import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class Tucker3DSequenceBox {
    var batches: [MLXArray] = []
    let maxBatches: Int

    init(maxBatches: Int) {
        self.maxBatches = maxBatches
    }

    func record(_ x: MLXArray) {
        guard batches.count < maxBatches else { return }
        let captured = x.ndim == 2 ? x.expandedDimensions(axis: 0) : x
        let f = captured.asType(.float32)
        eval(f)
        batches.append(f)
    }
}

final class Tucker3DLinearTap: Linear {
    let wrapped: Module
    var onForward: (MLXArray) -> Void

    init(wrapping module: Module, onForward: @escaping (MLXArray) -> Void) {
        self.wrapped = module
        self.onForward = onForward
        super.init(weight: MLXArray.zeros([1, 1], dtype: .float16), bias: nil)
        freeze()
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        onForward(x)
        if let ql = wrapped as? QuantizedLinear { return ql(x) }
        if let lin = wrapped as? Linear { return lin(x) }
        preconditionFailure("Unsupported tapped module: \(type(of: wrapped))")
    }
}

struct Tucker3DAttentionTarget {
    let layerIndex: Int
    let attentionPath: String
    let qProjPath: String
    let kProjPath: String
    let vProjPath: String
    let oProjPath: String
    let qNormPath: String?
    let kNormPath: String?
}

struct Tucker3DSurgeryGeometry {
    let hiddenSize: Int
    let attentionHeads: Int
    let kvHeads: Int
    let headDim: Int
    let rotaryDims: Int
    let ropeBase: Float
}

struct Tucker3DLayerSurgeryOutput {
    let manifest: Tucker3DLayerManifest
    let codec: Tucker3DLayerCodec
    let kReplacement: Module
    let vReplacement: Module
    let oReplacement: Module
}

private struct LayerProjectionSpec {
    let geometry: Tucker3DSurgeryGeometry
    let ranks: Tucker3DLayerRanks
    let sInv: MLXArray
    let saveDType: DType
}

private struct LayerRestorationInput {
    let target: Tucker3DAttentionTarget
    let geometry: Tucker3DSurgeryGeometry
    let config: Tucker3DGaugeConfig
    let codec: Tucker3DLayerCodec
    let qProj: Linear
    let kProj: Module
    let vProj: Module
    let wO: MLXArray
}

enum Tucker3DSurgeryLayerProcessor {
    static func processLayer(
        target: Tucker3DAttentionTarget,
        root: Module,
        geometry: Tucker3DSurgeryGeometry,
        config: Tucker3DGaugeConfig,
        batches: (x: [MLXArray], oRef: [MLXArray])
    ) throws(BasaltError) -> Tucker3DLayerSurgeryOutput {
        let named = Dictionary(root.namedModules(), uniquingKeysWith: { first, _ in first })
        guard let qLin = named[target.qProjPath] as? Linear,
              let kLin = named[target.kProjPath] as? Linear,
              let vLin = named[target.vProjPath] as? Linear,
              let oLin = named[target.oProjPath] as? Linear else {
            throw .modelConfigurationInvalid(path: target.attentionPath, reason: "tucker3d-gaugerope: missing attention projections")
        }
        let saveDType = preferredSaveDType(kLin, vLin, oLin)
        let (wQFull, _) = QTIPQuantizer.extractDenseWeight(qLin)
        let (wK, kBias) = QTIPQuantizer.extractDenseWeight(kLin)
        let (wV, vBias) = QTIPQuantizer.extractDenseWeight(vLin)
        let (wO, oBias) = QTIPQuantizer.extractDenseWeight(oLin)

        let hasGate = wQFull.dim(0) == 2 * geometry.attentionHeads * geometry.headDim
        let wQOnly = extractQueryOnlyWeight(wQFull, geometry: geometry, hasOutputGate: hasGate)
        let ranks = config.resolvedLayerRanks(
            kvHeads: geometry.kvHeads, headDim: geometry.headDim,
            rotaryDims: geometry.rotaryDims, hiddenSize: geometry.hiddenSize)
        let (s, sInv) = whiteningPair(batches: batches.x, dim: geometry.hiddenSize, damping: config.whiteningDamping)
        let kTilde = matmul(wK.asType(.float32), s).reshaped([geometry.kvHeads, geometry.headDim, geometry.hiddenSize])
        let vTilde = matmul(wV.asType(.float32), s).reshaped([geometry.kvHeads, geometry.headDim, geometry.hiddenSize])
        let qTilde = matmul(wQOnly, s).reshaped([geometry.attentionHeads, geometry.headDim, geometry.hiddenSize])

        let kRope = Tucker3DMath.complexGaugeHOOI(
            whitenedKey: kTilde[0..., 0 ..< geometry.rotaryDims, 0...],
            whitenedQuery: qTilde[0..., 0 ..< geometry.rotaryDims, 0...],
            rotaryDims: geometry.rotaryDims, ropeBase: geometry.ropeBase,
            ranks: (ranks.rH, ranks.rR, ranks.rInK), iterations: config.hooiIterations)
        let kNope = buildNopeFactors(
            kTilde: kTilde, geometry: geometry, ranks: ranks, uInK: kRope.uIn, hooiIterations: config.hooiIterations)
        let vRes = Tucker3DMath.realHOOI(
            tensor: vTilde, ranks: (ranks.rHv, ranks.rCv, ranks.rInV), iterations: config.hooiIterations)
        let projSpec = LayerProjectionSpec(geometry: geometry, ranks: ranks, sInv: sInv, saveDType: saveDType)
        let kProjTuple = buildKeyProjection(kRope: kRope, kNopeCore: kNope.mNope, spec: projSpec, bias: kBias)
        let vProjTuple = buildValueProjection(vRes: vRes, spec: projSpec, bias: vBias)

        let codec = makeCodec(target: target, geometry: geometry, kRope: kRope, kNope: kNope, vRes: vRes)
        let restInput = LayerRestorationInput(
            target: target, geometry: geometry, config: config, codec: codec,
            qProj: qLin, kProj: kProjTuple.module, vProj: vProjTuple.module, wO: wO)
        let restoredWO = restoreOutputIfTruncated(named: named, input: restInput, batches: batches)
        let oReplacement = Linear(weight: restoredWO.asType(saveDType), bias: oBias?.asType(saveDType))
        let manifest = Tucker3DLayerManifest(
            layerIndex: target.layerIndex,
            paths: Tucker3DLayerManifest.Paths(attn: target.attentionPath, q: target.qProjPath, k: target.kProjPath, v: target.vProjPath, o: target.oProjPath),
            shape: Tucker3DLayerManifest.Shape(kvHeads: geometry.kvHeads, attentionHeads: geometry.attentionHeads, headDim: geometry.headDim, rotaryDims: geometry.rotaryDims),
            ranks: ranks,
            ropeSubset: Tucker3DLayerManifest.RopeSubset(pairs: kRope.keptPairIndices, invFreq: kRope.invFreqSubset),
            factored: Tucker3DLayerManifest.Factored(k: kProjTuple.factored, v: vProjTuple.factored))
        return Tucker3DLayerSurgeryOutput(
            manifest: manifest, codec: codec,
            kReplacement: kProjTuple.module, vReplacement: vProjTuple.module, oReplacement: oReplacement)
    }
}

private struct NopeFactorResult {
    let uH: MLXArray?
    let uC: MLXArray?
    let mNope: MLXArray?
}

extension Tucker3DSurgeryLayerProcessor {
    private static func makeCodec(
        target: Tucker3DAttentionTarget,
        geometry: Tucker3DSurgeryGeometry,
        kRope: ComplexGaugeTuckerResult,
        kNope: NopeFactorResult,
        vRes: RealTuckerResult
    ) -> Tucker3DLayerCodec {
        Tucker3DLayerCodec(
            layerIndex: target.layerIndex, kvHeads: geometry.kvHeads, attentionHeads: geometry.attentionHeads,
            headDim: geometry.headDim, rotaryDims: geometry.rotaryDims, ropeBase: geometry.ropeBase,
            keptPairIndices: kRope.keptPairIndices, uHKRe: kRope.uHRe.materialized(), uHKIm: kRope.uHIm.materialized(),
            uKHNope: kNope.uH?.materialized(), uKCNope: kNope.uC?.materialized(),
            uHV: vRes.u0.materialized(), uCV: vRes.u1.materialized())
    }
    private static func preferredSaveDType(_ modules: Module...) -> DType {
        for mod in modules {
            if let ql = mod as? QuantizedLinear, [.float16, .bfloat16].contains(ql.scales.dtype) {
                return ql.scales.dtype
            }
            if let lin = mod as? Linear, [.float16, .bfloat16, .float32].contains(lin.weight.dtype) {
                return lin.weight.dtype
            }
        }
        return .bfloat16
    }

    private static func extractQueryOnlyWeight(
        _ wQFull: MLXArray, geometry: Tucker3DSurgeryGeometry, hasOutputGate: Bool
    ) -> MLXArray {
        let wf = wQFull.asType(.float32)
        guard hasOutputGate else { return wf }
        return wf.reshaped([geometry.attentionHeads, 2, geometry.headDim, geometry.hiddenSize])[0..., 0, 0..., 0...]
            .reshaped([geometry.attentionHeads * geometry.headDim, geometry.hiddenSize])
    }

    private static func whiteningPair(batches: [MLXArray], dim: Int, damping: Float) -> (s: MLXArray, sInv: MLXArray) {
        guard !batches.isEmpty else {
            let ident = MLXArray.eye(dim, dtype: .float32)
            return (ident, ident)
        }
        let stacked = concatenated(batches.map { $0.reshaped([-1, dim]).asType(.float32) }, axis: 0)
        let gram = matmul(stacked.T, stacked) / Float(max(1, stacked.dim(0)))
        return InputWhitenedSVD.computeWhiteningPair(hessian: gram, epsilonFloor: damping)
    }

    private static func buildNopeFactors(
        kTilde: MLXArray, geometry: Tucker3DSurgeryGeometry, ranks: Tucker3DLayerRanks, uInK: MLXArray, hooiIterations: Int
    ) -> NopeFactorResult {
        let dNope = geometry.headDim - geometry.rotaryDims
        guard dNope > 0, ranks.rNope > 0 else { return NopeFactorResult(uH: nil, uC: nil, mNope: nil) }
        let kNopeTilde = kTilde[0..., geometry.rotaryDims..., 0...]
        let res = Tucker3DMath.realHOOI(
            tensor: kNopeTilde, ranks: (ranks.rHNope, ranks.rNope, ranks.rInK), iterations: hooiIterations)
        let coreProj = Tucker3DMath.mode2Product(
            Tucker3DMath.mode1Product(Tucker3DMath.mode0Product(kNopeTilde, matrix: res.u0.T), matrix: res.u1.T),
            matrix: uInK.T)
        let mNope = Tucker3DMath.mode1Product(Tucker3DMath.mode0Product(coreProj, matrix: res.u0), matrix: res.u1)
        return NopeFactorResult(uH: res.u0, uC: res.u1, mNope: mNope)
    }

    private static func buildKeyProjection(
        kRope: ComplexGaugeTuckerResult, kNopeCore: MLXArray?, spec: LayerProjectionSpec, bias: MLXArray?
    ) -> (module: Module, factored: Bool) {
        let g = spec.geometry
        let (kvHeads, rH, rF, rIn) = (g.kvHeads, spec.ranks.rH, kRope.keptPairIndices.count, spec.ranks.rInK)
        let (hRe, hIm) = Tucker3DMath.complexMatmul(
            kRope.uHRe, kRope.uHIm, kRope.coreRe.reshaped([rH, rF * rIn]), kRope.coreIm.reshaped([rH, rF * rIn]))
        let hRe3 = hRe.reshaped([kvHeads, rF, rIn])
        let hIm3 = hIm.reshaped([kvHeads, rF, rIn])
        let mRope: MLXArray
        if kRope.keptPairIndices == Array(0 ..< (g.rotaryDims / 2)) {
            mRope = concatenated([hRe3, hIm3], axis: 1)
        } else {
            mRope = scatterRoPECore(re: hRe3, im: hIm3, indices: kRope.keptPairIndices, kvHeads: kvHeads, rotaryDims: g.rotaryDims, rIn: rIn)
        }
        let mFull = kNopeCore.map { concatenated([mRope, $0], axis: 1) } ?? mRope
        let core2D = mFull.reshaped([kvHeads * g.headDim, rIn])
        let pIn = matmul(kRope.uIn.T, spec.sInv)
        if rIn < g.hiddenSize {
            return (Tucker3DLinear(core: core2D.asType(spec.saveDType), pIn: pIn.asType(spec.saveDType), bias: bias?.asType(spec.saveDType)), true)
        }
        return (Linear(weight: matmul(core2D, pIn).asType(spec.saveDType), bias: bias?.asType(spec.saveDType)), false)
    }

    private static func scatterRoPECore(
        re: MLXArray, im: MLXArray, indices: [Int], kvHeads: Int, rotaryDims: Int, rIn: Int
    ) -> MLXArray {
        let half = rotaryDims / 2
        let rF = indices.count
        let reHost = re.asArray(Float.self)
        let imHost = im.asArray(Float.self)
        var out = [Float](repeating: 0, count: kvHeads * rotaryDims * rIn)
        for h in 0 ..< kvHeads {
            for (j, pairIdx) in indices.enumerated() {
                let srcOff = (h * rF + j) * rIn
                let dstRe = (h * rotaryDims + pairIdx) * rIn
                let dstIm = (h * rotaryDims + half + pairIdx) * rIn
                for k in 0 ..< rIn {
                    out[dstRe + k] = reHost[srcOff + k]
                    out[dstIm + k] = imHost[srcOff + k]
                }
            }
        }
        return MLXArray(out, [kvHeads, rotaryDims, rIn])
    }

    private static func buildValueProjection(
        vRes: RealTuckerResult, spec: LayerProjectionSpec, bias: MLXArray?
    ) -> (module: Module, factored: Bool) {
        let g = spec.geometry
        let mV = Tucker3DMath.mode1Product(
            Tucker3DMath.mode0Product(vRes.core, matrix: vRes.u0), matrix: vRes.u1
        ).reshaped([g.kvHeads * g.headDim, spec.ranks.rInV])
        let pIn = matmul(vRes.u2.T, spec.sInv)
        if spec.ranks.rInV < g.hiddenSize {
            return (Tucker3DLinear(core: mV.asType(spec.saveDType), pIn: pIn.asType(spec.saveDType), bias: bias?.asType(spec.saveDType)), true)
        }
        return (Linear(weight: matmul(mV, pIn).asType(spec.saveDType), bias: bias?.asType(spec.saveDType)), false)
    }
}

extension Tucker3DSurgeryLayerProcessor {
    fileprivate static func restoreOutputIfTruncated(
        named: [String: Module],
        input: LayerRestorationInput,
        batches: (x: [MLXArray], oRef: [MLXArray])
    ) -> MLXArray {
        let g = input.geometry
        let c = input.codec
        let isTruncated = c.rH < g.kvHeads || c.rR < g.rotaryDims || c.rNope < (g.headDim - g.rotaryDims)
            || c.rHv < g.kvHeads || c.rCv < g.headDim || (input.kProj is Tucker3DLinear) || (input.vProj is Tucker3DLinear)
        guard isTruncated, !batches.x.isEmpty, batches.x.count == batches.oRef.count else {
            return input.wO.asType(.float32)
        }
        let qNorm = input.target.qNormPath.flatMap { named[$0] as? RMSNorm }
        let kNorm = input.target.kNormPath.flatMap { named[$0] as? RMSNorm }
        var latList: [MLXArray] = []
        var refList: [MLXArray] = []
        for (xBatch, oRefBatch) in zip(batches.x, batches.oRef) where xBatch.dim(0) == 1 {
            let oLatFlat = forwardLatentBatch(xBatch, input: input, qNorm: qNorm, kNorm: kNorm)
            let oRefFlat = oRefBatch.reshaped([-1, g.attentionHeads * g.headDim])
            latList.append(oLatFlat)
            refList.append(matmul(oRefFlat.asType(.float32), input.wO.asType(.float32).T))
        }
        guard !latList.isEmpty else { return input.wO.asType(.float32) }
        return Tucker3DMath.restoreOutputProjection(
            originalWeight: input.wO,
            latentOutputs: concatenated(latList, axis: 0),
            referenceOutputs: concatenated(refList, axis: 0),
            ridge: input.config.obrRidge)
    }

    private static func forwardLatentBatch(
        _ xBatch: MLXArray, input: LayerRestorationInput, qNorm: RMSNorm?, kNorm: RMSNorm?
    ) -> MLXArray {
        let g = input.geometry
        let (b, l) = (xBatch.dim(0), xBatch.dim(1))
        let qRaw = input.qProj(xBatch)
        let hasGate = qRaw.dim(-1) == 2 * g.attentionHeads * g.headDim
        let qTensor: MLXArray
        let gateTensor: MLXArray?
        if hasGate {
            let parts = qRaw.reshaped([b, l, g.attentionHeads, 2 * g.headDim]).split(parts: 2, axis: -1)
            (qTensor, gateTensor) = (parts[0], parts[1].reshaped([b, l, -1]))
        } else {
            (qTensor, gateTensor) = (qRaw.reshaped([b, l, g.attentionHeads, g.headDim]), nil)
        }
        let kRaw = ((input.kProj as? Linear)?(xBatch) ?? xBatch).reshaped([b, l, g.kvHeads, g.headDim])
        let vRaw = ((input.vProj as? Linear)?(xBatch) ?? xBatch).reshaped([b, l, g.kvHeads, g.headDim])
        let qNormed = (qNorm.map { $0(qTensor) } ?? qTensor).transposed(0, 2, 1, 3)
        let kNormed = (kNorm.map { $0(kRaw) } ?? kRaw).transposed(0, 2, 1, 3)
        let qRot = GaugeRoPEKVCache.headMajor(
            GaugeRoPERotary.apply(GaugeRoPEKVCache.tokenMajor(qNormed), rotaryDims: g.rotaryDims, base: g.ropeBase), like: qNormed)
        let kRot = GaugeRoPEKVCache.headMajor(
            GaugeRoPERotary.apply(GaugeRoPEKVCache.tokenMajor(kNormed), rotaryDims: g.rotaryDims, base: g.ropeBase), like: kNormed)
        let att = Tucker3DGaugeRoPEKVCache(codec: input.codec).updateAndAttend(
            queries: qRot, keys: kRot, values: vRaw.transposed(0, 2, 1, 3), scale: pow(Float(g.headDim), -0.5), mask: .causal)
        var merged = att.transposed(0, 2, 1, 3).reshaped([b, l, g.attentionHeads * g.headDim])
        if let gateTensor { merged = sigmoid(gateTensor) * merged }
        return merged.reshaped([-1, g.attentionHeads * g.headDim])
    }
}
