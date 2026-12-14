import BasaltCore
import Foundation
import MLX
import MLXNN

final class SAM3DBodyAttention: Module {
    let numHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "proj") var proj: Linear

    init(embedDim: Int, numHeads: Int, queryDim: Int, keyDim: Int, valueDim: Int) {
        self.numHeads = numHeads
        self.headDim = max(1, embedDim / max(1, numHeads))
        self.scale = pow(Float(headDim), -0.5)
        self._toQ.wrappedValue = Linear(queryDim, embedDim)
        self._toK.wrappedValue = Linear(keyDim, embedDim)
        self._toV.wrappedValue = Linear(valueDim, embedDim)
        self._proj.wrappedValue = Linear(embedDim, queryDim)
    }

    func callAsFunction(query: MLXArray, key: MLXArray, value: MLXArray) -> MLXArray {
        let b = query.dim(0)
        let q = toQ(query).reshaped(b, query.dim(1), numHeads, headDim).transposed(0, 2, 1, 3)
        let k = toK(key).reshaped(b, key.dim(1), numHeads, headDim).transposed(0, 2, 1, 3)
        let v = toV(value).reshaped(b, value.dim(1), numHeads, headDim).transposed(0, 2, 1, 3)
        let out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        return proj(out.transposed(0, 2, 1, 3).reshaped(b, query.dim(1), numHeads * headDim))
    }
}

final class SAM3DBodyFFN: Module, UnaryLayer {
    @ModuleInfo(key: "layers") var layers: [Linear]

    init(embedDim: Int, feedforwardDim: Int, outputDim: Int, numFCs: Int) {
        var built: [Linear] = []
        let count = max(1, numFCs)
        for idx in 0 ..< count {
            let inD = idx == 0 ? embedDim : feedforwardDim
            let outD = idx == count - 1 ? outputDim : feedforwardDim
            built.append(Linear(inD, outD))
        }
        self._layers.wrappedValue = built
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        for (idx, layer) in layers.enumerated() {
            h = idx < layers.count - 1 ? gelu(layer(h)) : layer(h)
        }
        return h
    }
}

final class SAM3DBodyDecoderLayer: Module {
    let repeatPE: Bool
    let skipFirstPE: Bool

    @ModuleInfo(key: "ln_pe_1") var lnPe1: LayerNorm?
    @ModuleInfo(key: "ln_pe_2") var lnPe2: LayerNorm?
    @ModuleInfo(key: "ln1") var ln1: LayerNorm
    @ModuleInfo(key: "self_attn") var selfAttn: SAM3DBodyAttention
    @ModuleInfo(key: "ln2_1") var ln21: LayerNorm
    @ModuleInfo(key: "ln2_2") var ln22: LayerNorm
    @ModuleInfo(key: "cross_attn") var crossAttn: SAM3DBodyAttention
    @ModuleInfo(key: "ln3") var ln3: LayerNorm
    @ModuleInfo(key: "ffn") var ffn: SAM3DBodyFFN

    init(_ config: SAM3DBodyDecoderConfig, contextDim: Int, skipFirstPE: Bool) {
        let tokenDim = config.dim
        let attnDim = config.heads * config.dimHead
        self.repeatPE = config.repeatPe
        self.skipFirstPE = skipFirstPE
        self._lnPe1.wrappedValue = config.repeatPe ? LayerNorm(dimensions: tokenDim, eps: config.layerNormEps) : nil
        self._lnPe2.wrappedValue = config.repeatPe ? LayerNorm(dimensions: contextDim, eps: config.layerNormEps) : nil
        self._ln1.wrappedValue = LayerNorm(dimensions: tokenDim, eps: config.layerNormEps)
        self._selfAttn.wrappedValue = SAM3DBodyAttention(embedDim: attnDim, numHeads: config.heads, queryDim: tokenDim, keyDim: tokenDim, valueDim: tokenDim)
        self._ln21.wrappedValue = LayerNorm(dimensions: tokenDim, eps: config.layerNormEps)
        self._ln22.wrappedValue = LayerNorm(dimensions: contextDim, eps: config.layerNormEps)
        self._crossAttn.wrappedValue = SAM3DBodyAttention(embedDim: attnDim, numHeads: config.heads, queryDim: tokenDim, keyDim: contextDim, valueDim: contextDim)
        self._ln3.wrappedValue = LayerNorm(dimensions: tokenDim, eps: config.layerNormEps)
        self._ffn.wrappedValue = SAM3DBodyFFN(embedDim: tokenDim, feedforwardDim: config.mlpDim, outputDim: tokenDim, numFCs: 2)
    }

    func callAsFunction(
        tokens: MLXArray,
        context: MLXArray,
        tokenPE: MLXArray?,
        contextPE: MLXArray?
    ) -> MLXArray {
        let qSelf = (!skipFirstPE && repeatPE && tokenPE != nil) ? ln1(tokens) + tokenPE! : ln1(tokens)
        var h = tokens + selfAttn(query: qSelf, key: qSelf, value: ln1(tokens))
        let qCross = (repeatPE && tokenPE != nil) ? (lnPe1?(h) ?? ln21(h)) + tokenPE! : ln21(h)
        let kCross = (repeatPE && contextPE != nil) ? (lnPe2?(context) ?? ln22(context)) + contextPE! : ln22(context)
        h = h + crossAttn(query: qCross, key: kCross, value: ln22(context))
        return h + ffn(ln3(h))
    }
}

final class SAM3DBodyPromptableDecoder: Module {
    let config: SAM3DBodyDecoderConfig
    @ModuleInfo(key: "layers") var layers: [SAM3DBodyDecoderLayer]
    @ModuleInfo(key: "norm_final") var normFinal: LayerNorm

    init(_ config: SAM3DBodyDecoderConfig, contextDim: Int) {
        self.config = config
        self._layers.wrappedValue = (0 ..< config.depth).map { idx in
            SAM3DBodyDecoderLayer(config, contextDim: contextDim, skipFirstPE: idx == 0)
        }
        self._normFinal.wrappedValue = LayerNorm(dimensions: config.dim, eps: config.layerNormEps)
    }

    func callAsFunction(
        tokenEmbedding: MLXArray,
        imageEmbeddingNHWC: MLXArray,
        tokenAugment: MLXArray?,
        imageAugmentNHWC: MLXArray?,
        stepRefine: ((MLXArray, MLXArray?) -> MLXArray)? = nil
    ) -> (finalTokens: MLXArray, intermediates: [MLXArray]) {
        let (b, h, w, c) = (imageEmbeddingNHWC.dim(0), imageEmbeddingNHWC.dim(1), imageEmbeddingNHWC.dim(2), imageEmbeddingNHWC.dim(3))
        let flatContext = imageEmbeddingNHWC.reshaped(b, h * w, c)
        let flatAug = imageAugmentNHWC.map { broadcast($0, to: [b, h, w, c]).reshaped(b, h * w, c) }
        var tokens = tokenEmbedding
        var intermediates: [MLXArray] = []
        var prevEstimate: MLXArray? = nil
        for (idx, layer) in layers.enumerated() {
            tokens = layer(tokens: tokens, context: flatContext, tokenPE: tokenAugment, contextPE: flatAug)
            if config.doIntermPreds, idx < layers.count - 1, let stepRefine {
                let pred = stepRefine(normFinal(tokens), prevEstimate)
                intermediates.append(pred)
                prevEstimate = pred
            }
        }
        return (normFinal(tokens), intermediates)
    }
}

final class SAM3DBodyMHRHead: Module {
    struct BodyModelAssets {
        let baseShape: MLXArray
        let shapeVectors: MLXArray
        let faceShapeVectors: MLXArray
        let restJoints: MLXArray
        let keypointMapping: MLXArray?
    }

    let config: SAM3DBodyHeadConfig
    @ModuleInfo(key: "proj") var proj: SAM3DBodyFFN
    @ParameterInfo(key: "vertex_basis") var vertexBasis: MLXArray
    @ParameterInfo(key: "joint_regressor") var jointRegressor: MLXArray
    var bodyAssets: BodyModelAssets?

    init(inputDim: Int, headConfig: SAM3DBodyHeadConfig) {
        self.config = headConfig
        let ffDim = max(1, inputDim / max(1, headConfig.mlpChannelDivFactor))
        self._proj.wrappedValue = SAM3DBodyFFN(
            embedDim: inputDim,
            feedforwardDim: ffDim,
            outputDim: headConfig.numPoseParams,
            numFCs: headConfig.mlpDepth
        )
        self._vertexBasis.wrappedValue = MLXArray.zeros([headConfig.numPoseParams, headConfig.numMeshVertices * 3])
        self._jointRegressor.wrappedValue = MLXArray.zeros([headConfig.numPoseParams, headConfig.numJoints * 3])
    }

    func installBodyModelAssets(from rawWeights: [String: MLXArray]) {
        func lookup(_ suffix: String) -> MLXArray? {
            rawWeights[suffix] ?? rawWeights["model.\(suffix)"]
        }
        guard let base = lookup("head_pose.body_model.base_shape"),
              let shapes = lookup("head_pose.body_model.shape_vectors"),
              let faces = lookup("head_pose.body_model.face_shape_vectors"),
              let parentsArr = lookup("head_pose.body_model.joint_parents"),
              let offsetsArr = lookup("head_pose.body_model.joint_translation_offsets") else {
            return
        }
        let restJoints = Self.buildRestJoints(parents: parentsArr, offsets: offsetsArr)
        let kpMap = lookup("head_pose.keypoint_mapping")?.asType(.float32)
        self.bodyAssets = BodyModelAssets(
            baseShape: base.asType(.float32),
            shapeVectors: shapes.asType(.float32),
            faceShapeVectors: faces.asType(.float32),
            restJoints: restJoints,
            keypointMapping: kpMap
        )
    }

    func callAsFunction(_ poseToken: MLXArray, initEstimate: MLXArray? = nil) -> MLXArray {
        let pred = proj(poseToken)
        return initEstimate.map { pred + $0 } ?? pred
    }

    func regressMeshAndJoints(_ poseParams: MLXArray) -> (vertices3D: MLXArray, joints3D: MLXArray) {
        if let assets = bodyAssets {
            return regressFromBodyAssets(poseParams: poseParams, assets: assets)
        }
        let batch = poseParams.dim(0)
        let verts = matmul(poseParams.asType(vertexBasis.dtype), vertexBasis).reshaped(batch, config.numMeshVertices, 3)
        let joints = matmul(poseParams.asType(jointRegressor.dtype), jointRegressor).reshaped(batch, config.numJoints, 3)
        return (verts, joints)
    }

    private func regressFromBodyAssets(poseParams: MLXArray, assets: BodyModelAssets) -> (vertices3D: MLXArray, joints3D: MLXArray) {
        let b = poseParams.dim(0)
        let p = poseParams.asType(.float32)
        let numVerts = assets.baseShape.dim(0)
        let rot6D = p[0..., 0 ..< 6]
        let shapeStart = 6 + config.bodyContDim
        let shapeEnd = min(p.dim(1), shapeStart + min(config.numShapeComps, assets.shapeVectors.dim(0)))
        let faceStart = shapeStart + config.numShapeComps + config.numScaleComps + config.numHandComps * 2
        let faceEnd = min(p.dim(1), faceStart + min(config.numFaceComps, assets.faceShapeVectors.dim(0)))
        var verts = broadcast(assets.baseShape.expandedDimensions(axis: 0), to: [b, numVerts, 3])
        if shapeEnd > shapeStart {
            let sCoef = p[0..., shapeStart ..< shapeEnd]
            let sBasis = assets.shapeVectors[0 ..< (shapeEnd - shapeStart)].reshaped(shapeEnd - shapeStart, numVerts * 3)
            verts = verts + matmul(sCoef, sBasis).reshaped(b, numVerts, 3)
        }
        if faceEnd > faceStart {
            let fCoef = p[0..., faceStart ..< faceEnd]
            let fBasis = assets.faceShapeVectors[0 ..< (faceEnd - faceStart)].reshaped(faceEnd - faceStart, numVerts * 3)
            verts = verts + matmul(fCoef, fBasis).reshaped(b, numVerts, 3)
        }
        let rot = Self.rotationMatrixFrom6D(rot6D)
        let rotVerts = matmul(verts, rot.transposed(0, 2, 1))
        let restB = broadcast(assets.restJoints.expandedDimensions(axis: 0), to: [b, assets.restJoints.dim(0), 3])
        let rotSkel = matmul(restB, rot.transposed(0, 2, 1))
        if config.numJoints == rotSkel.dim(1) {
            return (rotVerts, rotSkel)
        }
        if let kpMap = assets.keypointMapping, kpMap.dim(1) == numVerts + rotSkel.dim(1) {
            let combined = concatenated([rotVerts, rotSkel], axis: 1)
            let count = min(config.numJoints, kpMap.dim(0))
            let joints = matmul(kpMap[0 ..< count], combined)
            return (rotVerts, joints)
        }
        return (rotVerts, rotSkel[0..., 0 ..< min(config.numJoints, rotSkel.dim(1)), 0...])
    }

    private static func rotationMatrixFrom6D(_ rot6D: MLXArray) -> MLXArray {
        let eps = Float(1e-6)
        let a1 = rot6D[0..., 0 ..< 3]
        let a2 = rot6D[0..., 3 ..< 6]
        let b1 = a1 / maximum(sqrt(sum(a1 * a1, axis: -1, keepDims: true)), MLXArray(eps))
        let proj = sum(b1 * a2, axis: -1, keepDims: true) * b1
        let orth = a2 - proj
        let b2 = orth / maximum(sqrt(sum(orth * orth, axis: -1, keepDims: true)), MLXArray(eps))
        let b3 = stacked([
            b1[0..., 1] * b2[0..., 2] - b1[0..., 2] * b2[0..., 1],
            b1[0..., 2] * b2[0..., 0] - b1[0..., 0] * b2[0..., 2],
            b1[0..., 0] * b2[0..., 1] - b1[0..., 1] * b2[0..., 0],
        ], axis: -1)
        return stacked([b1, b2, b3], axis: -1)
    }

    private static func buildRestJoints(parents: MLXArray, offsets: MLXArray) -> MLXArray {
        eval(parents, offsets)
        let parentIDs = parents.asType(.int32).asArray(Int32.self)
        let flatOff = offsets.asType(.float32).asArray(Float.self)
        let n = parentIDs.count
        guard n > 0, flatOff.count >= n * 3 else {
            return MLXArray.zeros([max(1, n), 3], dtype: .float32)
        }
        var world = [Float](repeating: 0, count: n * 3)
        var resolved = [Bool](repeating: false, count: n)
        for _ in 0 ..< n {
            var progressed = false
            for idx in 0 ..< n where !resolved[idx] {
                let p = Int(parentIDs[idx])
                if p < 0 || p >= n || p == idx {
                    for c in 0 ..< 3 { world[idx * 3 + c] = flatOff[idx * 3 + c] }
                    resolved[idx] = true
                    progressed = true
                } else if resolved[p] {
                    for c in 0 ..< 3 { world[idx * 3 + c] = world[p * 3 + c] + flatOff[idx * 3 + c] }
                    resolved[idx] = true
                    progressed = true
                }
            }
            if !progressed { break }
        }
        return MLXArray(world, [n, 3])
    }
}

final class SAM3DBodyCameraHead: Module {
    @ModuleInfo(key: "proj") var proj: SAM3DBodyFFN

    init(inputDim: Int, headConfig: SAM3DBodyHeadConfig) {
        let ffDim = max(1, inputDim / max(1, headConfig.mlpChannelDivFactor))
        self._proj.wrappedValue = SAM3DBodyFFN(
            embedDim: inputDim,
            feedforwardDim: ffDim,
            outputDim: headConfig.numCameraParams,
            numFCs: headConfig.mlpDepth
        )
    }

    func callAsFunction(_ poseToken: MLXArray, initEstimate: MLXArray? = nil) -> MLXArray {
        let pred = proj(poseToken)
        return initEstimate.map { pred + $0 } ?? pred
    }
}
