import BasaltCore
import Foundation
import MLX
import MLXNN

public struct ChunkedCrossEntropyConfig: Sendable, Equatable {
    public var chunkSize: Int
    public var softcap: Float?
    public var zLossWeight: Float
    public var ignoreIndex: Int32

    public init(
        chunkSize: Int = 256,
        softcap: Float? = nil,
        zLossWeight: Float = 0,
        ignoreIndex: Int32 = VarlenPackingCore.ignoreIndex
    ) {
        self.chunkSize = chunkSize
        self.softcap = softcap
        self.zLossWeight = zLossWeight
        self.ignoreIndex = ignoreIndex
    }
}

public enum ChunkedCrossEntropyKernel {
    public static let supportedDTypes: Set<DType> = [.float32, .bfloat16, .float16]

    private struct DenseFlags: Sendable {
        let computeWeightGrads: Bool
        let scalarLoss: Bool
        let config: ChunkedCrossEntropyConfig
    }

    private struct DenseSpec: Sendable {
        let rows: Int
        let vocab: Int
        let hiddenDim: Int
        let hasBias: Bool
        let computeWeightGrads: Bool
        let scalarLoss: Bool
        let config: ChunkedCrossEntropyConfig
    }

    public static func loss(
        hidden: MLXArray, weight: MLXArray, bias: MLXArray? = nil, targets: MLXArray,
        lossMask: MLXArray? = nil, config: ChunkedCrossEntropyConfig = ChunkedCrossEntropyConfig()
    ) -> MLXArray {
        runDense(
            hidden: hidden, weight: weight, bias: bias, targets: targets,
            lossMask: lossMask, flags: DenseFlags(computeWeightGrads: true, scalarLoss: true, config: config)
        )
    }

    public static func loss(
        hidden: MLXArray, head: Module, targets: MLXArray,
        lossMask: MLXArray? = nil, config: ChunkedCrossEntropyConfig = ChunkedCrossEntropyConfig()
    ) -> MLXArray {
        dispatchHead(hidden: hidden, head: head, targets: targets, lossMask: lossMask, config: config, scalarLoss: true)
    }

    public static func tokenLogProbs(
        hidden: MLXArray, weight: MLXArray, bias: MLXArray? = nil, targets: MLXArray,
        config: ChunkedCrossEntropyConfig = ChunkedCrossEntropyConfig()
    ) -> MLXArray {
        runDense(
            hidden: hidden, weight: weight, bias: bias, targets: targets,
            lossMask: nil, flags: DenseFlags(computeWeightGrads: true, scalarLoss: false, config: config)
        )
    }

    public static func tokenLogProbs(
        hidden: MLXArray, head: Module, targets: MLXArray,
        config: ChunkedCrossEntropyConfig = ChunkedCrossEntropyConfig()
    ) -> MLXArray {
        dispatchHead(hidden: hidden, head: head, targets: targets, lossMask: nil, config: config, scalarLoss: false)
    }

    public static func referenceLoss(
        hidden: MLXArray, weight: MLXArray, bias: MLXArray? = nil, targets: MLXArray,
        lossMask: MLXArray? = nil, config: ChunkedCrossEntropyConfig = ChunkedCrossEntropyConfig()
    ) -> MLXArray {
        chunkedPureMLX(
            hidden: hidden, projector: { chunkLinear($0, weight: weight, bias: bias) },
            targets: targets, lossMask: lossMask, config: config, scalarLoss: true
        )
    }

    package static func chunkedLogitLoss(
        logits: MLXArray, targets: MLXArray, lossMask: MLXArray?, config: ChunkedCrossEntropyConfig
    ) -> MLXArray {
        let rows = targets.size
        guard rows > 0 else { return MLXArray(Float(0), dtype: .float32) }
        let flatLogits = logits.reshaped(rows, logits.dim(-1)).asType(.float32)
        let flatTargets = targets.reshaped(rows).asType(.int32)
        let rw = normalizedRowWeights(targets: flatTargets, lossMask: lossMask, rows: rows, ignoreIndex: config.ignoreIndex)
        let chunk = max(1, config.chunkSize)
        var total = MLXArray(Float(0), dtype: .float32)
        for start in stride(from: 0, to: rows, by: chunk) {
            let end = min(start + chunk, rows)
            let rowLoss = pureMLXRowNLL(logits: flatLogits[start ..< end], targets: flatTargets[start ..< end], config: config)
            total = total + (rowLoss * rw[start ..< end]).sum()
        }
        return total
    }

    private static func dispatchHead(
        hidden: MLXArray, head: Module, targets: MLXArray,
        lossMask: MLXArray?, config: ChunkedCrossEntropyConfig, scalarLoss: Bool
    ) -> MLXArray {
        let headTrainable = !head.trainableParameters().flattened().isEmpty
        if ObjectIdentifier(type(of: head)) == ObjectIdentifier(Linear.self), let linear = head as? Linear {
            return runDense(
                hidden: hidden, weight: linear.weight, bias: linear.bias, targets: targets,
                lossMask: lossMask, flags: DenseFlags(computeWeightGrads: headTrainable, scalarLoss: scalarLoss, config: config)
            )
        }
        if ObjectIdentifier(type(of: head)) == ObjectIdentifier(Embedding.self), let emb = head as? Embedding {
            return runDense(
                hidden: hidden, weight: emb.weight, bias: nil, targets: targets,
                lossMask: lossMask, flags: DenseFlags(computeWeightGrads: headTrainable, scalarLoss: scalarLoss, config: config)
            )
        }
        if !headTrainable, let frozen = makeSendableProjector(for: head) {
            return runFrozenProjector(
                hidden: hidden, frozen: frozen, targets: targets,
                lossMask: lossMask, config: config, scalarLoss: scalarLoss
            )
        }
        guard let projector = makeProjector(for: head) else {
            return scalarLoss ? MLXArray(Float(0), dtype: .float32) : MLXArray.zeros(targets.shape, dtype: .float32)
        }
        return chunkedPureMLX(
            hidden: hidden, projector: projector, targets: targets,
            lossMask: lossMask, config: config, scalarLoss: scalarLoss
        )
    }

    private struct QuantizedHeadSpec {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray?
        let bias: MLXArray?
        let groupSize: Int
        let bits: Int
        let mode: QuantizationMode
    }

    private static func makeSendableProjector(for head: Module) -> FrozenProjection? {
        if ObjectIdentifier(type(of: head)) == ObjectIdentifier(QuantizedLinear.self),
           let q = head as? QuantizedLinear, q.globalScale == nil {
            return makeQuantizedProjection(QuantizedHeadSpec(
                weight: q.weight, scales: q.scales, biases: q.biases, bias: q.bias,
                groupSize: q.groupSize, bits: q.bits, mode: q.mode
            ))
        }
        if ObjectIdentifier(type(of: head)) == ObjectIdentifier(QuantizedEmbedding.self),
           let q = head as? QuantizedEmbedding, q.globalScale == nil {
            return makeQuantizedProjection(QuantizedHeadSpec(
                weight: q.weight, scales: q.scales, biases: q.biases, bias: nil,
                groupSize: q.groupSize, bits: q.bits, mode: q.mode
            ))
        }
        if ObjectIdentifier(type(of: head)) == ObjectIdentifier(NF4Linear.self),
           let nf4 = head as? NF4Linear {
            var extras: [MLXArray] = [nf4.weight, nf4.scales]
            if let b = nf4.bias { extras.append(b) }
            let (hasB, gs) = (nf4.bias != nil, nf4.groupSize)
            return FrozenProjection(extras: extras) { x, tensors in
                let y = NF4Metal.matmul(x, codes: tensors[0], scales: tensors[1], groupSize: gs, training: true)
                return hasB ? (y + tensors[2]) : y
            }
        }
        return nil
    }

    private static func makeQuantizedProjection(_ spec: QuantizedHeadSpec) -> FrozenProjection {
        var extras: [MLXArray] = [spec.weight, spec.scales]
        if let zb = spec.biases { extras.append(zb) }
        if let b = spec.bias { extras.append(b) }
        let (hasZB, hasB, gs, bits, mode) = (spec.biases != nil, spec.bias != nil, spec.groupSize, spec.bits, spec.mode)
        return FrozenProjection(extras: extras) { x, tensors in
            let zb: MLXArray? = hasZB ? tensors[2] : nil
            let b: MLXArray? = hasB ? tensors[hasZB ? 3 : 2] : nil
            let y = quantizedMM(
                x, tensors[0], scales: tensors[1], biases: zb, transpose: true,
                groupSize: gs, bits: bits, mode: mode
            )
            return b.map { y + $0 } ?? y
        }
    }

    private static func makeProjector(for head: Module) -> ((MLXArray) -> MLXArray)? {
        if let embedding = head as? Embedding { return { embedding.asLinear($0) } }
        if let unary = head as? any UnaryLayer { return { unary($0) } }
        return nil
    }
}

extension ChunkedCrossEntropyKernel {
    private static func runDense(
        hidden: MLXArray, weight: MLXArray, bias: MLXArray?,
        targets: MLXArray, lossMask: MLXArray?, flags: DenseFlags
    ) -> MLXArray {
        let config = flags.config
        let d = hidden.dim(-1)
        let rows = d > 0 ? hidden.size / d : 0
        let vocab = weight.dim(0)
        guard rows > 0, d > 0, vocab > 0 else {
            return flags.scalarLoss ? MLXArray(Float(0), dtype: .float32) : MLXArray.zeros(targets.shape, dtype: .float32)
        }
        guard canUseMetal(hidden.dtype, weight.dtype) else {
            return chunkedPureMLX(
                hidden: hidden, projector: { chunkLinear($0, weight: weight, bias: bias) },
                targets: targets, lossMask: lossMask, config: config, scalarLoss: flags.scalarLoss
            )
        }
        let effConfig = flags.scalarLoss ? config : ChunkedCrossEntropyConfig(
            chunkSize: config.chunkSize, softcap: config.softcap, zLossWeight: 0, ignoreIndex: config.ignoreIndex
        )
        let spec = DenseSpec(
            rows: rows, vocab: vocab, hiddenDim: d, hasBias: bias != nil,
            computeWeightGrads: flags.computeWeightGrads, scalarLoss: flags.scalarLoss, config: effConfig
        )
        let h2d = hidden.reshaped(rows, d)
        let t1d = targets.reshaped(rows).asType(.int32)
        let rw = flags.scalarLoss
            ? normalizedRowWeights(targets: t1d, lossMask: lossMask, rows: rows, ignoreIndex: effConfig.ignoreIndex)
            : MLXArray.ones([rows], dtype: .float32)
        var args = [h2d, weight, t1d, rw]
        if let bias { args.append(bias) }
        let out = makeDenseFunction(spec: spec)(args)[0]
        return flags.scalarLoss ? out : out.reshaped(targets.shape)
    }

    private static func makeDenseFunction(spec: DenseSpec) -> @Sendable ([MLXArray]) -> [MLXArray] {
        CustomFunction {
            Forward { arrays in
                chunkedForward(
                    rows: spec.rows, targets: arrays[2], weights: arrays[3],
                    config: spec.config, scalarLoss: spec.scalarLoss
                ) { chunkLinear(arrays[0][$0], weight: arrays[1], bias: spec.hasBias ? arrays[4] : nil) }
            }
            VJP { primals, cotangents in
                denseVJP(primals: primals, cotangent: cotangents[0], spec: spec)
            }
        }
    }

    private static func denseVJP(primals: [MLXArray], cotangent: MLXArray, spec: DenseSpec) -> [MLXArray] {
        let chunk = max(1, spec.config.chunkSize)
        let (h, w, t, rw) = (primals[0], primals[1], primals[2], primals[3])
        let b = spec.hasBias ? primals[4] : nil
        let effectiveWeights = spec.scalarLoss ? rw : -cotangent.reshaped(spec.rows).asType(.float32)
        let gradLoss = spec.scalarLoss ? cotangent.reshaped([1]).asType(.float32) : MLXArray([Float(1)])
        var dHChunks: [MLXArray] = []
        var dWAcc = spec.computeWeightGrads ? MLXArray.zeros([spec.vocab, spec.hiddenDim], dtype: .float32) : nil
        var dBAcc = (spec.computeWeightGrads && spec.hasBias) ? MLXArray.zeros([spec.vocab], dtype: .float32) : nil
        for start in stride(from: 0, to: spec.rows, by: chunk) {
            let end = min(start + chunk, spec.rows)
            let hChunk = h[start ..< end]
            let logits = chunkLinear(hChunk, weight: w, bias: b)
            let dLogits = metalBackward(
                logits: logits, targets: t[start ..< end], weights: effectiveWeights[start ..< end],
                gradLoss: gradLoss, config: spec.config
            )
            dHChunks.append(matmul(dLogits, w.asType(.float32)).asType(h.dtype))
            if let curW = dWAcc { dWAcc = curW + matmul(dLogits.T, hChunk.asType(.float32)) }
            if let curB = dBAcc { dBAcc = curB + dLogits.sum(axis: 0) }
        }
        let dH = (dHChunks.count == 1 ? dHChunks[0] : concatenated(dHChunks, axis: 0)).reshaped(h.shape)
        let dW = dWAcc?.asType(w.dtype) ?? MLXArray.zeros(like: w)
        var grads = [dH, dW, MLXArray.zeros(like: t), MLXArray.zeros(like: rw)]
        if let b { grads.append(dBAcc?.asType(b.dtype) ?? MLXArray.zeros(like: b)) }
        return grads
    }
}

extension ChunkedCrossEntropyKernel {
    private struct FrozenProjection {
        let extras: [MLXArray]
        let project: @Sendable (MLXArray, [MLXArray]) -> MLXArray
    }

    private static func runFrozenProjector(
        hidden: MLXArray, frozen: FrozenProjection,
        targets: MLXArray, lossMask: MLXArray?, config: ChunkedCrossEntropyConfig, scalarLoss: Bool
    ) -> MLXArray {
        let d = hidden.dim(-1)
        let rows = d > 0 ? hidden.size / d : 0
        guard rows > 0, d > 0 else {
            return scalarLoss ? MLXArray(Float(0), dtype: .float32) : MLXArray.zeros(targets.shape, dtype: .float32)
        }
        guard canUseMetal(hidden.dtype, hidden.dtype) else {
            return chunkedPureMLX(
                hidden: hidden, projector: { frozen.project($0, frozen.extras) }, targets: targets,
                lossMask: lossMask, config: config, scalarLoss: scalarLoss
            )
        }
        let effCfg = scalarLoss ? config : ChunkedCrossEntropyConfig(
            chunkSize: config.chunkSize, softcap: config.softcap, zLossWeight: 0, ignoreIndex: config.ignoreIndex
        )
        let h2d = hidden.reshaped(rows, d)
        let t1d = targets.reshaped(rows).asType(.int32)
        let rw = scalarLoss
            ? normalizedRowWeights(targets: t1d, lossMask: lossMask, rows: rows, ignoreIndex: effCfg.ignoreIndex)
            : MLXArray.ones([rows], dtype: .float32)
        let out = makeFrozenFunction(rows: rows, project: frozen.project, config: effCfg, scalarLoss: scalarLoss)([h2d, t1d, rw] + frozen.extras)[0]
        return scalarLoss ? out : out.reshaped(targets.shape)
    }

    private static func makeFrozenFunction(
        rows: Int, project: @escaping @Sendable (MLXArray, [MLXArray]) -> MLXArray,
        config: ChunkedCrossEntropyConfig, scalarLoss: Bool
    ) -> @Sendable ([MLXArray]) -> [MLXArray] {
        let chunk = max(1, config.chunkSize)
        return CustomFunction {
            Forward { arrays in
                let extras = Array(arrays.dropFirst(3))
                return chunkedForward(
                    rows: rows, targets: arrays[1], weights: arrays[2], config: config, scalarLoss: scalarLoss
                ) { project(arrays[0][$0], extras) }
            }
            VJP { primals, cotangents in
                let extras = Array(primals.dropFirst(3))
                let effW = scalarLoss ? primals[2] : -cotangents[0].reshaped(rows).asType(.float32)
                let gradLoss = scalarLoss ? cotangents[0].reshaped([1]).asType(.float32) : MLXArray([Float(1)])
                var dHChunks: [MLXArray] = []
                for start in stride(from: 0, to: rows, by: chunk) {
                    let end = min(start + chunk, rows)
                    let hChunk = primals[0][start ..< end]
                    let dLogits = metalBackward(
                        logits: project(hChunk, extras), targets: primals[1][start ..< end],
                        weights: effW[start ..< end], gradLoss: gradLoss, config: config
                    )
                    let dH = vjp(
                        { inputs in [project(inputs[0], extras).asType(.float32)] },
                        primals: [hChunk],
                        cotangents: [dLogits]
                    ).1[0]
                    dHChunks.append(dH.asType(hChunk.dtype))
                }
                let dHAll = (dHChunks.count == 1 ? dHChunks[0] : concatenated(dHChunks, axis: 0)).reshaped(primals[0].shape)
                return [dHAll] + primals.dropFirst().map { MLXArray.zeros(like: $0) }
            }
        }
    }

    private static func chunkedForward(
        rows: Int, targets: MLXArray, weights: MLXArray,
        config: ChunkedCrossEntropyConfig, scalarLoss: Bool, logitsForRange: (Range<Int>) -> MLXArray
    ) -> [MLXArray] {
        let chunk = max(1, config.chunkSize)
        if scalarLoss {
            var total = MLXArray(Float(0), dtype: .float32)
            for start in stride(from: 0, to: rows, by: chunk) {
                let end = min(start + chunk, rows)
                let range = start ..< end
                total = total + metalForward(
                    logits: logitsForRange(range), targets: targets[range], weights: weights[range], config: config
                ).sum()
            }
            return [total]
        }
        var chunks: [MLXArray] = []
        for start in stride(from: 0, to: rows, by: chunk) {
            let end = min(start + chunk, rows)
            let range = start ..< end
            chunks.append(-metalForward(
                logits: logitsForRange(range), targets: targets[range], weights: weights[range], config: config
            ))
        }
        return [chunks.count == 1 ? chunks[0] : concatenated(chunks, axis: 0)]
    }
}

extension ChunkedCrossEntropyKernel {
    private static func chunkedPureMLX(
        hidden: MLXArray, projector: (MLXArray) -> MLXArray, targets: MLXArray,
        lossMask: MLXArray?, config: ChunkedCrossEntropyConfig, scalarLoss: Bool
    ) -> MLXArray {
        let d = hidden.dim(-1)
        let rows = d > 0 ? hidden.size / d : 0
        guard rows > 0, d > 0 else {
            return scalarLoss ? MLXArray(Float(0), dtype: .float32) : MLXArray.zeros(targets.shape, dtype: .float32)
        }
        if Device.defaultDevice() == .gpu && hidden.dtype == .float64 {
            return Device.withDefaultDevice(.cpu) {
                chunkedPureMLX(hidden: hidden, projector: projector, targets: targets, lossMask: lossMask, config: config, scalarLoss: scalarLoss)
            }
        }
        let h2d = hidden.reshaped(rows, d)
        let t1d = targets.reshaped(rows).asType(.int32)
        let chunk = max(1, config.chunkSize)
        if scalarLoss {
            let rw = normalizedRowWeights(targets: t1d, lossMask: lossMask, rows: rows, ignoreIndex: config.ignoreIndex)
            var total = MLXArray(Float(0), dtype: .float32)
            for start in stride(from: 0, to: rows, by: chunk) {
                let end = min(start + chunk, rows)
                let rowLoss = pureMLXRowNLL(logits: projector(h2d[start ..< end]).asType(.float32), targets: t1d[start ..< end], config: config)
                total = total + (rowLoss * rw[start ..< end]).sum()
            }
            return total
        }
        var chunks: [MLXArray] = []
        let lpCfg = ChunkedCrossEntropyConfig(chunkSize: chunk, softcap: config.softcap, zLossWeight: 0, ignoreIndex: config.ignoreIndex)
        for start in stride(from: 0, to: rows, by: chunk) {
            let end = min(start + chunk, rows)
            let tChunk = t1d[start ..< end]
            let nll = pureMLXRowNLL(logits: projector(h2d[start ..< end]).asType(.float32), targets: tChunk, config: lpCfg)
            chunks.append(MLX.where(tChunk .!= MLXArray(config.ignoreIndex), -nll, MLXArray(Float(0))))
        }
        return (chunks.count == 1 ? chunks[0] : concatenated(chunks, axis: 0)).reshaped(targets.shape)
    }

    private static func pureMLXRowNLL(logits: MLXArray, targets: MLXArray, config: ChunkedCrossEntropyConfig) -> MLXArray {
        var z = logits
        if let cap = config.softcap, cap > 0 { z = MLX.tanh(z / cap) * cap }
        let safeT = MLX.where(targets .== MLXArray(config.ignoreIndex), MLXArray.zeros(like: targets), targets)
        let lse = MLX.logSumExp(z, axis: -1)
        let targetZ = MLX.takeAlong(z, safeT.expandedDimensions(axis: -1), axis: -1).squeezed(axis: -1)
        let ce = lse - targetZ
        return config.zLossWeight > 0 ? (ce + MLXArray(config.zLossWeight) * lse * lse) : ce
    }

    private static func canUseMetal(_ hType: DType, _ wType: DType) -> Bool {
        Device.defaultDevice() == .gpu && supportedDTypes.contains(hType) && supportedDTypes.contains(wType)
    }

    private static func chunkLinear(_ h: MLXArray, weight: MLXArray, bias: MLXArray?) -> MLXArray {
        let raw = h.dtype == weight.dtype ? matmul(h, weight.T) : matmul(h.asType(.float32), weight.asType(.float32).T)
        return bias.map { raw + $0.asType(raw.dtype) } ?? raw
    }

    private static func normalizedRowWeights(
        targets: MLXArray, lossMask: MLXArray?, rows: Int, ignoreIndex: Int32
    ) -> MLXArray {
        let base = (lossMask?.reshaped(rows) ?? MLXArray.ones([rows], dtype: .float32)).asType(.float32)
        let active = MLX.where(targets .== MLXArray(ignoreIndex), MLXArray(Float(0)), MLX.maximum(base, MLXArray(Float(0))))
        return stopGradient(active / MLX.maximum(active.sum(), MLXArray(Float(1))))
    }

    private static func metalForward(
        logits: MLXArray, targets: MLXArray, weights: MLXArray, config: ChunkedCrossEntropyConfig
    ) -> MLXArray {
        let m = logits.dim(0)
        let params = MLXArray([config.softcap ?? 0, config.zLossWeight])
        let ignore = MLXArray([config.ignoreIndex])
        return ChunkedCrossEntropyMSL.forwardKernel(
            [logits, targets.asType(.int32), weights.asType(.float32), params, ignore],
            template: [("T", logits.dtype)], grid: (ChunkedCrossEntropyMSL.threads, m, 1),
            threadGroup: (ChunkedCrossEntropyMSL.threads, 1, 1), outputShapes: [[m]], outputDTypes: [.float32]
        )[0]
    }

    private static func metalBackward(
        logits: MLXArray, targets: MLXArray, weights: MLXArray, gradLoss: MLXArray, config: ChunkedCrossEntropyConfig
    ) -> MLXArray {
        let m = logits.dim(0), v = logits.dim(1)
        let params = MLXArray([config.softcap ?? 0, config.zLossWeight])
        let ignore = MLXArray([config.ignoreIndex])
        return ChunkedCrossEntropyMSL.backwardKernel(
            [logits, targets.asType(.int32), weights.asType(.float32), gradLoss.asType(.float32), params, ignore],
            template: [("T", logits.dtype)], grid: (ChunkedCrossEntropyMSL.threads, m, 1),
            threadGroup: (ChunkedCrossEntropyMSL.threads, 1, 1), outputShapes: [[m, v]], outputDTypes: [.float32]
        )[0]
    }
}

private enum ChunkedCrossEntropyMSL {
    static let threads = 256
    static let header = """
        #include <metal_math>
        #include <metal_simdgroup>
        inline float basalt_ce_tanh_safe(float u) {
            if (isnan(u)) { return u; }
            if (u > 20.0f) { return 1.0f; }
            if (u < -20.0f) { return -1.0f; }
            return metal::tanh(u);
        }
        inline float basalt_ce_softcap(float x, float cap) { return (cap > 0.0f) ? (cap * basalt_ce_tanh_safe(x / cap)) : x; }
        inline float basalt_ce_softcap_deriv(float x, float cap) {
            if (!(cap > 0.0f)) { return 1.0f; }
            const float t = basalt_ce_tanh_safe(x / cap);
            return (1.0f - t) * (1.0f + t);
        }
        template <typename PtrLogits>
        inline void basalt_ce_row_lse(
            PtrLogits logits, size_t row_base, int V, float softcap, int tid, int lane, int sg,
            threadgroup float* tg_m, threadgroup float* tg_s, threadgroup int* tg_bad,
            thread float& out_m, thread float& out_s, thread int& out_bad
        ) {
            float m_loc = -INFINITY, s_loc = 0.0f;
            int bad = 0;
            for (uint col = uint(tid); col < uint(V); col += 256u) {
                const float x = basalt_ce_softcap(float(logits[row_base + size_t(col)]), softcap);
                if (isnan(x) || x == INFINITY) { bad = 1; }
                else if (x > -INFINITY) {
                    if (x > m_loc) { s_loc = s_loc * ((s_loc > 0.0f) ? metal::exp(m_loc - x) : 0.0f) + 1.0f; m_loc = x; }
                    else { s_loc += metal::exp(x - m_loc); }
                }
            }
            const int sg_bad = simd_max(bad);
            const float sg_m = simd_max(m_loc);
            const float sg_s = simd_sum(s_loc * ((s_loc > 0.0f) ? metal::exp(m_loc - sg_m) : 0.0f));
            if (lane == 0) { tg_m[sg] = sg_m; tg_s[sg] = sg_s; tg_bad[sg] = sg_bad; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                const float b_m = (lane < 8) ? tg_m[lane] : -INFINITY, b_s = (lane < 8) ? tg_s[lane] : 0.0f;
                const int row_bad = simd_max((lane < 8) ? tg_bad[lane] : 0);
                const float row_m = simd_max(b_m);
                const float row_s = simd_sum(b_s * ((b_s > 0.0f) ? metal::exp(b_m - row_m) : 0.0f));
                if (lane == 0) { tg_m[0] = row_m; tg_s[0] = row_s; tg_bad[0] = row_bad; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            out_m = tg_m[0]; out_s = tg_s[0]; out_bad = tg_bad[0];
        }
        """

    static let forwardSource = """
        const int row = int(threadgroup_position_in_grid.y), tid = int(thread_position_in_threadgroup.x);
        const int V = int(logits_shape[1]), target = int(targets[row]), ignore_val = int(ignore_idx[0]);
        const float w = float(row_weights[row]);
        if (w == 0.0f || target == ignore_val || target < 0 || target >= V) {
            if (tid == 0) { row_losses[row] = 0.0f; }
            return;
        }
        const float softcap = float(params[0]), z_w = float(params[1]);
        const size_t row_base = size_t(row) * size_t(V);
        threadgroup float tg_m[8], tg_s[8]; threadgroup int tg_bad[8];
        float row_m, row_s; int row_bad;
        basalt_ce_row_lse(logits, row_base, V, softcap, tid, int(thread_index_in_simdgroup),
            int(simdgroup_index_in_threadgroup), tg_m, tg_s, tg_bad, row_m, row_s, row_bad);
        if (tid == 0) {
            if (row_bad != 0 || !(row_s > 0.0f) || !(row_m > -INFINITY)) { row_losses[row] = NAN; }
            else {
                const float tz = basalt_ce_softcap(float(logits[row_base + size_t(target)]), softcap);
                const float lse = row_m + metal::log(row_s);
                row_losses[row] = w * ((lse - tz) + z_w * lse * lse);
            }
        }
        """

    static let backwardSource = """
        const int row = int(threadgroup_position_in_grid.y), tid = int(thread_position_in_threadgroup.x);
        const int V = int(logits_shape[1]), target = int(targets[row]), ignore_val = int(ignore_idx[0]);
        const float w = float(row_weights[row]) * float(grad_loss[0]);
        const size_t row_base = size_t(row) * size_t(V);
        if (w == 0.0f || target == ignore_val || target < 0 || target >= V) {
            for (uint col = uint(tid); col < uint(V); col += 256u) { grad_logits[row_base + size_t(col)] = 0.0f; }
            return;
        }
        const float softcap = float(params[0]), z_w = float(params[1]);
        threadgroup float tg_m[8], tg_s[8]; threadgroup int tg_bad[8];
        float row_m, row_s; int row_bad;
        basalt_ce_row_lse(logits, row_base, V, softcap, tid, int(thread_index_in_simdgroup),
            int(simdgroup_index_in_threadgroup), tg_m, tg_s, tg_bad, row_m, row_s, row_bad);
        if (row_bad != 0 || !(row_s > 0.0f) || !(row_m > -INFINITY)) {
            for (uint col = uint(tid); col < uint(V); col += 256u) { grad_logits[row_base + size_t(col)] = NAN; }
            return;
        }
        const float lse = row_m + metal::log(row_s);
        const float coeff = w * (1.0f + 2.0f * z_w * lse);
        for (uint col = uint(tid); col < uint(V); col += 256u) {
            const float raw_x = float(logits[row_base + size_t(col)]);
            const float p = metal::exp(basalt_ce_softcap(raw_x, softcap) - row_m) / row_s;
            const float dz = coeff * p - ((int(col) == target) ? w : 0.0f);
            grad_logits[row_base + size_t(col)] = dz * basalt_ce_softcap_deriv(raw_x, softcap);
        }
        """

    static let forwardKernel = MLXFast.metalKernel(
        name: "basalt_chunked_ce_forward",
        inputNames: ["logits", "targets", "row_weights", "params", "ignore_idx"],
        outputNames: ["row_losses"], source: forwardSource, header: header
    )

    static let backwardKernel = MLXFast.metalKernel(
        name: "basalt_chunked_ce_backward",
        inputNames: ["logits", "targets", "row_weights", "grad_loss", "params", "ignore_idx"],
        outputNames: ["grad_logits"], source: backwardSource, header: header
    )
}
