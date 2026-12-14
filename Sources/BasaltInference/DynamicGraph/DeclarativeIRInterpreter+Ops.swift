import BasaltCore
import Foundation
import MLX
import MLXNN

extension DeclarativeIRInterpreter {
    private static let fusedOps: Set<DeclarativeIROp> = [
        .rmsNorm, .layerNorm, .rope, .sdpa, .gatedDeltaStep, .fusedMoEDispatch, .quantizedMatmul,
    ]
    private static let mathOps: Set<DeclarativeIROp> = [
        .matmul, .add, .sub, .mul, .div, .silu, .gelu, .relu, .softmax,
    ]

    static func evaluateNode(
        _ node: DeclarativeIRNode,
        args: [MLXArray],
        modelName: String
    ) throws(BasaltError) -> [MLXArray] {
        if fusedOps.contains(node.op) {
            return try executeFusedOp(node, args: args, modelName: modelName)
        }
        if mathOps.contains(node.op) {
            return try executeMathOp(node, args: args)
        }
        return try executeShapeAndMiscOp(node, args: args, modelName: modelName)
    }

    private static func executeFusedOp(
        _ node: DeclarativeIRNode,
        args: [MLXArray],
        modelName: String
    ) throws(BasaltError) -> [MLXArray] {
        let attrs = node.attributes
        switch node.op {
        case .rmsNorm:
            let weight = args.count >= 2 ? args[1] : MLXArray.mlxNone
            return [MLXFast.rmsNorm(args[0], weight: weight, eps: Float(attrs.eps ?? 1e-5))]
        case .layerNorm:
            let weight: MLXArray? = args.count >= 2 ? args[1] : nil
            let bias: MLXArray? = args.count >= 3 ? args[2] : nil
            return [MLXFast.layerNorm(args[0], weight: weight, bias: bias, eps: Float(attrs.eps ?? 1e-5))]
        case .rope:
            return [executeRoPE(args: args, attrs: attrs)]
        case .sdpa:
            return [executeSDPA(args: args, attrs: attrs)]
        case .gatedDeltaStep:
            return try executeGatedDelta(args: args, outputCount: node.outputs.count)
        case .fusedMoEDispatch:
            return try executeMoEDispatch(args: args, attrs: attrs, outputCount: node.outputs.count, modelName: modelName)
        case .quantizedMatmul:
            return [try executeQuantizedMatmul(args: args, attrs: attrs, modelName: modelName)]
        default:
            throw .modelInferenceError(details: "unexpected fused op '\(node.op.rawValue)'")
        }
    }

    private static func executeRoPE(args: [MLXArray], attrs: DeclarativeIRAttributes) -> MLXArray {
        let x = args[0]
        let dims = attrs.dims ?? x.dim(-1)
        let traditional = attrs.traditional ?? false
        let base = Float(attrs.base ?? 10_000.0)
        let scale = Float(attrs.scale ?? 1.0)
        let offset = attrs.offset ?? 0
        let freqs: MLXArray? = args.count >= 2 ? args[1] : nil
        return MLXFast.RoPE(x, dimensions: dims, traditional: traditional, base: base, scale: scale, offset: offset, freqs: freqs)
    }

    private static func executeSDPA(args: [MLXArray], attrs: DeclarativeIRAttributes) -> MLXArray {
        let (q, k, v) = (args[0], args[1], args[2])
        let scale = Float(attrs.scale ?? (1.0 / Double(max(1, q.dim(-1))).squareRoot()))
        let maskMode: MLXFast.ScaledDotProductAttentionMaskMode = if args.count >= 4 {
            .array(args[3])
        } else {
            (attrs.causal ?? true) ? .causal : .none
        }
        return MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: maskMode)
    }

    private static func executeGatedDelta(args: [MLXArray], outputCount: Int) throws(BasaltError) -> [MLXArray] {
        var inputs = GatedDeltaInputs(queries: args[0], keys: args[1], values: args[2], gamma: args[3], beta: args[4])
        if args.count >= 6 { inputs = inputs.withInitialState(args[5]) }
        if args.count >= 7 { inputs = inputs.withMask(args[6]) }
        let pair: (output: MLXArray, state: MLXArray) = if Device.defaultDevice() == .gpu {
            try GatedDeltaFastPath.update(inputs)
        } else {
            try GatedDeltaFastPath.gatedDeltaStepReference(inputs)
        }
        return outputCount == 2 ? [pair.output, pair.state] : [pair.output]
    }
}

extension DeclarativeIRInterpreter {
    private static func executeMoEDispatch(
        args: [MLXArray],
        attrs: DeclarativeIRAttributes,
        outputCount: Int,
        modelName: String
    ) throws(BasaltError) -> [MLXArray] {
        let topK = attrs.topK ?? 2
        let normTopk = attrs.normTopkProb ?? true
        let softmaxFirst = attrs.softmaxBeforeTopK ?? true
        if args.count == 1 {
            let routed = FusedMoERouterKernel.route(
                args[0], k: topK, normTopkProb: normTopk, softmaxBeforeTopK: softmaxFirst
            )
            return outputCount == 2 ? [routed.indices, routed.weights] : [routed.weights]
        }
        let (x, routerLogits) = (args[0], args[1])
        let routed = FusedMoERouterKernel.route(
            routerLogits, k: topK, normTopkProb: normTopk, softmaxBeforeTopK: softmaxFirst
        )
        let transposeW = attrs.transposeB ?? true
        let hasGate = args.count == 5
        let (gateW, upW, downW): (MLXArray?, MLXArray, MLXArray) = hasGate
            ? (args[2], args[3], args[4])
            : (nil, args[2], args[3])
        return [runExperts(
            x: x,
            routed: routed,
            weights: (gateW, upW, downW),
            activation: attrs.activation ?? "silu",
            transposeW: transposeW,
            topK: min(topK, max(1, routerLogits.dim(-1))),
            numExperts: upW.dim(0),
            modelName: modelName
        )]
    }

    private static func runExperts(
        x: MLXArray,
        routed: FusedMoERouterOutput,
        weights: (gate: MLXArray?, up: MLXArray, down: MLXArray),
        activation: String,
        transposeW: Bool,
        topK: Int,
        numExperts: Int,
        modelName: String
    ) -> MLXArray {
        _ = modelName
        var acc = MLXArray.zeros(like: x)
        let xFlat = x.reshaped(-1, x.dim(-1))
        let idxFlat = routed.indices.reshaped(-1, topK)
        let wFlat = routed.weights.reshaped(-1, topK)
        eval(idxFlat)
        let activeIDs = Set(idxFlat.asArray(Int32.self).map(Int.init)).sorted()
        for expertID in activeIDs where expertID >= 0 && expertID < numExperts {
            let upProj = linearMatmul(xFlat, weight: weights.up[expertID], transposeB: transposeW)
            let hidden: MLXArray
            if let gateBank = weights.gate {
                let gateProj = linearMatmul(xFlat, weight: gateBank[expertID], transposeB: transposeW)
                hidden = applyActivation(gateProj, kind: activation) * upProj
            } else {
                hidden = applyActivation(upProj, kind: activation)
            }
            let expertOut = linearMatmul(hidden, weight: weights.down[expertID], transposeB: transposeW)
            let tokenMask = (idxFlat .== Int32(expertID)).asType(wFlat.dtype)
            let tokenWeight = (tokenMask * wFlat).sum(axis: -1, keepDims: true).asType(expertOut.dtype)
            acc = acc + (expertOut * tokenWeight).reshaped(x.shape)
        }
        return acc
    }

    private static func executeQuantizedMatmul(
        args: [MLXArray],
        attrs: DeclarativeIRAttributes,
        modelName: String
    ) throws(BasaltError) -> MLXArray {
        let mode = try resolveQuantMode(attrs.quantMode, modelName: modelName)
        let biases: MLXArray? = args.count >= 4 ? args[3] : nil
        return quantizedMM(
            args[0],
            args[1],
            scales: args[2],
            biases: biases,
            transpose: attrs.transposeB ?? true,
            groupSize: attrs.groupSize ?? 64,
            bits: attrs.bits ?? 4,
            mode: mode
        )
    }

    private static func resolveQuantMode(_ raw: String?, modelName: String) throws(BasaltError) -> QuantizationMode {
        switch raw ?? "affine" {
        case "affine": .affine
        case "mxfp4": .mxfp4
        case "mxfp8": .mxfp8
        case "nvfp4": .nvfp4
        default: throw .modelConfigurationInvalid(path: modelName, reason: "unsupported quantized_matmul mode '\(raw ?? "")'")
        }
    }

    private static func linearMatmul(_ x: MLXArray, weight: MLXArray, transposeB: Bool) -> MLXArray {
        transposeB ? MLX.matmul(x, transposeLastTwo(weight)) : MLX.matmul(x, weight)
    }

    private static func transposeLastTwo(_ array: MLXArray) -> MLXArray {
        let rank = array.ndim
        guard rank >= 2 else { return array }
        var axes = Array(0 ..< rank)
        axes.swapAt(rank - 2, rank - 1)
        return array.transposed(axes: axes)
    }

    private static func applyActivation(_ x: MLXArray, kind: String) -> MLXArray {
        switch kind {
        case "gelu": MLXNN.gelu(x)
        case "relu": MLXNN.relu(x)
        default: MLXNN.silu(x)
        }
    }
}

extension DeclarativeIRInterpreter {
    private static func executeMathOp(_ node: DeclarativeIRNode, args: [MLXArray]) throws(BasaltError) -> [MLXArray] {
        let attrs = node.attributes
        switch node.op {
        case .matmul:
            let lhs = (attrs.transposeA ?? false) ? transposeLastTwo(args[0]) : args[0]
            let rhs = (attrs.transposeB ?? false) ? transposeLastTwo(args[1]) : args[1]
            return [MLX.matmul(lhs, rhs)]
        case .add:
            return [args[0] + args[1]]
        case .sub:
            return [args[0] - args[1]]
        case .mul:
            return [args[0] * args[1]]
        case .div:
            return [args[0] / args[1]]
        case .silu:
            return [MLXNN.silu(args[0])]
        case .gelu:
            return [MLXNN.gelu(args[0])]
        case .relu:
            return [MLXNN.relu(args[0])]
        case .softmax:
            return [MLX.softmax(args[0], axis: attrs.axis ?? -1, precise: true)]
        default:
            throw .modelInferenceError(details: "unexpected math op '\(node.op.rawValue)'")
        }
    }

    private static func executeShapeAndMiscOp(
        _ node: DeclarativeIRNode,
        args: [MLXArray],
        modelName: String
    ) throws(BasaltError) -> [MLXArray] {
        let attrs = node.attributes
        switch node.op {
        case .transpose:
            return [attrs.axes.map { args[0].transposed(axes: $0) } ?? args[0].transposed()]
        case .reshape:
            return [args[0].reshaped(attrs.shape ?? args[0].shape)]
        case .slice:
            return [executeSlice(args[0], attrs: attrs)]
        case .concat:
            return [MLX.concatenated(args, axis: attrs.axis ?? 0)]
        case .embedding:
            return [args[0][args[1]]]
        case .cast:
            let dtype = BSLTMLXBridge.mlxDType(from: (attrs.dtype ?? .float32).bsltDType)
            return [args[0].asType(dtype)]
        case .reduceSum:
            return [executeReduce(args[0], attrs: attrs, isMean: false)]
        case .reduceMean:
            return [executeReduce(args[0], attrs: attrs, isMean: true)]
        case .constant:
            return [try executeConstant(attrs: attrs, modelName: modelName)]
        default:
            throw .modelInferenceError(details: "unexpected shape op '\(node.op.rawValue)'")
        }
    }

    private static func executeSlice(_ x: MLXArray, attrs: DeclarativeIRAttributes) -> MLXArray {
        let starts = attrs.starts ?? []
        let ends = attrs.ends ?? []
        let steps = attrs.steps ?? []
        var indices: [any MLXArrayIndex] = []
        indices.reserveCapacity(x.ndim)
        for axis in 0 ..< x.ndim {
            let s = axis < starts.count ? starts[axis] : nil
            let e = axis < ends.count ? ends[axis] : nil
            let st = axis < steps.count ? steps[axis] : nil
            indices.append(MLXSlice(start: s.map(Int32.init), end: e.map(Int32.init), stride: st.map(Int32.init)))
        }
        return x[indices]
    }

    private static func executeReduce(_ x: MLXArray, attrs: DeclarativeIRAttributes, isMean: Bool) -> MLXArray {
        let keepDims = attrs.keepDims ?? false
        if let axes = attrs.axes, !axes.isEmpty {
            return isMean ? MLX.mean(x, axes: axes, keepDims: keepDims) : MLX.sum(x, axes: axes, keepDims: keepDims)
        }
        if let axis = attrs.axis {
            return isMean ? x.mean(axis: axis, keepDims: keepDims) : x.sum(axis: axis, keepDims: keepDims)
        }
        return isMean ? x.mean(keepDims: keepDims) : x.sum(keepDims: keepDims)
    }

    private static func executeConstant(attrs: DeclarativeIRAttributes, modelName: String) throws(BasaltError) -> MLXArray {
        let targetDType = BSLTMLXBridge.mlxDType(from: (attrs.dtype ?? .float32).bsltDType)
        if let vals = attrs.valuesFloat {
            let shape = attrs.shape ?? [vals.count]
            return MLXArray(vals.map(Float.init), shape).asType(targetDType)
        }
        if let ints = attrs.valuesInt {
            let shape = attrs.shape ?? [ints.count]
            return MLXArray(ints.map(Int32.init), shape).asType(targetDType)
        }
        if let s = attrs.scalarFloat {
            let scalar = MLXArray(Float(s)).asType(targetDType)
            return attrs.shape.map { MLX.broadcast(scalar, to: $0) } ?? scalar
        }
        if let s = attrs.scalarInt {
            let scalar = MLXArray(Int32(s)).asType(targetDType)
            return attrs.shape.map { MLX.broadcast(scalar, to: $0) } ?? scalar
        }
        if let s = attrs.scalarBool {
            let scalar = MLXArray(s).asType(targetDType)
            return attrs.shape.map { MLX.broadcast(scalar, to: $0) } ?? scalar
        }
        throw .modelConfigurationInvalid(path: modelName, reason: "constant node missing literal payload")
    }
}
