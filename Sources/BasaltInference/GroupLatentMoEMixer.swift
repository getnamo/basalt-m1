import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct GroupLatentMoEConfig: Sendable, Equatable, Codable {
    public struct Dimensions: Sendable, Equatable, Codable {
        public let hiddenSize: Int
        public let latentSize: Int
        public let moeIntermediateSize: Int
        public let sharedExpertIntermediateSize: Int

        public init(
            hiddenSize: Int,
            latentSize: Int,
            moeIntermediateSize: Int,
            sharedExpertIntermediateSize: Int = 0
        ) {
            precondition(hiddenSize > 0 && latentSize > 0 && moeIntermediateSize > 0, "dimensions must be positive")
            self.hiddenSize = hiddenSize
            self.latentSize = latentSize
            self.moeIntermediateSize = moeIntermediateSize
            self.sharedExpertIntermediateSize = sharedExpertIntermediateSize
        }
    }

    public struct Routing: Sendable, Equatable, Codable {
        public let numExperts: Int
        public let numGroups: Int
        public let topK: Int
        public let normTopkProb: Bool

        public init(numExperts: Int, numGroups: Int, topK: Int, normTopkProb: Bool = true) {
            precondition(numExperts > 0 && numGroups > 0 && topK > 0 && topK <= numExperts, "invalid MoE counts")
            self.numExperts = numExperts
            self.numGroups = numGroups
            self.topK = topK
            self.normTopkProb = normTopkProb
        }
    }

    public let hiddenSize: Int
    public let latentSize: Int
    public let moeIntermediateSize: Int
    public let numExperts: Int
    public let numGroups: Int
    public let topK: Int
    public let normTopkProb: Bool
    public let sharedExpertIntermediateSize: Int

    public init(dimensions: Dimensions, routing: Routing) {
        self.hiddenSize = dimensions.hiddenSize
        self.latentSize = dimensions.latentSize
        self.moeIntermediateSize = dimensions.moeIntermediateSize
        self.sharedExpertIntermediateSize = dimensions.sharedExpertIntermediateSize
        self.numExperts = routing.numExperts
        self.numGroups = routing.numGroups
        self.topK = routing.topK
        self.normTopkProb = routing.normTopkProb
    }
}

package enum LatentMoEReduction {
    package static func projectDown(
        _ x: MLXArray,
        downProjGroups: MLXArray,
        groupIndices: MLXArray
    ) -> MLXArray {
        let g = downProjGroups.dim(0)
        let l = downProjGroups.dim(1)
        let d = downProjGroups.dim(2)
        let leading = Array(groupIndices.shape.dropLast())
        let k = groupIndices.dim(-1)
        let tokens = max(0, x.size / d)
        guard tokens > 0, k > 0 else {
            return MLXArray.zeros(leading + [k, 1, l], dtype: x.dtype)
        }
        let computeType: DType = x.dtype.isFloatingPoint ? x.dtype : .float32
        let downWeight = downProjGroups.dtype == computeType ? downProjGroups : downProjGroups.asType(computeType)
        let xFlat = (x.dtype == computeType ? x : x.asType(computeType)).reshaped(tokens, d)
        if g == 1 {
            let z = matmul(xFlat, downWeight[0].T).reshaped(leading + [1, 1, l])
            return broadcast(z, to: leading + [k, 1, l])
        }
        let allLatents = matmul(xFlat, downWeight.reshaped(g * l, d).T).reshaped(tokens * g, l)
        let tokenOffsets = (MLXArray.arange(tokens, dtype: .int32) * Int32(g)).reshaped(tokens, 1)
        let flatSlot = (tokenOffsets + groupIndices.asType(.int32).reshaped(tokens, k)).reshaped(tokens * k)
        return allLatents.take(flatSlot, axis: 0).reshaped(leading + [k, 1, l])
    }

    package static func combineGroupLatents(
        expertOut: MLXArray,
        weights: MLXArray,
        groupIndices: MLXArray?,
        numGroups: Int
    ) -> MLXArray {
        let weighted = expertOut.asType(.float32) * weights.expandedDimensions(axis: -1)
        if numGroups <= 1 || groupIndices == nil {
            return weighted.sum(axis: -2)
        }
        let leading = Array(weights.shape.dropLast())
        let tokens = max(0, leading.reduce(1, *))
        let k = weights.dim(-1)
        let l = expertOut.dim(-1)
        guard tokens > 0, k > 0 else {
            return MLXArray.zeros(leading + [numGroups, l], dtype: .float32)
        }
        let gIds = MLXArray(Int32(0) ..< Int32(numGroups)).reshaped(1, 1, numGroups)
        let mask = (groupIndices!.asType(.int32).reshaped(tokens, k, 1) .== gIds).asType(.float32)
        return matmul(mask.swappedAxes(-1, -2), weighted.reshaped(tokens, k, l)).reshaped(leading + [numGroups, l])
    }

    package static func projectGroupLatentsUp(
        _ groupLatents: MLXArray,
        upProjGroups: MLXArray,
        outputDType: DType
    ) -> MLXArray {
        let g = upProjGroups.dim(0)
        let d = upProjGroups.dim(1)
        let l = upProjGroups.dim(2)
        let computeType: DType = outputDType.isFloatingPoint ? outputDType : .float32
        let upWeight = upProjGroups.dtype == computeType ? upProjGroups : upProjGroups.asType(computeType)
        let latents = groupLatents.dtype == computeType ? groupLatents : groupLatents.asType(computeType)
        if g == 1 {
            let squeezed = latents.ndim >= 2 && groupLatents.shape.dropLast().last == 1 && groupLatents.ndim > 2
                ? latents.squeezed(axis: -2)
                : latents
            return matmul(squeezed, upWeight[0].T).asType(outputDType)
        }
        let leading = Array(groupLatents.shape.dropLast(2))
        let tokens = max(0, leading.reduce(1, *))
        guard tokens > 0 else {
            return MLXArray.zeros(leading + [d], dtype: outputDType)
        }
        let perGroup = matmul(
            latents.reshaped(tokens, g, l).swappedAxes(0, 1),
            upWeight.swappedAxes(-1, -2)
        )
        return perGroup.asType(.float32).sum(axis: 0).reshaped(leading + [d]).asType(outputDType)
    }

    package static func combineAndProjectUp(
        expertOut: MLXArray,
        weights: MLXArray,
        groupIndices: MLXArray?,
        numGroups: Int,
        upProjGroups: MLXArray?,
        outputDType: DType
    ) -> MLXArray {
        let groupLatents = combineGroupLatents(
            expertOut: expertOut,
            weights: weights,
            groupIndices: groupIndices,
            numGroups: numGroups
        )
        guard let upProjGroups else {
            return groupLatents.asType(outputDType)
        }
        return projectGroupLatentsUp(groupLatents, upProjGroups: upProjGroups, outputDType: outputDType)
    }

    package static func routeSoftmax(
        logits: MLXArray,
        topK: Int,
        normTopkProb: Bool
    ) -> (indices: MLXArray, weights: MLXArray) {
        let scores = softmax(logits.asType(.float32), axis: -1, precise: true)
        let k = min(topK, scores.dim(-1))
        let indices = stopGradient(argSort(-scores, axis: -1)[.ellipsis, ..<k]).asType(.int32)
        var weights = takeAlong(scores, indices, axis: -1)
        if normTopkProb {
            weights = weights / (weights.sum(axis: -1, keepDims: true) + MLXArray(Float(1e-20)))
        }
        return (indices, weights)
    }

    package static func addSharedExpert(
        _ x: MLXArray,
        to out: MLXArray,
        sharedExpert: Module?,
        sharedExpertGate: Linear?
    ) -> MLXArray {
        guard let sharedUnary = sharedExpert as? UnaryLayer else { return out }
        var shared = sharedUnary(x)
        if let sharedExpertGate {
            shared = sigmoid(sharedExpertGate(x).asType(.float32)).asType(shared.dtype) * shared
        }
        return out + shared
    }
}

open class GroupLatentSwitchMLP: Module {
    @ModuleInfo(key: "gate_proj") public var gateProj: SwitchLinear
    @ModuleInfo(key: "up_proj") public var upProj: SwitchLinear
    @ModuleInfo(key: "down_proj") public var downProj: SwitchLinear

    public init(inputDims: Int, hiddenDims: Int, numExperts: Int, bias: Bool = false) {
        self._gateProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: bias
        )
        self._upProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: bias
        )
        self._downProj.wrappedValue = SwitchLinear(
            inputDims: hiddenDims, outputDims: inputDims, numExperts: numExperts, bias: bias
        )
        super.init()
    }

    open func callAsFunction(
        _ zIn: MLXArray,
        _ indices: MLXArray,
        sortedIndices: Bool = false
    ) -> MLXArray {
        let gate = gateProj(zIn, indices, sortedIndices: sortedIndices)
        let up = upProj(zIn, indices, sortedIndices: sortedIndices)
        let mid = MLXNN.silu(gate) * up
        return downProj(mid, indices, sortedIndices: sortedIndices).squeezed(axis: -2)
    }
}

public final class GroupLatentMoEMixer: Module, UnaryLayer {
    public let config: GroupLatentMoEConfig
    private let normTopkProb: Bool
    private let topK: Int

    @ParameterInfo(key: "down_proj_groups") public var downProjGroups: MLXArray
    @ParameterInfo(key: "up_proj_groups") public var upProjGroups: MLXArray
    @ParameterInfo(key: "labels") public var labels: MLXArray
    @ParameterInfo(key: "col_scale") public var colScale: MLXArray
    @ModuleInfo(key: "gate") public var gate: Linear
    @ModuleInfo(key: "switch_mlp") public var switchMLP: GroupLatentSwitchMLP
    @ModuleInfo(key: "shared_expert") package var sharedExpert: Qwen4MLP?
    @ModuleInfo(key: "shared_expert_gate") public var sharedExpertGate: Linear?

    public init(config: GroupLatentMoEConfig, expertLabels: [Int]? = nil, colScale: MLXArray? = nil, bias: Bool = false) {
        self.config = config
        self.topK = config.topK
        self.normTopkProb = config.normTopkProb
        let downScale = (1.0 / Float(config.hiddenSize)).squareRoot()
        let upScale = (1.0 / Float(config.latentSize)).squareRoot()
        self._downProjGroups.wrappedValue = MLXRandom.uniform(
            low: -downScale,
            high: downScale,
            [config.numGroups, config.latentSize, config.hiddenSize]
        )
        self._upProjGroups.wrappedValue = MLXRandom.uniform(
            low: -upScale,
            high: upScale,
            [config.numGroups, config.hiddenSize, config.latentSize]
        )
        self._labels.wrappedValue = MLXArray(Self.resolvedLabels(expertLabels, numExperts: config.numExperts, numGroups: config.numGroups))
        self._colScale.wrappedValue = colScale ?? MLXArray.ones([config.latentSize], dtype: .float32)
        self._gate.wrappedValue = Linear(config.hiddenSize, config.numExperts, bias: false)
        self._switchMLP.wrappedValue = GroupLatentSwitchMLP(
            inputDims: config.latentSize,
            hiddenDims: config.moeIntermediateSize,
            numExperts: config.numExperts,
            bias: bias
        )
        if config.sharedExpertIntermediateSize > 0 {
            self._sharedExpert.wrappedValue = Qwen4MLP(
                hiddenSize: config.hiddenSize,
                intermediateSize: config.sharedExpertIntermediateSize
            )
            self._sharedExpertGate.wrappedValue = Linear(config.hiddenSize, 1, bias: false)
        } else {
            self._sharedExpert.wrappedValue = nil
            self._sharedExpertGate.wrappedValue = nil
        }
        super.init()
    }

    public func route(_ x: MLXArray) -> (indices: MLXArray, weights: MLXArray) {
        LatentMoEReduction.routeSoftmax(logits: gate(x), topK: topK, normTopkProb: normTopkProb)
    }

    public func forwardRouted(_ x: MLXArray, indices: MLXArray, weights: MLXArray) -> MLXArray {
        if indices.size == 0 {
            return MLXArray.zeros(x.shape, dtype: x.dtype)
        }
        let groupIndices = labels.take(indices.reshaped(-1), axis: 0).reshaped(indices.shape)
        var zIn = LatentMoEReduction.projectDown(x, downProjGroups: downProjGroups, groupIndices: groupIndices)
        let scaled = colScale.dtype == zIn.dtype ? colScale : colScale.asType(zIn.dtype)
        zIn = zIn * scaled
        let expertOut = switchMLP(zIn, indices, sortedIndices: false)
        return LatentMoEReduction.combineAndProjectUp(
            expertOut: expertOut,
            weights: weights,
            groupIndices: groupIndices,
            numGroups: config.numGroups,
            upProjGroups: upProjGroups,
            outputDType: x.dtype
        )
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        forward(x, layerIdx: 0, probe: nil)
    }

    package func forward(_ x: MLXArray, layerIdx: Int, probe: (any ForwardProbe)?) -> MLXArray {
        let rawLogits = gate(x)
        let logits = probe.map { Qwen4ForwardProbe.maskRouterLogits(rawLogits, layerIdx: layerIdx, probe: $0).logits } ?? rawLogits
        let routed = LatentMoEReduction.routeSoftmax(logits: logits, topK: topK, normTopkProb: normTopkProb)
        probe?.routerTopK(layer: layerIdx, indices: routed.indices, gates: routed.weights)
        let out = forwardRouted(x, indices: routed.indices, weights: routed.weights)
        return LatentMoEReduction.addSharedExpert(
            x,
            to: out,
            sharedExpert: sharedExpert,
            sharedExpertGate: sharedExpertGate
        )
    }

    private static func resolvedLabels(_ explicit: [Int]?, numExperts: Int, numGroups: Int) -> [Int32] {
        if let explicit, explicit.count == numExperts {
            return explicit.map { Int32(min(max(0, $0), numGroups - 1)) }
        }
        let perGroup = max(1, (numExperts + numGroups - 1) / numGroups)
        return (0 ..< numExperts).map { Int32(min($0 / perGroup, numGroups - 1)) }
    }
}
