import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct GroupLatentExpertConfig: Sendable, Equatable, Codable {
    public let hiddenSize: Int
    public let latentSize: Int
    public let moeIntermediateSize: Int
    public let numExperts: Int
    public let numGroups: Int

    public init(
        hiddenSize: Int,
        latentSize: Int,
        moeIntermediateSize: Int,
        numExperts: Int,
        numGroups: Int
    ) {
        precondition(hiddenSize > 0, "hiddenSize must be positive")
        precondition(latentSize > 0, "latentSize must be positive")
        precondition(moeIntermediateSize > 0, "moeIntermediateSize must be positive")
        precondition(numGroups > 0, "numGroups must be positive")
        precondition(
            numExperts > 0 && numExperts.isMultiple(of: numGroups),
            "numExperts must be a positive multiple of numGroups"
        )
        self.hiddenSize = hiddenSize
        self.latentSize = latentSize
        self.moeIntermediateSize = moeIntermediateSize
        self.numExperts = numExperts
        self.numGroups = numGroups
    }

    public var expertsPerGroup: Int { numExperts / numGroups }

    public func groupIndex(forExpert expert: Int) -> Int {
        precondition(expert >= 0 && expert < numExperts, "expert index \(expert) out of range 0..<\(numExperts)")
        return expert / expertsPerGroup
    }
}

public final class GroupLatentExpertMixer: Module {
    public let config: GroupLatentExpertConfig

    @ParameterInfo(key: "down_proj_groups") public var downProjGroups: MLXArray
    @ParameterInfo(key: "up_proj_groups") public var upProjGroups: MLXArray
    @ModuleInfo(key: "gate_proj") public var gateProj: SwitchLinear
    @ModuleInfo(key: "up_proj") public var upProj: SwitchLinear
    @ModuleInfo(key: "down_proj") public var downProj: SwitchLinear

    public init(config: GroupLatentExpertConfig, bias: Bool = false) {
        self.config = config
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
        self._gateProj.wrappedValue = SwitchLinear(
            inputDims: config.latentSize,
            outputDims: config.moeIntermediateSize,
            numExperts: config.numExperts,
            bias: bias
        )
        self._upProj.wrappedValue = SwitchLinear(
            inputDims: config.latentSize,
            outputDims: config.moeIntermediateSize,
            numExperts: config.numExperts,
            bias: bias
        )
        self._downProj.wrappedValue = SwitchLinear(
            inputDims: config.moeIntermediateSize,
            outputDims: config.latentSize,
            numExperts: config.numExperts,
            bias: bias
        )
        super.init()
    }

    public init(
        config: GroupLatentExpertConfig,
        downProjGroups: MLXArray,
        upProjGroups: MLXArray,
        gateProj: SwitchLinear,
        upProj: SwitchLinear,
        downProj: SwitchLinear
    ) {
        precondition(
            downProjGroups.shape == [config.numGroups, config.latentSize, config.hiddenSize],
            "downProjGroups shape mismatch"
        )
        precondition(
            upProjGroups.shape == [config.numGroups, config.hiddenSize, config.latentSize],
            "upProjGroups shape mismatch"
        )
        self.config = config
        self._downProjGroups.wrappedValue = downProjGroups
        self._upProjGroups.wrappedValue = upProjGroups
        self._gateProj.wrappedValue = gateProj
        self._upProj.wrappedValue = upProj
        self._downProj.wrappedValue = downProj
        super.init()
    }

    public func callAsFunction(_ x: MLXArray, indices: MLXArray) -> MLXArray {
        precondition(x.ndim >= 1 && indices.ndim >= 1, "x and indices must have at least one dimension")
        precondition(x.dim(-1) == config.hiddenSize, "input last dim \(x.dim(-1)) != hiddenSize \(config.hiddenSize)")
        precondition(
            Array(x.shape.dropLast()) == Array(indices.shape.dropLast()),
            "x leading shape must match indices leading shape"
        )
        if indices.size == 0 {
            return MLXArray.zeros(indices.shape + [config.hiddenSize], dtype: x.dtype)
        }
        var xExpanded = MLX.expandedDimensions(x, axes: [-2, -3])
        let doSort = indices.size >= 64
        var activeIndices = indices
        var inverseOrder: MLXArray?
        if doSort {
            let sorted = gatherSort(x: xExpanded, indices: indices)
            xExpanded = sorted.0
            activeIndices = sorted.1
            inverseOrder = sorted.2
        }
        let groupIndices = MLX.floorDivide(activeIndices, config.expertsPerGroup)
        let downWeight = downProjGroups.dtype == xExpanded.dtype ? downProjGroups : downProjGroups.asType(xExpanded.dtype)
        let zIn = MLX.gatherMM(
            xExpanded,
            downWeight.swappedAxes(-1, -2),
            rhsIndices: groupIndices,
            sortedIndices: doSort
        )
        let gate = gateProj(zIn, activeIndices, sortedIndices: doSort)
        let up = upProj(zIn, activeIndices, sortedIndices: doSort)
        let mid = MLXNN.silu(gate) * up
        let zOut = downProj(mid, activeIndices, sortedIndices: doSort)
        let upWeight = upProjGroups.dtype == zOut.dtype ? upProjGroups : upProjGroups.asType(zOut.dtype)
        var output = MLX.gatherMM(
            zOut,
            upWeight.swappedAxes(-1, -2),
            rhsIndices: groupIndices,
            sortedIndices: doSort
        )
        if let inverseOrder {
            output = scatterUnsort(x: output, invOrder: inverseOrder, shape: indices.shape)
        }
        return MLX.squeezed(output, axis: -2)
    }

    public func unfoldedDenseWeights() -> (gate: MLXArray, up: MLXArray, down: MLXArray) {
        let g = config.numGroups
        let perGroup = config.expertsPerGroup
        let d = config.hiddenSize
        let l = config.latentSize
        let h = config.moeIntermediateSize
        let wGate = Self.denseWeight(of: gateProj, targetDType: downProjGroups.dtype)
        let wUp = Self.denseWeight(of: upProj, targetDType: downProjGroups.dtype)
        let wDown = Self.denseWeight(of: downProj, targetDType: upProjGroups.dtype)
        let downCast = downProjGroups.dtype == wGate.dtype ? downProjGroups : downProjGroups.asType(wGate.dtype)
        let downExpanded = MLX.expandedDimensions(downCast, axis: 1)
        let gateFull = MLX.matmul(wGate.reshaped(g, perGroup, h, l), downExpanded).reshaped(config.numExperts, h, d)
        let upFull = MLX.matmul(wUp.reshaped(g, perGroup, h, l), downExpanded).reshaped(config.numExperts, h, d)
        let upCast = upProjGroups.dtype == wDown.dtype ? upProjGroups : upProjGroups.asType(wDown.dtype)
        let upExpanded = MLX.expandedDimensions(upCast, axis: 1)
        let downFull = MLX.matmul(upExpanded, wDown.reshaped(g, perGroup, l, h)).reshaped(config.numExperts, d, h)
        return (gate: gateFull, up: upFull, down: downFull)
    }

    private static func denseWeight(of layer: SwitchLinear, targetDType: DType) -> MLXArray {
        let params = Dictionary(uniqueKeysWithValues: layer.parameters().flattened())
        guard let weight = params["weight"] else {
            preconditionFailure("SwitchLinear missing weight parameter")
        }
        if let quantized = layer as? QuantizedSwitchLinear, let scales = params["scales"] {
            let resolved = targetDType.isFloatingPoint ? targetDType : .float32
            let q = BaseConfiguration.Quantization(
                groupSize: quantized.groupSize,
                bits: quantized.bits,
                mode: quantized.mode)
            return UniversalSourceReader.dequantizeWithGlobalScale(
                weight,
                scales: scales,
                biases: params["biases"],
                globalScale: quantized.globalScale ?? params["global_scale"],
                quantization: q,
                dtype: resolved)
        }
        return weight
    }
}
