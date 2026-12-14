import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

public enum MoELoRAMath {
    public static let trainableKeys: Set<String> = ["moe_gate", "moe_a", "moe_b"]

    public static func routingWeights(logits: MLXArray, topK: Int?) -> MLXArray {
        let numExperts = logits.dim(-1)
        guard let topK, topK < numExperts else {
            return softmax(logits, axis: -1)
        }
        let k = max(1, topK)
        let (idx, active) = topKSelection(logits: logits, k: k)
        return putAlong(MLXArray.zeros(logits.shape, dtype: logits.dtype), idx, values: active, axis: -1)
    }

    static func topKSelection(logits: MLXArray, k: Int) -> (indices: MLXArray, active: MLXArray) {
        let idx = stopGradient(argPartition(-logits, kth: k - 1, axis: -1)[.ellipsis, ..<k])
        if k == 1 {
            let fullProbs = softmax(logits, axis: -1)
            return (idx, takeAlong(fullProbs, idx, axis: -1))
        }
        let selected = takeAlong(logits, idx, axis: -1)
        return (idx, softmax(selected, axis: -1))
    }

    public static func loadBalanceLoss(routingWeights probs: MLXArray) -> MLXArray {
        let numExperts = probs.dim(-1)
        guard numExperts > 0, probs.size > 0 else { return MLXArray(Float(0)) }
        let flat = probs.asType(.float32).reshaped([-1, numExperts])
        let meanProb = flat.mean(axis: 0)
        let fraction = (flat .> MLXArray(Float(0))).asType(.float32).mean(axis: 0)
        return MLXArray(Float(numExperts)) * (meanProb * fraction).sum()
    }

    public static func loadBalanceLoss(logits: MLXArray, routingWeights: MLXArray) -> MLXArray {
        let numExperts = logits.dim(-1)
        guard numExperts > 0, logits.size > 0 else { return MLXArray(Float(0)) }
        let fullProbs = softmax(logits.asType(.float32), axis: -1).reshaped([-1, numExperts])
        let meanProb = fullProbs.mean(axis: 0)
        let flatWeights = routingWeights.asType(.float32).reshaped([-1, numExperts])
        let activeMask = stopGradient((flatWeights .> MLXArray(Float(0))).asType(.float32))
        let rawFraction = activeMask.mean(axis: 0)
        let normFraction = rawFraction / maximum(rawFraction.sum(), MLXArray(Float(1e-8)))
        return MLXArray(Float(numExperts)) * (meanProb * normFraction).sum()
    }

    static func expertDelta(
        x: MLXArray,
        gateWeight: MLXArray,
        loraA: MLXArray,
        loraB: MLXArray,
        config: MoELoRAConfig
    ) -> MLXArray {
        expertDeltaWithRouting(
            x: x,
            gateWeight: gateWeight,
            loraA: loraA,
            loraB: loraB,
            config: config,
            needsFullWeights: false
        ).delta
    }

    static func expertDeltaWithRouting(
        x: MLXArray,
        gateWeight: MLXArray,
        loraA: MLXArray,
        loraB: MLXArray,
        config: MoELoRAConfig,
        needsFullWeights: Bool
    ) -> (delta: MLXArray, logits: MLXArray, weights: MLXArray?) {
        let x32 = x.asType(.float32)
        let logits = matmul(x32, gateWeight.asType(.float32))
        let leading = Array(x32.shape.dropLast())
        let rows = leading.reduce(1, *)
        guard rows > 0 else {
            let emptyDelta = MLXArray.zeros(leading + [loraB.dim(2)], dtype: .float32)
            return (emptyDelta, logits, needsFullWeights ? MLXArray.zeros(logits.shape, dtype: .float32) : nil)
        }
        if let topK = config.topK, topK < config.numExperts, rows == 1 {
            let k = max(1, topK)
            let (idx, active) = topKSelection(logits: logits, k: k)
            let delta = sparseDecodeDelta(
                x32: x32,
                indices: idx,
                activeWeights: active,
                loraA: loraA,
                loraB: loraB,
                config: config
            )
            let fullWeights: MLXArray? = needsFullWeights
                ? putAlong(MLXArray.zeros(logits.shape, dtype: logits.dtype), idx, values: active, axis: -1)
                : nil
            return (delta, logits, fullWeights)
        }
        let weights = routingWeights(logits: logits, topK: config.topK)
        let expertOuts = projectExperts(x32: x32, loraA: loraA, loraB: loraB, config: config)
        let delta = (weights.expandedDimensions(axis: -1) * expertOuts).sum(axis: -2) * MLXArray(config.scale)
        return (delta, logits, needsFullWeights ? weights : nil)
    }

    static func sparseDecodeDelta(
        x32: MLXArray,
        indices: MLXArray,
        activeWeights: MLXArray,
        loraA: MLXArray,
        loraB: MLXArray,
        config: MoELoRAConfig
    ) -> MLXArray {
        let leading = Array(x32.shape.dropLast())
        let inputs = loraA.dim(1)
        let outputs = loraB.dim(2)
        let k = indices.dim(-1)
        let flatIdx = indices.reshaped([k])
        let xRow = x32.reshaped([1, inputs])
        let selectedB = loraB[flatIdx].asType(.float32)
        let expertOuts: MLXArray
        if config.sharedA {
            let hidden = matmul(xRow, loraA[0].asType(.float32))
            expertOuts = matmul(hidden.expandedDimensions(axis: 0), selectedB).reshaped([k, outputs])
        } else {
            let selectedA = loraA[flatIdx].asType(.float32)
            let hidden = matmul(xRow.expandedDimensions(axis: 0), selectedA)
            expertOuts = matmul(hidden, selectedB).reshaped([k, outputs])
        }
        let summed = (activeWeights.reshaped([k, 1]) * expertOuts).sum(axis: 0)
        return summed.reshaped(leading + [outputs]) * MLXArray(config.scale)
    }

    static func denseExpertDelta(
        x: MLXArray,
        gateWeight: MLXArray,
        loraA: MLXArray,
        loraB: MLXArray,
        config: MoELoRAConfig
    ) -> MLXArray {
        let x32 = x.asType(.float32)
        let logits = matmul(x32, gateWeight.asType(.float32))
        let weights = routingWeights(logits: logits, topK: config.topK)
        let expertOuts = projectExperts(x32: x32, loraA: loraA, loraB: loraB, config: config)
        return (weights.expandedDimensions(axis: -1) * expertOuts).sum(axis: -2) * MLXArray(config.scale)
    }

    static func projectExperts(
        x32: MLXArray,
        loraA: MLXArray,
        loraB: MLXArray,
        config: MoELoRAConfig
    ) -> MLXArray {
        let leading = Array(x32.shape.dropLast())
        let outputDims = loraB.dim(2)
        if config.sharedA {
            let hidden = matmul(x32, loraA[0].asType(.float32))
            let bFlat = loraB.asType(.float32).transposed(1, 0, 2).reshaped([config.rank, config.numExperts * outputDims])
            return matmul(hidden, bFlat).reshaped(leading + [config.numExperts, outputDims])
        }
        let rows = max(1, leading.reduce(1, *))
        let inputDims = loraA.dim(1)
        let xFlat = x32.reshaped([rows, inputDims])
        let aFlat = loraA.asType(.float32).transposed(1, 0, 2).reshaped([inputDims, config.numExperts * config.rank])
        let hidden = matmul(xFlat, aFlat).reshaped([rows, config.numExperts, config.rank]).transposed(1, 0, 2)
        let outK = matmul(hidden, loraB.asType(.float32)).transposed(1, 0, 2)
        return outK.reshaped(leading + [config.numExperts, outputDims])
    }

    static func initialParameters(
        inputDims: Int,
        outputDims: Int,
        config: MoELoRAConfig
    ) -> (gate: MLXArray, a: MLXArray, b: MLXArray) {
        let aScale = Float(1.0) / Float(max(1, inputDims)).squareRoot()
        let aRows = config.sharedA ? 1 : config.numExperts
        let gate = MLXRandom.normal([inputDims, config.numExperts]) * Float(0.02)
        let a = MLXRandom.normal([aRows, inputDims, config.rank]) * aScale
        let b = MLXArray.zeros([config.numExperts, config.rank, outputDims], dtype: .float32)
        eval(gate, a, b)
        return (gate, a, b)
    }

    static func materializeMeanDelta(loraA: MLXArray, loraB: MLXArray, config: MoELoRAConfig) -> MLXArray {
        let a32 = loraA.asType(.float32)
        let b32 = loraB.asType(.float32)
        let meanB = b32.mean(axis: 0)
        if config.sharedA {
            return (matmul(a32[0], meanB) * MLXArray(config.scale)).transposed()
        }
        var sum: MLXArray?
        let weight = MLXArray(config.scale / Float(max(1, config.numExperts)))
        for idx in 0 ..< config.numExperts {
            let term = matmul(a32[idx], b32[idx]) * weight
            sum = sum.map { $0 + term } ?? term
        }
        return (sum ?? MLXArray.zeros([a32.dim(1), b32.dim(2)], dtype: .float32)).transposed()
    }
}

public protocol MoELoRAAdapterLayer: ParameterEfficientLayer {
    var moeConfig: MoELoRAConfig { get }
    var gateWeight: MLXArray { get set }
    var loraA: MLXArray { get set }
    var loraB: MLXArray { get set }
    var captureLoadBalance: Bool { get set }
    var capturedLoadBalanceLosses: [MLXArray] { get set }
    var captureRoutingStats: Bool { get set }
    var capturedRoutingWeights: [MLXArray] { get set }
    var capturedRoutingProbs: [MLXArray] { get set }
    func routingWeights(for x: MLXArray) -> MLXArray
    func freezeExpertsKeepGateOnly() throws
}

public final class MoELoRALinear: Linear, MoELoRAAdapterLayer {
    public let moeConfig: MoELoRAConfig
    @ParameterInfo(key: "moe_gate") public var gateWeight: MLXArray
    @ParameterInfo(key: "moe_a") public var loraA: MLXArray
    @ParameterInfo(key: "moe_b") public var loraB: MLXArray
    public var adapterScale: Float { moeConfig.scale }
    public var loraEnabled: Bool = true
    public var captureLoadBalance: Bool = false
    public var capturedLoadBalanceLosses: [MLXArray] = []
    public var captureRoutingStats: Bool = false
    public var capturedRoutingWeights: [MLXArray] = []
    public var capturedRoutingProbs: [MLXArray] = []

    public init(linear: Linear, config: MoELoRAConfig) throws(BasaltError) {
        try config.validate(prefix: "moe_lora")
        let (outputDims, inputDims) = linear.shape
        let initParams = MoELoRAMath.initialParameters(inputDims: inputDims, outputDims: outputDims, config: config)
        self.moeConfig = config
        self._gateWeight.wrappedValue = initParams.gate
        self._loraA.wrappedValue = initParams.a
        self._loraB.wrappedValue = initParams.b
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    public static func from(linear: Linear, config: MoELoRAConfig) throws(BasaltError) -> any MoELoRAAdapterLayer {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedMoELoRALinear(linear: quantized, config: config)
        }
        return try MoELoRALinear(linear: linear, config: config)
    }

    static func wrappedModule(linear: Linear, config: MoELoRAConfig) throws(BasaltError) -> Module {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedMoELoRALinear(linear: quantized, config: config)
        }
        return try MoELoRALinear(linear: linear, config: config)
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = keys == nil ? local.filter { !MoELoRAMath.trainableKeys.contains($0) } : local
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func freezeExpertsKeepGateOnly() throws {
        try super.freeze(recursive: false, keys: ["moe_a", "moe_b"], strict: false)
    }

    public func routingWeights(for x: MLXArray) -> MLXArray {
        let logits = matmul(x.asType(.float32), gateWeight.asType(.float32))
        return MoELoRAMath.routingWeights(logits: logits, topK: moeConfig.topK)
    }

    public func materializeDeltaWeight() -> MLXArray {
        MoELoRAMath.materializeMeanDelta(loraA: loraA, loraB: loraB, config: moeConfig)
    }

    public func fused() -> Module {
        let updated = weight.asType(.float32) + materializeDeltaWeight()
        return Linear(weight: updated.asType(weight.dtype), bias: bias)
    }

    public func reverted() -> Module {
        Linear(weight: weight, bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = x.asType(weight.dtype)
        let baseOut = super.callAsFunction(baseInput)
        guard loraEnabled else { return baseOut }
        let needsWeights = captureLoadBalance || captureRoutingStats
        let out = MoELoRAMath.expertDeltaWithRouting(
            x: baseInput,
            gateWeight: gateWeight,
            loraA: loraA,
            loraB: loraB,
            config: moeConfig,
            needsFullWeights: needsWeights
        )
        if captureLoadBalance, let weights = out.weights {
            capturedLoadBalanceLosses.append(MoELoRAMath.loadBalanceLoss(logits: out.logits, routingWeights: weights))
        }
        if captureRoutingStats, let weights = out.weights {
            capturedRoutingWeights.append(stopGradient(weights))
            capturedRoutingProbs.append(stopGradient(softmax(out.logits.asType(.float32), axis: -1)))
        }
        return baseOut + out.delta.asType(baseOut.dtype)
    }
}

struct QuantizedAdapterExtras {
    let bias: MLXArray?
    let globalScale: MLXArray?

    func apply(to baseOut: MLXArray) -> MLXArray {
        var out = baseOut
        if let globalScale {
            out = (out * (globalScale / Float(448 * 6))).asType(out.dtype)
        }
        if let bias {
            out = out + bias
        }
        return out
    }

    func fusedLinear(layer: QuantizedLinear, delta: MLXArray) -> QuantizedLinear {
        let base = dequantized(
            layer.weight, scales: layer.scales, biases: layer.biases,
            groupSize: layer.groupSize, bits: layer.bits, mode: layer.mode, globalScale: globalScale, dtype: .float32
        )
        let updated = base + delta.asType(.float32)
        let newGlobalScale: MLXArray? = globalScale != nil
            ? maximum(abs(updated).max(), MLXArray(Float(1e-12)))
            : nil
        let merged = updated.asType(PEFTLoRAReader.computeType(of: layer))
        return QuantizedLinear(
            weight: merged, bias: bias, groupSize: layer.groupSize, bits: layer.bits, mode: layer.mode, globalScale: newGlobalScale
        )
    }

    func revertedLinear(layer: QuantizedLinear) -> QuantizedLinear {
        QuantizedLinear(
            weight: layer.weight, bias: bias, scales: layer.scales, biases: layer.biases,
            groupSize: layer.groupSize, bits: layer.bits, mode: layer.mode, globalScale: globalScale
        )
    }
}

public final class QuantizedMoELoRALinear: QuantizedLinear, MoELoRAAdapterLayer {
    public let moeConfig: MoELoRAConfig
    private let baseExtras: QuantizedAdapterExtras
    @ParameterInfo(key: "moe_gate") public var gateWeight: MLXArray
    @ParameterInfo(key: "moe_a") public var loraA: MLXArray
    @ParameterInfo(key: "moe_b") public var loraB: MLXArray
    public var adapterScale: Float { moeConfig.scale }
    public var loraEnabled: Bool = true
    public var captureLoadBalance: Bool = false
    public var capturedLoadBalanceLosses: [MLXArray] = []
    public var captureRoutingStats: Bool = false
    public var capturedRoutingWeights: [MLXArray] = []
    public var capturedRoutingProbs: [MLXArray] = []

    public init(linear: QuantizedLinear, config: MoELoRAConfig) throws(BasaltError) {
        try config.validate(prefix: "moe_lora")
        let (outputDims, inputDims) = linear.shape
        let initParams = MoELoRAMath.initialParameters(inputDims: inputDims, outputDims: outputDims, config: config)
        self.moeConfig = config
        self.baseExtras = QuantizedAdapterExtras(bias: linear.bias, globalScale: linear.globalScale)
        self._gateWeight.wrappedValue = initParams.gate
        self._loraA.wrappedValue = initParams.a
        self._loraB.wrappedValue = initParams.b
        super.init(weight: linear.weight, scales: linear.scales, biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode)
        train(linear.training)
        freeze()
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = keys == nil ? local.filter { !MoELoRAMath.trainableKeys.contains($0) } : local
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func freezeExpertsKeepGateOnly() throws {
        try super.freeze(recursive: false, keys: ["moe_a", "moe_b"], strict: false)
    }

    public func routingWeights(for x: MLXArray) -> MLXArray {
        let logits = matmul(x.asType(.float32), gateWeight.asType(.float32))
        return MoELoRAMath.routingWeights(logits: logits, topK: moeConfig.topK)
    }

    public func materializeDeltaWeight() -> MLXArray {
        MoELoRAMath.materializeMeanDelta(loraA: loraA, loraB: loraB, config: moeConfig)
    }

    public func fused() -> Module {
        baseExtras.fusedLinear(layer: self, delta: materializeDeltaWeight())
    }

    public func reverted() -> Module {
        baseExtras.revertedLinear(layer: self)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let targetDType = scales.dtype.isFloatingPoint ? scales.dtype : (x.dtype.isFloatingPoint ? x.dtype : .float32)
        let baseInput = x.asType(targetDType)
        let baseOut = baseExtras.apply(to: super.callAsFunction(baseInput))
        guard loraEnabled else { return baseOut }
        let needsWeights = captureLoadBalance || captureRoutingStats
        let out = MoELoRAMath.expertDeltaWithRouting(
            x: baseInput,
            gateWeight: gateWeight,
            loraA: loraA,
            loraB: loraB,
            config: moeConfig,
            needsFullWeights: needsWeights
        )
        if captureLoadBalance, let weights = out.weights {
            capturedLoadBalanceLosses.append(MoELoRAMath.loadBalanceLoss(logits: out.logits, routingWeights: weights))
        }
        if captureRoutingStats, let weights = out.weights {
            capturedRoutingWeights.append(stopGradient(weights))
            capturedRoutingProbs.append(stopGradient(softmax(out.logits.asType(.float32), axis: -1)))
        }
        return baseOut + out.delta.asType(baseOut.dtype)
    }
}
