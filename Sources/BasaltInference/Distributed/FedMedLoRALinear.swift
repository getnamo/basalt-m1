import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

package struct FedMedBranchArrays {
    package var globalA: MLXArray
    package var globalB: MLXArray
    package var localA: MLXArray
    package var localB: MLXArray
    package var gateAlpha: Float
}

package enum FedMedLoRAMath {
    package static let trainableKeys: Set<String> = [
        "global_lora_a",
        "global_lora_b",
        "local_lora_a",
        "local_lora_b",
    ]

    package static func validate(rank: Int, scale: Float, gateAlpha: Float) throws(BasaltError) {
        guard rank > 0 else {
            throw .invalidRequestStructure(details: "fedmed-lora: rank must be positive, got \(rank)")
        }
        guard scale.isFinite, scale > 0 else {
            throw .invalidRequestStructure(details: "fedmed-lora: scale must be finite and positive, got \(scale)")
        }
        guard gateAlpha.isFinite, gateAlpha >= 0, gateAlpha <= 1 else {
            throw .invalidRequestStructure(details: "fedmed-lora: gateAlpha must be in [0, 1], got \(gateAlpha)")
        }
    }

    package static func initialBranches(
        inputDims: Int,
        outputDims: Int,
        rank: Int,
        gateAlpha: Float
    ) -> FedMedBranchArrays {
        let bound = 1.0 / Float(max(1, inputDims)).squareRoot()
        let ga = MLXRandom.normal([inputDims, rank], dtype: .float32) * bound
        let la = MLXRandom.normal([inputDims, rank], dtype: .float32) * bound
        let gb = MLXArray.zeros([rank, outputDims], dtype: .float32)
        let lb = MLXArray.zeros([rank, outputDims], dtype: .float32)
        eval(ga, la, gb, lb)
        return FedMedBranchArrays(globalA: ga, globalB: gb, localA: la, localB: lb, gateAlpha: gateAlpha)
    }

    package static func forward(_ x: MLXArray, branches: FedMedBranchArrays) -> MLXArray {
        let x32 = x.asType(.float32)
        let gTerm = matmul(matmul(x32, branches.globalA.asType(.float32)), branches.globalB.asType(.float32))
        let lTerm = matmul(matmul(x32, branches.localA.asType(.float32)), branches.localB.asType(.float32))
        return (1.0 - branches.gateAlpha) * gTerm + branches.gateAlpha * lTerm
    }

    package static func mergedPair(branches: FedMedBranchArrays) -> (a: MLXArray, b: MLXArray) {
        let a = concatenated([branches.globalA.asType(.float32), branches.localA.asType(.float32)], axis: 1)
        let scaledGlobalB = (1.0 - branches.gateAlpha) * branches.globalB.asType(.float32)
        let scaledLocalB = branches.gateAlpha * branches.localB.asType(.float32)
        let b = concatenated([scaledGlobalB, scaledLocalB], axis: 0)
        return (a, b)
    }

    package static func materializedDelta(branches: FedMedBranchArrays) -> MLXArray {
        let g = matmul(branches.globalA.asType(.float32), branches.globalB.asType(.float32)).T
        let l = matmul(branches.localA.asType(.float32), branches.localB.asType(.float32)).T
        return (1.0 - branches.gateAlpha) * g + branches.gateAlpha * l
    }
}

package protocol FedMedLoRALayerProtocol: LoRALayer {
    var rank: Int { get }
    var adapterScale: Float { get }
    var gateAlpha: Float { get }
    var globalLoraA: MLXArray { get set }
    var globalLoraB: MLXArray { get set }
    var localLoraA: MLXArray { get set }
    var localLoraB: MLXArray { get set }
}

extension FedMedLoRALayerProtocol {
    var branches: FedMedBranchArrays {
        FedMedBranchArrays(
            globalA: globalLoraA,
            globalB: globalLoraB,
            localA: localLoraA,
            localB: localLoraB,
            gateAlpha: gateAlpha
        )
    }
}

package final class FedMedLoRALinear: Linear, FedMedLoRALayerProtocol {
    @ParameterInfo(key: "global_lora_a") package var globalLoraA: MLXArray
    @ParameterInfo(key: "global_lora_b") package var globalLoraB: MLXArray
    @ParameterInfo(key: "local_lora_a") package var localLoraA: MLXArray
    @ParameterInfo(key: "local_lora_b") package var localLoraB: MLXArray
    package let rank: Int
    package let adapterScale: Float
    package let gateAlpha: Float
    package var loraEnabled: Bool = true

    private init(validated linear: Linear, rank: Int, scale: Float, gateAlpha: Float) {
        let (outDims, inDims) = linear.shape
        let initB = FedMedLoRAMath.initialBranches(inputDims: inDims, outputDims: outDims, rank: rank, gateAlpha: gateAlpha)
        self._globalLoraA.wrappedValue = initB.globalA
        self._globalLoraB.wrappedValue = initB.globalB
        self._localLoraA.wrappedValue = initB.localA
        self._localLoraB.wrappedValue = initB.localB
        self.rank = rank
        self.adapterScale = scale
        self.gateAlpha = gateAlpha
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    package convenience init(
        linear: Linear,
        rank: Int,
        scale: Float = 20.0,
        gateAlpha: Float = 0.5
    ) throws(BasaltError) {
        try FedMedLoRAMath.validate(rank: rank, scale: scale, gateAlpha: gateAlpha)
        self.init(validated: linear, rank: rank, scale: scale, gateAlpha: gateAlpha)
    }

    package override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !FedMedLoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    package func fused() -> Module {
        let delta = FedMedLoRAMath.materializedDelta(branches: branches)
        return Linear(weight: weight + (adapterScale * delta).asType(weight.dtype), bias: bias)
    }

    package func reverted() -> Module {
        Linear(weight: weight, bias: bias)
    }

    package override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = super.callAsFunction(x.asType(weight.dtype))
        if !loraEnabled { return y }
        let z = FedMedLoRAMath.forward(x, branches: branches)
        return y + (adapterScale * z).asType(y.dtype)
    }
}

package enum FedMedLoRAAttachment {
    package static func attach(
        to model: Module,
        rank: Int,
        scale: Float,
        gateAlpha: Float,
        layers: [Int]? = nil,
        targetSuffixes: [String]? = nil
    ) throws(BasaltError) -> LoRAConfiguration {
        try FedMedLoRAMath.validate(rank: rank, scale: scale, gateAlpha: gateAlpha)
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer }) else {
            throw .invalidRequestStructure(details: "fedmed-lora: an adapter is already attached")
        }
        let spec = AdapterSpec(method: .lora(rank: rank, scale: scale), layers: layers)
        let targets = try PHMAdapterApplicator.resolveTargets(in: model, spec: spec, targetSuffixes: targetSuffixes)
        var replacements: [(String, Module)] = []
        replacements.reserveCapacity(targets.count)
        for target in targets {
            if let qLinear = target.linear as? QuantizedLinear {
                replacements.append((target.fullPath, try QuantizedFedMedLoRALinear(linear: qLinear, rank: rank, scale: scale, gateAlpha: gateAlpha)))
            } else {
                replacements.append((target.fullPath, try FedMedLoRALinear(linear: target.linear, rank: rank, scale: scale, gateAlpha: gateAlpha)))
            }
        }
        model.freeze()
        PHMAdapterApplicator.updateLeafModules(in: model, updates: replacements)
        model.invalidateCompiledTraces()
        MLXInferenceEngine.settle(model)
        let relativeKeys = Set(targets.map(\.relativeKey)).sorted()
        let blockCount = max(1, MLXInferenceEngine.loraBlocks(of: model).count)
        let startLayer = layers?.min() ?? 0
        return LoRAConfiguration(
            numLayers: max(1, blockCount - startLayer),
            fineTuneType: .lora,
            loraParameters: LoRAConfiguration.LoRAParameters(rank: rank, scale: scale, keys: relativeKeys)
        )
    }

    package static func exportMergedContainer(
        from model: Module,
        rank: Int,
        scale: Float,
        numLayers: Int
    ) throws(BasaltError) -> LoRAContainer {
        var flat: [String: MLXArray] = [:]
        var keys: Set<String> = []
        if let lora = model as? LoRAModel {
            for block in lora.loraLayers.suffix(max(1, numLayers)) {
                for (relKey, child) in block.namedModules() where child is any FedMedLoRALayerProtocol {
                    keys.insert(relKey)
                }
            }
        }
        for (path, module) in model.namedModules() {
            guard let layer = module as? any FedMedLoRALayerProtocol else { continue }
            let merged = FedMedLoRAMath.mergedPair(branches: layer.branches)
            flat["\(path).lora_a"] = merged.a
            flat["\(path).lora_b"] = merged.b
            if keys.isEmpty, let leaf = path.split(separator: ".").last {
                keys.insert(String(leaf))
            }
        }
        guard !flat.isEmpty else {
            throw .invalidRequestStructure(details: "fedmed-lora: no FedMedLoRA layers found to export")
        }
        let configuration = LoRAConfiguration(
            numLayers: max(1, numLayers),
            fineTuneType: .lora,
            loraParameters: LoRAConfiguration.LoRAParameters(rank: rank * 2, scale: scale, keys: keys.sorted())
        )
        return LoRAContainer(configuration: configuration, parameters: ModuleParameters.unflattened(flat))
    }
}

package final class QuantizedFedMedLoRALinear: QuantizedLinear, FedMedLoRALayerProtocol {
    @ParameterInfo(key: "global_lora_a") package var globalLoraA: MLXArray
    @ParameterInfo(key: "global_lora_b") package var globalLoraB: MLXArray
    @ParameterInfo(key: "local_lora_a") package var localLoraA: MLXArray
    @ParameterInfo(key: "local_lora_b") package var localLoraB: MLXArray
    package let rank: Int
    package let adapterScale: Float
    package let gateAlpha: Float
    package var loraEnabled: Bool = true

    package override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !FedMedLoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    package func fused() -> Module {
        let baseWeight = dequantized(
            weight,
            scales: scales,
            biases: biases,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        )
        let delta = FedMedLoRAMath.materializedDelta(branches: branches)
        return QuantizedLinear(
            weight: baseWeight + (adapterScale * delta).asType(baseWeight.dtype),
            bias: bias,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        )
    }

    package func reverted() -> Module {
        QuantizedLinear(
            weight: weight,
            bias: bias,
            scales: scales,
            biases: biases,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        )
    }

    package override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let targetDType = scales.dtype.isFloatingPoint ? scales.dtype : (x.dtype.isFloatingPoint ? x.dtype : .float32)
        let y = super.callAsFunction(x.asType(targetDType))
        if !loraEnabled { return y }
        let z = FedMedLoRAMath.forward(x, branches: branches)
        return y + (adapterScale * z).asType(y.dtype)
    }

    package convenience init(
        linear: QuantizedLinear,
        rank: Int,
        scale: Float = 20.0,
        gateAlpha: Float = 0.5
    ) throws(BasaltError) {
        guard linear.globalScale == nil else {
            throw .invalidRequestStructure(details: "fedmed-lora: QuantizedLinear with globalScale is not supported")
        }
        try FedMedLoRAMath.validate(rank: rank, scale: scale, gateAlpha: gateAlpha)
        self.init(validated: linear, rank: rank, scale: scale, gateAlpha: gateAlpha)
    }

    private init(validated linear: QuantizedLinear, rank: Int, scale: Float, gateAlpha: Float) {
        let (outDims, inDims) = linear.shape
        let initB = FedMedLoRAMath.initialBranches(inputDims: inDims, outputDims: outDims, rank: rank, gateAlpha: gateAlpha)
        self._globalLoraA.wrappedValue = initB.globalA
        self._globalLoraB.wrappedValue = initB.globalB
        self._localLoraA.wrappedValue = initB.localA
        self._localLoraB.wrappedValue = initB.localB
        self.rank = rank
        self.adapterScale = scale
        self.gateAlpha = gateAlpha
        super.init(
            weight: linear.weight,
            bias: linear.bias,
            scales: linear.scales,
            biases: linear.biases,
            groupSize: linear.groupSize,
            bits: linear.bits,
            mode: linear.mode,
            globalScale: linear.globalScale
        )
        train(linear.training)
        freeze()
    }
}
