import Foundation
import MLX
import MLXNN
import BasaltCore

struct DenseMemoryRequest: Sendable {
    let methodName: String
    let allowFlag: String
    let bytesPerWeight: Int64
    let hasExplicitLayers: Bool
    let allowAllLayers: Bool
    let availableBytesOverride: UInt64?

    init(
        methodName: String,
        allowFlag: String,
        bytesPerWeight: Int64,
        hasExplicitLayers: Bool,
        allowAllLayers: Bool,
        availableBytesOverride: UInt64? = nil
    ) {
        self.methodName = methodName
        self.allowFlag = allowFlag
        self.bytesPerWeight = bytesPerWeight
        self.hasExplicitLayers = hasExplicitLayers
        self.allowAllLayers = allowAllLayers
        self.availableBytesOverride = availableBytesOverride
    }
}

enum BasisLayerSupport: Sendable {
    static let largeModelLinearThreshold: Int64 = 3_000_000_000
    static let unconstrainedAdaptedThreshold: Int64 = 200_000_000

    static func layerSeed(baseSeed: UInt64, path: String) -> UInt64 {
        var hash: UInt64 = 14_695_981_039_346_656_037 ^ baseSeed
        for byte in path.utf8 {
            hash ^= UInt64(byte)
            hash &*= 1_099_511_628_211
        }
        return hash == 0 ? 0x9e3779b97f4a7c15 : hash
    }

    static func sampleUniqueIndices(count: Int, total: Int, seed: UInt64) -> [Int] {
        guard count > 0, total > 0 else { return [] }
        let k = min(count, total)
        var rng = SplitMix64(seed: seed)
        var chosen: Set<Int> = []
        chosen.reserveCapacity(k)
        for i in (total - k) ..< total {
            let t = Int(rng.next() % UInt64(i + 1))
            chosen.insert(chosen.contains(t) ? i : t)
        }
        return chosen.sorted()
    }

    static func nonTrainableLocalKeys(
        in module: Linear,
        trainableKeys: Set<String>,
        explicitKeys: [String]?
    ) -> [String] {
        let local = explicitKeys ?? module.filterMap(filter: Linear.filterLocalParameters).flattened().map(\.0)
        return local.filter { !trainableKeys.contains($0) }
    }

    static func quantizedForwardInput(_ x: MLXArray, scales: MLXArray) -> MLXArray {
        let targetDType = scales.dtype.isFloatingPoint ? scales.dtype : (x.dtype.isFloatingPoint ? x.dtype : .float32)
        return x.asType(targetDType)
    }

    static func fusedDenseLinear(
        linear: Linear,
        deltaWeight: MLXArray,
        deltaBias: MLXArray? = nil
    ) -> Linear {
        let nextWeight = linear.weight + deltaWeight.asType(linear.weight.dtype)
        let nextBias: MLXArray? = switch (linear.bias, deltaBias) {
        case (let b?, let db?): b + db.asType(b.dtype)
        case (nil, let db?): db.asType(linear.weight.dtype)
        case (let b?, nil): b
        case (nil, nil): nil
        }
        return Linear(weight: nextWeight, bias: nextBias)
    }

    static func fusedQuantizedLinear(
        _ layer: QuantizedLinear,
        extras: QuantizedAdapterExtras,
        deltaWeight: MLXArray?,
        overrideBias: MLXArray? = nil
    ) -> QuantizedLinear {
        let nextBias = overrideBias ?? extras.bias
        guard let deltaWeight else {
            return QuantizedLinear(
                weight: layer.weight,
                bias: nextBias,
                scales: layer.scales,
                biases: layer.biases,
                groupSize: layer.groupSize,
                bits: layer.bits,
                mode: layer.mode,
                globalScale: extras.globalScale
            )
        }
        let base = dequantized(
            layer.weight,
            scales: layer.scales,
            biases: layer.biases,
            groupSize: layer.groupSize,
            bits: layer.bits,
            mode: layer.mode,
            globalScale: extras.globalScale,
            dtype: .float32
        )
        let updated = base + deltaWeight.asType(.float32)
        let nextGlobalScale: MLXArray? = extras.globalScale != nil
            ? maximum(abs(updated).max(), MLXArray(Float(1e-12)))
            : nil
        let merged = updated.asType(PEFTLoRAReader.computeType(of: layer))
        return QuantizedLinear(
            weight: merged,
            bias: nextBias,
            groupSize: layer.groupSize,
            bits: layer.bits,
            mode: layer.mode,
            globalScale: nextGlobalScale
        )
    }

    static func fusedQuantizedMergedLinear(_ ql: QuantizedLinear, merged: MLXArray) -> QuantizedLinear {
        let dtype = PEFTLoRAReader.computeType(of: ql)
        if ql.mode == .nvfp4, ql.globalScale != nil {
            let pack = QuantAlignedQuantizer.quantize(merged, format: .nvfp4, dtype: dtype)
            return QuantizedLinear(
                weight: pack.wq,
                bias: ql.bias,
                scales: pack.scales,
                biases: nil,
                groupSize: ql.groupSize,
                bits: ql.bits,
                mode: ql.mode,
                globalScale: pack.globalScale
            )
        }
        return QuantizedLinear(
            weight: merged.asType(dtype),
            bias: ql.bias,
            groupSize: ql.groupSize,
            bits: ql.bits,
            mode: ql.mode,
            globalScale: ql.globalScale
        )
    }

    static func fusedCustomBaseLinear(
        linear: Linear,
        customBase: Linear?,
        deltaWeight: MLXArray
    ) -> Module {
        let base = customBase.map { SpectralLoRAMath.baseDenseWeight(of: $0) } ?? linear.weight.asType(.float32)
        let merged = base + deltaWeight
        if let nf4 = customBase as? NF4Linear {
            return NF4Linear(dense: merged, bias: nf4.bias, groupSize: nf4.groupSize)
        }
        if let rgs = customBase as? Raon1GlobalScaledLinear {
            let pack = QuantAlignedQuantizer.quantize(merged, format: .nvfp4, dtype: .bfloat16, directGlobalScale: true)
            return Raon1GlobalScaledLinear(weight: pack.wq, scales: pack.scales, globalScale: pack.globalScale!, bias: rgs.bias)
        }
        if let ql = customBase as? QuantizedLinear {
            return fusedQuantizedMergedLinear(ql, merged: merged)
        }
        return Linear(weight: merged.asType(linear.weight.dtype), bias: linear.bias)
    }

    static func kaimingUniformA(inDim: Int, rank: Int, seed: UInt64 = 42) -> MLXArray {
        let bound = Float(1.0) / Float(max(1, inDim)).squareRoot()
        return withRandomState(MLXRandom.RandomState(seed: seed)) {
            MLXRandom.uniform(low: -bound, high: bound, [inDim, rank], dtype: .float32)
        }
    }

    static func totalLinearWeights(in model: Module) -> Int64 {
        var total: Int64 = 0
        for (_, leaf) in model.leafModules().flattened() {
            if let linear = leaf as? Linear {
                let (outDim, inDim) = linear.shape
                total += Int64(outDim) * Int64(inDim)
            }
        }
        return total
    }

    static func validateDenseMemory(
        _ request: DenseMemoryRequest,
        modelLinearWeights: Int64,
        adaptedTargets: [(Int, Int)]
    ) throws(BasaltError) {
        let adaptedWeights = adaptedTargets.reduce(Int64(0)) { $0 + Int64($1.0) * Int64($1.1) }
        guard !request.allowAllLayers else { return }
        if !request.hasExplicitLayers,
           modelLinearWeights >= largeModelLinearThreshold,
           adaptedWeights >= unconstrainedAdaptedThreshold {
            let adaptedM = adaptedWeights / 1_000_000
            throw .invalidRequestStructure(
                details: "\(request.methodName): unconstrained adaptation of \(adaptedTargets.count) layers (\(adaptedM)M weights) on a >=3B model risks OOM; specify --layers or pass --\(request.allowFlag)"
            )
        }
        let available = request.availableBytesOverride ?? UInt64(max(0, SystemProfiler.availableSystemMemory()))
        let requiredBytes = UInt64(max(0, adaptedWeights)) &* UInt64(max(1, request.bytesPerWeight))
        let budgetBytes = (available * 60) / 100
        guard requiredBytes <= budgetBytes else {
            let needGB = Double(requiredBytes) / Double(1 << 30)
            let capGB = Double(budgetBytes) / Double(1 << 30)
            let msg = String(
                format: "%@: estimated %.2f GB workspace exceeds 60%% RAM budget (%.2f GB); narrow --layers or pass --%@",
                request.methodName,
                needGB,
                capGB,
                request.allowFlag
            )
            throw .invalidRequestStructure(details: msg)
        }
    }
}
