import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct MACaQLayerSpec: Codable, Sendable, Equatable {
    package var bits: Int
    package var groupSize: Int
    package var mode: String
    package var hadamardBlock: Int
    package var perExpertPreScale: Bool?
    package var scaleDType: String?
    package var hasBias: Bool?
    package var levels: Bool?
    package var perExpertLevels: Bool?
    package var codebookSize: Int?
    package var perExpertCodebook: Bool?

    enum CodingKeys: String, CodingKey {
        case bits
        case groupSize = "group_size"
        case mode
        case hadamardBlock = "hadamard_block"
        case perExpertPreScale = "per_expert_pre_scale"
        case scaleDType = "scale_dtype"
        case hasBias = "has_bias"
        case levels
        case perExpertLevels = "per_expert_levels"
        case codebookSize = "codebook_size"
        case perExpertCodebook = "per_expert_codebook"
    }

    package init(
        bits: Int,
        groupSize: Int,
        mode: QuantizationMode,
        hadamardBlock: Int
    ) {
        self.bits = bits
        self.groupSize = groupSize
        self.mode = mode.rawValue
        self.hadamardBlock = hadamardBlock
    }

    package var quantizationMode: QuantizationMode {
        QuantizationMode(rawValue: mode) ?? .affine
    }

    package var resolvedScaleDType: DType {
        if quantizationMode == .mxfp4 { return .uint8 }
        if let scaleDType, let match = DType.allCases.first(where: { "\($0)" == scaleDType }) {
            return match
        }
        return .bfloat16
    }
}

package struct MACaQSwitchGeometry: Sendable, Equatable {
    package var experts: Int
    package var outputs: Int
    package var inputs: Int

    package init(experts: Int, outputs: Int, inputs: Int) {
        self.experts = experts
        self.outputs = outputs
        self.inputs = inputs
    }
}

package final class MACaQQuantizedLinear: QuantizedLinear {
    package let hadamardBlock: Int
    package var activationMode: MACaQActivationMode
    package var useSmallMKernel: Bool = false
    package var useQ3Kernel: Bool = false
    package var useLearnedLevelsKernel: Bool = true
    package var useVectorCodebookKernel: Bool = true
    @ParameterInfo(key: "pre_scale") package var preScale: MLXArray
    @ParameterInfo(key: "row_scale") package var rowScale: MLXArray?
    @ParameterInfo(key: "levels") package var levels: MLXArray?
    @ParameterInfo(key: "codebook") package var codebook: MLXArray?
    private var trainable = TrainableQuantizedKeys()

    func allowTraining(_ keys: [String]) {
        trainable.unfrozen(keys)
    }

    package override func didSetNoGrad(_ noGrad: Set<String>) {
        super.didSetNoGrad(noGrad)
        trainable.frozen(nil)
    }

    package override func noGrad() -> Set<String> {
        super.noGrad().subtracting(trainable.keys)
    }

    package init(
        packed: MACaQPackedWeights,
        bias: MLXArray?,
        preScale: MLXArray,
        spec: MACaQLayerSpec,
        rowScale: MLXArray? = nil,
        activationMode: MACaQActivationMode = .environmentDefault
    ) {
        self.hadamardBlock = spec.hadamardBlock
        self.activationMode = activationMode
        self._preScale.wrappedValue = preScale
        self._rowScale.wrappedValue = rowScale
        self._levels.wrappedValue = packed.levels
        self._codebook.wrappedValue = packed.codebook
        let qMode = spec.quantizationMode
        if qMode == .affine {
            super.init(
                weight: packed.weight, bias: bias, scales: packed.scales,
                biases: packed.biases, groupSize: spec.groupSize, bits: spec.bits)
        } else if bias == nil {
            super.init(
                weight: packed.weight, scales: packed.scales, biases: nil,
                groupSize: spec.groupSize, bits: spec.bits, mode: qMode)
        } else {
            let stub = MLXArray.zeros([1, spec.groupSize], dtype: .float16)
            super.init(weight: stub, bias: bias, groupSize: spec.groupSize, bits: spec.bits, mode: qMode)
            update(parameters: ModuleParameters.unflattened([("weight", packed.weight), ("scales", packed.scales)]))
        }
        freeze()
    }

    package convenience init(replacing linear: Linear, spec: MACaQLayerSpec) {
        let (outputs, inputs) = linear.shape
        let groups = inputs / spec.groupSize
        let qMode = spec.quantizationMode
        let sType = spec.resolvedScaleDType
        let weight = MLXArray.zeros([outputs, (inputs * spec.bits) / 32], dtype: .uint32)
        let scales = MLXArray.zeros([outputs, groups], dtype: sType)
        let biases = (qMode == .affine && spec.codebookSize == nil) ? MLXArray.zeros([outputs, groups], dtype: sType) : nil
        let hasBias = spec.hasBias ?? (linear.bias != nil)
        let bias = hasBias ? (linear.bias ?? MLXArray.zeros([outputs], dtype: .bfloat16)) : nil
        let pre = MLXArray.ones([inputs], dtype: .bfloat16)
        let levels = spec.levels == true ? MLXArray.zeros([LearnedLevelsMetal.levelCount], dtype: .bfloat16) : nil
        let codebook = spec.codebookSize.map { MLXArray.zeros([$0, VectorCodebookMetal.vectorDim], dtype: .bfloat16) }
        let packed = MACaQPackedWeights(weight: weight, scales: scales, biases: biases, levels: levels, codebook: codebook)
        self.init(packed: packed, bias: bias, preScale: pre, spec: spec)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        if !training, levels == nil, codebook == nil, activationMode != .fp16 || rowScale != nil {
            let spec = MACaQLayerSpec(bits: bits, groupSize: groupSize, mode: mode, hadamardBlock: hadamardBlock)
            let inputs = MACaQFusedLinearInputs(
                packed: MACaQPackedWeights(weight: weight, scales: scales, biases: biases),
                preScale: preScale, spec: spec, rowScale: rowScale, bias: bias,
                activationMode: activationMode)
            if activationMode != .fp16 || MACaQFusedMatmul.supportsLinear(x, inputs: inputs) {
                return MACaQFusedMatmul.linear(x, inputs: inputs)
            }
        }
        let rotated = training
            ? MACaQFusedKernels.differentiableBlockHadamard(x, scaleVector: preScale, blockSize: hadamardBlock)
            : MACaQFusedKernels.blockHadamard(x, scaleVector: preScale, blockSize: hadamardBlock, isInverse: false)
        if let levels {
            let lvWeights = LearnedLevelsWeights(codes: weight, scales: scales, biases: biases, levels: levels, groupSize: groupSize)
            let raw = LearnedLevelsMetal.matmul(rotated, weights: lvWeights, training: training || !useLearnedLevelsKernel)
            return applyOutputPostProcess(raw, inputDType: x.dtype)
        }
        if let codebook {
            let vqWeights = VectorCodebookWeights(codes: weight, scales: scales, codebook: codebook, groupSize: groupSize)
            let raw = VectorCodebookMetal.matmul(rotated, weights: vqWeights, training: training || !useVectorCodebookKernel)
            return applyOutputPostProcess(raw, inputDType: x.dtype)
        }
        if !training, let raw = customKernelMatmul(rotated) {
            return applyOutputPostProcess(raw, inputDType: x.dtype)
        }
        if let rowScale {
            let raw = quantizedMM(
                rotated, weight, scales: scales, biases: biases,
                transpose: true, groupSize: groupSize, bits: bits, mode: mode)
            let scaled = (raw.asType(.float32) * rowScale.asType(.float32)).asType(x.dtype)
            return bias.map { scaled + $0 } ?? scaled
        }
        return super.callAsFunction(rotated)
    }

    private func applyOutputPostProcess(_ raw: MLXArray, inputDType: DType) -> MLXArray {
        let scaled = rowScale.map { (raw.asType(.float32) * $0.asType(.float32)).asType(inputDType) } ?? raw
        return bias.map { scaled + $0 } ?? scaled
    }

    private func customKernelMatmul(_ rotated: MLXArray) -> MLXArray? {
        guard let biases else { return nil }
        if useQ3Kernel, ThreeBitQMV.handlesSingleRow(rotated, scales: scales, biases: biases) {
            return ThreeBitQMV.matmul(rotated, indices: nil, weight: weight, scales: scales, biases: biases, groupSize: groupSize)
        }
        if useSmallMKernel, SmallMQuantizedMatmul.handles(rotated, layer: self) {
            return SmallMQuantizedMatmul.matmul(rotated, weight: weight, scales: scales, biases: biases, groupSize: groupSize)
        }
        return nil
    }

    package func unrotatedDenseWeight() -> MLXArray {
        var wRot: MLXArray
        if let levels {
            let lvWeights = LearnedLevelsWeights(codes: weight, scales: scales, biases: biases, levels: levels, groupSize: groupSize)
            wRot = LearnedLevelsMetal.dequantized(lvWeights, dtype: .float32)
        } else if let codebook {
            let vqWeights = VectorCodebookWeights(codes: weight, scales: scales, codebook: codebook, groupSize: groupSize)
            wRot = VectorCodebookMetal.dequantized(vqWeights, dtype: .float32)
        } else {
            wRot = dequantized(weight, scales: scales, biases: biases, groupSize: groupSize, bits: bits, mode: mode).asType(.float32)
        }
        if let rowScale {
            wRot = wRot * rowScale.asType(.float32).expandedDimensions(axis: -1)
        }
        let unrotated = MACaQMath.rotateBlocks(wRot, blockSize: hadamardBlock)
        return unrotated * preScale.asType(.float32).expandedDimensions(axis: 0)
    }
}

package final class MACaQSwitchLinear: SwitchLinear, Quantized {
    public let groupSize: Int
    public let bits: Int
    public let mode: QuantizationMode
    package let hadamardBlock: Int
    @ParameterInfo(key: "scales") package var scales: MLXArray
    @ParameterInfo(key: "biases") package var biases: MLXArray?
    @ParameterInfo(key: "pre_scale") package var preScale: MLXArray
    @ParameterInfo(key: "levels") package var levels: MLXArray?
    @ParameterInfo(key: "codebook") package var codebook: MLXArray?
    package var activationDType: DType?
    package var useQ3Kernel = false
    package var useLearnedLevelsKernel = true
    package var useVectorCodebookKernel = true

    package init(
        geometry: MACaQSwitchGeometry,
        packed: MACaQPackedWeights,
        bias: MLXArray?,
        preScale: MLXArray,
        spec: MACaQLayerSpec
    ) {
        self.groupSize = spec.groupSize
        self.bits = spec.bits
        self.mode = spec.quantizationMode
        self.hadamardBlock = spec.hadamardBlock
        self._scales.wrappedValue = packed.scales
        self._biases.wrappedValue = packed.biases
        self._preScale.wrappedValue = preScale
        self._levels.wrappedValue = packed.levels
        self._codebook.wrappedValue = packed.codebook
        super.init(
            inputDims: geometry.inputs,
            outputDims: geometry.outputs,
            numExperts: geometry.experts,
            weight: packed.weight,
            bias: bias)
        freeze()
    }

    package convenience init(replacing sw: SwitchLinear, spec: MACaQLayerSpec) {
        let flat = Dictionary(uniqueKeysWithValues: sw.parameters().flattened())
        let shape = flat["weight"]?.shape ?? [1, 1, spec.groupSize]
        let geo = MACaQSwitchGeometry(experts: shape[0], outputs: shape[1], inputs: shape[2])
        let (packed, bias, pre) = Self.placeholderBuffers(geo: geo, existingBias: flat["bias"], spec: spec)
        self.init(geometry: geo, packed: packed, bias: bias, preScale: pre, spec: spec)
    }

    private static func placeholderBuffers(
        geo: MACaQSwitchGeometry, existingBias: MLXArray?, spec: MACaQLayerSpec
    ) -> (packed: MACaQPackedWeights, bias: MLXArray?, preScale: MLXArray) {
        let groups = geo.inputs / spec.groupSize
        let sType = spec.resolvedScaleDType
        let weight = MLXArray.zeros([geo.experts, geo.outputs, (geo.inputs * spec.bits) / 32], dtype: .uint32)
        let scales = MLXArray.zeros([geo.experts, geo.outputs, groups], dtype: sType)
        let biases = (spec.quantizationMode == .affine && spec.codebookSize == nil)
            ? MLXArray.zeros([geo.experts, geo.outputs, groups], dtype: sType) : nil
        let bias = (spec.hasBias ?? (existingBias != nil))
            ? (existingBias ?? MLXArray.zeros([geo.experts, geo.outputs], dtype: .bfloat16)) : nil
        let pre = MLXArray.ones((spec.perExpertPreScale == true) ? [geo.experts, geo.inputs] : [geo.inputs], dtype: .bfloat16)
        let levels = placeholderLevels(experts: geo.experts, spec: spec)
        let codebook = spec.codebookSize.map { cb in
            MLXArray.zeros(spec.perExpertCodebook == true ? [geo.experts, cb, 4] : [cb, 4], dtype: .bfloat16)
        }
        return (MACaQPackedWeights(weight: weight, scales: scales, biases: biases, levels: levels, codebook: codebook), bias, pre)
    }

    private static func placeholderLevels(experts: Int, spec: MACaQLayerSpec) -> MLXArray? {
        if spec.perExpertLevels == true { return MLXArray.zeros([experts, LearnedLevelsMetal.levelCount], dtype: .bfloat16) }
        if spec.levels == true { return MLXArray.zeros([LearnedLevelsMetal.levelCount], dtype: .bfloat16) }
        return nil
    }

    public override func callAsFunction(
        _ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false
    ) -> MLXArray {
        let params = parameters()
        guard case .value(let w)? = params["weight"] else { return x }
        let numExperts = w.dim(0)
        let input = x.dtype == .float32 ? activationDType.map { x.asType($0) } ?? x : x
        let rotated: MLXArray
        if training {
            rotated = MACaQFusedKernels.differentiableSwitchHadamard(
                input, indices: indices, preScale: preScale, blockSize: hadamardBlock)
        } else {
            rotated = MACaQFusedKernels.switchBlockHadamard(
                input, indices: indices, preScale: preScale, blockSize: hadamardBlock, numExperts: numExperts)
        }
        var out = dispatchMatmul(rotated, indices: indices, weight: w, sortedIndices: sortedIndices)
        if case .value(let b)? = params["bias"] {
            let idx64 = indices.asType(.int64)
            let valid = (idx64 .>= Int64(0)) .&& (idx64 .< Int64(numExperts))
            let safeIdx = which(valid, idx64, Int64(0)).asType(.int32)
            let added = out + expandedDimensions(b.take(safeIdx, axis: 0), axis: -2)
            out = which(valid.reshaped(indices.shape + [1, 1]), added, MLXArray.zeros(added.shape, dtype: added.dtype))
        }
        return out.dtype == x.dtype ? out : out.asType(x.dtype)
    }

    private func dispatchMatmul(
        _ rotated: MLXArray, indices: MLXArray, weight: MLXArray, sortedIndices: Bool
    ) -> MLXArray {
        if let levels {
            let lvWeights = LearnedLevelsWeights(codes: weight, scales: scales, biases: biases, levels: levels, groupSize: groupSize)
            return LearnedLevelsMetal.gatherMatmul(rotated, weights: lvWeights, rhsIndices: indices, training: training || !useLearnedLevelsKernel)
        }
        if let codebook {
            let vqWeights = VectorCodebookWeights(codes: weight, scales: scales, codebook: codebook, groupSize: groupSize)
            return VectorCodebookMetal.gatherMatmul(rotated, weights: vqWeights, rhsIndices: indices, training: training || !useVectorCodebookKernel)
        }
        if !training, useQ3Kernel, !sortedIndices, let custom = q3Gather(rotated, indices: indices, weight: weight) {
            return custom
        }
        return MLX.gatherQuantizedMM(
            rotated, weight, scales: scales, biases: biases, rhsIndices: indices,
            transpose: true, groupSize: groupSize, bits: bits, mode: mode, sortedIndices: sortedIndices)
    }

    private func q3Gather(_ rotated: MLXArray, indices: MLXArray, weight: MLXArray) -> MLXArray? {
        guard let biases, ThreeBitQMV.handlesGather(rotated, indices: indices, scales: scales, biases: biases) else { return nil }
        return ThreeBitQMV.matmul(rotated, indices: indices, weight: weight, scales: scales, biases: biases, groupSize: groupSize)
    }

    package static func runInScaleDType(_ model: Module) {
        for (_, mod) in model.namedModules() {
            if let layer = mod as? MACaQSwitchLinear, layer.scales.dtype == .bfloat16 {
                layer.activationDType = .bfloat16
            } else if let streamed = mod as? MACaQStreamedSwitchLinear,
                      streamed.store.layouts[streamed.module].macaq?.scalesDTypeIsBFloat16 == true {
                streamed.activationDType = .bfloat16
            }
        }
    }
}

package enum MACaQNativeLoader {
    package static let configKey = "macaq_quantization"

    package struct Manifest: Codable, Sendable {
        package var version: Int = 1
        package var alpha: Float
        package var moeBPW: Double?
        package var modules: [String: MACaQLayerSpec]

        enum CodingKeys: String, CodingKey {
            case version
            case alpha
            case moeBPW = "moe_bpw"
            case modules
        }

        package init(
            version: Int = 1,
            alpha: Float,
            moeBPW: Double? = nil,
            modules: [String: MACaQLayerSpec]
        ) {
            self.version = version
            self.alpha = alpha
            self.moeBPW = moeBPW
            self.modules = modules
        }
    }

    struct WrapperConfig: Decodable {
        let macaqQuantization: Manifest?

        enum CodingKeys: String, CodingKey {
            case macaqQuantization = "macaq_quantization"
        }
    }

    package static func manifest(in directory: URL) throws(BasaltError) -> Manifest? {
        let configURL = directory.appending(component: "config.json")
        guard let data = try? Data(contentsOf: configURL),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              json[configKey] != nil else {
            return nil
        }
        guard let manifest = (try? JSONDecoder().decode(WrapperConfig.self, from: data))?.macaqQuantization,
              manifest.version == 1 else {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "invalid macaq_quantization manifest or unsupported version")
        }
        return manifest
    }

    package static func loadContainer(
        from directory: URL, tokenizerLoader: any TokenizerLoader, pleOnDisk: Bool = false
    ) async throws -> ModelContainer? {
        guard let manifest = try manifest(in: directory) else { return nil }
        let rawConfig = try Data(contentsOf: directory.appending(component: "config.json"))
        guard let json = try JSONSerialization.jsonObject(with: rawConfig) as? [String: Any],
              let modelType = (json["model_type"] as? String)
                  ?? ((json["text_config"] as? [String: Any])?["model_type"] as? String)
        else {
            throw BasaltError.inferenceError("MACaQ native: missing model_type in config.json")
        }
        var failure: (any Error)?
        await MLXInferenceEngine.registerAliases()
        let base = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: rawConfig)
        let perLayer = base?.perLayerQuantization
        let headerSummary = BaseConfiguration.PerLayerQuantization.safetensorsHeaderSummary(in: directory)
        for family in ExpertStreamingLoader.families where await family.types.contains(modelType) {
            do {
                let model = try await family.types.createModel(configuration: rawConfig, modelType: modelType)
                try InjectedBiasLoader.installIfPresent(in: directory, model: model)
                let (view, diskPLESetup) = try preparePLEViewIfEnabled(
                    pleOnDisk: pleOnDisk, model: model, directory: directory, base: base)
                defer { if let view { try? FileManager.default.removeItem(at: view) } }
                do {
                    try install(manifest.modules, in: model)
                    if let perLayer {
                        try installUntouchedQuantized(
                            perLayer: perLayer,
                            scaleKeys: headerSummary.scaleKeys,
                            globalScaleKeys: headerSummary.globalScaleKeys,
                            in: model)
                    }
                    let request = ModelContainerLoadRequest(
                        weightDirectory: view ?? directory,
                        configDirectory: directory,
                        base: base,
                        modelType: modelType,
                        headerSummary: headerSummary,
                        quantizationForSanitized: nil)
                    return try await request.finalize(model: model, family: family, tokenizerLoader: tokenizerLoader)
                } catch {
                    diskPLESetup?.closeAll()
                    throw error
                }
            } catch {
                failure = error
            }
        }
        throw failure ?? BasaltError.inferenceError("MACaQ native: no model factory knows model_type \(modelType)")
    }
}

extension MACaQNativeLoader {
    private static func preparePLEViewIfEnabled(
        pleOnDisk: Bool,
        model: any LanguageModel,
        directory: URL,
        base: BaseConfiguration?
    ) throws -> (view: URL?, setup: NGramRowStore.DiskPLESetup?) {
        guard pleOnDisk else { return (nil, nil) }
        if let gemmaView = try base.flatMap({ try DiskEmbeddingLoader.prepare(for: model, in: directory, base: $0) }) {
            return (gemmaView, nil)
        }
        if let qwenPLE = try NGramRowStore.prepareDiskPLEView(for: model, in: directory) {
            return (qwenPLE.view, qwenPLE.setup)
        }
        return (nil, nil)
    }

    private static func validateSpec(_ spec: MACaQLayerSpec, path: String) throws(BasaltError) {
        guard spec.hadamardBlock > 0, (spec.hadamardBlock & (spec.hadamardBlock - 1)) == 0,
              [2, 3, 4, 8].contains(spec.bits), [32, 64, 128].contains(spec.groupSize) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "invalid MACaQ spec (block=\(spec.hadamardBlock), bits=\(spec.bits), group=\(spec.groupSize))")
        }
        let hasLevels = spec.levels == true || spec.perExpertLevels == true
        if hasLevels {
            guard spec.bits == 4, spec.quantizationMode == .affine else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "invalid MACaQ learned-levels spec (bits=\(spec.bits), mode=\(spec.mode))")
            }
        }
        if let cbSize = spec.codebookSize {
            guard !hasLevels, spec.bits == 4, spec.quantizationMode == .affine,
                  (1 ... VectorCodebookMetal.maxCodebookSize).contains(cbSize) else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "invalid MACaQ vector codebook spec (codebook_size=\(cbSize), bits=\(spec.bits), mode=\(spec.mode))")
            }
        }
    }

    private static func candidatePaths(_ path: String) -> [String] {
        LayerPathCandidates.candidates(for: path)
    }

    private static func resolvePath(_ path: String, in named: [String: Module]) -> (String, Module)? {
        for candidate in candidatePaths(path) {
            if let mod = named[candidate] { return (candidate, mod) }
        }
        return nil
    }

    package static func install(_ modules: [String: MACaQLayerSpec], in model: Module) throws(BasaltError) {
        let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        var updates: [(String, Module)] = []
        for (path, spec) in modules.sorted(by: { $0.key < $1.key }) {
            try validateSpec(spec, path: path)
            guard let (resolvedPath, target) = resolvePath(path, in: named) else {
                throw .modelConfigurationInvalid(path: path, reason: "not a replaceable Linear or SwitchLinear")
            }
            let replacement: Module
            switch target {
            case let linear as Linear where !(linear is any Quantized):
                guard linear.shape.1.isMultiple(of: spec.hadamardBlock),
                      linear.shape.1.isMultiple(of: spec.groupSize)
                else {
                    throw .modelConfigurationInvalid(path: resolvedPath, reason: "width \(linear.shape.1) incompatible with block \(spec.hadamardBlock) / group \(spec.groupSize)")
                }
                replacement = MACaQQuantizedLinear(replacing: linear, spec: spec)
            case let sw as SwitchLinear where !(sw is any Quantized):
                let inDim = sw.parameters().flattened().first(where: { $0.0 == "weight" })?.1.dim(-1) ?? 0
                guard inDim > 0, inDim.isMultiple(of: spec.hadamardBlock), inDim.isMultiple(of: spec.groupSize) else {
                    throw .modelConfigurationInvalid(path: resolvedPath, reason: "SwitchLinear width \(inDim) incompatible with block \(spec.hadamardBlock) / group \(spec.groupSize)")
                }
                replacement = MACaQSwitchLinear(replacing: sw, spec: spec)
            default:
                throw .modelConfigurationInvalid(path: resolvedPath, reason: "not a replaceable Linear or SwitchLinear")
            }
            updates.append((resolvedPath, replacement))
        }
        try FlintModel.applyLeafModuleUpdatesChecked(updates, in: model)
    }

    static func installUntouchedQuantized(
        perLayer: BaseConfiguration.PerLayerQuantization,
        scaleKeys: Set<String>,
        globalScaleKeys: Set<String> = [],
        skipSSDResidentPLE: Bool = false,
        in model: Module
    ) throws(BasaltError) {
        try perLayer.installUntouchedQuantized(
            in: model,
            scaleKeys: scaleKeys,
            globalScaleKeys: globalScaleKeys,
            skipSSDResidentPLE: skipSSDResidentPLE)
    }

    static func swapChild(
        path: String,
        replacement: Module,
        named _: [String: Module],
        root: Module
    ) throws(BasaltError) {
        try FlintModel.applyLeafModuleUpdatesChecked([(path, replacement)], in: root)
    }

    static func safetensorsScaleKeys(in directory: URL) -> Set<String> {
        BaseConfiguration.PerLayerQuantization.safetensorsHeaderSummary(in: directory).scaleKeys
    }
}
