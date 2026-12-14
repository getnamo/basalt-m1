import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public final class UniversalBrainTokenizerSet: Module {
    @ModuleInfo(key: "eeg") public var eeg: UniversalBrainModalityTokenizer?
    @ModuleInfo(key: "meg") public var meg: UniversalBrainModalityTokenizer?
    @ModuleInfo(key: "ieeg") public var ieeg: UniversalBrainModalityTokenizer?
    @ModuleInfo(key: "fmri") public var fmri: UniversalBrainModalityTokenizer?
    @ModuleInfo(key: "fnirs") public var fnirs: UniversalBrainModalityTokenizer?

    public init(configuration: UniversalBrainBaseConfiguration) {
        let dim = configuration.encoderDim
        let modEmb = configuration.modalityEmbedding
        self._eeg.wrappedValue = configuration.tokenizers[.eeg].map {
            UniversalBrainModalityTokenizer(spec: $0, encoderDim: dim, modalityEmbedding: modEmb)
        }
        self._meg.wrappedValue = configuration.tokenizers[.meg].map {
            UniversalBrainModalityTokenizer(spec: $0, encoderDim: dim, modalityEmbedding: modEmb)
        }
        self._ieeg.wrappedValue = configuration.tokenizers[.ieeg].map {
            UniversalBrainModalityTokenizer(spec: $0, encoderDim: dim, modalityEmbedding: modEmb)
        }
        self._fmri.wrappedValue = configuration.tokenizers[.fmri].map {
            UniversalBrainModalityTokenizer(spec: $0, encoderDim: dim, modalityEmbedding: modEmb)
        }
        self._fnirs.wrappedValue = configuration.tokenizers[.fnirs].map {
            UniversalBrainModalityTokenizer(spec: $0, encoderDim: dim, modalityEmbedding: modEmb)
        }
    }

    public func tokenizer(for device: UniversalBrainDeviceKind) -> UniversalBrainModalityTokenizer? {
        switch device {
        case .eeg: eeg
        case .meg: meg
        case .ieeg: ieeg
        case .fmri: fmri
        case .fnirs: fnirs
        }
    }
}

public final class UniversalBrainBaseModel: Module, LLMModel, KVCacheDimensionProvider {
    public static let modelType = UniversalBrainBaseConfiguration.modelType
    public static let supportedModelTypes = UniversalBrainBaseConfiguration.supportedModelTypes

    public let configuration: UniversalBrainBaseConfiguration
    public let vocabularySize: Int
    public let kvHeads: [Int]

    @ParameterInfo(key: "register_tokens") public var registerTokens: MLXArray?
    @ModuleInfo(key: "tokenizers") public var tokenizers: UniversalBrainTokenizerSet
    @ModuleInfo(key: "encoder") public var encoder: UniversalBrainTitanEncoder

    public init(_ configuration: UniversalBrainBaseConfiguration) {
        self.configuration = configuration
        self.vocabularySize = configuration.encoderDim
        self.kvHeads = Array(repeating: configuration.encoder.heads, count: configuration.encoder.depth)
        self._registerTokens.wrappedValue = configuration.nRegisterTokens > 0
            ? MLXArray.zeros([configuration.nRegisterTokens, configuration.encoderDim], dtype: .float32)
            : nil
        self._tokenizers.wrappedValue = UniversalBrainTokenizerSet(configuration: configuration)
        self._encoder.wrappedValue = UniversalBrainTitanEncoder(configuration: configuration)
        super.init()
        train(false)
    }

    public convenience init(configurationData data: Data) throws {
        let decoded = try JSONDecoder.json5().decode(UniversalBrainBaseConfiguration.self, from: data).validated()
        self.init(decoded)
    }

    public var loraLayers: [Module] {
        encoder.layers
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        []
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        if inputs.ndim == 3, inputs.dim(-1) == configuration.encoderDim, inputs.dtype.isFloatingPoint {
            return encodeSequence(inputs, validMask: nil, returnRegisters: false)
        }
        let ids = inputs.ndim == 1 ? inputs.expandedDimensions(axis: 0) : inputs
        let batch = ids.dim(0)
        let seqLen = ids.dim(1)
        let dtype = encoder.norm.weight.dtype
        let zeros = MLXArray.zeros([batch, seqLen, configuration.encoderDim], dtype: dtype)
        return encodeSequence(zeros, validMask: nil, returnRegisters: false)
    }

    public func encode(
        device: UniversalBrainDeviceKind,
        signal: MLXArray,
        positions: MLXArray? = nil,
        validMask: MLXArray? = nil,
        returnRegisters: Bool = false
    ) throws(BasaltError) -> MLXArray {
        guard let tokenizer = tokenizers.tokenizer(for: device) else {
            throw .modelConfigurationInvalid(
                path: Self.modelType,
                reason: "universal_brain has no tokenizer configured for device '\(device.rawValue)'")
        }
        let patches = try patchify(signal: signal, spec: tokenizer.spec)
        let tokens = tokenizer.encodePatches(patches, positions: positions)
        return encodeSequence(tokens, validMask: validMask, returnRegisters: returnRegisters)
    }

    public func encode(
        inputs: [(device: UniversalBrainDeviceKind, signal: MLXArray, positions: MLXArray?, validMask: MLXArray?)],
        returnRegisters: Bool = false
    ) throws(BasaltError) -> MLXArray {
        guard !inputs.isEmpty else {
            throw .invalidRequestStructure(details: "universal_brain encode requires at least one modality input")
        }
        var tokenSegments: [MLXArray] = []
        var maskSegments: [MLXArray] = []
        var anyMask = false
        for item in inputs {
            guard let tokenizer = tokenizers.tokenizer(for: item.device) else {
                throw .modelConfigurationInvalid(
                    path: Self.modelType,
                    reason: "universal_brain has no tokenizer configured for device '\(item.device.rawValue)'")
            }
            let patches = try patchify(signal: item.signal, spec: tokenizer.spec)
            let tokens = tokenizer.encodePatches(patches, positions: item.positions)
            tokenSegments.append(tokens)
            if let m = item.validMask {
                anyMask = true
                maskSegments.append(m.asType(.bool))
            } else {
                maskSegments.append(MLXArray.ones([tokens.dim(0), tokens.dim(1)], dtype: .bool))
            }
        }
        let combined = tokenSegments.count == 1 ? tokenSegments[0] : concatenated(tokenSegments, axis: 1)
        let combinedMask = anyMask ? (maskSegments.count == 1 ? maskSegments[0] : concatenated(maskSegments, axis: 1)) : nil
        return encodeSequence(combined, validMask: combinedMask, returnRegisters: returnRegisters)
    }

    public func encodeSequence(
        _ sequence: MLXArray,
        validMask: MLXArray? = nil,
        returnRegisters: Bool = false
    ) -> MLXArray {
        var seq = sequence
        var mask = validMask?.asType(.bool)
        let nReg = configuration.nRegisterTokens
        if let registerTokens, nReg > 0 {
            let batch = seq.dim(0)
            let regs = repeated(registerTokens.asType(seq.dtype).expandedDimensions(axis: 0), count: batch, axis: 0)
            seq = concatenated([seq, regs], axis: 1)
            if let existing = mask {
                let regMask = MLXArray.ones([batch, nReg], dtype: .bool)
                mask = concatenated([existing, regMask], axis: 1)
            }
        }
        let encoded = encoder(seq, validMask: mask)
        guard registerTokens != nil, nReg > 0 else {
            return encoded
        }
        let total = encoded.dim(1)
        return returnRegisters ? encoded[0..., (total - nReg)..., 0...] : encoded[0..., ..<(total - nReg), 0...]
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        sanitize(weights: weights, isPyTorch: false)
    }

    public func sanitize(weights: [String: MLXArray], isPyTorch: Bool) -> [String: MLXArray] {
        let expected = Dictionary(parameters().flattened(), uniquingKeysWith: { first, _ in first })
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, rawValue) in weights {
            guard let exp = expected[rawKey] else { continue }
            var value = rawValue
            if value.ndim == 3,
               rawKey.contains(".input_proj.module.layers."),
               rawKey.hasSuffix(".weight") {
                let needsTranspose = isPyTorch || (value.shape != exp.shape && value.transposed(0, 2, 1).shape == exp.shape)
                if needsTranspose {
                    value = value.transposed(0, 2, 1)
                }
            }
            out[rawKey] = value
        }
        return out
    }

    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try UniversalBrainBaseModel(configurationData: data)
            }
        }
    }

    private func patchify(signal: MLXArray, spec: UniversalBrainTokenizerSpec) throws(BasaltError) -> MLXArray {
        if signal.ndim == 4 {
            return signal
        }
        guard signal.ndim == 3 else {
            throw .invalidRequestStructure(
                details: "universal_brain \(spec.device.rawValue) expects 3D or 4D signal tensor, got ndim=\(signal.ndim)")
        }
        let batch = signal.dim(0)
        switch spec.inputProj {
        case .convStack:
            let channels = signal.dim(1)
            let samples = signal.dim(2)
            let rem = samples % spec.patchSize
            let paddedSignal: MLXArray
            if rem != 0 {
                let padCount = spec.patchSize - rem
                let pad = MLXArray.zeros([batch, channels, padCount], dtype: signal.dtype)
                paddedSignal = concatenated([signal, pad], axis: 2)
            } else {
                paddedSignal = signal
            }
            let nTime = paddedSignal.dim(2) / spec.patchSize
            return paddedSignal.reshaped(batch, channels, nTime, spec.patchSize)
        case .patchLayers(_, let inFeatures, _, _, _):
            let patches = signal.dim(1)
            let total = signal.dim(2)
            guard total > 0, total.isMultiple(of: inFeatures) else {
                throw .invalidRequestStructure(
                    details: "universal_brain fmri signal dim(-1)=\(total) must be divisible by inFeatures=\(inFeatures)")
            }
            return signal.reshaped(batch, patches, total / inFeatures, inFeatures)
        case .mlp(let inFeatures, _, _):
            let channels = signal.dim(1)
            let samples = signal.dim(2)
            if spec.device == .fnirs, channels.isMultiple(of: 2), inFeatures == 2 * spec.patchSize {
                let pairs = channels / 2
                let rem = samples % spec.patchSize
                let paddedSignal: MLXArray
                if rem != 0 {
                    let pad = MLXArray.zeros([batch, channels, spec.patchSize - rem], dtype: signal.dtype)
                    paddedSignal = concatenated([signal, pad], axis: 2)
                } else {
                    paddedSignal = signal
                }
                let nTime = paddedSignal.dim(2) / spec.patchSize
                return paddedSignal
                    .reshaped(batch, pairs, 2, nTime, spec.patchSize)
                    .transposed(0, 1, 3, 2, 4)
                    .reshaped(batch, pairs, nTime, inFeatures)
            }
            guard samples > 0, samples.isMultiple(of: inFeatures) else {
                throw .invalidRequestStructure(
                    details: "universal_brain \(spec.device.rawValue) signal dim(-1)=\(samples) must be divisible by inFeatures=\(inFeatures)")
            }
            return signal.reshaped(batch, channels, samples / inFeatures, inFeatures)
        }
    }
}
