import Foundation

public struct MirageArchitectureConfig: Sendable, Equatable, Codable {
    public var text: Int = 8192
    public var dim: Int = 512
    public var kvHeads: Int = 2
    public var qkDim: Int = 48
    public var vDim: Int = 64
    public var decLayers: Int = 8
    public var taps: Int = 3
    public var lanes: Int = 4
    public var sites: [Int] = [3, 7]
    public var orders: [Int] = [2, 3]
    public var slots: Int = 18432
    public var hashes: Int = 2
    public var rope: Float = 100_000.0
    public var canvas: Int = 512
    public var stem: [Int] = [32, 64, 128, 256, 512]
    public var bodyLayers: Int = 16
    public var hconvKernel: Int = 65
    public var mixKernel: Int = 3
    public var attnLayers: Int = 12
    public var attnHeads: Int = 4
    public var attnKvHeads: Int = 1
    public var attnQkDim: Int = 32
    public var attnVDim: Int = 64
    public var encRope: Float = 10_000.0
    public var registers: Int = 4
    public var pooledSlots: Bool = true
    public var grn: Bool = true
    public var neck: Bool = true
    public var levelMemory: Bool = true
    public var convNorm: Bool = true
    public var maxTokens: Int = 1536
    public var buckets: [Int] = [512, 1024, 1536]
    public var detections: Int = 64
    public var regions: Int = 32
    public var reads: Int = 8
    public var stride: Int = 8
    public var denseDim: Int = 128
    public var readerDim: Int = 384
    public var readerBlocks: Int = 4
    public var readWidth: Int = 320
    public var pad: Int = 0
    public var eos: Int = 1
    public var bos: Int = 2
    public var dtype: String = "float32"
    public var vocabSizeOverride: Int? = nil
    public var readerVocabSize: Int = 307
    public var maskPrototypes: Int = 32
    public var denseOutChannels: Int = 10
    public var rmsNormEps: Float = 1e-6

    enum CodingKeys: String, CodingKey {
        case text, dim, taps, lanes, sites, orders, slots, hashes, rope, canvas, stem
        case grn, neck, buckets, detections, regions, reads, stride, pad, eos, bos, dtype
        case kvHeads = "kv_heads"
        case qkDim = "qk_dim"
        case vDim = "v_dim"
        case decLayers = "dec_layers"
        case bodyLayers = "body_layers"
        case hconvKernel = "hconv_kernel"
        case mixKernel = "mix_kernel"
        case attnLayers = "attn_layers"
        case attnHeads = "attn_heads"
        case attnKvHeads = "attn_kv_heads"
        case attnQkDim = "attn_qk_dim"
        case attnVDim = "attn_v_dim"
        case encRope = "enc_rope"
        case pooledSlots = "pooled_slots"
        case levelMemory = "level_memory"
        case convNorm = "conv_norm"
        case registers
        case maxTokens = "max_tokens"
        case denseDim = "dense_dim"
        case readerDim = "reader_dim"
        case readerBlocks = "reader_blocks"
        case readWidth = "read_width"
        case vocabSizeOverride = "vocab_size"
        case readerVocabSize = "reader_vocab_size"
        case maskPrototypes = "mask_prototypes"
        case denseOutChannels = "dense_out_channels"
        case rmsNormEps = "rms_norm_eps"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        text = try c.decodeIfPresent(Int.self, forKey: .text) ?? 8192
        dim = try c.decodeIfPresent(Int.self, forKey: .dim) ?? 512
        kvHeads = try c.decodeIfPresent(Int.self, forKey: .kvHeads) ?? 2
        qkDim = try c.decodeIfPresent(Int.self, forKey: .qkDim) ?? 48
        vDim = try c.decodeIfPresent(Int.self, forKey: .vDim) ?? 64
        decLayers = try c.decodeIfPresent(Int.self, forKey: .decLayers) ?? 8
        taps = try c.decodeIfPresent(Int.self, forKey: .taps) ?? 3
        lanes = try c.decodeIfPresent(Int.self, forKey: .lanes) ?? 4
        sites = try c.decodeIfPresent([Int].self, forKey: .sites) ?? [3, 7]
        orders = try c.decodeIfPresent([Int].self, forKey: .orders) ?? [2, 3]
        slots = try c.decodeIfPresent(Int.self, forKey: .slots) ?? 18432
        hashes = try c.decodeIfPresent(Int.self, forKey: .hashes) ?? 2
        rope = try c.decodeIfPresent(Float.self, forKey: .rope) ?? 100_000.0
        canvas = try c.decodeIfPresent(Int.self, forKey: .canvas) ?? 512
        stem = try c.decodeIfPresent([Int].self, forKey: .stem) ?? [32, 64, 128, 256, 512]
        bodyLayers = try c.decodeIfPresent(Int.self, forKey: .bodyLayers) ?? 16
        hconvKernel = try c.decodeIfPresent(Int.self, forKey: .hconvKernel) ?? 65
        mixKernel = try c.decodeIfPresent(Int.self, forKey: .mixKernel) ?? 3
        attnLayers = try c.decodeIfPresent(Int.self, forKey: .attnLayers) ?? 12
        attnHeads = try c.decodeIfPresent(Int.self, forKey: .attnHeads) ?? 4
        attnKvHeads = try c.decodeIfPresent(Int.self, forKey: .attnKvHeads) ?? 1
        attnQkDim = try c.decodeIfPresent(Int.self, forKey: .attnQkDim) ?? 32
        attnVDim = try c.decodeIfPresent(Int.self, forKey: .attnVDim) ?? 64
        encRope = try c.decodeIfPresent(Float.self, forKey: .encRope) ?? 10_000.0
        registers = try c.decodeIfPresent(Int.self, forKey: .registers) ?? 4
        pooledSlots = try c.decodeIfPresent(Bool.self, forKey: .pooledSlots) ?? true
        grn = try c.decodeIfPresent(Bool.self, forKey: .grn) ?? true
        neck = try c.decodeIfPresent(Bool.self, forKey: .neck) ?? true
        levelMemory = try c.decodeIfPresent(Bool.self, forKey: .levelMemory) ?? true
        convNorm = try c.decodeIfPresent(Bool.self, forKey: .convNorm) ?? true
        maxTokens = try c.decodeIfPresent(Int.self, forKey: .maxTokens) ?? 1536
        buckets = try c.decodeIfPresent([Int].self, forKey: .buckets) ?? [512, 1024, 1536]
        detections = try c.decodeIfPresent(Int.self, forKey: .detections) ?? 64
        regions = try c.decodeIfPresent(Int.self, forKey: .regions) ?? 32
        reads = try c.decodeIfPresent(Int.self, forKey: .reads) ?? 8
        stride = try c.decodeIfPresent(Int.self, forKey: .stride) ?? 8
        denseDim = try c.decodeIfPresent(Int.self, forKey: .denseDim) ?? 128
        readerDim = try c.decodeIfPresent(Int.self, forKey: .readerDim) ?? 384
        readerBlocks = try c.decodeIfPresent(Int.self, forKey: .readerBlocks) ?? 4
        readWidth = try c.decodeIfPresent(Int.self, forKey: .readWidth) ?? 320
        pad = try c.decodeIfPresent(Int.self, forKey: .pad) ?? 0
        eos = try c.decodeIfPresent(Int.self, forKey: .eos) ?? 1
        bos = try c.decodeIfPresent(Int.self, forKey: .bos) ?? 2
        dtype = try c.decodeIfPresent(String.self, forKey: .dtype) ?? "float32"
        vocabSizeOverride = try c.decodeIfPresent(Int.self, forKey: .vocabSizeOverride)
        readerVocabSize = try c.decodeIfPresent(Int.self, forKey: .readerVocabSize) ?? 307
        maskPrototypes = try c.decodeIfPresent(Int.self, forKey: .maskPrototypes) ?? 32
        denseOutChannels = try c.decodeIfPresent(Int.self, forKey: .denseOutChannels) ?? 10
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
    }

    public var numHeads: Int { max(1, dim / max(1, vDim)) }
    public var vocabSize: Int { vocabSizeOverride ?? (text + detections + regions + 11) }
    public var engramTableCount: Int { orders.count * hashes }
    public var engramSubDim: Int { dim / max(1, engramTableCount) }
    public var hadamardPaddedDim: Int {
        var n = 1
        while n < max(1, dim) { n <<= 1 }
        return n
    }
    public var hadamardBlockDims: (Int, Int) {
        let n = hadamardPaddedDim
        var bits = 0
        var v = n - 1
        while v > 0 { bits += 1; v >>= 1 }
        let ba = 1 << (bits / 2)
        return (ba, n / ba)
    }
}

public struct MirageConfiguration: Sendable, Equatable, Codable {
    public static let modelType = "mirage"
    public static let supportedModelTypes = [modelType]

    public var modelType: String = MirageConfiguration.modelType
    public var architecture: MirageArchitectureConfig = MirageArchitectureConfig()
    public var trainingStep: Int? = nil
    public var sourceCheckpointSha256: String? = nil
    public var cactBits: Int? = nil
    public var cactBitsMap: [String: Int]? = nil

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case architecture
        case trainingStep = "training_step"
        case sourceCheckpointSha256 = "source_checkpoint_sha256"
        case cactBits = "cact_bits"
        case cactBitsMap = "cact_bits_map"
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? Self.modelType
        if let nested = try c.decodeIfPresent(MirageArchitectureConfig.self, forKey: .architecture) {
            architecture = nested
        } else {
            architecture = try MirageArchitectureConfig(from: decoder)
        }
        trainingStep = try c.decodeIfPresent(Int.self, forKey: .trainingStep)
        sourceCheckpointSha256 = try c.decodeIfPresent(String.self, forKey: .sourceCheckpointSha256)
        cactBits = try c.decodeIfPresent(Int.self, forKey: .cactBits)
        cactBitsMap = try c.decodeIfPresent([String: Int].self, forKey: .cactBitsMap)
    }

    public func validated() throws(BasaltError) -> MirageConfiguration {
        let a = architecture
        guard modelType.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == Self.modelType else {
            throw .modelConfigurationInvalid(path: modelType, reason: "expected model_type 'mirage', got '\(modelType)'")
        }
        try validateDecoderDims(a)
        try validateVisionAndReaderDims(a)
        return self
    }

    private func validateDecoderDims(_ a: MirageArchitectureConfig) throws(BasaltError) {
        guard a.text > 0, a.dim > 0, a.kvHeads > 0, a.qkDim > 0, a.vDim > 0, a.decLayers > 0, a.lanes > 0, a.taps >= 1 else {
            throw .modelConfigurationInvalid(path: modelType, reason: "mirage requires positive decoder dimensions, layers, lanes, and taps")
        }
        guard a.dim.isMultiple(of: a.vDim), a.numHeads.isMultiple(of: a.kvHeads) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "mirage dim (\(a.dim)) must divide by v_dim (\(a.vDim)) and heads by kv_heads (\(a.kvHeads))")
        }
        guard !a.orders.isEmpty, a.orders.allSatisfy({ $0 > 0 }), a.hashes > 0, a.slots > 0, a.dim.isMultiple(of: a.engramTableCount) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "mirage engram orders/hashes/slots must divide dim (\(a.dim))")
        }
        guard a.sites.allSatisfy({ (0 ..< a.decLayers).contains($0) }), Set(a.sites).count == a.sites.count else {
            throw .modelConfigurationInvalid(path: modelType, reason: "mirage engram sites must be unique layer indices in 0..<\(a.decLayers)")
        }
        guard a.rope.isFinite && a.rope > 0 && a.encRope.isFinite && a.encRope > 0 && a.rmsNormEps.isFinite && a.rmsNormEps > 0 else {
            throw .modelConfigurationInvalid(path: modelType, reason: "mirage requires finite positive rope, enc_rope, and rms_norm_eps")
        }
    }

    private func validateVisionAndReaderDims(_ a: MirageArchitectureConfig) throws(BasaltError) {
        guard a.stem.count == 5, a.stem.allSatisfy({ $0 > 0 }), a.stem[4] == a.dim, a.canvas >= 32, a.canvas.isMultiple(of: 32) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "mirage stem must have 5 positive stages ending at dim (\(a.dim)) and canvas divisible by 32")
        }
        guard a.hconvKernel >= 1, !a.hconvKernel.isMultiple(of: 2), a.mixKernel >= 1, !a.mixKernel.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(path: modelType, reason: "mirage hconv_kernel and mix_kernel must be positive odd integers")
        }
        guard a.attnHeads > 0, a.attnKvHeads > 0, a.attnHeads.isMultiple(of: a.attnKvHeads), a.attnQkDim > 0, a.attnVDim > 0 else {
            throw .modelConfigurationInvalid(path: modelType, reason: "mirage encoder attention requires valid GQA dimensions")
        }
        guard a.denseDim > 0, a.readerDim > 0, a.readerBlocks > 0, a.readWidth > 0, a.readerVocabSize > 1, a.maskPrototypes > 0 else {
            throw .modelConfigurationInvalid(path: modelType, reason: "mirage dense/reader/mask dimensions must be positive")
        }
    }
}
