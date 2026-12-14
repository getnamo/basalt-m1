import Foundation

public protocol InferenceEngine: AudioTranscriber {
    func load(modelPath: String) async throws(BasaltError)
    func unload() async
    func releaseCaches() async
    func generate(request: GenerationRequest) async throws(BasaltError) -> GenerationResponse
    func generateStream(request: GenerationRequest) async throws(BasaltError) -> AsyncStream<StreamChunk>
    var isLoaded: Bool { get async }
    var kvMemoryBudget: ByteCount? { get async }
    var supportsKVZones: Bool { get async }
    var sharedKVRowLayout: KEqVRowLayout? { get async }
    var supportsKVEviction: Bool { get async }
    var supportsKVQuantization: Bool { get async }
    var evictsKVInFullPrecision: Bool { get async }
    var hybridAnchorUsage: (count: Int, bytes: Int64)? { get async }
    var expertTelemetry: ExpertTelemetry? { get async }
    var activeWeightBytes: UInt64 { get async }
    var drafterWeightBytes: UInt64 { get async }
    var activeDeltas: [OverlayInfo] { get async }
    func promptTokenCount(for request: GenerationRequest) async -> Int?
    func persistPromptCache(within deadline: Duration) async
    func persistExpertProfile() async
    func shutdownDistributedRing() async
    func apply(_ directive: MemoryDirective) async -> MemoryLimits?
    func pace(with pacer: PrefillPacer) async
    var adapterNames: [String] { get async }
    var activeAdapter: String? { get async }
    var dkeOverlayNames: [String] { get async }
    var ropeStatus: ModelRoPEStatus { get async }
    func loadAdapters(_ directories: [String: URL]) async throws(BasaltError)
    func loadDKEOverlays(calibrationURL: URL, overlays: [(name: String, url: URL)]) async throws(BasaltError)
    func useAdapter(_ name: String?) async throws(BasaltError)
    var transcribesAudio: Bool { get async }
    var takesImages: Bool { get async }
    func sharedImagePromptEmbedding(_ prompt: String, dimension: Int) async throws -> [Float]?
}

extension InferenceEngine {
    public func unload() async {}
    public func releaseCaches() async {}
    public var kvMemoryBudget: ByteCount? { get async { nil } }
    public var supportsKVZones: Bool { get async { true } }
    public var sharedKVRowLayout: KEqVRowLayout? { get async { nil } }
    public var supportsKVEviction: Bool { get async { true } }
    public var supportsKVQuantization: Bool { get async { true } }
    public var evictsKVInFullPrecision: Bool { get async { false } }
    public var hybridAnchorUsage: (count: Int, bytes: Int64)? { get async { nil } }
    public var expertTelemetry: ExpertTelemetry? { get async { nil } }
    public var activeWeightBytes: UInt64 { get async { 0 } }
    public var drafterWeightBytes: UInt64 { get async { 0 } }
    public var activeDeltas: [OverlayInfo] { get async { [] } }
    public func promptTokenCount(for request: GenerationRequest) async -> Int? { nil }
    public func persistPromptCache(within deadline: Duration) async {}
    public func persistExpertProfile() async {}
    public func shutdownDistributedRing() async {}
    public func apply(_ directive: MemoryDirective) async -> MemoryLimits? { nil }
    public func pace(with pacer: PrefillPacer) async {}
    public var adapterNames: [String] { get async { [] } }
    public var activeAdapter: String? { get async { nil } }
    public var dkeOverlayNames: [String] { get async { [] } }
    public var ropeStatus: ModelRoPEStatus { get async { .empty } }
    public func loadDKEOverlays(calibrationURL: URL, overlays: [(name: String, url: URL)]) async throws(BasaltError) {
        guard overlays.isEmpty else {
            throw .invalidRequestStructure(details: "this engine serves no DKE overlays")
        }
    }
    public func useAdapter(_ name: String?) async throws(BasaltError) {}
    public var transcribesAudio: Bool { get async { false } }
    public var takesImages: Bool { get async { true } }
    public func sharedImagePromptEmbedding(_ prompt: String, dimension: Int) async throws -> [Float]? { nil }

    public func transcribe(_ request: TranscriptionRequest) async throws(BasaltError) -> Transcription {
        throw .noAudioEncoder("")
    }

    public func loadAdapters(_ directories: [String: URL]) async throws(BasaltError) {
        guard directories.isEmpty else { throw .invalidRequestStructure(details: "this engine serves no LoRA adapters") }
    }
}
