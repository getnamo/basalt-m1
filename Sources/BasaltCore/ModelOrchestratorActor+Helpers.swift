import Foundation

enum OrchestratorPolicy {
    static func logStatus(_ error: BasaltError) -> String {
        if case .inferenceError(let message) = error {
            if message.hasPrefix("Timeout after") { return "timeout" }
            if message == "Cancelled" { return "cancelled" }
        }
        return Task.isCancelled ? "cancelled" : "error"
    }

    static func budgetedText(_ request: GenerationRequest) -> String {
        guard let messages = request.messages, !messages.isEmpty else { return request.prompt }
        return ChatMessageInput.plainText(messages)
    }

    static func estimatedTokens(_ prompt: String) -> Int {
        prompt.utf8.count / 4
    }

    static func watchdogSeconds(maxTokens: Int, promptTokens: Int, floor: UInt64 = 300) -> UInt64 {
        let decodeSeconds = UInt64(max(0, maxTokens)) / 4
        let prefillSeconds = UInt64(max(0, promptTokens)) / 50
        return max(floor, decodeSeconds + prefillSeconds)
    }

    static func resolvedDirectorySize(at url: URL) -> Int64 {
        ModelCache.directorySize(at: url)
    }
}

extension ModelOrchestratorActor {
    static func newRequestId() -> String {
        "req_" + UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased().prefix(24)
    }

    static func logStatus(_ error: BasaltError) -> String {
        OrchestratorPolicy.logStatus(error)
    }

    static func basaltError(_ error: any Error, _ context: String) -> BasaltError {
        error as? BasaltError ?? .inferenceError("\(context): \(error)")
    }

    static func budgetedText(_ request: GenerationRequest) -> String {
        OrchestratorPolicy.budgetedText(request)
    }

    static func estimatedTokens(_ prompt: String) -> Int {
        OrchestratorPolicy.estimatedTokens(prompt)
    }

    static func watchdogSeconds(maxTokens: Int, promptTokens: Int, floor: UInt64 = 300) -> UInt64 {
        OrchestratorPolicy.watchdogSeconds(maxTokens: maxTokens, promptTokens: promptTokens, floor: floor)
    }

    static func timeout(for request: GenerationRequest) -> UInt64 {
        watchdogSeconds(maxTokens: request.maxTokens ?? 0, promptTokens: estimatedTokens(budgetedText(request)))
    }

    static func endingWithErrorMetadata(
        _ source: AsyncThrowingStream<StreamChunk, Error>, telemetry: TelemetryTracker? = nil
    ) -> AsyncStream<StreamChunk> {
        AsyncStream { continuation in
            let task = Task {
                do {
                    for try await chunk in source {
                        if case .metadata(let metadata) = chunk { await telemetry?.recordRemote(metadata) }
                        continuation.yield(chunk)
                    }
                } catch {
                    BasaltLogger(module: "ModelOrchestrator").warn("Cloud stream failed mid-way: \(error)")
                    continuation.yield(.metadata(GenerationResponse(
                        generatedText: "", promptTokens: 0, completionTokens: 0, tokensPerSecond: 0,
                        generationTime: 0, timeToFirstToken: 0,
                        memory: .init(peakBytes: 0, activeBytes: 0, cacheBytes: 0), finishReason: .error)))
                }
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    static func resolvedDirectorySize(at url: URL) -> Int64 {
        OrchestratorPolicy.resolvedDirectorySize(at: url)
    }
}

public struct CachedModelInfo: Sendable {
    public let id: String
    public let sizeBytes: Int64
    public let isLoaded: Bool

    public var sizeFormatted: String {
        switch sizeBytes {
        case 0..<1_048_576:    return String(format: "%.1f KB", Double(sizeBytes) / 1_024)
        case 0..<1_073_741_824: return String(format: "%.1f MB", Double(sizeBytes) / 1_048_576)
        default:               return String(format: "%.2f GB", Double(sizeBytes) / 1_073_741_824)
        }
    }
}

enum OrchestratorEvent {
    case loaded(path: String, modelId: String?, geometry: KVCacheGeometry, takes: (zones: Bool, eviction: Bool, quantization: Bool, fullPrecisionEviction: Bool))
    case named(String)
    case unloaded
    case switchStarted(String, Task<Void, Error>)
    case switchEnded(String)
    case reserved(ticket: Int, bytes: ByteCount, budget: ByteCount, epoch: Int)
    case released(Int)
    case limitsApplied(MemoryLimits)
    case refusedForMemory
    case trainingStarted
    case trainingEnded
}

struct OrchestratorState: Sendable {
    var kv: KVPlanner
    var reservations = KVReservations()
    var modelPath = ""
    var modelId = ""
    var modelEpoch = 0
    var pendingSwitch: (modelId: String, task: Task<Void, Error>)?
    var memoryLimits: MemoryLimits?
    var memoryRefusals = 0
    var training = false

    func checkInvariants(after previous: OrchestratorState) -> [String] {
        modelEpoch < previous.modelEpoch ? ["the model epoch went back from \(previous.modelEpoch) to \(modelEpoch)"] : []
    }

    static func reduce(_ state: OrchestratorState, _ event: OrchestratorEvent) -> OrchestratorState {
        var next = state
        switch event {
        case .loaded(let path, let modelId, let geometry, let takes):
            next.modelPath = path
            next.modelId = modelId ?? state.modelId
            next.modelEpoch += 1
            next.kv.geometry = geometry
            (next.kv.takesZones, next.kv.takesEviction, next.kv.takesQuantization, next.kv.takesFullPrecisionEviction) = takes
        case .named(let id):
            next.modelId = id
        case .unloaded:
            next.modelPath = ""
            next.modelId = ""
            next.modelEpoch += 1
        case .switchStarted(let id, let task):
            next.pendingSwitch = (id, task)
        case .switchEnded(let id):
            if state.pendingSwitch?.modelId == id { next.pendingSwitch = nil }
        case .reserved(let ticket, let bytes, let budget, let epoch):
            guard epoch == state.modelEpoch else { return state }
            _ = next.reservations.reserve(bytes, for: ticket, within: budget)
        case .released(let ticket):
            next.reservations.release(ticket)
        case .limitsApplied(let limits):
            next.memoryLimits = limits
        case .refusedForMemory:
            next.memoryRefusals += 1
        case .trainingStarted:
            next.training = true
        case .trainingEnded:
            next.training = false
        }
        return next
    }
}
