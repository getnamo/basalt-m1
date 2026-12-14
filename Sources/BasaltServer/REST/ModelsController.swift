import Foundation
import Hummingbird
import BasaltCore

// MARK: — Model Management Endpoints
//
// GET  /v1/models          — list locally cached HuggingFace models (OpenAI-compatible)
// GET  /v1/models/current  — currently loaded model + status
// POST /v1/models/load     — hot-swap the loaded model at runtime
//
// ── Claude Code integration ─────────────────────────────────────────────────
//
// Recommended setup (add to ~/.zshrc):
//
//   function basalt-claude() {
//     ANTHROPIC_BASE_URL=http://localhost:8080       \
//     ANTHROPIC_AUTH_TOKEN=local                    \
//     ANTHROPIC_DEFAULT_HAIKU_MODEL=mlx-community/gemma-4-e4b-it-4bit    \
//     ANTHROPIC_DEFAULT_SONNET_MODEL=mlx-community/Qwen3.5-4B-4bit       \
//     ANTHROPIC_DEFAULT_OPUS_MODEL=mlx-community/gemma-4-31b-it-4bit     \
//     claude "$@"
//   }
//
//   basalt-claude                   # sonnet alias → Qwen 4B
//   basalt-claude --model haiku     # haiku alias  → Gemma 4B (fastest)
//   basalt-claude --model opus      # opus alias   → Gemma 31B (strongest)
//
// Key: ANTHROPIC_AUTH_TOKEN avoids touching ANTHROPIC_API_KEY (different header).
//
// ── Model discovery ──────────────────────────────────────────────────────────
//
// Claude Code (v2.1.126+) queries GET /v1/models at startup and adds returned
// models to the /model picker — BUT only if the ID starts with "claude" or "anthropic".
//
// Strategy: /v1/models returns IDs with a "claude-local/" prefix so discovery
// works. The prefix is stripped when the ID arrives in a generate request, so
// switchModel resolves the actual HuggingFace repo ID.
//
//   claude-local/mlx-community--Qwen3.5-4B-4bit  →  mlx-community/Qwen3.5-4B-4bit
//
// Users can also pass HF IDs directly (e.g. via ANTHROPIC_MODEL) — the
// orchestrator handles both forms.

struct ModelsController: Sendable {

    let orchestrator: any ModelOrchestrating
    let defaultModelId: String
    var embeddingModels: [EmbeddingModelInfo] = []

    @Sendable
    func listModels(request: Request, context: BasicRequestContext) async throws -> Response {
        let cached   = await orchestrator.cachedModels().filter { model in !embeddingModels.contains { $0.id == model.id } }
        let loadedId = await orchestrator.currentModelId
        let rope     = await orchestrator.ropeStatus
        let now      = Int(Date().timeIntervalSince1970)

        var entries: [[String: Any]]

        if cached.isEmpty {
            let hfId     = loadedId.isEmpty ? defaultModelId : loadedId
            var entry: [String: Any] = [
                "id":           claudeLocalId(from: hfId),
                "display_name": hfId,
                "object":       "model",
                "created":      now,
                "owned_by":     "basalt",
                "is_loaded":    true,
            ]
            Self.applyRoPEFields(rope, to: &entry)
            entries = [entry]
        } else {
            let sorted = cached.sorted { a, b in
                if a.isLoaded != b.isLoaded { return a.isLoaded }
                return a.id < b.id
            }
            entries = sorted.map { m -> [String: Any] in
                var entry: [String: Any] = [
                    "id":           claudeLocalId(from: m.id),
                    "display_name": m.id,
                    "object":       "model",
                    "created":      now,
                    "owned_by":     "basalt",
                    "is_loaded":    m.isLoaded,
                    "size_bytes":   m.sizeBytes,
                    "size_human":   m.sizeFormatted,
                ]
                if m.isLoaded { Self.applyRoPEFields(rope, to: &entry) }
                return entry
            }
        }

        entries += embeddingModels.map {
            ["id": $0.id, "object": "model", "created": now, "owned_by": "basalt", "is_loaded": true, "task": $0.task.rawValue]
        }
        return makeJSONResponse(["object": "list", "data": entries])
    }

    // MARK: — GET /v1/models/current

    @Sendable
    func currentModel(request: Request, context: BasicRequestContext) async throws -> Response {
        let snapshot = await orchestrator.healthSnapshot(modelId: nil)
        let loadedId = await orchestrator.currentModelId
        let rope     = await orchestrator.ropeStatus
        let cached   = await orchestrator.cachedModels()
        let sizeInfo = cached.first(where: { $0.id == loadedId })
        let hfId     = loadedId.isEmpty ? defaultModelId : loadedId

        var payload: [String: Any] = [
            "id":           claudeLocalId(from: hfId),
            "display_name": hfId,
            "object":       "model",
            "created":      Int(Date().timeIntervalSince1970),
            "owned_by":     "basalt",
            "is_ready":     snapshot.isReady,
            "status":       snapshot.status,
            "size_bytes":   sizeInfo?.sizeBytes ?? 0,
            "size_human":   sizeInfo?.sizeFormatted ?? "unknown",
        ]
        Self.applyRoPEFields(rope, to: &payload)
        return makeJSONResponse(payload)
    }

    @Sendable
    func previewModel(request: Request, context: BasicRequestContext) async throws -> Response {
        if let name = request.uri.queryParameters.get("pipeline_preset") {
            return await previewPreset(String(name), memory: request.uri.queryParameters.get("pipeline_memory").map { String($0) } ?? PipelineMemory.auto.rawValue)
        }
        guard let raw = request.uri.queryParameters.get("model_id"), !raw.isEmpty else {
            return makeErrorResponse(status: .badRequest, message: "model_id is required, e.g. ?model_id=mlx-community/Qwen3-4B-4bit")
        }
        let modelId = hfRepoId(from: raw)
        guard Self.isRepoId(modelId) else {
            return makeErrorResponse(status: .badRequest, message: "model_id must be a Hugging Face repo id (org/name)")
        }
        let tokens = request.uri.queryParameters.get("context").flatMap { Int($0) }.map { min(max($0, 1), 1 << 20) } ?? 4096
        let pleOnDisk = request.uri.queryParameters.get("ple_on_disk").map { $0 == "true" || $0 == "1" } ?? false
        let evaluator = MemoryEvaluator(perLayerTableOnDisk: pleOnDisk)
        let empty = await evaluator.evaluate(modelId: modelId, contextLength: 0)
        let thousand = await evaluator.evaluate(modelId: modelId, contextLength: 1_000)
        let assessment = await evaluator.evaluate(modelId: modelId, contextLength: tokens)
        var body: [String: Any] = [
            "model_id": modelId,
            "cached": FileManager.default.fileExists(atPath: ModelCache.cacheDir(for: modelId).path),
            "context_tokens": tokens,
            "ple_on_disk": pleOnDisk,
            "weights_bytes": empty.requiredRAMBytes,
            "kv_bytes_per_1k_tokens": thousand.requiredRAMBytes - empty.requiredRAMBytes,
            "required_bytes": assessment.requiredRAMBytes,
            "available_bytes": assessment.availableRAMBytes,
            "total_bytes": assessment.totalPhysicalRAMBytes,
            "fits": assessment.fitsInMemory,
            "fit_level": String(describing: assessment.fitLevel),
            "max_context_tokens": assessment.maxContextBudgetTokens,
            "max_prompt_tokens": assessment.maxPromptBudgetTokens,
        ]
        body["warning"] = assessment.warning
        body["recommendation"] = assessment.recommendation
        return makeJSONResponse(body)
    }

    static func claudeLocalId(from hfId: String) -> String {
        ModelCache.claudeLocalId(from: hfId)
    }

    private func claudeLocalId(from hfId: String) -> String {
        Self.claudeLocalId(from: hfId)
    }

    /// Inverse of claudeLocalId — strips prefix and restores "/" separator.
    /// Also passes through plain HF IDs (those containing "/") unchanged.
    static func hfRepoId(from modelId: String) -> String {
        ModelCache.hfRepoId(from: modelId)
    }

    private func hfRepoId(from modelId: String) -> String {
        Self.hfRepoId(from: modelId)
    }

    static let repoIdRequired = "\"model\" must be a Hugging Face repo id (org/name). Local paths are accepted only by `basalt serve --model-path` and MCP."
    static let pathRejected = "\"model\" must be a model id, not a filesystem path."

    static func isRepoId(_ id: String) -> Bool {
        let parts = id.split(separator: "/", omittingEmptySubsequences: false)
        return parts.count == 2 && parts.allSatisfy(isRepoIdComponent)
    }

    private static func isRepoIdComponent(_ part: Substring) -> Bool {
        guard let first = part.first, first.isASCII, first.isLetter || first.isNumber, part.count <= 96,
              !part.contains("..") else { return false }
        return part.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || "-_.".contains($0)) }
    }

    static func publicMessage(for error: any Error) -> String {
        switch error as? BasaltError {
        case .modelNotFound?, .weightsCorrupted?, .modelNotCached?, .modelConfigurationInvalid?, .modelProbeFailed?:
            fputs("🔴 [REST] \(error.localizedDescription)\n", stderr)
            return modelUnavailable
        case .outOfMemory?, .inferenceHardwareFailure?, .invalidRequestStructure?, .contextLengthExceeded?, .rateLimitExceeded?,
             .authenticationFailed?, .modelInferenceError?, .nonFiniteLogits?, .inferenceError?, .modelNotLoaded?,
             .modelSwitching?, .serverBusy?, .memoryPressure?, nil:
            return error.localizedDescription
        }
    }

    static let modelUnavailable = "The model could not be loaded; the server log has the details."
    static let generationFailed = "Generation stopped mid-stream; the server log has the cause."

    enum RESTModel: Equatable {
        case repoId(String)
        case alias
        case path

        var repoId: String? {
            if case .repoId(let id) = self { return id }
            return nil
        }
    }

    static func restModel(from raw: String) -> RESTModel {
        let id = hfRepoId(from: raw.trimmingCharacters(in: .whitespacesAndNewlines))
        if isRepoId(id) { return .repoId(id) }
        let isPath = id.hasPrefix("/") || id.hasPrefix(".") || id.hasPrefix("~") || id.contains("..")
        return isPath ? .path : .alias
    }

    // MARK: — Response helpers

    private func makeJSONResponse(_ body: [String: Any], status: HTTPResponse.Status = .ok) -> Response {
        let data = (try? JSONSerialization.data(withJSONObject: body)) ?? Data()
        var buf  = ByteBuffer()
        buf.writeBytes(data)
        return Response(status: status,
                        headers: [.contentType: "application/json"],
                        body: ResponseBody(byteBuffer: buf))
    }

    private func makeErrorResponse(status: HTTPResponse.Status, message: String) -> Response {
        ProviderErrorResponse.response(status: status, message: message, shape: .openAI)
    }
}

extension ModelsController {
    @Sendable
    func loadModel(request: Request, context: BasicRequestContext) async throws -> Response {
        let buffer = try await request.body.collect(upTo: 1 * 1024 * 1024)
        let data   = Data(buffer.readableBytesView)

        struct LoadRequest: Codable { let model: String }

        guard let dto = try? JSONDecoder().decode(LoadRequest.self, from: data),
              !dto.model.isEmpty else {
            return makeErrorResponse(status: .badRequest,
                                     message: "Request body must be JSON with a non-empty \"model\" field.")
        }

        guard let hfId = Self.restModel(from: dto.model).repoId else {
            fputs("🔴 [Models] Load refused, not a repo id: \(dto.model)\n", stderr)
            return makeErrorResponse(status: .badRequest, message: Self.repoIdRequired)
        }
        fputs("🔄 [Models] Load: \(dto.model) → \(hfId)\n", stderr)

        do {
            try await orchestrator.switchModel(to: hfId)
        } catch {
            return makeErrorResponse(status: HTTPResponse.Status(code: error.httpStatus),
                                     message: Self.publicMessage(for: error))
        }

        let loadedId = await orchestrator.currentModelId
        let rope     = await orchestrator.ropeStatus
        fputs("✅ [Models] Loaded: \(loadedId)\n", stderr)
        var payload: [String: Any] = [
            "id":       Self.claudeLocalId(from: loadedId),
            "display_name": loadedId,
            "object":   "model",
            "created":  Int(Date().timeIntervalSince1970),
            "owned_by": "basalt",
            "status":   "loaded",
        ]
        Self.applyRoPEFields(rope, to: &payload)
        if !rope.loadWarnings.isEmpty {
            payload["warnings"] = rope.loadWarnings
        }
        return makeJSONResponse(payload)
    }

    static func applyRoPEFields(_ status: ModelRoPEStatus, to payload: inout [String: Any]) {
        guard let label = status.ropeLabel else { return }
        payload["rope"] = label
        if let effective = status.effectiveContext {
            payload["effective_context"] = effective
        }
    }
}
