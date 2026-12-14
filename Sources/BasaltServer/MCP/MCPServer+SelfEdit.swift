import BasaltCore
import Foundation

public actor SelfEditSessionStore {
    private struct TrackedTask {
        let epoch: UInt64
        let task: Task<Void, Never>
    }

    private var core = SelfEditSessionStoreCore()
    private var tasks: [String: TrackedTask] = [:]

    public init() {}

    @discardableResult
    public func register(_ record: SelfEditSessionRecord) -> UInt64 {
        core.register(record)
    }

    public func attachTask(_ task: Task<Void, Never>, sessionId: String, epoch: UInt64) {
        guard core.isCurrent(sessionId: sessionId, epoch: epoch) else {
            task.cancel()
            return
        }
        tasks[sessionId] = TrackedTask(epoch: epoch, task: task)
    }

    public func updateProgress(sessionId: String, epoch: UInt64, update: SelfEditProgressUpdate) {
        _ = core.updateProgress(sessionId: sessionId, epoch: epoch, update: update)
    }

    public func finish(sessionId: String, epoch: UInt64, outcome: SelfEditRunOutcome) {
        let updated = core.finish(
            sessionId: sessionId,
            epoch: epoch,
            phase: outcome.phase,
            turnCount: outcome.turnCount,
            budget: outcome.budget,
            savedAdapterPath: outcome.savedAdapterPath
        )
        if updated, tasks[sessionId]?.epoch == epoch {
            tasks.removeValue(forKey: sessionId)
        }
    }

    public func fail(sessionId: String, epoch: UInt64, reason: String) {
        let updated = core.finish(
            sessionId: sessionId,
            epoch: epoch,
            phase: .exhausted(reason: reason),
            turnCount: core.record(for: sessionId)?.turnCount ?? 0,
            budget: nil,
            savedAdapterPath: nil
        )
        if updated, tasks[sessionId]?.epoch == epoch {
            tasks.removeValue(forKey: sessionId)
        }
    }

    public func clearTask(sessionId: String, epoch: UInt64) {
        if tasks[sessionId]?.epoch == epoch {
            tasks.removeValue(forKey: sessionId)
        }
    }

    @discardableResult
    public func cancel(sessionId: String) -> Bool {
        let marked = core.markCancelled(sessionId: sessionId)
        tasks[sessionId]?.task.cancel()
        return marked
    }

    public func cancelAndWait(sessionId: String) async {
        let task = tasks[sessionId]?.task
        task?.cancel()
        _ = core.markCancelled(sessionId: sessionId)
        await task?.value
    }

    public func waitForCompletion(sessionId: String) async {
        let task = tasks[sessionId]?.task
        await task?.value
    }

    public func cancelAll() async {
        let snapshot = Array(tasks)
        for (sessionId, tracked) in snapshot {
            tracked.task.cancel()
            _ = core.markCancelled(sessionId: sessionId)
        }
        for (_, tracked) in snapshot {
            await tracked.task.value
        }
    }

    public func updatePhase(
        sessionId: String,
        phase: EditSessionPhase,
        turnCount: Int,
        savedAdapterPath: String?
    ) {
        guard let existing = core.record(for: sessionId) else { return }
        let nextEpoch = core.register(existing)
        _ = core.finish(
            sessionId: sessionId,
            epoch: nextEpoch,
            phase: phase,
            turnCount: turnCount,
            budget: existing.budget,
            savedAdapterPath: savedAdapterPath
        )
    }

    public func record(for sessionId: String) -> SelfEditSessionRecord? {
        core.record(for: sessionId)
    }

    public func allRecords() -> [SelfEditSessionRecord] {
        core.allRecords()
    }
}

struct SelfEditStatusOutput: Codable, Sendable {
    struct PersistedTranscript: Codable, Sendable {
        let sessionId: String
        let path: String
        let entries: Int
    }

    let sessions: [SelfEditSessionRecord]
    let transcripts: [PersistedTranscript]
}

extension MCPToolCatalog {
    static let selfEditStartDescriptor = MCPToolDescriptor(
        name: "selfedit_start",
        description: "Experiment: launch a copy-on-write self-rewriting session (#676, #770, #1072). Requires serve --research-tools and explicit experimentalSelfRewrite=true (plus allowCloudEditor=true for cloud:gemini/*).",
        inputSchema: ResearchTool.object(
            [
                "experimentalSelfRewrite": ["type": "boolean", "description": "Must be true to opt into experimental self-rewriting"],
                "practicePath": ["type": "string", "description": "Path to JSONL practice dataset"],
                "decontaminatePath": ["type": "string", "description": "Optional benchmark JSONL/text path for n-gram decontamination"],
                "practiceCount": ["type": "integer", "minimum": 1, "description": "Optional practice split size (rest stays private reserved)"],
                "editor": ["type": "string", "description": "Editor mode: 'local' (default) or 'cloud:gemini/<model>'"],
                "allowCloudEditor": ["type": "boolean", "description": "Explicit opt-in required for cloud:gemini/* editors"],
                "task": ["type": "string", "description": "'improve' (default) or 'repair:<tensor>:<rows>:<scale>'"],
                "scope": ["type": "string", "description": "'text_backbone_only' (default) or 'include_multimodal'"],
                "maxForwardPasses": ["type": "integer", "minimum": 1, "description": "Forward-pass budget (default 20)"],
                "maxToolCalls": ["type": "integer", "minimum": 1, "description": "Tool-call budget (default 200)"],
                "maxCloudUSD": ["type": "number", "minimum": 0, "description": "Maximum cloud spend in USD (default 2.0)"],
                "baseAdapters": ["type": "array", "items": ["type": "string"], "description": "Optional list of approved EditAdapter directories to chain onto baseline"],
                "gateCheck": ["type": "boolean", "description": "Run ModelProbe/KL gate_check during pairedReserved and before submit"],
                "maxKL": ["type": "number", "minimum": 0, "description": "Maximum KL divergence allowed by gateCheck (default 0.5)"],
                "maxPerplexityRise": ["type": "number", "minimum": 0, "description": "Maximum perplexity rise allowed by gateCheck (default 0.1)"],
                "grader": ["type": "string", "description": "Answer grader: 'math' (default) or 'translation'"],
                "maxAlpha": ["type": "number", "description": "Optional research alpha cap (<= 10.0)"],
                "maxEvalTokens": ["type": "integer", "minimum": 16, "description": "Max generation tokens per paired-test answer (default 512)"],
                "maxEditorTokens": ["type": "integer", "minimum": 16, "description": "Max generation tokens per editor turn (default 1024 local, 4096 cloud)"],
                "editorThinking": ["type": "boolean", "description": "Allow local editor reasoning/thinking tokens before JSON output"],
                "startingDiagnosisCount": ["type": "integer", "minimum": 0, "description": "Number of starting census diagnosis problems before Turn 0"],
                "seeds": ["type": "array", "items": ["type": "integer"], "description": "Deterministic evaluation seeds (default [42])"],
            ],
            required: ["experimentalSelfRewrite", "practicePath"]
        )
    )

    static let selfEditStatusDescriptor = MCPToolDescriptor(
        name: "selfedit_status",
        description: "Experiment: report status of copy-on-write self-rewriting sessions (live turn count, budget left, terminal phase, saved adapter path) and persisted ~/.basalt/selfedit/*.jsonl transcripts (#676, #770, #1072).",
        inputSchema: ResearchTool.object([
            "sessionId": ["type": "string", "description": "Optional session id filter"],
            "cancel": ["type": "boolean", "description": "When true with sessionId, cancels the running session cleanly"],
        ])
    )
}

extension MCPServer {
    private struct SelfEditStartTuning {
        let grader: SelfRewriteGraderKind
        let maxAlpha: Float?
        let maxEvalTokens: Int
        let maxEditorTokens: Int
        let editorThinking: Bool
        let startingDiagnosisCount: Int
        let seeds: [UInt64]
    }

    private struct SelfEditStartParams {
        let editor: String
        let allowCloudEditor: Bool
        let taskMode: SelfRewriteTaskMode
        let scope: EditTargetScope
        let budget: SelfRewriteBudget
        let split: PairedDatasetSplit
        let removedDuplicates: Int
        let baseAdapterPaths: [String]
        let gateRequest: GateRequest?
        let tuning: SelfEditStartTuning
    }

    func selfEdit(_ tool: MCPTool, _ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        switch tool {
        case .selfEditStart: try await selfEditStart(args)
        default: try await selfEditStatus(args)
        }
    }

    private static let maxSelfEditDatasetBytes = 32 * 1024 * 1024

    func selfEditStart(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let params = try parseSelfEditStart(args)
        guard await orchestrator.isLoaded else {
            throw MCPFailure(BasaltError.modelNotLoaded)
        }
        let sessionId = "selfedit-\(UUID().uuidString.prefix(8))"
        let loaded = await orchestrator.currentModelId
        let transcriptURL = selfEditDirectory.appending(path: "\(sessionId).jsonl")
        let adapterURL = selfEditDirectory.appending(path: "\(sessionId)-adapter")
        let lineageURL = selfEditDirectory.appending(path: "lineage.jsonl")
        let metadata = SelfEditSessionMetadata(
            sessionId: sessionId,
            modelPath: loaded.isEmpty ? (modelId ?? "unloaded") : loaded,
            editor: params.editor,
            taskMode: params.taskMode,
            transcriptPath: transcriptURL.path,
            startedAtISO8601: ISO8601DateFormatter().string(from: Date())
        )
        var record = SelfEditSessionRecord(
            metadata: metadata,
            phase: .running,
            practiceCount: params.split.practice.count,
            reservedCount: params.split.reservedCount,
            removedDuplicates: params.removedDuplicates,
            turnCount: 0
        )
        record.budget = params.budget
        record.baseAdapterPaths = params.baseAdapterPaths
        let epoch = await selfEditSessions.register(record)
        var runRequest = SelfEditRunRequest(
            sessionId: sessionId,
            split: params.split,
            taskMode: params.taskMode,
            scope: params.scope,
            budget: params.budget,
            transcriptURL: transcriptURL
        )
        runRequest.outputDirectory = adapterURL
        runRequest.lineageURL = lineageURL
        runRequest.baseAdapterPaths = params.baseAdapterPaths
        runRequest.gateRequest = params.gateRequest
        runRequest.maxAlpha = params.tuning.maxAlpha
        runRequest.grader = params.tuning.grader
        runRequest.maxEvalTokens = params.tuning.maxEvalTokens
        runRequest.maxEditorTokens = params.tuning.maxEditorTokens
        runRequest.editorThinking = params.tuning.editorThinking
        runRequest.startingDiagnosisCount = params.tuning.startingDiagnosisCount
        runRequest.seeds = params.tuning.seeds
        runRequest.editorName = params.editor
        runRequest.allowCloudEditor = params.allowCloudEditor
        let task = launchSelfEditTask(request: runRequest, epoch: epoch)
        await selfEditSessions.attachTask(task, sessionId: sessionId, epoch: epoch)
        return .json(record)
    }

    private func launchSelfEditTask(request: SelfEditRunRequest, epoch: UInt64) -> Task<Void, Never> {
        let orchestrator = self.orchestrator
        let sessions = self.selfEditSessions
        let gpuLock = self.selfEditGPULock
        let fixedEditor = self.selfEditEditor
        let editorFactory = self.selfEditEditorFactory
        return Task(priority: .background) {
            defer {
                await withTaskCancellationShield {
                    await sessions.clearTask(sessionId: request.sessionId, epoch: epoch)
                }
            }
            do {
                let resolvedEditor = try fixedEditor ?? editorFactory?(request, request.editorName)
                let runBody: @Sendable () async throws -> SelfEditRunOutcome = {
                    try await orchestrator.research { model throws(BasaltError) in
                        try await ResearchCall.lab(model).runSelfEdit(request, editor: resolvedEditor) { progress in
                            await sessions.updateProgress(sessionId: request.sessionId, epoch: epoch, update: progress)
                        }
                    }
                }
                let outcome: SelfEditRunOutcome
                if let gpuLock {
                    outcome = try await gpuLock(runBody)
                } else {
                    outcome = try await runBody()
                }
                await sessions.finish(sessionId: request.sessionId, epoch: epoch, outcome: outcome)
            } catch is CancellationError {
                await withTaskCancellationShield {
                    await sessions.fail(sessionId: request.sessionId, epoch: epoch, reason: "cancelled")
                }
            } catch let basaltError as BasaltError {
                let reason: String
                if case .inferenceError(let detail) = basaltError, detail.lowercased().contains("cancelled") {
                    reason = "cancelled"
                } else {
                    reason = basaltError.localizedDescription
                }
                await withTaskCancellationShield {
                    await sessions.fail(sessionId: request.sessionId, epoch: epoch, reason: reason)
                }
            } catch {
                await withTaskCancellationShield {
                    await sessions.fail(sessionId: request.sessionId, epoch: epoch, reason: "\(error)")
                }
            }
        }
    }
}

extension MCPServer {
    private func parseSelfEditStart(_ args: [String: Any]?) throws(MCPFailure) -> SelfEditStartParams {
        guard (try MCPArguments.optionalBoolean("experimentalSelfRewrite", in: args)) == true else {
            throw .invalidParams("selfedit_start requires experimentalSelfRewrite=true")
        }
        let practicePath = try MCPArguments.required("practicePath", MCPArguments.string("practicePath", in: args))
        let editor = (try MCPArguments.string("editor", in: args)) ?? "local"
        let allowCloud = (try MCPArguments.optionalBoolean("allowCloudEditor", in: args)) ?? false
        let taskRaw = (try MCPArguments.string("task", in: args)) ?? "improve"
        let scopeRaw = (try MCPArguments.string("scope", in: args)) ?? EditTargetScope.textBackboneOnly.rawValue
        let decontamPath = try MCPArguments.string("decontaminatePath", in: args)
        let practiceCount = try MCPArguments.integer("practiceCount", in: args, 1 ... 100_000)
        let maxPasses = (try MCPArguments.integer("maxForwardPasses", in: args, 1 ... 10_000)) ?? 20
        let maxTools = (try MCPArguments.integer("maxToolCalls", in: args, 1 ... 100_000)) ?? 200
        let maxCloudUSD = (try MCPArguments.double("maxCloudUSD", in: args)) ?? 2.0
        guard maxCloudUSD.isFinite, maxCloudUSD >= 0 else {
            throw .invalidParams("maxCloudUSD must be a finite non-negative number")
        }

        try Self.validateSelfEditEditor(editor, allowCloud: allowCloud)
        guard let scope = EditTargetScope(rawValue: scopeRaw) else {
            throw .invalidParams("invalid scope '\(scopeRaw)'")
        }
        let taskMode = try Self.parseSelfEditTask(taskRaw)
        let budget = try Self.validateSelfEditBudget(passes: maxPasses, tools: maxTools, editor: editor, maxCloudUSD: maxCloudUSD)
        let allowedRoots = harnessRoots + [selfEditDirectory]
        let practiceURL = try Self.validatedSelfEditFile(practicePath, label: "practicePath", allowedRoots: allowedRoots)
        let decontamURL: URL? = if let decontamPath {
            try Self.validatedSelfEditFile(decontamPath, label: "decontaminatePath", allowedRoots: allowedRoots)
        } else {
            nil
        }
        let baseAdapters = try Self.parseBaseAdapters(args, allowedRoots: allowedRoots)
        let gateRequest = try Self.parseGateRequest(args)
        let tuning = try Self.parseSelfEditTuning(args, editor: editor)
        let splitInfo = try Self.loadSelfEditSplit(
            practiceURL: practiceURL,
            decontamURL: decontamURL,
            practiceCount: practiceCount
        )
        return SelfEditStartParams(
            editor: editor,
            allowCloudEditor: allowCloud,
            taskMode: taskMode,
            scope: scope,
            budget: budget,
            split: splitInfo.split,
            removedDuplicates: splitInfo.removedDuplicates,
            baseAdapterPaths: baseAdapters,
            gateRequest: gateRequest,
            tuning: tuning
        )
    }

    func selfEditStatus(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let filterId = try MCPArguments.string("sessionId", in: args)
        let cancelRequested = (try MCPArguments.optionalBoolean("cancel", in: args)) ?? false
        if cancelRequested {
            guard let filterId, !filterId.isEmpty else {
                throw .invalidParams("cancel=true requires a non-empty sessionId")
            }
            await selfEditSessions.cancelAndWait(sessionId: filterId)
        }
        let sessions: [SelfEditSessionRecord]
        if let filterId, !filterId.isEmpty {
            sessions = await selfEditSessions.record(for: filterId).map { [$0] } ?? []
        } else {
            sessions = await selfEditSessions.allRecords()
        }
        let transcripts = Self.scanSelfEditTranscripts(in: selfEditDirectory, filterId: filterId)
        return .json(SelfEditStatusOutput(sessions: sessions, transcripts: transcripts))
    }

    private static func parseSelfEditTuning(_ args: [String: Any]?, editor: String) throws(MCPFailure) -> SelfEditStartTuning {
        let graderRaw = (try MCPArguments.string("grader", in: args)) ?? SelfRewriteGraderKind.math.rawValue
        guard let grader = SelfRewriteGraderKind(rawValue: graderRaw) else {
            throw .invalidParams("invalid grader '\(graderRaw)' (expected 'math' or 'translation')")
        }
        let maxAlphaRaw = try MCPArguments.double("maxAlpha", in: args)
        if let maxAlphaRaw, (!maxAlphaRaw.isFinite || maxAlphaRaw <= 0 || maxAlphaRaw > Double(EditProgramValidator.maxAllowedResearchAlpha)) {
            throw .invalidParams("maxAlpha must be finite in (0, \(EditProgramValidator.maxAllowedResearchAlpha)]")
        }
        let maxEvalTokens = (try MCPArguments.integer("maxEvalTokens", in: args, 16 ... 16_384)) ?? 512
        let defaultEditorTokens = editor.hasPrefix("cloud:") ? 4096 : 1024
        let maxEditorTokens = (try MCPArguments.integer("maxEditorTokens", in: args, 16 ... 32_768)) ?? defaultEditorTokens
        let editorThinking = (try MCPArguments.optionalBoolean("editorThinking", in: args)) ?? false
        let startingDiagnosis = (try MCPArguments.integer("startingDiagnosisCount", in: args, 0 ... 10_000)) ?? 0
        let seeds = try parseSeeds(args)
        return SelfEditStartTuning(
            grader: grader,
            maxAlpha: maxAlphaRaw.map(Float.init),
            maxEvalTokens: maxEvalTokens,
            maxEditorTokens: maxEditorTokens,
            editorThinking: editorThinking,
            startingDiagnosisCount: startingDiagnosis,
            seeds: seeds
        )
    }

    private static func parseSeeds(_ args: [String: Any]?) throws(MCPFailure) -> [UInt64] {
        guard let raw = args?["seeds"] else { return [42] }
        guard let ints = raw as? [Int], !ints.isEmpty, ints.allSatisfy({ $0 >= 0 }) else {
            throw .invalidParams("seeds must be a non-empty array of non-negative integers")
        }
        return ints.map(UInt64.init)
    }

    private static func validateSelfEditEditor(_ editor: String, allowCloud: Bool) throws(MCPFailure) {
        if editor == "local" { return }
        guard editor.hasPrefix("cloud:gemini/"), editor.count > "cloud:gemini/".count else {
            throw .invalidParams("invalid editor '\(editor)' (expected 'local' or 'cloud:gemini/<model>')")
        }
        guard allowCloud else {
            throw .invalidParams(SelfRewriteSessionError.cloudEditorDisabled.description)
        }
    }

    private static func parseSelfEditTask(_ raw: String) throws(MCPFailure) -> SelfRewriteTaskMode {
        do {
            return try SelfRewriteTaskMode.parse(raw)
        } catch {
            throw .invalidParams(error.description)
        }
    }

    private static func validateSelfEditBudget(
        passes: Int,
        tools: Int,
        editor: String,
        maxCloudUSD: Double
    ) throws(MCPFailure) -> SelfRewriteBudget {
        do {
            return try SelfRewriteBudget(
                maxForwardPasses: passes,
                maxToolCalls: tools,
                maxReservedTests: 1,
                maxEditApplies: 32,
                maxCloudUSD: editor.hasPrefix("cloud:") ? maxCloudUSD : nil
            )
        } catch {
            throw .invalidParams(error.description)
        }
    }
}

extension MCPServer {
    private static func parseBaseAdapters(_ args: [String: Any]?, allowedRoots: [URL]) throws(MCPFailure) -> [String] {
        guard let raw = args?["baseAdapters"] else { return [] }
        guard let paths = raw as? [String] else {
            throw .invalidParams("baseAdapters must be an array of directory paths")
        }
        return try paths.map { rawPath throws(MCPFailure) in
            let dir = try validatedSelfEditDirectory(rawPath, label: "baseAdapters", allowedRoots: allowedRoots)
            let programURL = dir.appending(component: "edit.json")
            guard let data = try? Data(contentsOf: programURL),
                  let program = try? JSONDecoder().decode(EditProgram.self, from: data) else {
                throw .invalidParams("baseAdapters entry '\(rawPath)' is missing a valid edit.json")
            }
            guard program.approval == .approved else {
                throw .invalidParams(SelfRewriteSessionError.unapprovedBaseAdapter(path: dir.path, status: program.approval).description)
            }
            return dir.path
        }
    }

    private static func parseGateRequest(_ args: [String: Any]?) throws(MCPFailure) -> GateRequest? {
        let enabled = (try MCPArguments.optionalBoolean("gateCheck", in: args)) ?? false
        guard enabled else { return nil }
        let maxKL = (try MCPArguments.double("maxKL", in: args)) ?? 0.5
        let maxPPL = (try MCPArguments.double("maxPerplexityRise", in: args)) ?? 0.1
        guard maxKL.isFinite, maxKL >= 0, maxPPL.isFinite, maxPPL >= 0 else {
            throw .invalidParams("maxKL and maxPerplexityRise must be finite and non-negative")
        }
        return GateRequest(
            heldOut: CorpusTrainRequest.defaultHeldOutPrompts,
            maxKL: Float(maxKL),
            maxPerplexityRise: Float(maxPPL)
        )
    }

    static func validatedSelfEditDirectory(
        _ rawPath: String,
        label: String,
        allowedRoots: [URL]
    ) throws(MCPFailure) -> URL {
        let resolved = try resolveInsideAllowedRoots(rawPath, label: label, allowedRoots: allowedRoots)
        guard let values = try? resolved.resourceValues(forKeys: [.isDirectoryKey]),
              values.isDirectory == true else {
            throw .invalidParams("\(label) must refer to a readable directory")
        }
        return resolved
    }

    static func validatedSelfEditFile(
        _ rawPath: String,
        label: String,
        allowedRoots: [URL]
    ) throws(MCPFailure) -> URL {
        let resolved = try resolveInsideAllowedRoots(rawPath, label: label, allowedRoots: allowedRoots)
        guard let values = try? resolved.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
              values.isRegularFile == true else {
            throw .invalidParams("\(label) must refer to a readable regular file")
        }
        if let bytes = values.fileSize, bytes > maxSelfEditDatasetBytes {
            throw .invalidParams("\(label) exceeds \(maxSelfEditDatasetBytes) byte limit")
        }
        return resolved
    }

    private static func resolveInsideAllowedRoots(
        _ rawPath: String,
        label: String,
        allowedRoots: [URL]
    ) throws(MCPFailure) -> URL {
        let resolved = URL(fileURLWithPath: rawPath).resolvingSymlinksInPath().standardizedFileURL
        let allowed = allowedRoots.map { $0.resolvingSymlinksInPath().standardizedFileURL.path }
        let insideAllowed = allowed.contains { root in
            let prefix = root.hasSuffix("/") ? root : root + "/"
            return resolved.path.hasPrefix(prefix)
        }
        guard insideAllowed else {
            throw .invalidParams("\(label) must reside inside an allowed root")
        }
        return resolved
    }

    private static func loadSelfEditSplit(
        practiceURL: URL,
        decontamURL: URL?,
        practiceCount: Int?
    ) throws(MCPFailure) -> (split: PairedDatasetSplit, removedDuplicates: Int) {
        do {
            return try SelfRewriteDatasetLoader.buildSplit(
                practiceURL: practiceURL,
                decontaminateURL: decontamURL,
                practiceCount: practiceCount
            )
        } catch {
            throw .invalidParams("failed to load practice dataset: \(error)")
        }
    }

    private static func scanSelfEditTranscripts(
        in directory: URL,
        filterId: String?
    ) -> [SelfEditStatusOutput.PersistedTranscript] {
        guard let urls = try? FileManager.default.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }
        return urls
            .filter { $0.pathExtension == "jsonl" && $0.lastPathComponent != "lineage.jsonl" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
            .compactMap { url -> SelfEditStatusOutput.PersistedTranscript? in
                let sessionId = url.deletingPathExtension().lastPathComponent
                if let filterId, !filterId.isEmpty, sessionId != filterId { return nil }
                let count = (try? SelfEditSessionRecord.loadTranscript(at: url).count) ?? 0
                return SelfEditStatusOutput.PersistedTranscript(sessionId: sessionId, path: url.path, entries: count)
            }
    }
}
