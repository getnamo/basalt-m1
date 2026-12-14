import Foundation
import BasaltCore
import BasaltHarness

extension MCPServer {
    func handleToolsCall(id: JSONRPCId?, params: AnyCodable?) async {
        do throws(MCPFailure) {
            let call = try MCPArguments.toolCall(params)
            let known = MCPTool(name: call.name)
            let extraTool = Self.extraDiagnosticTool(call.name)
            guard known != nil || extraTool != nil else { throw MCPFailure.methodNotFound("Unknown tool: \(call.name)") }
            let isMediaGenTool = MCPToolName(rawValue: call.name) != nil || MCPVideoToolName(rawValue: call.name) != nil
            let allowed = isMediaGenTool
                ? MCPToolName.isAllowed(call.name, by: toolFilter)
                : toolFilter.allows(call.name, researchTools: researchTools)
            guard allowed else {
                let mediaDisabled = isMediaGenTool && toolFilter.disabled.isSuperset(of: MCPToolFilter.Group.media.tools)
                if toolFilter.isExplicitlyDisabled(call.name) || mediaDisabled {
                    throw MCPFailure.methodNotFound("Tool '\(call.name)' is disabled by server configuration (--mcp-disable)")
                }
                throw MCPFailure.methodNotFound("\(call.name) is an experiment tool: start the server with serve --research-tools or --mcp-enable \(call.name) to use it")
            }
            try await enforceHITLApproval(toolName: call.name, args: call.arguments)
            let output: ToolResult
            if let known {
                output = try await result(of: known, args: call.arguments)
            } else if let extraTool {
                output = try await runExtraDiagnostic(extraTool, args: call.arguments)
            } else {
                throw MCPFailure.methodNotFound("Unknown tool: \(call.name)")
            }
            writer(MCPWire.result(id: id, output))
        } catch {
            writer(MCPWire.error(id: id, error))
        }
    }

    func enforceHITLApproval(toolName: String, args: [String: Any]?) async throws(MCPFailure) {
        guard let approvals = hitlApprovals, await approvals.requiresApproval(toolName: toolName) else { return }
        let requestId = UUID().uuidString
        let summary = args.flatMap { try? JSONSerialization.data(withJSONObject: $0) }
            .flatMap { String(data: $0, encoding: .utf8) }
            .map { String($0.prefix(256)) } ?? "{}"
        do throws(BasaltError) {
            _ = try await approvals.enqueue(
                id: requestId,
                toolName: toolName,
                argumentsSummary: summary,
                now: Date().timeIntervalSince1970
            )
        } catch {
            throw MCPFailure(error)
        }
        let decision = await approvals.awaitDecision(id: requestId)
        guard decision.approved else {
            throw MCPFailure.invalidParams("Tool '\(toolName)' denied by HITL governance: \(decision.reason)")
        }
    }

    func result(of tool: MCPTool, args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        switch tool {
        case .status, .checkHardware, .health: await serverInfo(tool, args)
        case .inspectModel: try await inspectModel(args)
        case .switchModel: try await switchModel(args)
        case .generate: try await generate(args)
        case .addKnowledge: try await addKnowledge(args)
        case .harnessValidate, .harnessLibraryQuery, .harnessOptimize: try await harness(tool, args)
        case .research(let tool): try await research(tool, args)
        case .introspect: try await introspect(args)
        case .telemetryQuery, .basaltQuery, .basaltMutate: try await queryOrMutate(tool, args)
        case .selfEditStart, .selfEditStatus: try await selfEdit(tool, args)
        case .media(let tool): try await media(tool, args)
        case .containers(let tool): try await containerTool(tool, args: args)
        }
    }

    private func serverInfo(_ tool: MCPTool, _ args: [String: Any]?) async -> ToolResult {
        switch tool {
        case .status: await status(args)
        case .checkHardware: .json(await SystemProfiler().generateReport())
        default: await health()
        }
    }

    private func harness(_ tool: MCPTool, _ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        switch tool {
        case .harnessValidate: try validateHarness(args)
        case .harnessLibraryQuery: try await queryLibrary(args)
        default: try await optimizeHarness(args)
        }
    }

    private func research(_ tool: ResearchTool, _ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let call = try ResearchCall(tool, args)
        if case .tensor(let request) = call, request.spectrum, !toolFilter.allowsSpectrum(researchTools: researchTools) {
            throw .methodNotFound("model_tensor spectrum holds the model for seconds: start the server with serve --research-tools to use it")
        }
        do throws(BasaltError) {
            if case .distill(let request) = call {
                return .json(try await orchestrator.preemptibly { lab, lease throws(BasaltError) in try await lab.distill(request, lease: lease) })
            }
            let output = try await orchestrator.research { model throws(BasaltError) in try await call.run(on: model) }
            if [.intervene, .weightsDelta, .overlayUndo, .adapterApply, .tensorPack, .steerCommit].contains(tool) {
                await orchestrator.telemetry.recordIntervention(InterventionTelemetryEvent(kind: tool.rawValue))
            }
            return output
        } catch {
            throw MCPFailure(error)
        }
    }
}

extension ResearchCall {
    static func lab(_ model: any ModelResearch) throws(BasaltError) -> any ModelLab {
        guard let lab = model as? any ModelLab else {
            throw .invalidRequestStructure(details: "the inference engine of this server has no lab tools")
        }
        return lab
    }

    func run(on model: any ModelResearch) async throws(BasaltError) -> ToolResult {
        switch self {
        case .describe: return .json(try await model.anatomy())
        case .tensors(let filter): return .json(try await model.tensors(matching: filter))
        case .tensor(let request): return .json(try await model.tensor(request))
        case .promptCache(let namespace): return .json(await model.promptCacheReport(namespace: namespace))
        case .trace(let request): return .json(try await model.trace(request))
        case .intervene(let intervention): return .json(try await model.intervene(intervention))
        case .delta(let delta): return .json(try await model.applyDelta(delta))
        case .overlays: return .json(await model.overlays())
        case .undo(let overlay):
            try await model.undo(overlay)
            return .text("Overlay \(overlay) undone")
        case .compare(let request): return .json(try await model.compare(request))
        case .adapter, .gate, .pack, .train, .trainJepa, .platonicViewSearch, .platonicReason, .distill, .contrast, .commitSteering, .traceTokens, .activationContrast:
            return try await run(on: Self.lab(model))
        }
    }

    func run(on lab: any ModelLab) async throws(BasaltError) -> ToolResult {
        switch self {
        case .adapter(let source, let gate): .json(try await lab.applyAdapter(source, gate: gate))
        case .gate(let request): .json(try await lab.gate(request))
        case .pack(let request): .json(try await lab.pack(request))
        case .train(let request): .json(try await lab.train(request))
        case .trainJepa(let request): .json(try await lab.trainJEPA(request))
        case .platonicViewSearch(let request): .json(try await lab.searchPlatonicViews(request))
        case .platonicReason(let request): .json(try await lab.platonicReason(request))
        case .contrast(let request): .json(try await lab.contrast(request))
        case .commitSteering(let commit): .json(try await lab.commitSteering(commit))
        case .traceTokens(let request): .json(try await lab.traceTokens(request))
        case .activationContrast(let request): .json(try await lab.activationContrast(request))
        case .describe, .tensors, .tensor, .promptCache, .trace, .intervene, .delta, .overlays, .undo, .compare, .distill: throw .invalidRequestStructure(details: "not a lab call")
        }
    }
}

extension MCPServer {
    private func status(_ args: [String: Any]?) async -> ToolResult {
        let loaded = await orchestrator.currentModelId
        let health = await orchestrator.healthSnapshot(modelId: loaded.isEmpty ? modelId : loaded)
        let telemetry = await readModelSource.snapshot().telemetry
        return .json(StatusOutput(health: health, loaded: loaded, requested: args?["modelId"] as? String, telemetry: telemetry))
    }

    private func queryOrMutate(_ tool: MCPTool, _ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        switch tool {
        case .telemetryQuery: try await telemetryQuery(args)
        case .basaltQuery: try await graphQL(args, allowMutations: false)
        default: try await graphQL(args, allowMutations: true)
        }
    }

    private func telemetryQuery(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let raw = MCPArguments.present("sections", in: args)
        guard raw == nil || raw is [String] else {
            throw .invalidParams("sections must be an array of strings")
        }
        let requested = (raw as? [String]) ?? TelemetryQuery.sections
        guard let sections = TelemetryQuery.validated(requested) else {
            throw .invalidParams("telemetry_query sections are \(TelemetryQuery.sections.joined(separator: ", "))")
        }
        return .json(TelemetryQuery(await readModelSource.snapshot().telemetry, sections: sections))
    }

    private func graphQL(_ args: [String: Any]?, allowMutations: Bool) async throws(MCPFailure) -> ToolResult {
        guard let query = args?["query"] as? String, !query.isEmpty else {
            throw .invalidParams("Missing required argument: query")
        }
        let rawVars = MCPArguments.present("variables", in: args)
        guard rawVars == nil || rawVars is [String: Any] else {
            throw .invalidParams("variables must be a JSON object")
        }
        let variables = (rawVars as? [String: Any]) ?? [:]
        let operationName = try MCPArguments.string("operationName", in: args)
        let executor = GraphQLExecutor(
            readModel: readModelSource, orchestrator: orchestrator,
            pipelines: pipelines, compose: compose, graphServices: graphServices
        )
        let outcome = await executor.execute(
            query: query,
            variables: variables,
            operationName: operationName,
            allowMutations: allowMutations
        )
        guard outcome.statusCode == 200 else {
            throw .invalidParams(outcome.errorMessages.joined(separator: "; "))
        }
        return .text(String(decoding: outcome.bodyData, as: UTF8.self), isError: !outcome.errorMessages.isEmpty)
    }

    private func health() async -> ToolResult {
        let health = await orchestrator.healthSnapshot(modelId: modelId)
        return .text("status=\(health.status) ready=\(health.isReady) version=\(health.version)")
    }

    private func inspectModel(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let target = try MCPArguments.modelId(args)
        let verify = try MCPArguments.optionalBoolean("verify", in: args) ?? false
        let report = await ModelInspector().inspect(modelIdOrPath: target, verifyingWith: verify ? HuggingFaceHub() : nil)
        return .json(report, isError: !report.intact)
    }

    private func switchModel(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let target = try MCPArguments.modelId(args)
        do throws(BasaltError) {
            try await orchestrator.switchModel(to: target)
        } catch {
            throw MCPFailure(error)
        }
        return .text("Successfully switched model to '\(target)'")
    }

    private func generate(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let request = try MCPArguments.generation(args, images: try MCPImages.parse(args?["images"], allowedIn: imageDirectories))
        do throws(BasaltError) {
            return .generated(try await orchestrator.generate(request: try await orchestrator.transcribingImages(in: request).request))
        } catch {
            throw MCPFailure(error)
        }
    }

    private func addKnowledge(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let knowledge = try KnowledgeArguments(args, libraryConfigured: library != nil)
        guard let library else { throw .libraryMissing }
        do {
            let entry = try await library.addKnowledge(
                topic: knowledge.topic, content: knowledge.content, domain: knowledge.domain,
                cue: knowledge.cue, confidence: knowledge.confidence
            )
            return .text("Stored '\(entry.topic)' in the Experience Library as \(entry.domain)/harnesses/\(entry.slug).")
        } catch {
            throw .knowledge(error)
        }
    }

    private func queryLibrary(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        guard let library else { throw .libraryMissing }
        let query = try MCPArguments.string("query", in: args)
        let domain = try MCPArguments.string("domain", in: args)
        let includeStaged = try MCPArguments.optionalBoolean("includeStaged", in: args) ?? false
        do {
            return .json(try await library.query(query, domain: domain, includeStaged: includeStaged))
        } catch {
            throw .internalError("Cannot read the Experience Library: \(error)")
        }
    }

    private func loadHarness(_ args: [String: Any]?) throws(MCPFailure) -> (spec: HarnessSurfaceSpec, harness: LoadedHarness) {
        let input = try HarnessInputArguments(args)
        do {
            switch input.source {
            case .directory(let root):
                return (input.spec, try HarnessLoader.load(root: root, spec: input.spec, allowedRoots: harnessRoots, limits: harnessLimits))
            case .files(let files):
                return (input.spec, try HarnessLoader.inline(files, limits: harnessLimits))
            }
        } catch {
            throw .invalidParams("Cannot load harness: \(error)")
        }
    }

    private func validateHarness(_ args: [String: Any]?) throws(MCPFailure) -> ToolResult {
        let input = try loadHarness(args)
        var report = HarnessValidator.validate(input.harness.tree, spec: input.spec)
        report.warnings += input.harness.skipped.map { "skipped \($0)" }
        return .json(report, isError: !report.isValid)
    }

    private func optimizeHarness(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let arguments = try HarnessOptimizeArguments(args)
        let input = try loadHarness(args)
        var tokens = HarnessOptimizer.TokenBudgets()
        tokens.proposer = arguments.proposerMaxTokens
        let selector = HarnessSelectorOptions(mode: arguments.selector, decisions: decisions)
        do {
            let optimizer = HarnessOptimizer(orchestrator: orchestrator, spec: input.spec, library: library, tokens: tokens, selector: selector)
            return .json(try await optimizer.optimize(
                task: arguments.task, base: input.harness.tree, k: arguments.k, skipped: input.harness.skipped
            ))
        } catch {
            throw .optimization(error)
        }
    }
}

extension MCPServer {
    private func introspect(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let request = try IntrospectRequest(mcp: args)
        if request.allowInterventions {
            try await enforceHITLApproval(toolName: "intervene", args: args)
        }
        let introspector = Introspector(
            orchestrator: orchestrator, interventions: request.allowInterventions, filter: toolFilter, researchTools: researchTools)
        do throws(BasaltError) {
            return .json(try await introspector.introspect(request))
        } catch {
            throw MCPFailure(error)
        }
    }

    enum ExtraDiagnosticTool: String {
        case phasorProbe = "phasor_probe"
        case depthDiagnostics = "depth_diagnostics"
        case outlierProfile = "outlier_profile"
        case causalSweep = "causal_sweep"
        case rewardSHAP = "reward_shap"
        case explainInteractions = "explain_interactions"
        case explainIndices1196 = "explain_indices_1196"
        case explainMetagame = "explain_metagame"
        case explainFANOVA = "explain_fanova"
        case explainVerify = "explain_verify"
        case explainCausalSHAP = "explain_causal_shap"
        case composeExplainGraph = "compose_explain_graph"
        case visionConcepts = "vision_concepts"
        case explainSurvival = "explain_survival"
        case additiveModel = "additive_model"
        case additiveNeural = "additive_neural"
        case xrayFaithfulness = "xray_faithfulness"
        case vlmAttribution = "vlm_attribution"
        case overlayExport = "overlay_export"
        case overlayImport = "overlay_import"
        case adapterCompose = "adapter_compose"
        case rubricValidate = "rubric_validate"
        case rubricScore = "rubric_score"
        case rubricGenerate = "rubric_generate"
        case sarmAttribute = "sarm_attribute"
        case sarmSteer = "sarm_steer"
        case conceptControl = "concept_control"
        case circuitInfer = "circuit_infer"
        case klDecompose = "kl_decompose"
        case verifyCheckpoint = "verify_checkpoint"
        case decontaminateCorpus = "decontaminate_corpus"
        case researchVaultEval = "research_vault_eval"
        case dataValuation = "data_valuation"
    }

    static func extraDiagnosticTool(_ name: String) -> ExtraDiagnosticTool? {
        ExtraDiagnosticTool(rawValue: name)
    }

    func runExtraDiagnostic(_ tool: ExtraDiagnosticTool, args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        if let result = try await runAttributionExtraDiagnostic(tool, args: args) {
            return result
        }
        return try await runControlExtraDiagnostic(tool, args: args)
    }

    private func runAttributionExtraDiagnostic(_ tool: ExtraDiagnosticTool, args: [String: Any]?) async throws(MCPFailure) -> ToolResult? {
        switch tool {
        case .phasorProbe: return try await phasorProbe(args)
        case .depthDiagnostics: return try await depthDiagnostics(args)
        case .outlierProfile: return try await outlierProfile(args)
        case .causalSweep: return try await causalSweep(args)
        case .rewardSHAP: return try await rewardSHAP(args)
        case .explainInteractions: return try await explainInteractions(args)
        case .xrayFaithfulness: return try await xrayFaithfulness(args)
        case .vlmAttribution: return try await vlmAttribution(args)
        default: return nil
        }
    }

    private func runControlExtraDiagnostic(_ tool: ExtraDiagnosticTool, args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        switch tool {
        case .overlayExport: try await overlayExport(args)
        case .overlayImport: try await overlayImport(args)
        case .adapterCompose: try await adapterCompose(args)
        case .rubricValidate: try rubricValidate(args)
        case .rubricScore: try await rubricScore(args)
        case .rubricGenerate: try rubricGenerate(args)
        case .sarmAttribute: try await sarmAttribute(args)
        case .sarmSteer: try await sarmSteer(args)
        case .circuitInfer: try circuitInfer(args)
        case .klDecompose: try await klDecompose(args)
        case .verifyCheckpoint: try await verifyCheckpoint(args)
        case .conceptControl, .decontaminateCorpus, .researchVaultEval, .dataValuation:
            try await runWave13Diagnostic(tool, args: args)
        case .explainIndices1196, .explainMetagame, .explainFANOVA, .explainVerify, .explainCausalSHAP, .composeExplainGraph, .visionConcepts, .explainSurvival, .additiveModel, .additiveNeural:
            try await runWave14Diagnostic(tool, args: args)
        default: throw .methodNotFound("Unknown tool: \(tool.rawValue)")
        }
    }

    private func runWave13Diagnostic(_ tool: ExtraDiagnosticTool, args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        switch tool {
        case .conceptControl: try await conceptControl(args)
        case .decontaminateCorpus: try await decontaminateCorpus(args)
        case .researchVaultEval: try await researchVaultEval(args)
        case .dataValuation: try await dataValuation(args)
        default: throw .methodNotFound("Unknown tool: \(tool.rawValue)")
        }
    }

    private func phasorProbe(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let request = try PhasorProbeRequest(mcp: args)
        do throws(BasaltError) {
            return .json(try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).phasorProbe(request)
            })
        } catch {
            throw MCPFailure(error)
        }
    }

    private func depthDiagnostics(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let request = try MCPToolCatalog.parseDepthDiagnosticsRequest(args)
        do throws(BasaltError) {
            return .json(try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runDepthDiagnostics(request)
            })
        } catch {
            throw MCPFailure(error)
        }
    }

    private func outlierProfile(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let request = try OutlierProfileRequest(mcp: args)
        do throws(BasaltError) {
            return .json(try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runOutlierProfile(request)
            })
        } catch {
            throw MCPFailure(error)
        }
    }

    private func causalSweep(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let request = try CausalSweepRequest(mcp: args)
        do throws(BasaltError) {
            return .json(try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runCausalSweep(request)
            })
        } catch {
            throw MCPFailure(error)
        }
    }

    private func xrayFaithfulness(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let request = try FaithfulnessRequest(mcp: args)
        do throws(BasaltError) {
            return .json(try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runFaithfulness(request)
            })
        } catch {
            throw MCPFailure(error)
        }
    }
}

extension MCPServer {
    private func media(_ tool: MediaTool, _ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        switch tool {
        case .transcribe: try await transcribe(args)
        case .ocr: try await ocr(args)
        case .decide: try await decide(args)
        case .pipeline: try await pipeline(args)
        case .generateImage: try await generateImageTool(args)
        case .editImage: try await editImageTool(args)
        case .generateVideo: try await generateVideoTool(args)
        }
    }

    private func transcribe(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        guard let audio = try MCPArguments.string("audio", in: args), let format = try MCPArguments.string("format", in: args) else {
            throw .invalidParams("Missing required arguments: audio and format")
        }
        let language = try MCPArguments.string("language", in: args)
        let temperature = try MCPArguments.number("temperature", in: args).map(Double.init)
        do throws(BasaltError) {
            guard audio.utf8.count <= (AudioClip.maxBytes + 2) / 3 * 4 else {
                throw .invalidRequestStructure(details: "audio is over the limit of \(AudioClip.maxBytes >> 20) MB")
            }
            guard let data = Data(base64Encoded: audio) else { throw .invalidRequestStructure(details: "audio is not valid base64") }
            let request = try TranscriptionRequest(audio: AudioClip(encoded: data, format: format), language: language, temperature: temperature)
            return .text(try await orchestrator.transcribe(request).text)
        } catch {
            throw MCPFailure(error)
        }
    }

    private func decide(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        guard let decisions else { throw .methodNotFound("basalt_systemone_decide needs a decision model: start serve with --decision-model <self|repo|dir>") }
        guard let args, JSONSerialization.isValidJSONObject(args), let data = try? JSONSerialization.data(withJSONObject: args),
              let request = SystemOneController.request(from: data)
        else { throw .invalidParams("basalt_systemone_decide needs state (text, object or array) and questions {id: {type, instructions, criteria?}}") }
        do throws(BasaltError) {
            return .json(try await SystemOneController.decide(
                decisions, request, log: orchestrator.sessionLog, origin: RequestOrigin(source: "mcp", endpoint: "basalt_systemone_decide", stream: false), sessionId: nil,
                telemetry: orchestrator.telemetry))
        } catch {
            throw MCPFailure(error)
        }
    }
}
