import Foundation
import BasaltCore
import BasaltCloud
import BasaltServer
import BasaltSpeech

extension ComposeHost {
    func systems(for spec: ComposeSpec, held: [String: ComposeHeld], defaultDecisions: (any DecisionEngine)?) async throws -> [String: PipelineSystem] {
        var systems: [String: PipelineSystem] = [:]
        for (name, view) in spec.views {
            let first = name == ComposeSpec.defaultPipeline
            let decisions = try (first ? defaultDecisions : nil)
                ?? services.decisions(view, localDeciders(view, of: spec, held: held), chat.gate, besideDecode, cloudGate)
            systems[name] = PipelineSystem(
                decisions: decisions,
                stages: try stages(view, held: held, first: first, pipeline: name),
                speech: speechSynthesizer(for: view, held: held),
                image: imageSynthesizer(for: view, of: spec, held: held)
            )
        }
        for (name, graphSystem) in try graphSystems(for: spec, held: held, defaultDecisions: defaultDecisions) {
            guard systems[name] == nil else {
                throw BasaltError.invalidRequestStructure(details: "compose: graph '\(name)' collides with pipeline '\(name)'")
            }
            systems[name] = graphSystem
        }
        return systems
    }

    func stages(_ view: ComposeSpec, held: [String: ComposeHeld], first: Bool, pipeline: String = ComposeSpec.defaultPipeline) throws -> PipelineStages {
        func orchestrator(_ name: String?) -> (any ModelOrchestrating)? {
            switch name.flatMap({ held[$0] }) {
            case .resident(let model): model
            case .onDemand(let model): model.model
            case .cloud, .decision, .onDemandDecision, .speaker, .onDemandSpeaker, .imageGenerator, .onDemandImageGenerator, .imageDecoder, nil: nil
            }
        }
        let speech: (any AudioTranscriber)? = view.usesSpeechAnalyzer ? (first ? (startup.speech ?? SpeechAnalyzerTranscriber()) : SpeechAnalyzerTranscriber()) : nil
        var stages = PipelineStages(ocr: orchestrator(view.ocr), audio: orchestrator(view.speech), speech: speech, abstainBelow: view.abstainBelow, minMargin: view.minMargin)
        for (perceiver, name) in [(PipelineCore.Perceiver.ocrModel, view.ocr), (.speechModel, view.speech)] {
            if case .onDemand(let model)? = name.flatMap({ held[$0] }) { stages.onDemand[perceiver] = model }
        }
        if first { stages.swap = startup.swap }
        stages.shareMedia = view.cascade.contains { view.models[$0]?.data == ComposeSpec.shareMedia }
        stages.epistemic = view.epistemic
        stages.hasTools = view.routes.contains { $0.when.decide["epistemic_verdict"] == EpistemicVerdict.needsTool.rawValue }
        stages.answers = try router(view, held: held, pipeline: pipeline)
        return stages
    }

    func router(_ view: ComposeSpec, held: [String: ComposeHeld], pipeline: String = ComposeSpec.defaultPipeline) throws -> AnswerRouter? {
        guard !view.routes.isEmpty || view.answer != spec.answer || view.answerAdapter != nil else { return nil }
        var targets: [String: any AnswerTarget] = [:]
        for name in view.answerModels { targets[name] = try target(name, held: held, in: view) }
        let fallbackRule = "\(ComposeSpec.pipelinePath(pipeline)).answer"
        return AnswerRouter(
            routes: view.routes.isEmpty ? [AnswerRoute(model: view.answer, adapter: view.answerAdapter, rule: fallbackRule)] : view.routes,
            targets: targets,
            fallback: try target(view.answer, held: held, in: view),
            defaultAdapter: view.answerAdapter,
            pipelineName: pipeline
        )
    }

    func target(_ name: String, held: [String: ComposeHeld], in spec: ComposeSpec) throws -> any AnswerTarget {
        switch held[name] {
        case .resident(let model): return LocalAnswer(model)
        case .onDemand(let model): return OnDemandAnswer(model)
        case .cloud(let id):
            let client = try OpenRouterClient(config: .init(apiKey: services.key(spec.models[name]), baseURL: ServeCommand.openRouterAnswers, timeout: 120, maxRetries: 1))
            return CloudAnswer(client: client, model: id, gate: cloudGate)
        case .decision, .onDemandDecision, .speaker, .onDemandSpeaker, .imageGenerator, .onDemandImageGenerator, .imageDecoder, nil:
            throw BasaltError.invalidRequestStructure(details: "compose: \(name) is not loaded as an answer model")
        }
    }

    func status() async -> ComposeStatus {
        var models: [ComposeModelStatus] = []
        for (name, model) in spec.models.sorted(by: { $0.key < $1.key }) {
            var entry = ComposeModelStatus(name: name, source: Self.describe(model.source), keep: Self.keep(model), state: .failed)
            switch held[name] {
            case .resident(let orchestrator): entry.state = await orchestrator.isLoaded ? .ready : .unloaded
            case .onDemand(let onDemand):
                (entry.state, entry.lastUsed, entry.idleUnload) = (ComposeModelState(await onDemand.phase), await onDemand.lastUsed, model.idleUnload ?? ComposeSpec.defaultIdleUnload)
            case .onDemandDecision(let onDemand):
                (entry.state, entry.lastUsed, entry.idleUnload) = (ComposeModelState(await onDemand.phase), await onDemand.lastUsed, model.idleUnload ?? ComposeSpec.defaultIdleUnload)
            case .onDemandSpeaker(let onDemand):
                (entry.state, entry.lastUsed, entry.idleUnload) = (ComposeModelState(await onDemand.phase), await onDemand.lastUsed, model.idleUnload ?? ComposeSpec.defaultIdleUnload)
            case .onDemandImageGenerator(let onDemand):
                (entry.state, entry.lastUsed, entry.idleUnload) = (ComposeModelState(await onDemand.phase), await onDemand.lastUsed, model.idleUnload ?? ComposeSpec.defaultIdleUnload)
            case .speaker, .imageGenerator, .imageDecoder:
                entry.state = .ready
            case .cloud(let id):
                let refusal = await cloudGate.refusal(id)
                (entry.state, entry.spentToday, entry.limit, entry.refusal) = (Self.cloudState(refusal, key: services.key(model)), await cloudGate.spent(id), model.budget, refusal?.reason)
            case .decision: entry.state = .decision
            case nil: break
            }
            if let failure = failures[name] { (entry.state, entry.refusal) = (.failed, failure) }
            models.append(entry)
        }
        return ComposeStatus(name: spec.name, pipelines: spec.pipelineNames, models: models, spentToday: await cloudGate.spent(CloudGateCore.total))
    }

    static func keep(_ model: ComposeSpec.Model) -> String { model.keep?.rawValue ?? (model.isCloud ? "cloud" : "resident") }

    static func cloudState(_ refusal: CloudGateCore.Refusal?, key: String) -> ComposeModelState {
        switch refusal {
        case _ where key.isEmpty: .noKey
        case .budget?: .overBudget
        case .paused?: .rateLimited
        case .disabled?: .refused
        case nil: .cloud
        }
    }

    static func describe(_ source: ComposeSpec.Source) -> String {
        switch source {
        case .local(let source): source
        case .cloud(let provider, let id): "cloud:\(provider)/\(id)"
        }
    }

    func applyExperimental(_ spec: ComposeSpec) async {
        await chat.setSpeechFallback(spec.usesSpeechAnalyzer ? SpeechAnalyzerTranscriber() : nil)
        await chat.setDocumentTranscriber(VisionDocumentTranscriber(), imageFallback: spec.experimental.imageFallback == "ocr")
        await chat.telemetry.sampleConfidence(every: spec.experimental.telemetryConfidenceEvery ?? 0)
        await chat.setAdaptiveThinkingBudget(spec.experimental.adaptiveThinkingBudget)
        await chat.setReasoningMonitorPolicy(spec.reasoningMonitor)
    }
}
