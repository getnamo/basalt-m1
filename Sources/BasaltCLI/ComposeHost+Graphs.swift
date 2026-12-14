import Foundation
import BasaltCore
import BasaltCloud
import BasaltServer
import BasaltSpeech

extension ComposeHost {
    func graphSystems(
        for spec: ComposeSpec,
        held: [String: ComposeHeld],
        defaultDecisions: (any DecisionEngine)?
    ) throws -> [String: PipelineSystem] {
        var systems: [String: PipelineSystem] = [:]
        for name in spec.graphs.keys.sorted() {
            guard let graph = spec.graphs[name] else { continue }
            let first = name == ComposeSpec.defaultPipeline
            let runtime = try graphRuntimeSystem(
                name: name,
                graph: graph,
                spec: spec,
                held: held,
                defaultDecisions: first ? defaultDecisions : nil
            )
            systems[name] = PipelineSystem(
                decisions: runtime.deciders[ComposeSpec.defaultPipeline] ?? runtime.deciders.values.first,
                stages: runtime.stages,
                graph: runtime
            )
        }
        return systems
    }

    private func graphRuntimeSystem(
        name: String,
        graph: ComposeGraphSpec,
        spec: ComposeSpec,
        held: [String: ComposeHeld],
        defaultDecisions: (any DecisionEngine)?
    ) throws -> GraphRuntimeSystem {
        var targets: [String: any AnswerTarget] = [:]
        for modelName in spec.models.keys.sorted() {
            if let resolved = try? target(modelName, held: held, in: spec) {
                targets[modelName] = resolved
            }
        }
        var deciders: [String: any DecisionEngine] = [:]
        if let defaultDecisions {
            deciders[ComposeSpec.defaultPipeline] = defaultDecisions
        }
        for step in graph.steps where step.type == .decide && !step.cascade.isEmpty {
            var decideView = ComposeSpec(name: spec.name, models: spec.models, answer: spec.answer)
            decideView.cascade = step.cascade
            decideView.escalateBelow = step.escalateBelow
            decideView.abstainBelow = step.abstainBelow
            decideView.minMargin = step.minMargin
            decideView.epistemic = step.epistemic
            let locals = localDeciders(decideView, of: spec, held: held)
            if let engine = try services.decisions(decideView, locals, chat.gate, besideDecode, cloudGate) {
                deciders[step.id] = engine
            }
        }
        let usesSpeech = spec.experimental.speechAnalyzer
            || graph.steps.contains { $0.type == .perceive && $0.audio.contains(ComposeSpec.speechAnalyzer) }
        let speech: (any AudioTranscriber)? = usesSpeech ? (startup.speech ?? SpeechAnalyzerTranscriber()) : nil
        let stages = PipelineStages(ocr: startup.ocr, audio: startup.audio, speech: speech)
        let shareMedia = Set(spec.models.filter { $0.value.data == ComposeSpec.shareMedia }.keys)
        var system = GraphRuntimeSystem(
            name: name,
            spec: graph,
            allGraphs: spec.graphs,
            targets: targets,
            deciders: deciders,
            stages: stages
        )
        system.besideDecode = besideDecode
        system.shareMediaModels = shareMedia
        system.defaultAdapter = spec.answerAdapter
        return system
    }
}
