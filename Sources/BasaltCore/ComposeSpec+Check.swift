import Foundation

extension ComposeSpec {
    public struct Issue: Sendable, Equatable {
        public var path: String
        public var message: String

        public init(_ path: String, _ message: String) {
            (self.path, self.message) = (path, message)
        }
    }

    public static func isValidSystemName(_ name: String) -> Bool {
        guard !name.isEmpty, name != ".", name != ".." else { return false }
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "._-"))
        return name.unicodeScalars.allSatisfy(allowed.contains)
    }

    public var issues: [Issue] {
        var issues: [Issue] = []
        if !ComposeSchema.versions.contains(version) { issues.append(Issue("version", "version 1, 2 or 3 is supported")) }
        if name.trimmingCharacters(in: .whitespaces).isEmpty {
            issues.append(Issue("name", "a compose file needs a name"))
        } else if !Self.isValidSystemName(name) {
            issues.append(Issue("name", "a compose system name uses letters, digits, ., _ and -"))
        }
        for (pipeline, view) in views {
            let prefix = pipeline == Self.defaultPipeline ? "pipeline" : "pipelines.\(pipeline)"
            issues += (view.answerIssues + view.perceiveIssues + view.cascadeIssues + view.speakIssues + view.imagineIssues).map { issue in
                Issue(issue.path.hasPrefix("pipeline.") ? prefix + issue.path.dropFirst("pipeline".count) : issue.path, issue.message)
            }
        }
        issues += pipelineIssues + experimentalIssues + imageTokenBudgetIssues + mcpIssues + reasoningMonitorIssues + adapterIssues + benchmarkIssues + v22Issues + ComposeGraphValidator.validate(self) + models.sorted { $0.key < $1.key }.flatMap { modelIssues($0.key, $0.value) }
        issues += ringAttentionIssues
        issues += researchVaultIssues(vault: vault, attestation: attestation)
        issues += pilotWaveIssues
        let v22Used = v22ReferencedModels
        let graphUsed = graphReferencedModels
        let pwUsed: Set<String> = pilotWave.map { $0.baseModel.isEmpty ? [] : [$0.baseModel] } ?? []
        for (name, _) in models.sorted(by: { $0.key < $1.key }) where !roles.keys.contains(name) && !benchmarkModels.contains(name) && !adapterBaseModels.contains(name) && !v22Used.contains(name) && !graphUsed.contains(name) && !pwUsed.contains(name) {
            issues.append(Issue("models.\(name)", "declared but not used by any pipeline's perceive, decide, answer, speak or imagine"))
        }
        return issues.reduce(into: [Issue]()) { unique, issue in if !unique.contains(issue) { unique.append(issue) } }
    }

    var pipelineRoles: [String: Set<String>] {
        var roles: [String: Set<String>] = [:]
        let pairs: [(String, [String])] = [
            ("answer", answerModels), ("documents", documents), ("audio", audio),
            ("cascade", cascade), ("speak", speak?.chain ?? []),
            ("imagine", imagineRoleNames), ("imagine_decoder", imagineDecoderRoleNames),
            ("imagine_aux", imagineAuxRoleNames),
        ]
        for (role, names) in pairs {
            for name in names where models[name] != nil { roles[name, default: []].insert(role) }
        }
        return roles
    }

    var roles: [String: Set<String>] {
        var result = views.map(\.spec.pipelineRoles).reduce(into: [:]) { union, roles in union.merge(roles) { $0.union($1) } }
        let graphCascade = Set(graphs.values.flatMap { $0.steps.filter { $0.type == .decide }.flatMap(\.cascade) }.filter { models[$0] != nil })
        for (role, names) in [("answer", graphAnswerModels), ("documents", graphOCRModels), ("audio", graphAudioModels), ("cascade", graphCascade)] {
            for name in names { result[name, default: []].insert(role) }
        }
        return result
    }

    var pipelineIssues: [Issue] {
        var issues: [Issue] = []
        let sequentialPerceiver = [ocr, speech].contains { $0.flatMap { models[$0]?.keep } == .sequential }
        if deciderModels.contains(where: { models[$0]?.keep == .onDemand }), memory == .sequential || sequentialPerceiver {
            issues.append(Issue("memory", "an on-demand decider may be loaded at any time, so the set must fit resident; use memory: auto or resident"))
        }
        if pipelines[Self.defaultPipeline] != nil {
            issues.append(Issue("pipelines.\(Self.defaultPipeline)", "default is reserved for the top-level pipeline"))
        }
        for (pipeline, view) in views where pipeline != Self.defaultPipeline {
            let path = "pipelines.\(pipeline)"
            if !pipeline.allSatisfy({ $0.isLowercase || $0.isNumber || $0 == "-" }) { issues.append(Issue(path, "a pipeline name uses lowercase letters, digits and -")) }
            if [view.ocr, view.speech].contains(where: { $0.flatMap { models[$0]?.keep } == .sequential }) {
                issues.append(Issue("\(path).perceive", "sequential perceivers swap models around the default pipeline only; keep them resident or on-demand here"))
            }
        }
        return issues
    }

    var answerIssues: [Issue] {
        guard let model = models[answer] else { return [Issue("pipeline.answer", "\(answer) is not a model declared under models")] }
        if model.isCloud { return [Issue("pipeline.answer", "the default answer model is local: perceived text never leaves the machine, so routes end with a local model")] }
        var issues: [Issue] = []
        if let keep = model.keep, keep != .resident {
            issues.append(Issue("models.\(answer).keep", "the answer model stays resident; set memory: sequential to unload it around perceivers that do not fit beside it"))
        }
        if let last = routes.last, last.when != AnswerRoute.When() {
            issues.append(Issue("pipeline.answer.routes", "the last route takes every request left: give it no when"))
        }
        for name in answerModels where models[name] == nil { issues.append(Issue("pipeline.answer.routes", "\(name) is not a declared model")) }
        if let total = budget, !(total > 0) || !total.isFinite { issues.append(Issue("budget", "usd_per_day must be positive")) }
        return issues
    }

    var perceiveIssues: [Issue] {
        var issues: [Issue] = []
        for (key, names, builtin) in [("documents", documents, Self.appleVision), ("audio", audio, Self.speechAnalyzer)] {
            let declared = names.filter { models[$0] != nil }
            for name in names where name != builtin && models[name] == nil {
                issues.append(Issue("pipeline.perceive.\(key)", "\(name) is neither a declared model nor \(builtin)"))
            }
            if declared.count > 1 { issues.append(Issue("pipeline.perceive.\(key)", "one model per modality; \(declared.joined(separator: ", ")) are several")) }
            for name in declared where models[name]?.isCloud == true {
                issues.append(Issue("pipeline.perceive.\(key)", "\(name) is a cloud model; perceived documents and audio never leave the machine"))
            }
        }
        let keeps = Set([ocr, speech].compactMap { $0 }.compactMap { models[$0]?.keep })
        if keeps.contains(.sequential), keeps.contains(.onDemand) {
            issues.append(Issue("pipeline.perceive", "perceivers are either all sequential or each resident or on-demand"))
        }
        if keeps.contains(.onDemand), memory == .sequential {
            issues.append(Issue("memory", "an on-demand perceiver may be loaded at any time, so the set must fit resident; use memory: auto or resident, or keep: sequential"))
        }
        return issues
    }

    var cascadeIssues: [Issue] {
        guard !cascade.isEmpty else {
            var missing: [Issue] = escalateBelow == nil ? [] : [Issue("pipeline.decide.escalate_below", "needs a cascade of a cloud model and a local one")]
            if epistemic?.enabled == true { missing.append(Issue("pipeline.decide.epistemic", "needs a decision model in decide.cascade")) }
            return missing + epistemicIssues
        }
        var issues: [Issue] = []
        for name in cascade where models[name] == nil { issues.append(Issue("pipeline.decide.cascade", "\(name) is not a declared model")) }
        if Set(cascade).count != cascade.count { issues.append(Issue("pipeline.decide.cascade", "a model appears twice")) }
        let cloud = cascade.map { models[$0]?.isCloud == true }
        if cloud.last != false {
            issues.append(Issue("pipeline.decide.cascade", "a cascade ends with a local model, which takes unsure questions, failed calls and perceived text"))
        } else if cascade.count > 4 {
            issues.append(Issue("pipeline.decide.cascade", "a cascade has at most four stages, cloud and local in any order"))
        }
        if escalateBelow != nil, cascade.count < 2 { issues.append(Issue("pipeline.decide.escalate_below", "applies only to a cascade of more than one model")) }
        for (key, value) in [("escalate_below", escalateBelow), ("abstain_below", abstainBelow), ("min_margin", minMargin)] {
            if let value, !(0 ... 1).contains(value) { issues.append(Issue("pipeline.decide.\(key)", "must lie between 0 and 1")) }
        }
        return issues + epistemicIssues
    }

    var epistemicIssues: [Issue] {
        guard let epistemic else { return [] }
        var issues: [Issue] = []
        for (key, value) in [
            ("support_threshold", epistemic.supportThreshold),
            ("refutation_threshold", epistemic.refutationThreshold),
            ("tool_threshold", epistemic.toolThreshold),
        ] where !(0 ... 1).contains(value) || !value.isFinite {
            issues.append(Issue("pipeline.decide.epistemic.\(key)", "must lie between 0 and 1"))
        }
        return issues
    }
}

extension ComposeSpec {
    func isPerceiverModel(_ name: String) -> Bool {
        views.contains { $0.spec.ocr == name || $0.spec.speech == name } || graphOCRModels.contains(name) || graphAudioModels.contains(name)
    }

    func isRoutedAnswerModel(_ name: String) -> Bool {
        views.contains { $0.spec.answer != name && $0.spec.answerModels.contains(name) } || graphAnswerModels.contains(name)
    }

    func modelIssues(_ name: String, _ model: Model) -> [Issue] {
        let path = "models.\(name)"
        let perceiver = isPerceiverModel(name)
        let routed = isRoutedAnswerModel(name)
        var issues = keepIssues(path, model, perceiver: perceiver, onDemandAllowed: routed || onDemandRoles.contains(name) || benchmarkModels.contains(name))
        issues += roleIssues(name, model, path: path)
        if model.budget != nil, !model.isCloud { issues.append(Issue("\(path).budget", "applies only to cloud models")) }
        if let budget = model.budget, !(budget > 0) || !budget.isFinite { issues.append(Issue("\(path).budget", "usd_per_day must be positive")) }
        switch model.source {
        case .local(let source):
            if source.isEmpty { issues.append(Issue("\(path).source", "is empty")) }
            if model.apiKeyEnv != nil || model.data != nil { issues.append(Issue(path, "api_key_env and data apply only to cloud models")) }
        case .cloud(let provider, let id):
            issues += cloudIssues(path, model, provider: provider, id: id)
        }
        return issues
    }

    func keepIssues(_ path: String, _ model: Model, perceiver: Bool, onDemandAllowed: Bool) -> [Issue] {
        var issues: [Issue] = []
        let allowed = perceiver || (onDemandAllowed && model.keep == .onDemand)
        if let keep = model.keep, keep != .resident, !allowed { issues.append(Issue("\(path).keep", "\(keep.rawValue) applies only to a perceiver, or on-demand to a decider or routed answer model")) }
        if model.idleUnload != nil, model.keep != .onDemand { issues.append(Issue("\(path).idle_unload", "applies only to keep: on-demand")) }
        if let idle = model.idleUnload, idle <= 0 { issues.append(Issue("\(path).idle_unload", "must be a positive duration")) }
        return issues
    }
}

extension ComposeSpec {
    func roleIssues(_ name: String, _ model: Model, path: String) -> [Issue] {
        var issues: [Issue] = []
        let answering = views.contains { $0.spec.answer == name } || (!hasPipeline && answer == name)
        let routedAnswer = views.contains { $0.spec.answerModels.contains(name) }
        let extraAllowed: Set<String> = answering ? ["cascade", "imagine_aux"] : (routedAnswer ? ["imagine_aux"] : [])
        if deciderModels.contains(name), roles[name] != ["cascade"] {
            issues.append(Issue(path, "a decision model only decides; the chat model (the default pipeline's answer) may also decide"))
        } else if !model.isCloud, (roles[name]?.subtracting(extraAllowed).count ?? 0) > 1 {
            issues.append(Issue(path, "one model serves one role; the answer model may also decide"))
        }
        if case .cloud("gemini", _) = model.source, roles[name] != ["cascade"] {
            issues.append(Issue(path, "cloud:gemini models serve decisions only; put them in a decide cascade"))
        }
        return issues
    }

    func cloudIssues(_ path: String, _ model: Model, provider: String, id: String) -> [Issue] {
        var issues: [Issue] = []
        if !Source.providers.contains(provider) { issues.append(Issue("\(path).source", "cloud provider \(provider) is not supported; use cloud:openrouter/<model> or, for decisions, cloud:gemini/<model>")) }
        if id.isEmpty { issues.append(Issue("\(path).source", "names no model after cloud:\(provider)/")) }
        if model.keep != nil || model.idleUnload != nil { issues.append(Issue(path, "keep and idle_unload apply only to local models")) }
        if model.apiKeyEnv.map(Self.isEnvName) != true { issues.append(Issue("\(path).api_key_env", "a cloud model names the environment variable that holds its key, such as OPENROUTER_API_KEY")) }
        if let data = model.data, data != Self.noPerceived, !(data == Self.shareMedia && provider == "gemini") {
            issues.append(Issue("\(path).data", "no-perceived keeps OCR text and transcripts on this Mac; media, which sends the attached files themselves, is supported only for cloud:gemini decision models"))
        }
        return issues
    }

    public var speakerModels: Set<String> {
        Set(views.flatMap { $0.spec.speak?.chain ?? [] }.filter { models[$0]?.isCloud == false })
    }

    var onDemandRoles: Set<String> {
        deciderModels.union(speakerModels).union(imageGeneratorModels).union(imagineDecoderModels).union(imagineAuxModels).union(v22ReferencedModels).union(graphAnswerModels)
    }

    var speakIssues: [Issue] {
        guard let speak else { return [] }
        var issues = speakChainIssues(speak.chain)
        if let voice = speak.voice, voice.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            issues.append(Issue("pipeline.speak.voice", "cannot be blank"))
        }
        if let language = speak.language, language.wholeMatch(of: /[A-Za-z]{2,3}([-_][A-Za-z0-9]{2,8})?/) == nil {
            issues.append(Issue("pipeline.speak.language", "must be a BCP-47 / ISO-639 code such as en, en_us or ru-RU"))
        }
        if let referenceAudio = speak.referenceAudio {
            do { try SpeechRequest.validateReferenceAudio(referenceAudio) } catch {
                issues.append(Issue("pipeline.speak.reference_audio", error.localizedDescription))
            }
        }
        if let exaggeration = speak.exaggeration, !exaggeration.isFinite || !(0 ... 2).contains(exaggeration) {
            issues.append(Issue("pipeline.speak.exaggeration", "must lie between 0 and 2"))
        }
        if let maxTTFAMs = speak.maxTTFAMs, maxTTFAMs <= 0 {
            issues.append(Issue("pipeline.speak.max_ttfa_ms", "must be positive"))
        }
        return issues
    }

    func speakChainIssues(_ chain: [String]) -> [Issue] {
        var issues: [Issue] = []
        if chain.isEmpty { issues.append(Issue("pipeline.speak.chain", "a speak chain names at least one synthesizer or \(Self.appleSpeech)")) }
        if Set(chain).count != chain.count { issues.append(Issue("pipeline.speak.chain", "a synthesizer appears twice")) }
        for name in chain where name != Self.appleSpeech {
            if models[name] == nil {
                issues.append(Issue("pipeline.speak.chain", "\(name) is neither a declared model nor \(Self.appleSpeech)"))
            } else if models[name]?.isCloud == true {
                issues.append(Issue("pipeline.speak.chain", "\(name) is a cloud model; speech synthesis stays local"))
            }
        }
        return issues
    }

    static func isEnvName(_ name: String) -> Bool {
        guard let first = name.unicodeScalars.first, first == "_" || ("A" ... "Z").contains(first) else { return false }
        return name.unicodeScalars.allSatisfy { $0 == "_" || ("A" ... "Z").contains($0) || ("0" ... "9").contains($0) }
    }

    var pilotWaveIssues: [Issue] {
        guard let pw = pilotWave, pw.enabled else { return [] }
        var issues: [Issue] = []
        do { try pw.validate() } catch { issues.append(Issue("pilot_wave", error.errorDescription ?? "\(error)")) }
        let candidate = pw.baseModel.isEmpty ? answer : pw.baseModel
        if candidate.isEmpty {
            issues.append(Issue("pilot_wave.base", "pilot_wave: no base model specified and pipeline.answer is empty"))
        } else if let model = models[candidate] {
            if model.isCloud {
                issues.append(Issue("pilot_wave.base", "pilot_wave: base model '\(candidate)' must be local, not cloud"))
            }
        } else {
            issues.append(Issue("pilot_wave.base", "pilot_wave: base model '\(candidate)' is not declared under models"))
        }
        return issues
    }
}
