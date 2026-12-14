import Foundation
import ArgumentParser
import BasaltCore
import BasaltCloud
import BasaltInference
import BasaltServer

enum ComposeHeld: Sendable {
    case resident(any ModelOrchestrating)
    case onDemand(OnDemandModel)
    case cloud(String)
    case decision(any DecisionEngine)
    case onDemandDecision(OnDemandDecision)
    case speaker(SpeechSynthesizerLoader.LoadedSynthesizer)
    case onDemandSpeaker(OnDemandSpeechSynthesizer)
    case imageGenerator(any ImageSynthesizer)
    case onDemandImageGenerator(OnDemandImageSynthesizer)
    case imageDecoder(source: String, path: String)
}

struct ComposeStart: Sendable {
    let chat: any ModelOrchestrating
    let decider: (any DecisionEngine)?
    let decisions: (any DecisionEngine)?
    let cloudGate: CloudGate
    let startup: PipelineStages
    let besideDecode: Bool
    var admission = ComposeAdmission.machine
    var registry = PipelineRegistry([:])
    var events = ComposeEvents()
}

struct ComposeAdmission: Sendable {
    var sizes: ComposeSpec.Sizes
    var budget: @Sendable () async -> (bytes: Int64, power: PowerState)

    static let machine = ComposeAdmission(sizes: ComposeCommand.sizes) { (await SystemProfiler().detectResources().gpuMemory, PowerSource.current()) }
}

actor ComposeHost {
    let services: ComposeServices
    let chat: any ModelOrchestrating
    let startDecider: (any DecisionEngine)?
    var selfDecider: (any DecisionEngine)?
    let cloudGate: CloudGate
    let startup: PipelineStages
    let besideDecode: Bool
    let admission: ComposeAdmission
    let registry: PipelineRegistry
    let events: ComposeEvents
    private(set) var spec: ComposeSpec
    private(set) var held: [String: ComposeHeld] = [:]
    var failures: [String: String] = [:]
    private var applying = false

    init(services: ComposeServices, spec: ComposeSpec, start: ComposeStart) {
        (self.services, self.spec, self.chat, self.cloudGate) = (services, spec, start.chat, start.cloudGate)
        (startDecider, selfDecider) = spec.decider == "self" ? (nil, start.decider) : (start.decider, nil)
        (self.startup, self.besideDecode, self.admission) = (start.startup, start.besideDecode, start.admission)
        (registry, events) = (start.registry, start.events)
    }

    func start(defaultDecisions: (any DecisionEngine)?) async throws {
        if let media = spec.unservedMediaModels.sorted().first {
            throw BasaltError.invalidRequestStructure(details: "compose: the music: or video: block (\(media)) is not served by compose yet; serve the model with basalt serve --video, or remove the block")
        }
        held = try await loadOrderedTargets(
            Array(spec.models.keys.sorted()),
            in: spec,
            base: startupHeld()
        )
        try await registerComposeAdapters(for: spec, held: held)
        try await ensureSelfDecider(spec)
        await applyExperimental(spec)
        await registry.replace(try await systems(for: spec, held: held, defaultDecisions: defaultDecisions))
    }

    func startupHeld() -> [String: ComposeHeld] {
        var held: [String: ComposeHeld] = spec.answer.isEmpty ? [:] : [spec.answer: .resident(chat)]
        if let name = spec.deciderModel, spec.models[name]?.keep != .onDemand, let startDecider { held[name] = .decision(startDecider) }
        for (name, perceiver, orchestrator) in [(spec.ocr, PipelineCore.Perceiver.ocrModel, startup.ocr), (spec.speech, .speechModel, startup.audio)] {
            guard let name, let orchestrator else { continue }
            held[name] = startup.onDemand[perceiver].map(ComposeHeld.onDemand) ?? .resident(orchestrator)
        }
        return held
    }

    func load(_ name: String, in spec: ComposeSpec, visibleHeld: [String: ComposeHeld]? = nil) async throws -> ComposeHeld {
        guard let model = spec.models[name] else { throw ExitCode.failure }
        switch model.source {
        case .cloud(_, let id): return .cloud(id)
        case .local(let source):
            if spec.deciderModels.contains(name) { return try await loadDecider(name, source: source, model: model) }
            if spec.speakerModels.contains(name) { return try await loadSpeaker(name, source: source, model: model) }
            if spec.imagineDecoderModels.contains(name) { return try await loadImageDecoder(name, source: source, model: model) }
            if spec.imageGeneratorModels.contains(name) {
                return try await loadImageGenerator(name, source: source, model: model, in: spec, held: visibleHeld ?? held)
            }
            let path = try await services.resolve(source)
            if spec.usesOCRModel(name),
               let refusal = ServeCommand.ocrRefusal(source, path: path) { throw BasaltError.invalidRequestStructure(details: refusal) }
            if spec.usesSpeechModel(name),
               let refusal = ServeCommand.audioRefusal(source, path: path) { throw BasaltError.invalidRequestStructure(details: refusal) }
            let onDemand = model.keep == .onDemand
            await events.emit(onDemand ? "registered" : "loading", model: name, source)
            guard let orchestrator = try await services.load(source, path, name, onDemand) else { throw ExitCode.failure }
            if !onDemand { await events.emit("ready", model: name, source) }
            return onDemand ? .onDemand(OnDemandModel(model: orchestrator, path: path, idle: .seconds(model.idleUnload ?? ComposeSpec.defaultIdleUnload), adapters: spec.adapters(forBase: name))) : .resident(orchestrator)
        }
    }

    func apply(_ request: ComposeApply) async throws(BasaltError) -> ComposeDiff {
        do {
            let diff = try await change(request)
            await events.emit("applied", diff.lines.joined(separator: "\n"))
            return diff
        } catch {
            if case .serverBusy = error {} else { await events.emit("refused", "\(error)") }
            throw error
        }
    }

    func preview(_ request: ComposeApply) async throws(BasaltError) -> ComposeDiff {
        let next = try Self.parse(request)
        var diff = ComposeDiff.between(spec, next)
        if let missing = next.missingKeys(ProcessInfo.processInfo.environment).first {
            diff.refusal = "\(missing) in the server's environment"
        } else if diff.restart == nil {
            let (bytes, power) = await admission.budget()
            if case .failure(let refusal) = diff.admission(previous: spec, next: next, sizes: admission.sizes, budgetBytes: bytes, power: power) { diff.refusal = refusal.reason }
        }
        return diff
    }

    private func change(_ request: ComposeApply) async throws(BasaltError) -> ComposeDiff {
        guard !applying else { throw .serverBusy(retryAfterSeconds: 5) }
        applying = true
        defer { applying = false }
        let next = try Self.parse(request)
        let diff = ComposeDiff.between(spec, next)
        if let restart = diff.restart { throw .invalidRequestStructure(details: "compose apply: \(restart)") }
        if let missing = next.missingKeys(ProcessInfo.processInfo.environment).first { throw .invalidRequestStructure(details: "compose apply: \(missing) in the server's environment") }
        if let media = next.unservedMediaModels.sorted().first { throw .invalidRequestStructure(details: "compose apply: the music: or video: block (\(media)) is not served by compose yet") }
        let order = try await admit(diff, next)
        let replaced = diff.removed + diff.reloaded
        let chatPath = await chat.modelPath
        if order == .unloadFirst {
            for name in replaced { await Self.unload(held[name]) }
            if diff.chat != nil { await chat.unloadModel() }
        }
        var fresh: [String: ComposeHeld] = [:]
        do {
            try await switchChat(diff, next)
            var baseHeld = held.filter { diff.kept.contains($0.key) }
            if !next.answer.isEmpty { baseHeld[next.answer] = .resident(chat) }
            fresh = try await loadNewTargets(diff.added + diff.reloaded, in: next, baseHeld: baseHeld)
            try await ensureSelfDecider(next)
            let nextHeld = baseHeld.merging(fresh) { $1 }
            try await registerComposeAdapters(for: next, held: nextHeld)
            let built = try await systems(for: next, held: nextHeld, defaultDecisions: nil)
            let previous = held
            (held, spec) = (nextHeld, next)
            await applyExperimental(next)
            await registry.replace(built)
            await cloudGate.update(limits: services.cloudLimits(next), rekeyed: Set(diff.rekeyed.compactMap { Self.cloudID(next.models[$0]) }))
            if order == .loadFirst { for name in replaced { await Self.unload(previous[name]) } }
            await probe(diff.added + diff.reloaded + (diff.chat.map { [$0] } ?? []), in: next)
        } catch {
            await withTaskCancellationShield {
                for model in fresh.values { await Self.unload(model) }
                if diff.chat != nil { await restoreChat(chatPath) }
                if order == .unloadFirst { await restore(replaced) }
            }
            throw error as? BasaltError ?? .invalidRequestStructure(details: "compose apply: \(error.localizedDescription)")
        }
        return diff
    }

    static func parse(_ request: ComposeApply) throws(BasaltError) -> ComposeSpec {
        var context = ComposeContext.machine
        let resolvedBase: URL?
        if let rawBase = request.base {
            guard !rawBase.isEmpty, !rawBase.contains("\0") else {
                throw .invalidRequestStructure(details: "compose apply: invalid base directory")
            }
            let candidate = URL(fileURLWithPath: rawBase).standardizedFileURL
            var isDir: ObjCBool = false
            guard FileManager.default.fileExists(atPath: candidate.path, isDirectory: &isDir), isDir.boolValue else {
                throw .invalidRequestStructure(details: "compose apply: base directory does not exist")
            }
            resolvedBase = candidate
        } else {
            resolvedBase = nil
        }
        (context.base, context.variables, context.profiles) = (resolvedBase, request.variables ?? [:], request.profiles)
        do {
            return try ComposeFile.parse(request.yaml, file: "compose apply", context: context)
        } catch {
            throw .invalidRequestStructure(details: error.description)
        }
    }

    func admit(_ diff: ComposeDiff, _ next: ComposeSpec) async throws(BasaltError) -> ComposeDiff.Order {
        let (bytes, power) = await admission.budget()
        switch diff.admission(previous: spec, next: next, sizes: admission.sizes, budgetBytes: bytes, power: power) {
        case .success(let order): return order
        case .failure(let refusal): throw .invalidRequestStructure(details: "compose apply: the new system does not fit, nothing changed: \(refusal.reason)")
        }
    }

    func restore(_ names: [String]) async {
        for name in names {
            do {
                held[name] = try await load(name, in: spec)
            } catch {
                failures[name] = error.localizedDescription
            }
        }
        if let built = try? await systems(for: spec, held: held, defaultDecisions: nil) { await registry.replace(built) }
    }

    static func cloudID(_ model: ComposeSpec.Model?) -> String? {
        guard case .cloud(_, let id)? = model?.source else { return nil }
        return id
    }

    static func unload(_ held: ComposeHeld?) async {
        switch held {
        case .resident(let orchestrator): await orchestrator.unloadModel()
        case .onDemand(let model): await model.unload()
        case .decision(let engine): await engine.unload()
        case .onDemandDecision(let decider): await decider.unload()
        case .speaker(let loaded): await loaded.synthesizer.unload()
        case .onDemandSpeaker(let speaker): await speaker.unload()
        case .imageGenerator(let generator): await generator.unload()
        case .onDemandImageGenerator(let generator): await generator.unload()
        case .imageDecoder, .cloud, nil: break
        }
    }
}
