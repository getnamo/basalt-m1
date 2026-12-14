import Foundation
import BasaltCore
import BasaltInference
import BasaltServer

struct ComposeBoot<Orchestrator: ModelOrchestrating>: Sendable {
    let config: ServerConfig
    let engine: MLXInferenceEngine
    let orchestrator: Orchestrator
    let chatPath: String
}

extension ServeCommand {
    func runComposed(_ spec: ComposeSpec, _ boot: ComposeBoot<some ModelOrchestrating>) async throws {
        let memory = noMemoryCoordinator ? nil : MemoryCoordinator()
        let launch = try await composedLaunch(spec, boot, memory: memory)
        var launchTransferred = false
        defer {
            if !launchTransferred {
                await withTaskCancellationShield {
                    await launch.duplexSpeech?.unload()
                }
            }
        }
        try await prepare(boot.orchestrator, virtualKeys: boot.config.virtualKeys, memory: memory)
        log("REST → http://\(boot.config.host):\(boot.config.restPort); the models load after the bind, GET /v1/health/ready says when they are ready")
        defer { ComposeRecord.remove(spec.name) }
        launchTransferred = true
        try await Self.runServers(launch, orchestrator: boot.orchestrator)
    }

    func composedLaunch(
        _ spec: ComposeSpec,
        _ boot: ComposeBoot<some ModelOrchestrating>,
        memory: MemoryCoordinator? = nil
    ) async throws -> ServerLaunch {
        let embeddings = try await loadEmbeddings()
        let explicitSpeech = try await loadSpeechSynthesizer(gate: boot.orchestrator.gate, memory: memory)
        let explicitDuplex = try await loadDuplexSpeechProvider()
        var duplexTransferred = false
        defer {
            if !duplexTransferred {
                await withTaskCancellationShield {
                    await explicitDuplex?.unload()
                }
            }
        }
        let explicitImage = try await loadImageSynthesizer(gate: boot.orchestrator.gate)
        let explicitVideo = try await loadVideoSynthesizer()
        let slot = ComposeSlot(spec: spec, cloudGate: cloudGate(spec)) { [self] model in ProcessInfo.processInfo.environment[model?.apiKeyEnv ?? decision.keyEnvironment] ?? "" }
        let file = pipeline.compose ?? ""
        let filter = try mcpOptions.toolFilter()
        let launch = ServerLaunch(
            config: boot.config, startREST: true, mcpServer: nil, embeddings: BesideDecodeEmbeddingEngine.serving(embeddings, besideDecode: false),
            pipelines: slot.registry, compose: slot.control,
            statsInterval: stats ? min(max(1, statsInterval), 86_400) : nil, canaryInterval: canaryMinutes.map { .seconds($0 * 60) },
            announceReady: network.announceReady,
            onBind: { port in Self.recordBind(spec.name, port: port, file: file) },
            startup: { [self] in try await startComposed(spec, boot, embeddings: embeddings, slot: slot, memory: memory, duplexSpeech: explicitDuplex) },
            speechSynthesizer: explicitSpeech,
            duplexSpeech: explicitDuplex,
            imageSynthesizer: explicitImage,
            videoSynthesizer: explicitVideo,
            researchTools: researchTools,
            toolFilter: filter)
        duplexTransferred = true
        return launch
    }

    func startComposed(
        _ spec: ComposeSpec,
        _ boot: ComposeBoot<some ModelOrchestrating>,
        embeddings: (any EmbeddingEngine)?,
        slot: ComposeSlot,
        memory: MemoryCoordinator? = nil,
        duplexSpeech: (any DuplexSpeechProvider)? = nil
    ) async throws {
        var completed = false
        defer {
            if !completed {
                await withTaskCancellationShield {
                    await duplexSpeech?.unload()
                    await slot.registry.system(ComposeSpec.defaultPipeline)?.duplexSpeech?.unload()
                }
            }
        }
        let loadedDecisions = try await loadDecisions(chat: boot.engine, chatPath: boot.chatPath)
        let perceivePaths = try await pipelinePerceivePaths()
        let plan = try await admitComputePlan(chatPath: boot.chatPath, embeddings: embeddings, decisions: loadedDecisions, perceive: perceivePaths)
        let besideDecode = !plan.degraded
        await slot.events.emit("loading", model: spec.answer, boot.chatPath)
        try await load(boot.orchestrator, from: boot.chatPath)
        await slot.events.emit("ready", model: spec.answer, boot.chatPath)
        let stages = try await loadPipelineStages(perceivePaths, plan: plan)
        var start = ComposeStart(chat: boot.orchestrator, decider: loadedDecisions, decisions: nil, cloudGate: slot.cloudGate, startup: stages, besideDecode: besideDecode)
        (start.registry, start.events) = (slot.registry, slot.events)
        let host = try await composeHost(spec, start: start, engine: boot.engine, chatPath: boot.chatPath, memory: memory)
        await host.probe(spec.models.keys.sorted(), in: spec)
        for (name, failure) in await host.failures.sorted(by: { $0.key < $1.key }) { log("\(red("[error]")) \(name): \(failure)") }
        await slot.started(host)
        completed = true
        await slot.events.emit("up", "every model is loaded and probed")
        log("Compose \(bold(spec.name)) is up; GET /v1/health/ready says whether every model passed its startup probe")
    }

    static func recordBind(_ name: String, port: Int, file: String) {
        do {
            _ = try ComposeRecord.write(name: name, port: port, file: file)
        } catch {
            fputs("[compose] could not write the run record for \(name): \(error.localizedDescription)\n", stderr)
        }
    }

    func prepare(_ orchestrator: any ModelOrchestrating, virtualKeys: [VirtualKey], memory: MemoryCoordinator? = nil) async throws {
        if !noMemoryCoordinator { await orchestrator.coordinateMemory(with: memory ?? MemoryCoordinator()) }
        if !noThermalPolicy { await orchestrator.coordinateThermal() }
        await experimental.attachMediaFallbacks(to: orchestrator)
        try await attachCloudFallback(to: orchestrator, virtualKeys: virtualKeys)
    }
}
