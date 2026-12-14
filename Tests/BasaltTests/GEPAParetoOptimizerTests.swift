import ArgumentParser
import Foundation
import Hummingbird
import HTTPTypes
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltHarness
@testable import BasaltServer

@Suite("Native Pareto GEPA Optimizer & CLI")
struct GEPAParetoOptimizerTests {
    @Test("GEPAParetoPool preserves non-dominated specialists, prunes dominated candidates, and selects complementary crossover pairs")
    func paretoPoolDominanceAndCrossover() {
        var pool = GEPAParetoPool(paretoTaskIds: ["t1", "t2", "t3"])
        let seed = GEPACandidateRecord(
            id: "c0", parentIDs: [], sourceOperation: "seed", delta: [:],
            metrics: GEPAEvalMetrics(scoresByTask: ["t1": 0.4, "t2": 0.4, "t3": 0.4], totalTokens: 120), generation: 0
        )
        let dominated = GEPACandidateRecord(
            id: "c_weak", parentIDs: ["c0"], sourceOperation: "mutate", delta: ["CLAUDE.md": "w"],
            metrics: GEPAEvalMetrics(scoresByTask: ["t1": 0.3, "t2": 0.4, "t3": 0.3], totalTokens: 150), generation: 1
        )
        let specialistA = GEPACandidateRecord(
            id: "c_spec_a", parentIDs: ["c0"], sourceOperation: "mutate", delta: ["CLAUDE.md": "a"],
            metrics: GEPAEvalMetrics(scoresByTask: ["t1": 0.95, "t2": 0.3, "t3": 0.4], totalTokens: 110), generation: 2
        )
        let specialistB = GEPACandidateRecord(
            id: "c_spec_b", parentIDs: ["c0"], sourceOperation: "mutate", delta: ["AGENTS.md": "b"],
            metrics: GEPAEvalMetrics(scoresByTask: ["t1": 0.3, "t2": 0.95, "t3": 0.9], totalTokens: 115), generation: 3
        )
        pool.admit(seed)
        pool.admit(dominated)
        pool.admit(specialistA)
        pool.admit(specialistB)

        #expect(!pool.frontierIds.contains("c_weak"))
        #expect(pool.frontierIds.contains("c_spec_a"))
        #expect(pool.frontierIds.contains("c_spec_b"))

        var rng = SplitMix64(seed: 42)
        var picked: Set<String> = []
        for _ in 0 ..< 20 {
            if let item = pool.sampleParent(using: &rng) { picked.insert(item.id) }
        }
        #expect(picked.contains("c_spec_a"))
        #expect(picked.contains("c_spec_b"))

        let pair = pool.selectMergePair(using: &rng)
        #expect(pair != nil)
        #expect(pair?.0.id != pair?.1.id)
    }

    @Test("GEPAParetoScorer sanitizes leak tokens and computes rubric + JSON scores accurately")
    func failureTraceSanitizationAndScoring() {
        let task = GEPATask(
            id: "json-task",
            prompt: "Return structured summary",
            domain: "code",
            split: .pareto,
            requiredTerms: ["alpha"]
        ).withExtras(forbiddenTerms: ["forbid_me"], expectsJSON: true, requiredJSONKeys: ["status"], expected: "secret_gold_phrase")

        let goodResp = GenerationResponse(
            generatedText: #"{"status":"ok","note":"alpha secret_gold_phrase"}"#,
            promptTokens: 20, completionTokens: 12, tokensPerSecond: 30, generationTime: 0.4, timeToFirstToken: 0.1,
            memory: GenerationResponse.MemoryUsage(peakBytes: 1, activeBytes: 1, cacheBytes: 0), finishReason: .stop
        )
        let good = GEPAParetoScorer.scoreResponse(goodResp, task: task, split: .pareto, candidateId: "c1", maxExecutionTokens: 256)
        #expect(good.trace.score > 0.9)
        #expect(good.trace.conforms)
        #expect(good.trace.exactMatch)

        let dirtyTrace = GEPAParetoScorer.sanitizeFailureTrace(
            "<think>internal</think><thought>hidden</thought> Failed due to benchmark_score ground_truth_answer and sk-1234567890abcdef"
        )
        #expect(!dirtyTrace.contains("benchmark_score"))
        #expect(!dirtyTrace.contains("ground_truth_answer"))
        #expect(!dirtyTrace.contains("<think>"))
        #expect(!dirtyTrace.contains("<thought>"))
        #expect(!dirtyTrace.contains("sk-1234567890abcdef"))
    }

    @Test("GEPAOptimizer drives reflective mutation + crossover within maxRollouts and exports BetterTogether rows")
    func gepaEndToEndReflectionAndMerge() async throws {
        let engine = MockInferenceEngine()
        await engine.setResponderForGEPA { req in
            if req.prompt.contains("Reply with one JSON object") {
                if req.prompt.contains("<candidate_edit") {
                    return #" "CLAUDE.md": "Always output VERIFIED and check schema_ok.", ".claude/rules/json.md": "Return JSON with key ok." }, "rationale": "combine specialist fixes"}"#
                }
                if req.prompt.contains("failure_trace") {
                    return #" "CLAUDE.md": "Always output VERIFIED and key ok." }, "rationale": "address failure trace"}"#
                }
                return #" "CLAUDE.md": "Always verify." }, "rationale": "initial polish"}"#
            }
            if req.prompt.contains("CLAUDE.md") && (req.prompt.contains("VERIFIED") || req.prompt.contains("schema_ok")) {
                return #"{"ok": true, "tag": "VERIFIED"}"#
            }
            return "incomplete raw answer"
        }
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "/mock")

        let tasks = [
            GEPATask(id: "tr1", prompt: "Verify unit contract", domain: "code", split: .train, requiredTerms: ["VERIFIED"]).withExtras(expectsJSON: true, requiredJSONKeys: ["ok"]),
            GEPATask(id: "tr2", prompt: "Verify parser contract", domain: "code", split: .train, requiredTerms: ["VERIFIED"]).withExtras(expectsJSON: true, requiredJSONKeys: ["ok"]),
            GEPATask(id: "pa1", prompt: "Check build hygiene", domain: "code", split: .pareto, requiredTerms: ["VERIFIED"]).withExtras(expectsJSON: true, requiredJSONKeys: ["ok"]),
            GEPATask(id: "pa2", prompt: "Check schema output", domain: "code", split: .pareto, requiredTerms: ["VERIFIED"]).withExtras(expectsJSON: true, requiredJSONKeys: ["ok"]),
        ]
        let baseTree = HarnessTree(files: ["CLAUDE.md": "Be careful."])
        let spec = HarnessSurfaceSpec.named("claude")!
        let config = GEPAConfig(maxRollouts: 14, minibatchSize: 2, mergeEvery: 2, seed: 9)
        let libRoot = FileManager.default.temporaryDirectory.appending(component: "gepa-lib-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: libRoot) }

        let result = try await GEPAOptimizer(
            orchestrator: orchestrator,
            spec: spec,
            config: config,
            library: HarnessExperienceLibrary(rootDirectory: libRoot)
        ).optimize(tasks: tasks, base: baseTree)

        #expect(result.rolloutsUsed <= config.maxRollouts)
        #expect(result.meanParetoScore >= 0.9)
        #expect(result.minibatchAccepted >= 1)
        #expect(!result.betterTogetherRows.isEmpty)
        #expect(result.betterTogetherRows[0].messages.count == 3)
        #expect(result.librarySlug != nil)

        let jsonlLines = try result.betterTogetherRows.map { row -> String in
            let obj: [String: Any] = ["id": row.taskId, "messages": row.messages]
            let data = try JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])
            return String(decoding: data, as: UTF8.self)
        }.joined(separator: "\n")
        let parsedRows = try NemotronRowMapper.parseJSONLines(jsonlLines)
        #expect(parsedRows.count == result.betterTogetherRows.count)
    }

    @Test("CLI validation covers GEPA flags, distributed training flags, and cluster worker bind checks")
    func cliValidationChecks() throws {
        let gepaCmd = try HarnessOptimizeCommand.parse([
            ".", "--model", "m", "--mode", "gepa", "--tasks", "/tmp/t.jsonl", "--gepa-rollouts", "12", "--gepa-minibatch", "2", "--seed", "7"
        ])
        #expect(gepaCmd.gepaOptions.mode == .gepa)
        #expect(gepaCmd.gepaOptions.gepaRollouts == 12)

        #expect(throws: (any Error).self) {
            _ = try HarnessOptimizeCommand.parse([".", "--model", "m", "--mode", "gepa"])
        }
        #expect(throws: (any Error).self) {
            _ = try HarnessOptimizeCommand.parse([".", "--model", "m", "--mode", "harness2"])
        }

        let distCmd = try TrainSubcommand.parse([
            "m", "--distributed", "per-fedlora", "--local-workers", "2", "--dataset", "/tmp/d.jsonl"
        ])
        #expect(distCmd.distributedOptions.distributed == .perFedLoRA)
        let shardCmd = try TrainSubcommand.parse([
            "m", "--distributed", "zero2", "--local-workers", "2", "--client-datasets", "/tmp/a.jsonl,/tmp/b.jsonl"
        ])
        #expect(shardCmd.distributedOptions.distributed == .zero2)
        let peerOnlyCmd = try TrainSubcommand.parse([
            "m", "--distributed", "per-fedlora", "--cluster-peers", "w0@http://127.0.0.1:9421,w1@http://127.0.0.1:9422", "--cluster-secret", "secret-key-1234"
        ])
        #expect(peerOnlyCmd.distributedOptions.distributed == .perFedLoRA)
        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse(["m", "--distributed", "zero2", "--local-workers", "1", "--dataset", "/tmp/d.jsonl"])
        }
        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse(["m", "--distributed", "zero2", "--local-workers", "2", "--grpo"])
        }

        #expect(throws: (any Error).self) {
            _ = try ClusterCommand.Worker.parse(["--model", "m", "--bind", "0.0.0.0", "--cluster-secret", "secret-key-1234"])
        }
        let okWorker = try ClusterCommand.Worker.parse([
            "--model", "m", "--bind", "0.0.0.0", "--allow-insecure-wildcard-bind", "--cluster-secret", "secret-key-1234"
        ])
        #expect(okWorker.allowInsecureWildcardBind)
    }

    @Test("GEPAOptimizer terminates cleanly when proposals repeat under cached task evals")
    func gepaTerminatesUnderDuplicateProposalsWithCache() async throws {
        let engine = MockInferenceEngine()
        await engine.setResponderForGEPA { req in
            req.prompt.contains("Reply with one JSON object")
                ? #" "CLAUDE.md": "Always verify duplicate." }, "rationale": "static edit"}"#
                : "plain response missing term"
        }
        let orch = ModelOrchestratorActor(engine: engine)
        try await orch.loadModel(path: "/mock")
        let tasks = [
            GEPATask(id: "t1", prompt: "Check", domain: "ops", split: .train, requiredTerms: ["VERIFIED"]),
            GEPATask(id: "p1", prompt: "Verify", domain: "ops", split: .pareto, requiredTerms: ["VERIFIED"]),
        ]
        let cfg = GEPAConfig(maxRollouts: 20, minibatchSize: 1, mergeEvery: 10, seed: 1)
        let res = try await GEPAOptimizer(orchestrator: orch, spec: HarnessSurfaceSpec.named("claude")!, config: cfg)
            .optimize(tasks: tasks, base: HarnessTree(files: ["CLAUDE.md": "Base."]))
        #expect(res.rolloutsUsed <= cfg.maxRollouts && res.mutationsProposed <= 4)
    }
}

extension MockInferenceEngine {
    func setResponderForGEPA(_ fn: @escaping @Sendable (GenerationRequest) -> String) {
        self.responder = fn
    }
}

@Suite("GEPA & Distributed CLI End-to-End Validation")
struct DistributedAndGEPACLIValidationTests {
    @Test("HarnessOptimizeCommand --mode gepa runs against live REST endpoint and writes Pareto report + BetterTogether JSONL")
    func gepaCommandEndToEndWithLocalREST() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "gepa-cli-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try "Base instruction: state facts clearly and end with OK.\n".write(
            to: dir.appending(component: "CLAUDE.md"), atomically: true, encoding: .utf8
        )
        let tasksURL = dir.appending(component: "tasks.jsonl")
        let tasksText = """
        {"id":"t1","prompt":"Verify status","domain":"ops","requiredTerms":["VERIFIED"]}
        {"id":"t2","prompt":"Check health","domain":"ops","requiredTerms":["VERIFIED"]}
        """
        try tasksText.write(to: tasksURL, atomically: true, encoding: .utf8)

        let router = Router(context: BasicRequestContext.self)
        router.get("/v1/health/ready") { _, _ in
            Response(status: .ok, body: ResponseBody(byteBuffer: ByteBuffer(string: #"{"status":"ready"}"#)))
        }
        router.post("/v1/chat/completions") { request, _ in
            let buf = try await request.body.collect(upTo: 256 * 1024)
            let reqText = String(buffer: buf)
            let content = reqText.contains("targeted edits")
                ? #"<<<FILE: CLAUDE.md>>>\#nAlways output VERIFIED clearly.\n<<<END_FILE>>>"#
                : "Result: VERIFIED cleanly."
            let escaped = String(data: try JSONEncoder().encode(content), encoding: .utf8) ?? "\"VERIFIED\""
            let body = #"{"choices":[{"message":{"role":"assistant","content":\#(escaped)},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5}}"#
            return Response(status: .ok, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: ByteBuffer(string: body)))
        }
        let (portStream, portCont) = AsyncStream.makeStream(of: Int.self)
        let app = Application(
            router: router, server: .http1(), configuration: ApplicationConfiguration(address: .hostname("127.0.0.1", port: 0)),
            onServerRunning: { channel in
                if let port = channel.localAddress?.port {
                    portCont.yield(port)
                    portCont.finish()
                }
            }
        )
        let serverTask = Task { try await app.runService() }
        defer { serverTask.cancel() }
        var it = portStream.makeAsyncIterator()
        let port = try #require(await it.next())

        let reportURL = dir.appending(component: "pareto.json")
        let btURL = dir.appending(component: "bt.jsonl")
        let cmd = try HarnessOptimizeCommand.parse([
            dir.path, "--model", "local-mock", "--no-library", "--mode", "gepa",
            "--tasks", tasksURL.path, "--gepa-rollouts", "4", "--gepa-minibatch", "2", "--gepa-merge-every", "2",
            "--endpoint", "http://127.0.0.1:\(port)", "--pareto-report", reportURL.path, "--then-train", btURL.path,
        ])
        try await cmd.run()
        let reportData = try Data(contentsOf: reportURL)
        let decoded = try JSONDecoder().decode(GEPAOptimizationResult.self, from: reportData)
        #expect(decoded.rolloutsUsed >= 2)
        let btText = try String(contentsOf: btURL, encoding: .utf8)
        #expect(btText.contains(#""messages""#))
    }

    @Test("DistributedTrainingOptions and ClusterCommand.Worker validate topologies, configs, and credentials")
    func distributedAndWorkerCLIValidationMatrix() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "dist-cli-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let identity = try ClusterFrameAuth.NodeIdentity.generate(peerId: "w0")
        let peer = try ClusterPeerEndpoint(peerId: "w0", scheme: "http", host: "127.0.0.1", port: 9421)
        let cfg = ClusterNodeConfig(
            peerId: "w0", bindHost: "127.0.0.1", port: 9421, secret: "super-secret-cluster-psk-2026", identity: identity, peers: [peer]
        )
        let cfgURL = dir.appending(component: "cluster.json")
        try ClusterCommand.saveConfig(cfg, to: cfgURL)

        let trainPeerCmd = try TrainSubcommand.parse([
            "m", "--distributed", "diloco", "--cluster-config", cfgURL.path, "--dataset", "/tmp/d.jsonl",
            "--diloco-inner-steps", "4", "--powersgd-rank", "2", "--fed-prox-mu", "0.05", "--fedmed-alpha", "0.3",
        ])
        let built = try trainPeerCmd.distributedOptions.buildRequest(
            modelPath: "/tmp/model", corpusTemplate: trainPeerCmd.buildCorpusRequest(dataset: "/tmp/d.jsonl", method: nil, effectiveLR: 1e-4, outputPath: nil, applyOverlay: false)
        )
        #expect(built.mode == .diloco && built.peerEndpoints.count == 1 && built.powerSGDRank == 2)

        let envPeers = try trainPeerCmd.distributedOptions.resolvePeersAndSecret(env: ["BASALT_CLUSTER_SECRET": "env-cluster-secret-2026"])
        #expect(envPeers.secret == "env-cluster-secret-2026")

        let okWorker = try ClusterCommand.Worker.parse(["--model", "m", "--config", cfgURL.path, "--fed-mode", "fedmed-lora", "--fedmed-alpha", "0.4"])
        #expect(okWorker.fedMedAlpha == 0.4)

        let badArgs: [[String]] = [
            ["m", "--distributed", "zero2", "--local-workers", "2", "--cluster-peers", "w0@http://127.0.0.1:9421", "--dataset", "/tmp/d.jsonl"],
            ["m", "--distributed", "zero2", "--local-workers", "2", "--dataset", "/tmp/d.jsonl", "--client-datasets", "/tmp/a.jsonl"],
            ["m", "--distributed", "zero2", "--local-workers", "2", "--dataset", "/tmp/d.jsonl", "--diloco-nesterov", "1.2"],
            ["m", "--distributed", "zero2", "--local-workers", "2", "--dataset", "/tmp/d.jsonl", "--moe-experts", "2"],
            ["m", "--distributed", "zero2", "--local-workers", "2", "--dataset", "/tmp/d.jsonl", "--qad"],
            ["m", "--distributed", "zero2", "--local-workers", "2", "--dataset", "/tmp/d.jsonl", "--full-rank"],
            ["m", "--local-workers", "2", "--dataset", "/tmp/d.jsonl"],
        ]
        for args in badArgs {
            #expect(throws: (any Error).self) { _ = try TrainSubcommand.parse(args) }
        }
        #expect(throws: (any Error).self) { _ = try ClusterCommand.Worker.parse(["--model", "m", "--port", "70000", "--cluster-secret", "secret-1234567890"]) }
        #expect(throws: (any Error).self) { _ = try ClusterCommand.Worker.parse(["--model", "m", "--fed-mode", "bad", "--cluster-secret", "secret-1234567890"]) }
        #expect(throws: (any Error).self) { _ = try HarnessOptimizeCommand.parse([".", "--model", "m", "--mode", "gepa", "--tasks", "/tmp/t.jsonl", "--endpoint", "ftp://bad"]) }
        #expect(throws: (any Error).self) { _ = try HarnessOptimizeCommand.parse([".", "--model", "m", "--mode", "gepa", "--tasks", "/tmp/t.jsonl", "--gepa-rollouts", "0"]) }
    }
}

@Suite("RemoteRESTInferenceEngine & OpenAI Assistant Prefix")
struct RemoteRESTInferenceEngineTests {
    @Test("RemoteRESTInferenceEngine runs live OpenAI-compatible completions over localhost HTTP")
    func remoteRESTEngineConnectsToLiveServer() async throws {
        let router = Router(context: BasicRequestContext.self)
        router.get("/v1/health/ready") { _, _ in
            Response(status: .ok, body: ResponseBody(byteBuffer: ByteBuffer(string: #"{"status":"ready"}"#)))
        }
        router.post("/v1/chat/completions") { request, _ in
            let buf = try await request.body.collect(upTo: 256 * 1024)
            let decoded = try ChatRequestFastReader.read(buf)
            let okPrefix = decoded.dto.assistantPrefix == #"{"files": {"#
            let body = okPrefix
                ? #"{"choices":[{"message":{"role":"assistant","content":"VERIFIED remote"},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":4}}"#
                : #"{"choices":[{"message":{"role":"assistant","content":"missing prefix"},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":4}}"#
            return Response(status: .ok, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: ByteBuffer(string: body)))
        }
        let (portStream, portCont) = AsyncStream.makeStream(of: Int.self)
        let app = Application(
            router: router,
            server: .http1(),
            configuration: ApplicationConfiguration(address: .hostname("127.0.0.1", port: 0)),
            onServerRunning: { channel in
                if let port = channel.localAddress?.port {
                    portCont.yield(port)
                    portCont.finish()
                }
            }
        )
        let task = Task { try await app.runService() }
        defer { task.cancel() }
        var it = portStream.makeAsyncIterator()
        let port = try #require(await it.next())

        let engine = RemoteRESTInferenceEngine(endpoint: try #require(URL(string: "http://127.0.0.1:\(port)/v1")), modelName: "test-model")
        let orch = ModelOrchestratorActor(engine: engine)
        try await orch.loadModel(path: "test-model")
        var req = GenerationRequest(prompt: "hi", maxTokens: 32)
        req.assistantPrefix = #"{"files": {"#
        let reply = try await orch.generate(request: req)
        #expect(reply.generatedText == "VERIFIED remote")
        #expect(reply.completionTokens == 4)

        let fallbackRouter = Router(context: BasicRequestContext.self)
        fallbackRouter.get("/health/ready") { _, _ in
            Response(status: .ok, body: ResponseBody(byteBuffer: ByteBuffer(string: #"{"status":"ready"}"#)))
        }
        let (fbStream, fbCont) = AsyncStream.makeStream(of: Int.self)
        let fbApp = Application(
            router: fallbackRouter, server: .http1(), configuration: ApplicationConfiguration(address: .hostname("127.0.0.1", port: 0)),
            onServerRunning: { ch in
                if let p = ch.localAddress?.port { fbCont.yield(p); fbCont.finish() }
            }
        )
        let fbTask = Task { try await fbApp.runService() }
        defer { fbTask.cancel() }
        var fbIt = fbStream.makeAsyncIterator()
        let fbPort = try #require(await fbIt.next())
        let fbEngine = RemoteRESTInferenceEngine(endpoint: try #require(URL(string: "http://127.0.0.1:\(fbPort)")), modelName: "m")
        try await fbEngine.load(modelPath: "m")
        #expect(await fbEngine.isLoaded)
    }
}
