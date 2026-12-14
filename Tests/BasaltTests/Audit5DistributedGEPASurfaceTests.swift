import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import Synchronization
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltHarness
@testable import BasaltInference
@testable import BasaltServer

@Suite("Audit-5 Distributed Cluster Security & Integrity")
struct Audit5DistributedRegressionTests {
    @Test("ClusterFrameAuth enforces min secret length, nonce bounds, canonical transcripts, and bounded nonce FIFO eviction")
    func authSecretMinLengthNoncesAndTranscripts() throws {
        #expect(throws: ClusterError.emptySecret) {
            _ = try ClusterFrameAuth.validateSecret("   ")
        }
        #expect(throws: ClusterError.self) {
            _ = try ClusterFrameAuth.validateSecret("short")
        }
        let validPSK = try ClusterFrameAuth.validateSecret("12345678")
        #expect(validPSK.count == 8)

        let coord = try ClusterFrameAuth.NodeIdentity.generate(peerId: "coord")
        let worker = try ClusterFrameAuth.NodeIdentity.generate(peerId: "worker-0")
        let shortNonce = Data(repeating: 0x11, count: 8)
        let hugeNonce = Data(repeating: 0x22, count: 256)
        #expect(throws: ClusterError.self) {
            _ = try ClusterFrameAuth.makeChallenge(runId: "r", challenger: coord, secret: "super-secret-key", nonce: shortNonce)
        }
        #expect(throws: ClusterError.self) {
            _ = try ClusterFrameAuth.makeChallenge(runId: "r", challenger: coord, secret: "super-secret-key", nonce: hugeNonce)
        }

        let chalA = try ClusterFrameAuth.makeChallenge(
            runId: "run\0a", challenger: coord, secret: "super-secret-key", nonce: Data(repeating: 0xAA, count: 16)
        )
        let tamperedRun = ClusterFrameAuth.HandshakeChallenge(
            runId: "run", challengerId: "a\0coord", nonce: chalA.nonce, publicKey: chalA.publicKey, mac: chalA.mac
        )
        #expect(throws: ClusterError.macMismatch) {
            _ = try ClusterFrameAuth.acceptChallenge(tamperedRun, responder: worker, secret: "super-secret-key")
        }

        var cache = ClusterFrameAuth.BoundedNonceCache(capacity: 3)
        let n1 = Data([1]), n2 = Data([2]), n3 = Data([3]), n4 = Data([4])
        let insertedFirst = cache.insert(n1)
        let insertedDuplicate = cache.insert(n1)
        let insertedSecond = cache.insert(n2)
        let insertedThird = cache.insert(n3)
        let insertedFourth = cache.insert(n4)
        #expect(insertedFirst && !insertedDuplicate && insertedSecond && insertedThird && insertedFourth)
        #expect(!cache.contains(n1))
        #expect(cache.contains(n2) && cache.contains(n4))
    }

    @Test("Cluster worker rejects mismatched tensor shapes across sync, ZeRO-2, DiLoCo, and Per-FedLoRA instead of crashing")
    func workerRejectsMismatchedTensorShapes() throws {
        let seed = try DistributedTestFixtures.prepareTinyAdapterModel(.qwen3Small, rank: 4)
        let firstKey = try #require(seed.shapes.keys.sorted().first { $0.hasSuffix(".lora_a") })
        let wrongTensor = SerializedTensor.fromFloats([1, 2, 3], shape: [1, 3])
        let ctx = ClusterWorkerExecutionContext(
            peerId: "w0",
            params: seed.params,
            shapes: seed.shapes,
            fallbackBatches: [[1, 2, 3, 4]]
        )
        var ef: [String: EF21ResidualState] = [:]

        #expect(throws: ClusterError.self) {
            _ = try ClusterWorkerComputeMath.executeOnModel(
                model: seed.model,
                request: .syncSharedParameters(federatedMode: nil, parameters: [firstKey: wrongTensor]),
                context: ctx,
                efByKey: &ef
            )
        }
        #expect(throws: ClusterError.self) {
            _ = try ClusterWorkerComputeMath.executeOnModel(
                model: seed.model,
                request: .perFedLoRARound(
                    round: 0,
                    config: PerFedLoRAConfig(mode: .perFedLoRA, rounds: 1, innerSteps: 1, powerSGDRank: 0),
                    learningRate: 1e-3,
                    tokenBatches: [[1, 2, 3, 4]],
                    sharedParameters: [firstKey: wrongTensor]
                ),
                context: ctx,
                efByKey: &ef
            )
        }
        #expect(throws: ClusterError.self) {
            _ = try ClusterWorkerComputeMath.executeOnModel(
                model: seed.model,
                request: .dilocoInnerRound(
                    round: 0, innerSteps: 1, learningRate: 1e-3,
                    tokenBatches: [[1, 2, 3, 4]], globalParameters: [firstKey: wrongTensor], powerSGDRank: 0
                ),
                context: ctx,
                efByKey: &ef
            )
        }
    }

    @Test("Federated mixed PowerSGD/raw wire responses preserve deltas and reject malformed PowerSGD packets cleanly")
    func mixedPowerSGDFederatedAndInvalidPackets() throws {
        let key = "model.layers.0.self_attn.q_proj.lora_a"
        let key2 = "model.layers.0.self_attn.k_proj.lora_a"
        let anchor: [String: [Float]] = [
            key: [Float](repeating: 2.0, count: 16),
            key2: [Float](repeating: 3.0, count: 16),
        ]
        let shapes: [String: [Int]] = [key: [4, 4], key2: [4, 4]]
        var warmQ: [Float] = []
        let delta = [Float](repeating: 1.0, count: 16)
        let pkt = PowerSGDCompressor.compress(matrix: delta, rows: 4, cols: 4, rank: 4, warmQ: &warmQ)
        let resp = ClusterWorkResponse.perFedLoRARound(
            sharedParameters: [key2: SerializedTensor.fromFloats([Float](repeating: 5.0, count: 16), shape: [4, 4])],
            powerSGDPackets: [key: pkt],
            shapes: shapes,
            telemetry: DistributedWorkerTelemetry(peerId: "p0", stepDurationSeconds: 0.1, meanLoss: 1.0, sampleCount: 4)
        )
        var telemetryMap: [String: PeerStepTelemetry] = [:]
        let collected = try DistributedWireCodec.collectFederatedResponses(
            ["p0": resp], mode: .perFedLoRA, telemetryMap: &telemetryMap
        )
        var agg = PerFedLoRAAggregator()
        let result = try agg.aggregate(
            globalAnchor: anchor,
            shapes: shapes,
            contributions: collected.contributions,
            config: PerFedLoRAConfig(mode: .perFedLoRA, rounds: 1, innerSteps: 1, powerSGDRank: 2)
        )
        let mergedKey = try #require(result.updatedGlobal[key])
        let mergedKey2 = try #require(result.updatedGlobal[key2])
        #expect(abs(mergedKey[0] - 3.0) < 0.05)
        #expect(abs(mergedKey2[0] - 5.0) < 1e-4)

        let badPacket = PowerSGDLowRankPacket(rows: 4, cols: 4, rank: 2, leftP: [1.0], rightQ: [])
        #expect(!badPacket.hasValidShape)
        #expect(PowerSGDCompressor.decompress(badPacket).isEmpty)
        let badResp = ClusterWorkResponse.dilocoInnerRound(
            pseudoGradients: [:],
            powerSGDPackets: [key: badPacket],
            telemetry: DistributedWorkerTelemetry(peerId: "p0", stepDurationSeconds: 0.1, meanLoss: 1.0, sampleCount: 1)
        )
        #expect(throws: ClusterError.self) {
            _ = try DistributedWireCodec.collectDiLoCoResponses(["p0": badResp], telemetryMap: &telemetryMap)
        }
    }

    @Test("ZeRO-2 shards, federated export paths, endpoints, and VeRA merger reject truncated or unsafe inputs")
    func zero2BoundsTraversalAndVeRADimChecks() throws {
        let plan = ZeRO2PartitionPlan.build(parameterShapes: [(key: "w", shape: [2, 4])], worldSize: 2)
        let reduced = ZeRO2CollectiveCore.reduceScatterGradients(
            rankGradients: [(microbatchCount: 2, grads: ["w": [1.0, 2.0]])],
            plan: plan
        )
        #expect(reduced[0]?.first?.count == 4)

        var shard = ZeRO2RankOptimizerShard(rank: 0, plan: plan)
        let updates = shard.stepOwnedSlices(
            currentParams: ["w": [Float](repeating: 1.0, count: 8)],
            scatteredGrads: [[1.0]],
            config: ZeRO2AdamWConfig()
        )
        #expect(updates.isEmpty)

        #expect(throws: ClusterError.self) {
            _ = try ClusterPeerEndpoint(peerId: "../escape", scheme: "http", host: "127.0.0.1", port: 9420)
        }
        let tempDir = FileManager.default.temporaryDirectory.appending(component: "fed-trav-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let topo = try DistributedTestFixtures.makeTopology(runId: "trav", peerIds: ["w0"])
        var spec = DistributedTrainSpec(mode: .perFedLoRA, topology: topo, secret: "super-secret-key")
        spec.outputDirectory = tempDir
        #expect(throws: ClusterError.self) {
            _ = try DistributedAdapterExport.persistFederated(
                shared: ["a": [1, 2]],
                initial: ["a": [1, 2]],
                shapes: ["a": [1, 2]],
                clientParamsByPeer: ["../evil": ["a": [1, 2]]],
                config: PerFedLoRAConfig(),
                spec: spec
            )
        }

        let op = BasisWeightOp.vera(
            lambdaD: MLXArray([Float](repeating: 0.1, count: 8), [8]),
            lambdaB: MLXArray([Float](repeating: 0.1, count: 4), [4]),
            sharedA: MLXArray([Float](repeating: 0.1, count: 16), [4, 4]),
            sharedB: MLXArray([Float](repeating: 0.1, count: 16), [4, 4]),
            scale: 1.0
        )
        #expect(throws: WeightConverter.Failure.self) {
            _ = try op.apply(to: MLXArray([Float](repeating: 1.0, count: 16), [4, 4]), layer: "q_proj")
        }
    }
}

@Suite("Audit-5 Pareto GEPA & Remote REST Engine")
struct Audit5GEPARegressionTests {
    @Test("GEPA discards rejected merge/mutation caches, blocks partial Pareto admissions, and rejects length-truncated JSON")
    func gepaCacheCleanupPartialParetoAndTruncation() async throws {
        let step = Mutex(0)
        let host = StubURLProtocol.host { request, body in
            let idx = step.withLock { v -> Int in v += 1; return v }
            if request.url?.path.hasSuffix("/health/ready") == true {
                return (200, [:], Data(#"{"status":"ready"}"#.utf8))
            }
            let rawBody = body.map { String(decoding: $0, as: UTF8.self) } ?? ""
            if rawBody.contains("Reply with one JSON object") {
                if idx <= 4 {
                    let truncated = #" "CLAUDE.md": "Always output VERIFIED truncated"#
                    let esc = String(data: try! JSONEncoder().encode(truncated), encoding: .utf8) ?? "\"\""
                    let json = #"{"choices":[{"message":{"role":"assistant","content":\#(esc)},"finish_reason":"length"}],"usage":{"prompt_tokens":10,"completion_tokens":5}}"#
                    return (200, ["Content-Type": "application/json"], Data(json.utf8))
                }
                let edit = #" "CLAUDE.md": "Candidate edit \#(idx): output VERIFIED." }, "rationale": "valid""#
                let esc = String(data: try! JSONEncoder().encode(edit), encoding: .utf8) ?? "\"\""
                let json = #"{"choices":[{"message":{"role":"assistant","content":\#(esc)},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5}}"#
                return (200, ["Content-Type": "application/json"], Data(json.utf8))
            }
            let reply = rawBody.contains("Candidate edit") ? "bad output missing key" : "ok"
            let esc = String(data: try! JSONEncoder().encode(reply), encoding: .utf8) ?? "\"ok\""
            let json = #"{"choices":[{"message":{"role":"assistant","content":\#(esc)},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":4}}"#
            return (200, ["Content-Type": "application/json"], Data(json.utf8))
        }
        let remote = RemoteRESTInferenceEngine(
            endpoint: URL(string: "https://\(host)")!, modelName: "test", sessionConfiguration: StubURLProtocol.configuration
        )
        let orch = ModelOrchestratorActor(engine: remote)
        try await orch.loadModel(path: "/mock")
        defer { await orch.shutdown() }

        let tasks = [
            GEPATask(id: "tr1", prompt: "Train 1", domain: "ops", split: .train, requiredTerms: ["VERIFIED"]),
            GEPATask(id: "p1", prompt: "Pareto 1", domain: "ops", split: .pareto, requiredTerms: ["VERIFIED"]),
            GEPATask(id: "p2", prompt: "Pareto 2", domain: "ops", split: .pareto, requiredTerms: ["VERIFIED"]),
            GEPATask(id: "p3", prompt: "Pareto 3", domain: "ops", split: .pareto, requiredTerms: ["VERIFIED"]),
        ]
        let cfg = GEPAConfig(maxRollouts: 6, minibatchSize: 1, mergeEvery: 10, seed: 42)
        let result = try await GEPAOptimizer(
            orchestrator: orch, spec: HarnessSurfaceSpec.named("claude")!, config: cfg
        ).optimize(tasks: tasks, base: HarnessTree(files: ["CLAUDE.md": "Base"]))

        #expect(result.bestCandidateId == "c0")
        #expect(result.frontier.allSatisfy { $0.scoresByTask.count == 3 })
    }

    @Test("GEPA discards rejected merge cache before reusing generation id on subsequent mutation")
    func rejectedMergeDoesNotPolluteNextCandidateCache() async throws {
        let proposals = Mutex(0)
        let engine = MockInferenceEngine()
        await engine.setResponderForGEPA { req in
            if req.prompt.contains("Reply with one JSON object") {
                let n = proposals.withLock { v -> Int in v += 1; return v }
                if req.prompt.contains("<candidate_edit") {
                    return #" "CLAUDE.md": "Bad merge edit." }, "rationale": "bad merge""#
                }
                if n == 1 {
                    return #" "CLAUDE.md": "Spec A only: output ALPHA." }, "rationale": "spec a""#
                }
                return #" "CLAUDE.md": "Final c2 edit: output ALPHA and BETA." }, "rationale": "fix both""#
            }
            if req.prompt.contains("Spec A only") {
                return (req.prompt.contains("Train 1") || req.prompt.contains("Pareto 1")) ? "ALPHA" : "miss"
            }
            if req.prompt.contains("Bad merge edit") {
                return "REJECTED_STALE_DELIVERABLE"
            }
            if req.prompt.contains("Final c2 edit") {
                return "ALPHA BETA"
            }
            return req.prompt.contains("Pareto 2") ? "BETA" : "miss"
        }
        let orch = ModelOrchestratorActor(engine: engine)
        try await orch.loadModel(path: "/mock")
        defer { await orch.shutdown() }

        let tasks = [
            GEPATask(id: "tr1", prompt: "Train 1", domain: "ops", split: .train, requiredTerms: ["ALPHA"]),
            GEPATask(id: "p1", prompt: "Pareto 1", domain: "ops", split: .pareto, requiredTerms: ["ALPHA"]),
            GEPATask(id: "p2", prompt: "Pareto 2", domain: "ops", split: .pareto, requiredTerms: ["BETA"]),
        ]
        let cfg = GEPAConfig(maxRollouts: 24, minibatchSize: 1, mergeEvery: 2, seed: 42)
        let result = try await GEPAOptimizer(
            orchestrator: orch, spec: HarnessSurfaceSpec.named("claude")!, config: cfg
        ).optimize(tasks: tasks, base: HarnessTree(files: ["CLAUDE.md": "Base only"]))

        #expect(result.mergesAttempted >= 1 && result.mergesAccepted == 0)
        #expect(result.meanParetoScore >= 0.9)
        #expect(result.betterTogetherRows.allSatisfy { row in
            !(row.messages.last?["content"] ?? "").contains("REJECTED_STALE_DELIVERABLE")
        })
    }

    @Test("GEPAParetoPool prevents epsilon dominance inversion and GEPAOptimizer deduplicates identical task IDs")
    func paretoDominanceTieBreakAndTaskDeduplication() throws {
        var pool = GEPAParetoPool(paretoTaskIds: ["t1", "t2"])
        let slightlyWorse = GEPACandidateRecord(
            id: "c0", parentIDs: [], sourceOperation: "seed", delta: [:],
            metrics: GEPAEvalMetrics(scoresByTask: ["t1": 0.8000000000, "t2": 0.8000000000], totalTokens: 50), generation: 0
        )
        let slightlyBetter = GEPACandidateRecord(
            id: "c1", parentIDs: ["c0"], sourceOperation: "mutate", delta: ["CLAUDE.md": "x"],
            metrics: GEPAEvalMetrics(scoresByTask: ["t1": 0.8000000005, "t2": 0.8000000005], totalTokens: 100), generation: 1
        )
        pool.admit(slightlyWorse)
        pool.admit(slightlyBetter)
        #expect(pool.frontierIds.contains("c1"))

        let dups = GEPAOptimizer.deduplicateTaskIds([
            GEPATask(id: "same", prompt: "A"),
            GEPATask(id: "same", prompt: "B"),
            GEPATask(id: "same", prompt: "C"),
        ])
        #expect(dups.map(\.id) == ["same", "same-2", "same-3"])
    }

    @Test("RemoteRESTInferenceEngine forwards multi-turn messages, includes HTTP error body, and CLI validates endpoint host")
    func remoteRESTMessagesErrorDetailAndCLIHostValidation() async throws {
        let host = StubURLProtocol.host { request, _ in
            if request.url?.path.hasSuffix("/health/ready") == true {
                return (200, [:], Data(#"{"status":"ready"}"#.utf8))
            }
            return (502, [:], Data("upstream gateway offline".utf8))
        }
        let remote = RemoteRESTInferenceEngine(
            endpoint: URL(string: "https://\(host)")!, modelName: "m", sessionConfiguration: StubURLProtocol.configuration
        )
        try await remote.load(modelPath: "m")
        let req = GenerationRequest(
            prompt: "ignored",
            maxTokens: 32,
            temperature: 0,
            messages: [
                ChatMessageInput(role: .system, text: "sys rules"),
                ChatMessageInput(role: .user, text: "hello"),
            ]
        )
        do {
            _ = try await remote.generate(request: req)
            Issue.record("expected HTTP 502 error")
        } catch {
            let desc = error.localizedDescription
            #expect(desc.contains("502") && desc.contains("upstream gateway offline"))
        }
        let captured = try #require(StubURLProtocol.requests(for: host).last?.1)
        let payload = try #require(try JSONSerialization.jsonObject(with: captured) as? [String: Any])
        let msgs = try #require(payload["messages"] as? [[String: String]])
        #expect(msgs.count == 2 && msgs[0]["role"] == "system" && msgs[1]["content"] == "hello")

        #expect(throws: (any Error).self) {
            _ = try HarnessOptimizeCommand.parse([".", "--model", "m", "--mode", "gepa", "--task", "t", "--endpoint", "http://"])
        }
        let ok = try HarnessOptimizeCommand.parse([
            ".", "--model", "m", "--mode", "gepa", "--task", "t", "--expects-json", "--proposer-max-tokens", "2048",
        ])
        #expect(ok.expectsJSON && ok.proposerMaxTokens == 2048)
    }
}

@Suite("Audit-5 #546 CLI, Compose & MCP Surface Parity")
struct Audit5SurfaceParityRegressionTests {
    @Test("CLI help strings, basis/QA-LoRA conflicts, full-rank exclusions, and distributed checks align across commands")
    func cliValidationAndHelpStrings() throws {
        let convertHelp = ConvertSubcommand.helpMessage()
        #expect(convertHelp.contains("FourierFT") && convertHelp.contains("VeRA") && convertHelp.contains("WaveFT"))
        #expect(TrainSubcommand.configuration.abstract.contains("QA-LoRA"))
        #expect(ComposeCommand.Train.configuration.abstract.contains("QA-LoRA"))

        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse(["m", "--dataset", "d.jsonl", "--adapter-method", "lora", "--fourierft-n", "512"])
        }
        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse(["m", "--dataset", "d.jsonl", "--waveft-wavelet", "db2"])
        }
        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse(["m", "--dataset", "d.jsonl", "--adapter-method", "fourierft", "--lora-alpha", "16"])
        }
        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse(["m", "--dataset", "d.jsonl", "--adapter-method", "lora", "--qalora-group-size", "32"])
        }
        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse(["m", "--dataset", "d.jsonl", "--full-rank", "--fourierft-n", "512"])
        }
        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse(["m", "--dataset", "d.jsonl", "--full-rank", "--prefix-length", "12"])
        }
        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse(["m", "--distributed", "zero2", "--local-workers", "2", "--dataset", "d.jsonl", "--adapter-method", "oft"])
        }
        #expect(throws: (any Error).self) {
            _ = try DistillSubcommand.parse([
                "m", "--prompts", "p.jsonl", "--teacher-url", "https://api.example.com/v1", "--teacher-model", "gpt-4o", "--fourierft-n", "512",
            ])
        }
    }

    @Test("Compose v2 schema and parser support QA-LoRA, Q-GaLore diagnostics, and reject mismatched adapter flags")
    func composeSchemaAndParserParity() throws {
        let keys = ComposeSchema.keys("compose_adapter")
        #expect(keys.contains("qalora_group_size"))
        let yaml = """
        version: 2
        name: parity
        models:
          base:
            source: mlx-community/test
        adapters:
          qa:
            base: base
            method: qalora
            rank: 8
            qalora_group_size: 32
            lora_alpha: 16
            optimizer: qgalore
            corpus:
              source: ./d.jsonl
        pipeline:
          answer: base
        """
        let spec = try ComposeFile.parse(yaml, file: "/tmp/basalt-compose.yml")
        let qa = try #require(spec.adapters["qa"])
        #expect(qa.method == .qalora(rank: 8, groupSize: 32, scale: 2.0))
        #expect(qa.optimizer == .qgalore)

        let badYAML = """
        version: 2
        name: bad-scale
        models:
          base:
            source: mlx-community/test
        adapters:
          f:
            base: base
            method: fourierft
            lora_alpha: 16
            corpus:
              source: ./d.jsonl
        pipeline:
          answer: base
        """
        #expect(throws: ServeConfigError.self) {
            _ = try ComposeFile.parse(badYAML, file: "/tmp/bad-compose.yml")
        }
    }

    @Test("MCP schema and parser cover qalora, ia3Targets, all alternative bases, and enforce scale compatibility")
    func mcpSchemaAndArgumentParity() throws {
        let props = ResearchTool.adapterMethodProperties
        let methodSpec = try #require(props["adapterMethod"] as? [String: Any])
        let allowed = try #require(methodSpec["enum"] as? [String])
        #expect(allowed.contains("qalora") && allowed.contains("fourierft") && allowed.contains("ia3"))
        for requiredKey in [
            "qaloraGroupSize", "ia3Targets", "basisSeed", "adapterScale", "veraRank", "veraDInitial",
            "fourierftN", "roraRankPower", "roraGamma", "lrloraKnots", "bitfitMode",
            "sparseCount", "sparseRatio", "shiraMask", "waveftWavelet", "fishmaskSamples",
            "l0Weight", "hiraAllowAllLayers", "diffPruningAllowAllLayers",
        ] {
            #expect(props[requiredKey] != nil, "MCP schema missing \(requiredKey)")
        }

        let qa = try AdapterMethod.fromMCP(["adapterMethod": "qalora", "qaloraGroupSize": 32, "loraAlpha": 16], fallbackRank: 8)
        #expect(qa == .qalora(rank: 8, groupSize: 32, scale: 2.0))

        let vera = try AdapterMethod.fromMCP(["veraRank": 64, "veraDInitial": 0.25], fallbackRank: 8)
        #expect(vera == .vera(VeRAConfig(rank: 64, dInitial: 0.25, scale: 1.0, seed: 42)))

        let rora = try AdapterMethod.fromMCP(["adapterMethod": "rora", "roraGamma": false], fallbackRank: 8)
        #expect(rora == .rora(RoRAConfig(rank: 8, scale: 20.0, rankScalePower: 0.5, learnableResidualScale: false)))

        let hira = try AdapterMethod.fromMCP(["adapterMethod": "hira", "hiraAllowAllLayers": true], fallbackRank: 8)
        #expect(hira == .hira(HiRAConfig(rank: 8, scale: 20.0, allowAllLayers: true)))

        let diff = try AdapterMethod.fromMCP(["adapterMethod": "diff_pruning", "diffPruningAllowAllLayers": true], fallbackRank: 8)
        if case .sparse(let cfg) = diff {
            #expect(cfg.tuning.allowAllLayers)
        } else {
            Issue.record("expected sparse diff_pruning")
        }

        #expect(throws: MCPFailure.self) {
            _ = try AdapterMethod.fromMCP(["adapterMethod": "fourierft", "loraAlpha": 16], fallbackRank: 8)
        }
    }

    @Test("VeRA CLI/Compose honor scale & basis_seed and distributed CLI forwards LoRA scale while rejecting unsupported overrides")
    func veraScaleSeedAndDistributedScaleForwarding() throws {
        let trainVeRA = try TrainSubcommand.parse([
            "m", "--dataset", "d.jsonl", "--adapter-method", "vera", "--adapter-scale", "4.0", "--basis-seed", "77",
        ])
        let trainMethod = try trainVeRA.adapter.resolveMethod(
            fallbackRank: trainVeRA.rank, basisOptions: trainVeRA.basisOptions, veraOptions: trainVeRA.spectral
        )
        #expect(trainMethod == .vera(VeRAConfig(rank: 256, dInitial: 0.1, scale: 4.0, seed: 77)))

        let distillVeRA = try DistillSubcommand.parse([
            "m", "--prompts", "p.jsonl", "--teacher-url", "https://api.example.com/v1", "--teacher-model", "gpt-4o",
            "--adapter-method", "vera", "--adapter-scale", "2.5", "--basis-seed", "91",
        ])
        let distillMethod = try distillVeRA.adapter.resolveMethod(
            fallbackRank: distillVeRA.rank, basisOptions: distillVeRA.basisOptions, veraOptions: distillVeRA.spectral
        )
        #expect(distillMethod == .vera(VeRAConfig(rank: 256, dInitial: 0.1, scale: 2.5, seed: 91)))

        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse(["m", "--dataset", "d.jsonl", "--adapter-method", "vera", "--vera-seed", "99", "--basis-seed", "77"])
        }
        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse(["m", "--dataset", "d.jsonl", "--adapter-method", "vera", "--adapter-scale", "0"])
        }

        let composeYAML = """
        version: 2
        name: vera-seed
        models:
          base: { source: mlx-community/test }
        adapters:
          v:
            base: base
            method: vera
            vera_rank: 64
            basis_seed: 77
            scale: 3.0
            corpus: { source: ./d.jsonl }
        pipeline: { answer: base }
        """
        let spec = try ComposeFile.parse(composeYAML, file: "/tmp/vera-seed.yml")
        #expect(spec.adapters["v"]?.method == .vera(VeRAConfig(rank: 64, dInitial: 0.1, scale: 3.0, seed: 77)))

        let badSeedYAML = composeYAML.replacingOccurrences(of: "basis_seed: 77", with: "basis_seed: 77\n    vera_seed: 99")
        #expect(throws: ServeConfigError.self) {
            _ = try ComposeFile.parse(badSeedYAML, file: "/tmp/vera-seed-conflict.yml")
        }

        let distCmd = try TrainSubcommand.parse([
            "m", "--distributed", "zero2", "--local-workers", "2", "--dataset", "/tmp/d.jsonl",
            "--rank", "8", "--lora-alpha", "16", "--rslora",
        ])
        let distScale = try distCmd.adapter.resolvedLoRAScale(rank: distCmd.rank)
        let template = distCmd.buildCorpusRequest(
            dataset: "/tmp/d.jsonl", method: .lora(rank: distCmd.rank, scale: distScale),
            effectiveLR: distCmd.learningRate, outputPath: nil, applyOverlay: false
        )
        let distReq = try distCmd.distributedOptions.buildRequest(modelPath: "/tmp/m", corpusTemplate: template, adapterScale: distScale)
        #expect(abs(distReq.scale - 16.0 / Float(8).squareRoot()) < 1e-5)

        for args in [
            ["m", "--distributed", "zero2", "--local-workers", "2", "--dataset", "d.jsonl", "--layers", "0,1"],
            ["m", "--distributed", "zero2", "--local-workers", "2", "--dataset", "d.jsonl", "--optimizer", "muon"],
            ["m", "--distributed", "zero2", "--local-workers", "2", "--dataset", "d.jsonl", "--adapter-init", "pissa"],
        ] {
            #expect(throws: (any Error).self) { _ = try TrainSubcommand.parse(args) }
        }
    }
}
