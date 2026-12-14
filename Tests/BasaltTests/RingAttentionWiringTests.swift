import Foundation
import Testing
import ArgumentParser
import MLX
import MLXLMCommon
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("--experimental-ring-attention: flag, hostfile, config file and Compose wiring, plan routing, launch and end-to-end greedy parity (#1000 P1+P2)", .serialized)
struct RingAttentionWiringTests {
    static let flag = "--experimental-ring-attention"
    static let hostfileFlag = "--experimental-ring-hostfile"
    static let expectedSupport: [TinyModel.Family: Bool] = [.qwen3: true, .qwen3HeadDim32: true, .qwen35: true, .gemma4KEqV: true, .gemma4: false]

    static func refusal(_ arguments: [String]) -> String? {
        do {
            _ = try ServeCommand.parse(arguments)
            return nil
        } catch {
            return ServeCommand.message(for: error)
        }
    }

    static func context(_ family: TinyModel.Family) throws -> ModelContext {
        ModelContext(
            configuration: ModelConfiguration(id: "tiny-\(family.rawValue)"), model: try TinyModel.make(family),
            processor: ByteInputProcessor(), tokenizer: ByteTokenizer())
    }

    static func run(_ family: TinyModel.Family, shards: Int?) async throws -> (applies: Bool, replies: [GenerationResponse]) {
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: FeatureMatrixTests.promptCacheBytes, ringShards: shards))
        await engine.attach(try TinyModel.container(family))
        await engine.probeRingAttention()
        var replies: [GenerationResponse] = []
        for request in FeatureMatrixTests.turns { replies.append(try await engine.generate(request: request)) }
        return (await engine.ringAttentionApplies, replies)
    }

    @Test("The flag is off by default, parses a shard count and hands it to the engine configuration")
    func flagReachesTheEngine() async throws {
        let plain = try ServeCommand.parse([])
        #expect(plain.experimental.ringAttention == nil)
        let plainEngine = try plain.makeEngine()
        #expect(await plainEngine.configuration.ringShards == nil)
        let command = try ServeCommand.parse([Self.flag, "3"])
        #expect(command.experimental.ringAttention == 3)
        let engine = try command.makeEngine()
        #expect(await engine.configuration.ringShards == 3)
        let alias = try ServeCommand.parse(["--experimental-ring-kv", "4"])
        #expect(alias.experimental.ringAttention == 4)
        let aliasEngine = try alias.makeEngine()
        #expect(await aliasEngine.configuration.ringShards == 4)
    }

    @Test("The flag refuses a shard count outside 1...64", arguments: ["0", "65"])
    func shardCountOutOfRange(count: String) {
        #expect(Self.refusal([Self.flag, count])?.contains("1...64") == true)
    }

    @Test("The flag refuses every other KV format, a custom attention backend and --mtp, naming itself in the refusal",
          arguments: [["--kv-head-split", "0.5"], ["--quest-top-k", "8"], ["--attention-backend", "sagemx"], ["--kv-bits", "4"],
                      ["--experimental-kv-shared-row"], ["--experimental-kv-unrotated-key"], ["--mtp"], ["--experimental-paged-kv"]])
    func refusesOtherFormats(other: [String]) {
        #expect(Self.refusal(other) == nil, "\(other) must parse on its own for this refusal to mean anything")
        #expect(Self.refusal([Self.flag, "3"] + other)?.contains(Self.flag) == true)
    }

    @Test("ring_attention in a Compose file lowers to the flag, needs a restart to change, and refuses a count outside 1...64 or a second KV format; the serve config key lowers to the same flag")
    func composeAndConfigFile() throws {
        let base = ComposeExperimentalParsingTests.base
        let spec = try ComposeFile.parse(base + "\nexperimental:\n  ring_attention: 3\n", file: "ring.yaml")
        #expect(spec.experimental.ringAttention == 3)
        #expect(spec.optionArguments.contains(Self.flag))
        #expect(try ServeCommand.parse(spec.serveArguments).experimental.ringAttention == 3)
        var next = spec
        next.experimental.ringAttention = 4
        #expect(spec.experimentalRestartReason(to: next)?.contains("ring_attention") == true)
        var invalid = spec
        invalid.experimental.ringAttention = 0
        #expect(invalid.issues.contains { $0.path == "experimental.ring_attention" && $0.message.contains("between 1 and 64") })
        var combined = spec
        combined.experimental.questTopK = 8
        #expect(combined.issues.contains { $0.path == "experimental.ring_attention" && $0.message.contains("does not combine") })
        #expect(!spec.issues.contains { $0.path == "experimental.ring_attention" })
        #expect(throws: (any Error).self) {
            _ = try ComposeFile.parse(base + "\nexperimental:\n  ring_attention: 0\n", file: "ring.yaml")
        }
        let tokens = try ServeConfigFile.tokens(
            yaml: "version: 1\ndefaults:\n  serve:\n    experimental_ring_attention: 3\n", file: "basalt.yaml", cli: [])
        #expect(tokens == ["\(Self.flag)=3"])
        #expect(try ServeCommand.parse(tokens).experimental.ringAttention == 3)
        let kvTokens = try ServeConfigFile.tokens(
            yaml: "version: 1\ndefaults:\n  serve:\n    experimental_ring_kv: 4\n", file: "basalt.yaml", cli: [])
        #expect(kvTokens == ["\(Self.flag)=4"])
        #expect(try ServeCommand.parse(kvTokens).experimental.ringAttention == 4)
    }

    @Test("The plan shards only a request that keeps the stock full-precision cache: a quantized request and Quest keep their own caches, and without the setting nothing is sharded")
    func planRouting() {
        let settings = GenerationPlan.Settings(ringShards: 3)
        #expect(GenerationPlan.cache(precision: nil, settings).ringShards == 3)
        #expect(GenerationPlan.cache(precision: .q4, settings).ringShards == nil)
        #expect(GenerationPlan.cache(precision: nil, GenerationPlan.Settings(questTopK: 2, ringShards: 3)).ringShards == nil)
        #expect(GenerationPlan.cache(precision: nil, GenerationPlan.Settings()).ringShards == nil)
        #expect(LaunchOptions(params: GenerateParameters()).ringShards == nil)
        #expect(EngineConfiguration(ringShards: 0).normalized.ringShards == 1)
        #expect(EngineConfiguration.standard.ringShards == nil)
    }

    @Test("A launch with ring shards decodes through sharded caches whether or not it keeps its prompt cache, and the cache it keeps is one the prompt-cache tree can share",
          arguments: [false, true])
    func launchUsesShardedCaches(keepsCache: Bool) async throws {
        let tokens = (0 ..< 48).map { Int32(1 + ($0 * 31 + 7) % 200) }
        let launch = try MLXInferenceEngine.launch(
            input: LMInput(tokens: MLXArray(tokens)), prompt: CachedPrompt(boundary: tokens.count - 1),
            options: LaunchOptions(params: GenerateParameters(maxTokens: 4, temperature: 0), keepsCache: keepsCache, ringShards: 3),
            context: try Self.context(.qwen3))
        await MLXInferenceEngine.settle(launch.task, cancelled: false)
        let layers = try #require(launch.stateLayers).compactMap { $0 as? ShardedKVCache }
        #expect(layers.count == 4)
        #expect(layers.allSatisfy { $0.shardCount == 3 && $0.mergedSteps > 0 && $0.denseSteps == 0 && !$0.materializedForCaller })
        #expect(layers.allSatisfy { $0.offset >= tokens.count })
        #expect((launch.cache?.isSharable ?? false) == keepsCache)
    }

    @Test("A launch without ring shards builds no sharded cache")
    func launchWithoutShardsIsStock() async throws {
        let launch = try MLXInferenceEngine.launch(
            input: LMInput(tokens: MLXArray([5, 9, 5, 9, 5].map(Int32.init))), prompt: CachedPrompt(boundary: 4),
            options: LaunchOptions(params: GenerateParameters(maxTokens: 2, temperature: 0), keepsCache: true), context: try Self.context(.qwen3))
        await MLXInferenceEngine.settle(launch.task, cancelled: false)
        let layers = try #require(launch.stateLayers)
        #expect(layers.allSatisfy { type(of: $0) == KVCacheSimple.self })
    }

    @Test("An engine configured with another KV format or with --mtp leaves ring attention off on a model it would otherwise shard")
    func engineYieldsToOtherFormats() async throws {
        let configurations = [
            EngineConfiguration(questTopK: 2, ringShards: 3), EngineConfiguration(kvPrecision: .q4, ringShards: 3),
            EngineConfiguration(mtp: true, ringShards: 3), EngineConfiguration(kvSharedRow: true, ringShards: 3),
        ]
        for configuration in configurations {
            let engine = MLXInferenceEngine(configuration)
            await engine.attach(try TinyModel.container(.qwen3))
            await engine.probeRingAttention()
            let applies = await engine.ringAttentionApplies
            #expect(!applies)
        }
    }

    @Test("With the flag on, a plain first turn, a cached first turn and a second turn reusing its prefix decode the same greedy text and reuse the same number of prompt tokens as without it, on every tiny family; ring attention reports itself on for dense full-attention stacks and off for hybrid stacks and Gemma 4",
          .timeLimit(.minutes(5)), arguments: FeatureMatrixTests.families)
    func greedyOutputIsUnchanged(family: TinyModel.Family) async throws {
        let plain = try await Self.run(family, shards: nil)
        let ring = try await Self.run(family, shards: 3)
        #expect(!plain.applies)
        #expect(ring.replies.map(\.generatedText) == plain.replies.map(\.generatedText))
        #expect(ring.replies.map(\.cachedPromptTokens) == plain.replies.map(\.cachedPromptTokens))
        if let expected = Self.expectedSupport[family] {
            #expect(ring.applies == expected, "ring attention on \(family) reported \(ring.applies ? "on" : "off")")
        }
        if ring.applies {
            #expect((ring.replies.last?.cachedPromptTokens ?? 0) > 0, "the second turn on \(family) must reuse its stored prefix through the sharded cache")
        }
    }

    @Test("Hostfile option requires >= 2 shards, --max-concurrent 1, matching rank count, wires into EngineConfiguration and disables distributed prompt-cache reuse; ring-worker validates rank and hostfile")
    func hostfileAndWorkerValidation() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "ring-hostfile-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let hostfile = scratch.appending(component: "hosts.json")
        try Data(#"[["127.0.0.1:29500"], ["127.0.0.1:29501"]]"#.utf8).write(to: hostfile)

        #expect(Self.refusal([Self.hostfileFlag, hostfile.path])?.contains("at least 2") == true)
        #expect(Self.refusal([Self.flag, "1", Self.hostfileFlag, hostfile.path])?.contains("at least 2") == true)
        #expect(Self.refusal([Self.flag, "3", Self.hostfileFlag, hostfile.path])?.contains("defines 2 ranks") == true)
        #expect(Self.refusal([Self.flag, "2", Self.hostfileFlag, hostfile.path, "--max-concurrent", "2"])?.contains("--max-concurrent 1") == true)

        let serve = try ServeCommand.parse([Self.flag, "2", Self.hostfileFlag, hostfile.path])
        #expect(serve.experimental.ringHostfile == hostfile.path)
        let engine = try serve.makeEngine()
        #expect(await engine.configuration.ringHostfile == hostfile.path)

        let tokens = try ServeConfigFile.tokens(
            yaml: "version: 1\ndefaults:\n  serve:\n    experimental_ring_attention: 2\n    experimental_ring_hostfile: \(hostfile.path)\n",
            file: "basalt.yaml", cli: [])
        #expect(tokens.contains("--experimental-ring-hostfile=\(hostfile.path)"))

        let distributed = GenerationPlan.Settings(ringShards: 2, ringDistributed: true)
        let req = greedy("hi", key: "k", maxTokens: 4)
        #expect(GenerationPlan.cacheNamespace(req, distributed, cacheEnabled: true, media: .text, sameEpoch: true) == nil)
        #expect(GenerationPlan.cacheNamespace(req, GenerationPlan.Settings(ringShards: 2), cacheEnabled: true, media: .text, sameEpoch: true) == "k")

        let worker = try RingWorkerCommand.parse([
            "--model-path", scratch.path, Self.flag, "2", Self.hostfileFlag, hostfile.path, "--rank", "1",
        ])
        #expect(worker.shards == 2 && worker.rank == 1 && worker.hostfile == hostfile.path)
        let workerAlias = try RingWorkerCommand.parse([
            "--model-path", scratch.path, "--experimental-ring-kv", "2", Self.hostfileFlag, hostfile.path, "--rank", "1",
        ])
        #expect(workerAlias.shards == 2 && workerAlias.rank == 1 && workerAlias.hostfile == hostfile.path)
        #expect(throws: (any Error).self) {
            _ = try RingWorkerCommand.parse(["--model-path", scratch.path, Self.flag, "2", Self.hostfileFlag, hostfile.path, "--rank", "0"])
        }
        #expect(throws: (any Error).self) {
            _ = try RingWorkerCommand.parse(["--model-path", scratch.path, Self.flag, "2", Self.hostfileFlag, hostfile.path, "--rank", "2"])
        }
    }
}

extension RingAttentionWiringTests {
    @Test("Hostfile refuses adapters, --rope-yarn, --research-tools and --overlay so all ranks run identical weights and config")
    func hostfileRefusesDivergentRankZeroFlags() throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "ring-diverge-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let hostfile = scratch.appending(component: "hosts.json")
        try Data(#"[["127.0.0.1:29500"], ["127.0.0.1:29501"]]"#.utf8).write(to: hostfile)
        let base = [Self.flag, "2", Self.hostfileFlag, hostfile.path]
        #expect(Self.refusal(base + ["--rope-yarn", "2"])?.contains("--rope-yarn") == true)
        #expect(Self.refusal(base + ["--research-tools"])?.contains("--research-tools") == true)
        #expect(Self.refusal(base + ["--adapter", "a=\(scratch.path)"])?.contains("--adapter") == true)
        let overlay = scratch.appending(component: "overlay.json")
        try Data("{}".utf8).write(to: overlay)
        #expect(Self.refusal(base + ["--overlay", overlay.path])?.contains("--overlay") == true)
    }

    @Test("Hostfile defers shard validation until prepareCompose merges compose ring_attention and rejects mismatches afterwards")
    func hostfileValidatedAfterPrepareCompose() throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "ring-compose-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let hostfile = scratch.appending(component: "hosts.json")
        try Data(#"[["127.0.0.1:29500"], ["127.0.0.1:29501"]]"#.utf8).write(to: hostfile)

        let goodCompose = scratch.appending(component: "good.yaml")
        try (ComposeExperimentalParsingTests.base + "\nexperimental:\n  ring_attention: 2\n")
            .write(to: goodCompose, atomically: true, encoding: .utf8)
        var good = try ServeCommand.parse(["--compose", goodCompose.path, Self.hostfileFlag, hostfile.path])
        #expect(good.experimental.ringAttention == nil)
        _ = try good.prepareCompose()
        try good.validateRingAttention()
        #expect(good.experimental.ringAttention == 2)

        let missingRing = scratch.appending(component: "missing.yaml")
        try ComposeExperimentalParsingTests.base.write(to: missingRing, atomically: true, encoding: .utf8)
        var missing = try ServeCommand.parse(["--compose", missingRing.path, Self.hostfileFlag, hostfile.path])
        #expect(throws: ValidationError.self) {
            _ = try missing.prepareCompose()
        }

        let wrongCount = scratch.appending(component: "wrong.yaml")
        try (ComposeExperimentalParsingTests.base + "\nexperimental:\n  ring_attention: 3\n")
            .write(to: wrongCount, atomically: true, encoding: .utf8)
        var wrong = try ServeCommand.parse(["--compose", wrongCount.path, Self.hostfileFlag, hostfile.path])
        #expect(throws: ValidationError.self) {
            _ = try wrong.prepareCompose()
        }
    }

    @Test("RingWorkerCommand.validate rejects missing, blank, or mutually exclusive --model and --model-path")
    func ringWorkerModelValidation() throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "ring-worker-val-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let hostfile = scratch.appending(component: "hosts.json")
        try Data(#"[["127.0.0.1:29500"], ["127.0.0.1:29501"]]"#.utf8).write(to: hostfile)
        let common = [Self.flag, "2", Self.hostfileFlag, hostfile.path, "--rank", "1"]

        #expect(throws: (any Error).self) {
            _ = try RingWorkerCommand.parse(common)
        }
        #expect(throws: (any Error).self) {
            _ = try RingWorkerCommand.parse(["--model", "   "] + common)
        }
        #expect(throws: (any Error).self) {
            _ = try RingWorkerCommand.parse(["--model-path", ""] + common)
        }
        #expect(throws: (any Error).self) {
            _ = try RingWorkerCommand.parse(["--model", "org/m", "--model-path", scratch.path] + common)
        }
        let valid = try RingWorkerCommand.parse(["--model", scratch.path] + common)
        #expect(valid.model == scratch.path && valid.modelPath == nil)
    }
}
