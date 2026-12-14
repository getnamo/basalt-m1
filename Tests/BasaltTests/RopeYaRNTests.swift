import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("YaRN RoPE end-to-end: Qwen 3.5/3.8 VLM & LLM staging, Gemma 4 p-RoPE refusal, cache namespace & probe keying, CLI/config validation (#729)", .serialized)
struct RopeYaRNTests {
    static func tinyQwen35Root(maxPositions: Int = 32) throws -> [String: Any] {
        var text = try #require(
            JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen35.config.utf8)) as? [String: Any]
        )
        text["max_position_embeddings"] = maxPositions
        text["rope_parameters"] = [
            "rope_type": "default",
            "partial_rotary_factor": 0.5,
            "rope_theta": 10_000_000.0,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": true,
        ] as [String: Any]
        return [
            "model_type": "qwen3_5",
            "text_config": text,
            "vision_config": [
                "model_type": "qwen3_vl",
                "depth": 1,
                "hidden_size": 32,
                "intermediate_size": 64,
                "out_hidden_size": 64,
                "num_heads": 2,
                "patch_size": 14,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "num_position_embeddings": 16,
            ] as [String: Any],
        ]
    }

    static func makeDirectory(_ config: [String: Any]) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "rope-yarn-e2e-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys])
            .write(to: dir.appending(component: "config.json"))
        try Data("weights".utf8).write(to: dir.appending(component: "model.safetensors"))
        try Data("{}".utf8).write(to: dir.appending(component: "tokenizer.json"))
        return dir
    }

    @Test("TinyModel .qwen35 staged YaRN produces finite logits matching across text and VLM paths and differing from stock past native context")
    func qwen35StagedTextAndVLMParity() throws {
        let stockRoot = try Self.tinyQwen35Root(maxPositions: 32)
        let (yarnRoot, native, effective) = try RopeYarnStage.rewritten(stockRoot, factor: 4)
        #expect(native == 32 && effective == 128)
        let yarnText = try #require(yarnRoot["text_config"] as? [String: Any])
        let yarnRope = try #require(yarnText["rope_parameters"] as? [String: Any])
        #expect(yarnRope["rope_type"] as? String == "yarn" && yarnRope["type"] as? String == "yarn")
        #expect(yarnRope["original_max_position_embeddings"] as? Int == 32)
        #expect(yarnRope["partial_rotary_factor"] as? Double == 0.5)
        #expect(yarnRope["mrope_interleaved"] as? Bool == true)
        #expect(yarnRope["mrope_section"] as? [Int] == [2, 1, 1])

        let decoder = JSONDecoder()
        let stockData = try JSONSerialization.data(withJSONObject: stockRoot)
        let yarnData = try JSONSerialization.data(withJSONObject: yarnRoot)
        let stockLLM = try withRandomState(MLXRandom.RandomState(seed: 729)) {
            MLXLLM::Qwen35Model(try decoder.decode(MLXLLM::Qwen35Configuration.self, from: stockData))
        }
        let yarnLLM = MLXLLM::Qwen35Model(try decoder.decode(MLXLLM::Qwen35Configuration.self, from: yarnData))
        let yarnVLM = MLXVLM::Qwen35(try decoder.decode(MLXVLM::Qwen35Configuration.self, from: yarnData))
        try yarnLLM.update(parameters: stockLLM.parameters(), verify: [])
        try yarnVLM.update(parameters: stockLLM.parameters(), verify: [])

        let tokens = MLXArray((0 ..< 64).map { Int32(($0 * 17 + 3) % 250) })[.newAxis]
        let stockLogits = stockLLM(tokens, cache: nil)
        let yarnLLMLogits = yarnLLM(tokens, cache: nil)
        let yarnVLMLogits = yarnVLM(LMInput.Text(tokens: tokens), cache: nil, state: nil).logits
        eval(stockLogits, yarnLLMLogits, yarnVLMLogits)

        #expect(isFinite(yarnLLMLogits).all().item(Bool.self))
        #expect(isFinite(yarnVLMLogits).all().item(Bool.self))
        #expect(abs(yarnLLMLogits - yarnVLMLogits).max().item(Float.self) < 1e-4)
        #expect(abs(yarnLLMLogits - stockLogits).max().item(Float.self) > 1e-3)
    }

    @Test("Gemma 4 p-RoPE refuses YaRN in config.json as modelConfigurationInvalid and warns while keeping stock RoPE for --rope-yarn")
    func gemma4RefusalAndLoadFailureMapping() async throws {
        let yarnEntry = #""rope_parameters": {"full_attention": {"rope_type": "yarn", "factor": 2.0, "partial_rotary_factor": 0.25, "rope_theta": 1000000.0}, "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}}, "#
        let gemma4Text = "{" + yarnEntry + TinyModel.Family.gemma4.config.drop { $0 != "{" }.dropFirst()
        let gemma4Unified = TinyModel.Family.gemma4Unified.config.replacingOccurrences(
            of: #""model_type": "gemma4_unified_text", "#,
            with: #""model_type": "gemma4_unified_text", "# + yarnEntry
        )
        for (family, config) in [(TinyModel.Family.gemma4, gemma4Text), (.gemma4Unified, gemma4Unified)] {
            #expect {
                _ = try family.model(Data(config.utf8))
            } throws: { error in
                "\(error)".contains("rope_type 'yarn' is not supported")
            }
        }

        let mapped = await MLXInferenceEngine.loadFailure(
            ModelFactoryError.invalidConfiguration("Gemma 4 full_attention rope_type 'yarn' is not supported"),
            modelPath: "/tmp/gemma4"
        )
        if case .modelConfigurationInvalid(let path, let reason) = mapped {
            #expect(path == "/tmp/gemma4" && reason.contains("yarn"))
        } else {
            Issue.record("expected .modelConfigurationInvalid, got \(mapped)")
        }

        let gemmaDir = try Self.makeDirectory(["model_type": "gemma4_unified", "text_config": ["max_position_embeddings": 262_144]])
        defer { try? FileManager.default.removeItem(at: gemmaDir) }
        var cfg = EngineConfiguration()
        cfg.ropeYarn = 2.0
        let engine = MLXInferenceEngine(cfg)
        let res = await engine.ropeSourceWithStatus(gemmaDir, modelType: "gemma4_unified", modelPath: gemmaDir.path)
        #expect(res.url == gemmaDir && res.status.ropeLabel == nil && res.status.loadWarnings.count == 1)
        #expect(res.status.loadWarnings[0].contains("p-RoPE"))
    }
}

extension RopeYaRNTests {
    @Test("GenerationPlan.cacheNamespace and baseCacheNamespace key by active YaRN label and compose with adapter and effort")
    func cacheNamespaceKeying() throws {
        let req = GenerationRequest(prompt: "hi").with { $0.cacheKey = "session-1" }
        let stock = GenerationPlan.Settings()
        var yarn2 = GenerationPlan.Settings()
        yarn2.ropeLabel = ModelRoPEStatus(factor: 2.0, nativeContext: 262_144, effectiveContext: 524_288).ropeLabel
        var yarn4 = GenerationPlan.Settings()
        yarn4.ropeLabel = ModelRoPEStatus(factor: 4.0, nativeContext: 262_144, effectiveContext: 1_048_576).ropeLabel

        let stockNS = try #require(GenerationPlan.cacheNamespace(req, stock, cacheEnabled: true, media: .text, sameEpoch: true))
        let yarn2NS = try #require(GenerationPlan.cacheNamespace(req, yarn2, cacheEnabled: true, media: .text, sameEpoch: true))
        let yarn4NS = try #require(GenerationPlan.cacheNamespace(req, yarn4, cacheEnabled: true, media: .text, sameEpoch: true))
        #expect(stockNS == "session-1")
        #expect(yarn2NS == "session-1|rope:yarn ×2")
        #expect(yarn4NS == "session-1|rope:yarn ×4")
        #expect(Set([stockNS, yarn2NS, yarn4NS]).count == 3)

        var adaptedYarn2 = yarn2
        adaptedYarn2.adapter = "lora@abc"
        let fullNS = GenerationPlan.cacheNamespace(req, adaptedYarn2, cacheEnabled: true, media: .text, sameEpoch: true)
        let baseNS = GenerationPlan.baseCacheNamespace(req, adaptedYarn2, cacheEnabled: true, media: .text, sameEpoch: true)
        #expect(fullNS == "session-1|adapter:lora@abc|rope:yarn ×2")
        #expect(baseNS == "session-1|rope:yarn ×2")
    }

    @Test("Disk cache identity, ModelProbe cache path, and KVHeadClassifier cache path split between stock and staged YaRN directories")
    func diskProbeAndHeadScoreKeying() throws {
        let source = try Self.makeDirectory(try Self.tinyQwen35Root(maxPositions: 32))
        let root = FileManager.default.temporaryDirectory.appending(path: "rope-yarn-caches-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: source)
            try? FileManager.default.removeItem(at: root)
        }
        let staged = try RopeYarnStage.stage(directory: source, modelType: "qwen3_5", factor: 2, root: root)
        let stockFP = PromptCacheDiskStore.fingerprint(modelDirectory: source)
        let yarnFP = PromptCacheDiskStore.fingerprint(modelDirectory: staged.directory)
        #expect(stockFP != yarnFP)
        #expect(
            PromptCacheDiskStore.fileName(fingerprint: stockFP, namespace: "s", tokens: [1, 2, 3])
                != PromptCacheDiskStore.fileName(fingerprint: yarnFP, namespace: "s|rope:yarn ×2", tokens: [1, 2, 3])
        )
        #expect(ModelProbe.stored(fingerprint: stockFP) != ModelProbe.stored(fingerprint: yarnFP))
        #expect(
            KVHeadClassifier.storedSelection(for: source, ratio: 0.5)
                != KVHeadClassifier.storedSelection(for: staged.directory, ratio: 0.5)
        )
    }

    @Test("RopeYarnStage validates non-finite/overflow/conflicting inputs, accepts Qwen 3.6/3.8 aliases, and detects pre-configured YaRN in config.json")
    func stageEdgeCasesAndPreconfiguredStatus() async throws {
        let base = try Self.tinyQwen35Root(maxPositions: 32)
        for badFactor in [Double.nan, .infinity, -.infinity, 0.0, 1.0, -2.0, 64.5] {
            #expect(throws: RopeYarnStage.Refusal.self) {
                _ = try RopeYarnStage.rewritten(base, factor: badFactor)
            }
        }
        var overflow = base
        var text = try #require(overflow["text_config"] as? [String: Any])
        text["max_position_embeddings"] = Int.max / 4
        overflow["text_config"] = text
        #expect(throws: RopeYarnStage.Refusal.self) {
            _ = try RopeYarnStage.rewritten(overflow, factor: 4)
        }

        var conflict = base
        var conflictText = try #require(conflict["text_config"] as? [String: Any])
        conflictText["rope_parameters"] = ["rope_type": "default", "type": "linear"]
        conflict["text_config"] = conflictText
        #expect(throws: RopeYarnStage.Refusal.self) {
            _ = try RopeYarnStage.rewritten(conflict, factor: 2)
        }

        for alias in ["qwen3_5", "qwen3_5_text", "qwen3_6", "qwen3_6_text", "qwen3_6_moe", "qwen3_6_moe_text", "qwen3_8", "qwen3.8", "qwen3_8_text", "qwen3.8_text", "qwen3_8_moe", "qwen3_8_moe_text"] {
            #expect(RopeYarnStage.refusal(modelType: alias) == nil)
        }

        let preconfiguredDir = try Self.makeDirectory([
            "model_type": "qwen3_5",
            "text_config": [
                "model_type": "qwen3_5_text",
                "max_position_embeddings": 1_048_576,
                "rope_parameters": [
                    "rope_type": "yarn",
                    "factor": 4,
                    "original_max_position_embeddings": 262_144,
                ] as [String: Any],
            ] as [String: Any],
        ])
        let gemmaPreDir = try Self.makeDirectory([
            "model_type": "gemma4",
            "text_config": [
                "max_position_embeddings": 262_144,
                "rope_parameters": ["rope_type": "yarn", "factor": 2.0] as [String: Any],
            ] as [String: Any],
        ])
        defer {
            try? FileManager.default.removeItem(at: preconfiguredDir)
            try? FileManager.default.removeItem(at: gemmaPreDir)
        }

        let status = RopeYarnStage.configuredStatus(at: preconfiguredDir)
        #expect(status.factor == 4.0 && status.nativeContext == 262_144 && status.effectiveContext == 1_048_576)
        #expect(status.ropeLabel == "yarn ×4")
        #expect(RopeYarnStage.configuredStatus(at: gemmaPreDir).ropeLabel == nil)

        let engine = MLXInferenceEngine(EngineConfiguration())
        let loaded = await engine.ropeSourceWithStatus(preconfiguredDir, modelType: "qwen3_5", modelPath: preconfiguredDir.path)
        #expect(loaded.url == preconfiguredDir && loaded.status.ropeLabel == "yarn ×4")
    }

    @Test("ServeCommand, ServeConfigFile (serve.rope_yarn), and ChatCommand accept valid factors in (1, 64] and reject invalid values")
    func cliAndConfigValidation() throws {
        let serve = try ServeCommand.parse(["--rope-yarn", "2.5"])
        try serve.kvCache.validateCombination()
        #expect(serve.kvCache.ropeYarn == 2.5)

        let chat = try ChatCommand.parse(["--rope-yarn", "4"])
        try chat.validate()
        #expect(chat.ropeYarn == 4.0)

        let yamlURL = FileManager.default.temporaryDirectory.appending(path: "serve-rope-yarn-\(UUID().uuidString).yaml")
        try "version: 1\ndefaults:\n  serve:\n    rope_yarn: 2\n".write(to: yamlURL, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: yamlURL) }
        let fromConfig = try ServeCommand.parse(Array(ServeConfigFile.expand(["serve", "--config", yamlURL.path]).dropFirst()))
        try fromConfig.kvCache.validateCombination()
        #expect(fromConfig.kvCache.ropeYarn == 2.0)

        for bad in ["1", "0", "-2", "65", "nan", "inf"] {
            #expect(throws: (any Error).self) {
                let cmd = try ServeCommand.parse(["--rope-yarn", bad])
                try cmd.kvCache.validateCombination()
            }
            #expect(throws: (any Error).self) {
                let cmd = try ChatCommand.parse(["--rope-yarn", bad])
                try cmd.validate()
            }
        }
    }
}

extension RopeYaRNTests {
    @Test("RopeYarnStage enforces 0o700/0o600 permissions, preserves HF symlink extensions, and refuses mixed-case or nested text_config Gemma 4")
    func stagingPermissionsHFSymlinksAndCaseInsensitiveGemma4() throws {
        let fm = FileManager.default
        let base = fm.temporaryDirectory.appending(path: "rope-yarn-hf-\(UUID().uuidString)")
        let blobs = base.appending(component: "blobs")
        let snapshot = base.appending(component: "snapshot")
        let stageRoot = base.appending(component: "stage-root")
        try fm.createDirectory(at: blobs, withIntermediateDirectories: true)
        try fm.createDirectory(at: snapshot, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: base) }

        let weightBlob = blobs.appending(component: "abcdef0123456789")
        try Data("weights".utf8).write(to: weightBlob)
        try fm.createSymbolicLink(at: snapshot.appending(component: "model.safetensors"), withDestinationURL: weightBlob)
        try JSONSerialization.data(withJSONObject: try Self.tinyQwen35Root(maxPositions: 32), options: [.sortedKeys])
            .write(to: snapshot.appending(component: "config.json"))

        let staged = try RopeYarnStage.stage(directory: snapshot, modelType: "Qwen3_8", factor: 2, root: stageRoot)
        let stagedWeight = staged.directory.appending(component: "model.safetensors")
        #expect(stagedWeight.pathExtension == "safetensors")
        #expect(stagedWeight.resolvingSymlinksInPath() == weightBlob.resolvingSymlinksInPath())

        let rootMode = try #require(fm.attributesOfItem(atPath: stageRoot.path)[.posixPermissions] as? Int)
        let dirMode = try #require(fm.attributesOfItem(atPath: staged.directory.path)[.posixPermissions] as? Int)
        let cfgMode = try #require(fm.attributesOfItem(atPath: staged.directory.appending(component: "config.json").path)[.posixPermissions] as? Int)
        #expect((rootMode & 0o777) == 0o700)
        #expect((dirMode & 0o777) == 0o700)
        #expect((cfgMode & 0o777) == 0o600)

        let gemmaMixed = RopeYarnStage.refusal(modelType: "Gemma4_Unified")
        #expect(gemmaMixed?.reason.contains("p-RoPE") == true)

        let nestedGemmaDir = try Self.makeDirectory([
            "text_config": [
                "model_type": "Gemma4_Unified_Text",
                "max_position_embeddings": 262_144,
                "rope_parameters": ["rope_type": "yarn", "factor": 2.0] as [String: Any],
            ] as [String: Any],
        ])
        defer { try? fm.removeItem(at: nestedGemmaDir) }
        #expect(RopeYarnStage.configuredStatus(at: nestedGemmaDir).ropeLabel == nil)
        #expect {
            _ = try RopeYarnStage.stage(directory: nestedGemmaDir, modelType: nil, factor: 2, root: stageRoot)
        } throws: { error in
            guard let refusal = error as? RopeYarnStage.Refusal else { return false }
            return refusal.reason.contains("p-RoPE")
        }
    }
}
