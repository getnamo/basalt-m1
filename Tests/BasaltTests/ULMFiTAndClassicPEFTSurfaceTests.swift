import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private enum SurfaceTestHelper {
    static func writeCorpus(to dir: URL, count: Int = 6) throws -> URL {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let file = dir.appending(component: "corpus.jsonl")
        let lines = (0..<count).map { idx in
            #"{"messages":[{"role":"user","content":"Prompt \#(idx)?"},{"role":"assistant","content":"Reply \#(idx % 2)."}]}"#
        }.joined(separator: "\n")
        try Data(lines.utf8).write(to: file)
        return file
    }

    static func writeCheckpoint(_ model: any LanguageModel, family: TinyModel.Family, to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var flat: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            flat[key] = value.asType(.float32)
        }
        try save(arrays: flat, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))
        try Data(family.config.utf8).write(to: dir.appending(component: "config.json"))
    }
}

@Suite("Classic PEFT & ULMFiT #546 Surface Parity, Serving & Compatibility Refusals (#1141)", .serialized)
struct ULMFiTAndClassicPEFTSurfaceTests {
    @Test("CLI ClassicPEFTTrainingOptions parses ULMFiT, (IA)3, bottlenecks, and soft prompts")
    func cliOptionsParsingAndValidation() throws {
        let cmd = try TrainSubcommand.parse([
            "dummy/model",
            "--dataset", "data.jsonl",
            "--adapter-method", "unipelt",
            "--prefix-length", "12",
            "--bottleneck-dim", "32",
            "--adapter-scaling", "2.0",
            "--ulmfit-stlr",
            "--ulmfit-stlr-cut-frac", "0.15",
            "--ulmfit-stlr-ratio", "16",
            "--ulmfit-discriminative-divisor", "2.6",
            "--ulmfit-gradual-unfreeze",
            "--ulmfit-unfreeze-every", "2",
        ])
        let resolved = try cmd.adapter.resolveMethod(
            fallbackRank: cmd.rank,
            adaLoRATargetRank: cmd.adaLoRATargetRank,
            moeOptions: cmd.moeOptions,
            classicOptions: cmd.classicOptions
        )
        guard case .bottleneck(let cfg) = resolved else {
            Issue.record("expected bottleneck unipelt method")
            return
        }
        #expect(cfg.variant == .unipelt && cfg.prefixLength == 12 && cfg.bottleneckDim == 32 && cfg.scaling == 2.0)
        let ulmfit = try cmd.classicOptions.buildULMFiTConfig()
        #expect(ulmfit?.stlr?.cutFrac == 0.15 && ulmfit?.stlr?.ratio == 16.0)
        #expect(ulmfit?.discriminative?.divisor == 2.6 && ulmfit?.gradualUnfreeze?.everySteps == 2)

        #expect(throws: Error.self) {
            _ = try TrainSubcommand.parse(["dummy/model", "--dataset", "data.jsonl", "--adapter-method", "ia3", "--bottleneck-dim", "16"])
        }

        let fullRankCmd = try TrainSubcommand.parse([
            "dummy/model",
            "--dataset", "data.jsonl",
            "--full-rank",
            "--ulmfit-stlr",
            "--ulmfit-gradual-unfreeze",
        ])
        let fullRankRequest = fullRankCmd.buildCorpusRequest(
            dataset: "data.jsonl",
            method: nil,
            effectiveLR: fullRankCmd.learningRate,
            outputPath: nil,
            applyOverlay: false
        )
        #expect(fullRankRequest.fullRank && fullRankRequest.loftqIterations == nil)
        try FullRankTrainer.validateCorpusExclusions(fullRankRequest)
    }

    @Test("Compose YAML and JSON Schema support all new PEFT methods and ULMFiT keys")
    func composeYamlParsingAndSchema() throws {
        let yaml = """
            version: 2
            name: peft-compose
            models:
              chat: { source: org/chat }
            adapters:
              ia3_code:
                base: chat
                method: ia3
                ia3_targets: [k_proj, v_proj, down_proj]
                ulmfit_stlr: true
                ulmfit_discriminative_divisor: 2.6
                ulmfit_gradual_unfreeze: true
                corpus: { source: nemotron:code }
              prefix_math:
                base: chat
                method: prefix_tuning
                prefix_length: 8
                prompt_reparam_dim: 64
                corpus: { source: nemotron:math }
            pipeline:
              answer: { model: chat }
            """
        let spec = try ComposeFile.parse(yaml, file: "compose.yaml")
        #expect(spec.adapters["ia3_code"]?.ulmfit?.stlr != nil)
        #expect(spec.adapters["ia3_code"]?.ulmfit?.discriminative?.divisor == 2.6)
        #expect(spec.adapters["ia3_code"]?.ulmfit?.gradualUnfreeze?.everySteps == 1)
        if case .softPrompt(let soft)? = spec.adapters["prefix_math"]?.method {
            #expect(soft.variant == .prefixTuning && soft.length == 8 && soft.reparamHiddenDim == 64)
        } else {
            Issue.record("expected prefix_tuning compose adapter")
        }
        let fieldNames = Set(ComposeSchema.adapterFields.map(\.name))
        #expect(fieldNames.contains("ulmfit_stlr"))
        #expect(fieldNames.contains("prefix_length"))
        #expect(fieldNames.contains("bottleneck_dim"))
    }

    @Test("MCP AdapterMethod.fromMCP and schema expose all classic PEFT methods and ULMFiT options")
    func mcpParity() throws {
        let args: [String: Any] = [
            "heldOut": ["Explain sorting briefly."],
            "adapterMethod": "p_tuning",
            "prefixLength": 10,
            "promptReparamDim": 64,
            "ulmfitSTLR": true,
            "ulmfitDiscriminativeDivisor": 2.6,
        ]
        let trainReq = try TrainRequest(mcp: args)
        if case .softPrompt(let cfg) = trainReq.method {
            #expect(cfg.variant == .pTuning && cfg.length == 10 && cfg.reparamHiddenDim == 64)
        } else {
            Issue.record("expected p_tuning from MCP")
        }
        #expect(trainReq.ulmfit?.stlr != nil && trainReq.ulmfit?.discriminative?.divisor == 2.6)
        let props = ResearchTool.adapterMethodProperties
        #expect(props["prefixLength"] != nil && props["bottleneckDim"] != nil && props["ulmfitSTLR"] != nil)
    }

    @Test("Hybrid NemotronH and Gemma4 sliding-window models refuse Prefix/MAM/UniPELT cleanly, and WeightConverter refuses non-mergeable adapters")
    func compatibilityAndConverterRefusals() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "refuse-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let baseDir = scratch.appending(component: "base")
        let adapterDir = scratch.appending(component: "bn-adapter")
        let outDir = scratch.appending(component: "merged")

        let nemotron = try TinyModel.make(.nemotronH)
        let gemma4 = try TinyModel.make(.gemma4)
        #expect(throws: BasaltError.self) {
            _ = try ClassicPEFTCompatibility.validateCoDesignSupport(model: nemotron, hints: nil, methodLabel: "prefix_tuning")
        }
        #expect(throws: BasaltError.self) {
            _ = try ClassicPEFTCompatibility.validateCoDesignSupport(model: gemma4, hints: nil, methodLabel: "unipelt")
        }
        #expect(throws: BasaltError.self) {
            try ClassicPEFTCompatibility.validateSingleRequestServing(batchSlots: 2, methodLabel: "mam")
        }

        let qwen = try TinyModel.make(.qwen3Small)
        try SurfaceTestHelper.writeCheckpoint(qwen, family: .qwen3Small, to: baseDir)
        let bnConfig = BottleneckAdapterConfig(variant: .pfeiffer, bottleneckDim: 8)
        _ = try BottleneckApplicator.apply(to: qwen, config: bnConfig, layers: nil)
        try BottleneckAdapterContainer.save(
            configuration: BottleneckAdapterConfiguration(fineTuneType: "adapter_p", numLayers: 2, bottleneckParameters: bnConfig),
            model: qwen,
            to: adapterDir
        )
        let converter = WeightConverter(precision: .dense(.float32), adapter: adapterDir)
        #expect(throws: BasaltError.self) {
            _ = try converter.run(source: baseDir, output: outDir)
        }
    }
}

@Suite("Classic PEFT & ULMFiT End-to-End Serving, Quality & Q4 Merge (#1141)", .serialized)
struct ULMFiTAndClassicPEFTEndToEndTests {
    @Test("End-to-end training & opt-in serving smoke for AdapterP, MAM, UniPELT, and PrefixTuning on TinyModel.qwen3Small")
    func endToEndTrainAndServeSmoke() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "serve-peft-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let corpusURL = try SurfaceTestHelper.writeCorpus(to: scratch, count: 6)

        for (label, method) in [
            ("adapter_p", AdapterMethod.bottleneck(BottleneckAdapterConfig(variant: .pfeiffer, bottleneckDim: 8))),
            ("mam", AdapterMethod.bottleneck(BottleneckAdapterConfig(variant: .mam, bottleneckDim: 8, prefixLength: 4))),
            ("unipelt", AdapterMethod.bottleneck(BottleneckAdapterConfig(variant: .unipelt, bottleneckDim: 8, loraRank: 4, prefixLength: 4))),
            ("prefix_tuning", AdapterMethod.softPrompt(SoftPromptConfig(variant: .prefixTuning, length: 4, reparamHiddenDim: 16))),
        ] {
            let engine = try await TinyModel.engine(.qwen3Small)
            let outDir = scratch.appending(component: "out-\(label)")
            var req = CorpusTrainRequest(corpus: CorpusSourceSpec(source: corpusURL.path, maxRows: 6))
            req.method = method
            req.iterations = 3
            req.batchSize = 2
            req.learningRate = 5e-3
            req.maxSeqLen = 256
            req.checkpointEvery = 0
            req.output = outDir.path
            let report = try await engine.trainCorpus(req, lease: nil)
            #expect(report.losses.count == 3)

            try await engine.loadAdapters([label: outDir])
            try await engine.useAdapter(label)
            let genReq = GenerationRequest(prompt: "Question 0?", maxTokens: 3, temperature: 0).withAdapter(label)
            let resp = try await engine.generate(request: genReq)
            #expect(resp.completionTokens > 0)
            try await engine.useAdapter(nil)
        }
    }

    @Test("Budget matching helpers, QualitySubcommand --adapter parsing, and FullRankTrainer + ULMFiT gradual unfreezing")
    func budgetHelpersQualityCLIAndFullRankULMFiT() async throws {
        let projs: [(inputDim: Int, outputDim: Int)] = [(64, 64), (64, 64)]
        let baseLoRA = AdapterMethod.lora(rank: 8)
        let ia3Matched = try baseLoRA.matchingIA3(projections: projs)
        let prefixMatched = try baseLoRA.matchingSoftPrompt(variant: .prefixTuning, projections: projs)
        let bnMatched = try baseLoRA.matchingBottleneck(variant: .houlsby, projections: projs)
        #expect(ia3Matched.fineTuneTypeIdentifier == "ia3")
        #expect(prefixMatched.isSoftPromptFamily && !prefixMatched.isMergeable)
        #expect(!bnMatched.isMergeable && !bnMatched.isCoDesignGraphAdapter)
        #expect(ia3Matched.parameterCount(inputDim: 64, outputDim: 64, layerCount: 2) == ia3Matched.parameterCount(projections: projs))
        #expect(prefixMatched.parameterCount(inputDim: 64, outputDim: 64, layerCount: 2) == prefixMatched.parameterCount(projections: projs))
        #expect(bnMatched.parameterCount(inputDim: 64, outputDim: 64, layerCount: 2) == bnMatched.parameterCount(projections: projs))

        let qCmd = try QualitySubcommand.parse(["org/model", "--reference", "/tmp/ref.jsonl", "--adapter", "/tmp/ia3-dir"])
        #expect(qCmd.adapter == "/tmp/ia3-dir")

        let scratch = FileManager.default.temporaryDirectory.appending(path: "fullrank-ulmfit-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let corpusURL = try SurfaceTestHelper.writeCorpus(to: scratch, count: 6)
        let outDir = scratch.appending(component: "fr-out")

        let engine = try await TinyModel.engine(.qwen3Small)
        var req = CorpusTrainRequest(corpus: CorpusSourceSpec(source: corpusURL.path, maxRows: 6))
        req.fullRank = true
        req.iterations = 3
        req.batchSize = 2
        req.learningRate = 1e-3
        req.maxSeqLen = 256
        req.checkpointEvery = 0
        req.output = outDir.path
        req.ulmfit = ULMFiTConfig(
            stlr: STLRConfig(cutFrac: 0.34, ratio: 4.0),
            discriminative: DiscriminativeLRConfig(divisor: 2.6),
            gradualUnfreeze: GradualUnfreezeConfig(everySteps: 1)
        )
        let report = try await engine.trainCorpus(req, lease: nil)
        #expect(report.losses.count == 3)
        #expect(FileManager.default.fileExists(atPath: outDir.appending(component: FullRankDeltaAdapterContainer.deltasFile).path))
    }

    @Test("Quantized WeightConverter folds Q4 (IA)3 zero-error affine output scales and refuses MAM/UniPELT/PrefixTuning")
    func quantizedWeightConverterIA3AndRefusals() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "q-wc-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let baseDir = scratch.appending(component: "qbase")
        let ia3Dir = scratch.appending(component: "ia3")
        let mergedDir = scratch.appending(component: "qmerged")

        let modelQ = try TinyModel.make(.qwen3Small)
        MLXNN.quantize(model: modelQ, groupSize: 32, bits: 4, mode: .affine)
        try FileManager.default.createDirectory(at: baseDir, withIntermediateDirectories: true)
        var flat: [String: MLXArray] = [:]
        for (k, v) in modelQ.parameters().flattened() { flat[k] = v }
        try save(arrays: flat, metadata: ["format": "mlx"], url: baseDir.appending(component: "model.safetensors"))
        let qCfg = TinyModel.Family.qwen3Small.config.replacingOccurrences(
            of: "}",
            with: ",\"model_type\":\"qwen3\",\"quantization\":{\"group_size\":32,\"bits\":4}}"
        )
        try Data(qCfg.utf8).write(to: baseDir.appending(component: "config.json"))

        let ia3Cfg = IA3Config(targets: ["k_proj", "v_proj"])
        _ = try IA3Applicator.apply(to: modelQ, config: ia3Cfg, layers: nil)
        for (_, mod) in modelQ.namedModules() {
            if let ql = mod as? QuantizedIA3Linear {
                let s = MLXArray.full([ql.baseOutputDim], values: MLXArray(Float(1.05)), dtype: .float32)
                try ql.update(parameters: .unflattened(["ia3_scale": s]), verify: .noUnusedKeys)
            }
        }
        eval(modelQ)
        let liveQ = modelQ(MLXArray([Int32(2), 5, 9, 14], [1, 4]), cache: nil)
        eval(liveQ)
        try IA3AdapterContainer.save(
            configuration: IA3AdapterConfiguration(numLayers: 2, ia3Parameters: ia3Cfg),
            model: modelQ,
            to: ia3Dir
        )

        let converter = WeightConverter(precision: .affine(bits: 4, groupSize: 32), adapter: ia3Dir)
        let summary = try converter.run(source: baseDir, output: mergedDir)
        #expect(summary.zeroDequantMergedLayers == 4)

        let reloaded = try TinyModel.make(.qwen3Small)
        MLXNN.quantize(model: reloaded, groupSize: 32, bits: 4, mode: .affine)
        let mergedArrays = try MLX.loadArrays(url: mergedDir.appending(component: "model.safetensors"))
        try reloaded.update(parameters: .unflattened(mergedArrays), verify: .noUnusedKeys)
        eval(reloaded)
        let diskQ = reloaded(MLXArray([Int32(2), 5, 9, 14], [1, 4]), cache: nil)
        eval(diskQ)
        let diff = MLX.abs(liveQ.asType(.float32) - diskQ.asType(.float32)).max()
        eval(diff)
        #expect(diff.item(Float.self) < 1e-4)

        for method in ["mam", "prefix_tuning"] {
            let badDir = scratch.appending(component: "bad-\(method)")
            try FileManager.default.createDirectory(at: badDir, withIntermediateDirectories: true)
            try Data(#"{"fine_tune_type":"\#(method)"}"#.utf8).write(to: badDir.appending(component: "adapter_config.json"))
            let badConv = WeightConverter(precision: .dense(.float32), adapter: badDir)
            #expect(throws: BasaltError.self) {
                _ = try badConv.run(source: baseDir, output: scratch.appending(component: "bad-out-\(method)"))
            }
        }
    }

    @Test("Quality scoring exercises Prefix-Tuning KV injection and CoDesign MAM forward paths")
    func qualityPositionsClassicPEFTPaths() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "q-quality-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let corpusURL = try SurfaceTestHelper.writeCorpus(to: scratch, count: 6)
        let prefixDir = scratch.appending(component: "pfx")
        let mamDir = scratch.appending(component: "mam")

        let engine = try await TinyModel.engine(.qwen3Small)
        var prefixReq = CorpusTrainRequest(corpus: CorpusSourceSpec(source: corpusURL.path, maxRows: 6))
        prefixReq.method = .softPrompt(SoftPromptConfig(variant: .prefixTuning, length: 4))
        prefixReq.iterations = 2
        prefixReq.batchSize = 2
        prefixReq.learningRate = 1e-3
        prefixReq.maxSeqLen = 128
        prefixReq.checkpointEvery = 0
        prefixReq.output = prefixDir.path
        _ = try await engine.trainCorpus(prefixReq, lease: nil)

        var mamReq = CorpusTrainRequest(corpus: CorpusSourceSpec(source: corpusURL.path, maxRows: 6))
        mamReq.method = .bottleneck(BottleneckAdapterConfig(variant: .mam, bottleneckDim: 8, scaling: 2.0, prefixLength: 4))
        mamReq.iterations = 2
        mamReq.batchSize = 2
        mamReq.learningRate = 1e-3
        mamReq.maxSeqLen = 128
        mamReq.checkpointEvery = 0
        mamReq.output = mamDir.path
        _ = try await engine.trainCorpus(mamReq, lease: nil)

        let rowJSON = #"{"id":"q-0","model":"m","revision":"r","tokenizer_sha":"s","prompt_tokens":[5,11,17],"continuation_tokens":[23,29],"topk_ids":[[23,5],[29,11]],"topk_logprobs":[[-0.5,-1.2],[-0.4,-1.5]],"token_logprob":[-0.5,-0.4]}"#
        let row = try JSONDecoder().decode(QualityReferenceRow.self, from: Data(rowJSON.utf8))

        let baseline = try await engine.qualityPositions(row)
        #expect(baseline.count == 2)

        try await engine.loadAdapters(["pfx": prefixDir, "mam": mamDir])
        try await engine.useAdapter("pfx")
        let prefixPos = try await engine.qualityPositions(row)
        #expect(prefixPos.count == 2)

        try await engine.useAdapter("mam")
        let mamPos = try await engine.qualityPositions(row)
        #expect(mamPos.count == 2)
        try await engine.useAdapter(nil)
    }
}
