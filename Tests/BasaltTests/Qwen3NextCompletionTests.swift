import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Qwen3-Next completion: 512-expert router, GGUF split QKVZ round-trip, MACaQ expert streaming, and MoERW shared-expert guards (#642)", .serialized)
struct Qwen3NextCompletionTests {
    @Test("FusedMoERouterKernel handles 512 experts x top-10 with exact indices and <= 1e-6 weight parity vs stock softmax/argSort/takeAlong (#642)")
    func fusedRouter512ExpertsTop10Parity() {
        #expect(FusedMoERouterKernel.maxExperts == 1024)
        let shapes = [[1, 1, 512], [2, 3, 512]]
        for (shapeIdx, shape) in shapes.enumerated() {
            let logits = MLXRandom.normal(shape, dtype: .float32, key: MLXRandom.key(UInt64(64200 + shapeIdx)))
            #expect(FusedMoERouterKernel.supports(logits, k: 10))
            for softmaxFirst in [true, false] {
                let actual = FusedMoERouterKernel.route(
                    logits, k: 10, normTopkProb: true, softmaxBeforeTopK: softmaxFirst, weightDType: .float32)
                let (expIndices, expWeights) = Self.stockRouterReference(logits, k: 10, softmaxFirst: softmaxFirst)
                eval(actual.indices, actual.weights, expIndices, expWeights)
                #expect(actual.indices.asArray(Int32.self) == expIndices.asArray(Int32.self))
                let gap = abs(actual.weights.asType(.float32) - expWeights.asType(.float32)).max().item(Float.self)
                #expect(gap <= 1e-6, "shape=\(shape) softmaxFirst=\(softmaxFirst) gap=\(gap)")
            }
        }
    }

    @Test("GGUFQwen3NextLayout + GGUFImporter round-trips tiny qwen3_next with split attn_qkv+attn_gate, conv1d, ssm_a, 1D shared_expert_gate, and fails closed on unsupported GGML types (#642)")
    func ggufQwen3NextRoundTripAndFailClosedTypes() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "qwen3next-gguf-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let template = root.appending(component: "template")
        let imported = root.appending(component: "imported")
        try FileManager.default.createDirectory(at: template, withIntermediateDirectories: true)
        try Data(TinyModel.Family.qwen3Next.config.utf8).write(to: template.appending(component: "config.json"))
        try Data("{}".utf8).write(to: template.appending(component: "tokenizer_config.json"))

        let layout = try #require(try GGUFImporter.layout(template: template) as? GGUFQwen3NextLayout)
        let reference = try TinyModel.make(.qwen3Next)
        eval(reference)

        let ggufURL = root.appending(component: "tiny-qwen3next.gguf")
        let tensors = try Self.exportTinyQwen3NextTensors(model: reference, layout: layout)
        try Self.encodeGGUF(architecture: "qwen3_next", tensors: tensors).write(to: ggufURL)

        let gguf = try GGUFFile(url: ggufURL)
        _ = try GGUFImporter(file: gguf, layout: layout, grid: .native).run(output: imported, template: template)

        var weights: [String: MLXArray] = [:]
        for url in try FileManager.default.contentsOfDirectory(at: imported, includingPropertiesForKeys: nil)
            where url.pathExtension == "safetensors" {
            weights.merge(try loadArrays(url: url)) { $1 }
        }
        #expect(weights["model.layers.0.linear_attn.in_proj_qkvz.weight"]?.shape == [192, 64])
        #expect(weights["model.layers.0.linear_attn.in_proj_ba.weight"]?.shape == [8, 64])
        #expect(weights["model.layers.0.linear_attn.conv1d.weight"]?.shape == [128, 4, 1])
        #expect(weights["model.layers.0.mlp.shared_expert_gate.weight"]?.shape == [1, 64])
        #expect(weights["model.layers.0.mlp.switch_mlp.gate_proj.weight"]?.shape == [16, 32, 64])

        for (key, orig) in reference.parameters().flattened() {
            let loaded = try #require(weights[key], "missing imported key \(key)")
            #expect(loaded.shape == orig.shape, "shape mismatch for \(key)")
            let maxW = abs(loaded.asType(.float32) - orig.asType(.bfloat16).asType(.float32)).max().item(Float.self)
            #expect(maxW <= 1e-3, "weight mismatch for \(key): \(maxW)")
        }

        let referenceBF16 = try TinyModel.make(.qwen3Next)
        try referenceBF16.update(
            parameters: reference.parameters().mapValues { $0.asType(.bfloat16) }, verify: .all)

        let restored = try TinyModel.make(.qwen3Next)
        try restored.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        let prompt = TinyModel.tokens("qwen3 next gguf parity")
        let input = MLXArray(prompt.map(Int32.init))[.newAxis]
        let refLogits = referenceBF16(input, cache: nil).asType(.float32)
        let gotLogits = restored(input, cache: nil).asType(.float32)
        eval(refLogits, gotLogits)
        let denom = max(1e-6, abs(refLogits).max().item(Float.self))
        let relErr = abs(gotLogits - refLogits).max().item(Float.self) / denom
        #expect(relErr <= 1e-3)
        #expect(try CacheBlendQualityTests.greedy(prompt, count: 6, model: restored) == CacheBlendQualityTests.greedy(prompt, count: 6, model: referenceBF16))

        for rawType in [UInt32(3), UInt32(39), UInt32(34)] {
            let badURL = root.appending(component: "bad-\(rawType).gguf")
            try Self.encodeGGUFWithRawType(rawType: rawType).write(to: badURL)
            #expect(throws: BasaltError.self) { _ = try GGUFFile(url: badURL) }
        }
    }

    @Test("MACaQStreamedSwitchLinear streams stacked MACaQ experts + per-expert pre_scale identically to resident MACaQNativeLoader on TinyModel(.qwen3Next) (#642, #228)")
    func macaqStreamedSwitchLinearMatchesResident() async throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "qwen3next-macaq-stream-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let template = root.appending(component: "template")
        let macaqDir = root.appending(component: "macaq")
        try FileManager.default.createDirectory(at: template, withIntermediateDirectories: true)
        try Data(TinyModel.Family.qwen3Next.config.utf8).write(to: template.appending(component: "config.json"))
        try Data("{}".utf8).write(to: template.appending(component: "tokenizer_config.json"))

        let model = try TinyModel.make(.qwen3Next)
        var cfg = MACaQConfig()
        cfg.hadamardBlock = 32
        cfg.maxFlipIterations = 4
        let cal: [[Int32]] = [[5, 19, 42, 7, 13, 21, 33, 44]]
        let res = try MoERWPipeline.quantizeUniformMACaQ(
            model, targetMode: .affine(bits: 4, groupSize: 32), batches: cal,
            estimator: MoERouterWeightedHessian(), config: cfg, onStep: nil)
        _ = try MACaQRefiner.writeMACaQDirectory(
            model: model as Module, manifest: res.manifest, alpha: cfg.alpha, source: template, output: macaqDir)

        #expect(ModelFitAnalyzer.hasStackedExperts(in: macaqDir))
        let summary = try #require(ModelFitAnalyzer.stackedExperts(in: macaqDir))
        #expect(summary.expertBytes > .zero)
        let tightBudget = summary.residentWeights + summary.expertBytes / 2
        #expect(ModelFitAnalyzer.autoExpertStreaming(directory: macaqDir, workingSetBudget: tightBudget, environment: [:]) != nil)

        let resident = try #require(try await MACaQNativeLoader.loadContainer(from: macaqDir, tokenizerLoader: ByteTokenizerLoader()))
        let prompt = TinyModel.tokens("macaq streamed parity")
        let residentOut = try await Self.evaluateModel(resident, prompt: prompt)

        for cacheBytes in [ByteCount(1 << 24), ByteCount(1)] {
            let streamed = try #require(try await ExpertStreamingLoader.loadContainer(
                from: macaqDir, streaming: ExpertStreaming(cacheBytes: cacheBytes), tokenizerLoader: ByteTokenizerLoader()))
            let hasStreamedMACaQ = await streamed.perform { ctx in
                ExpertStreamingLoader.store(in: ctx.model) != nil
                    && ctx.model.namedModules().contains { $0.1 is MACaQStreamedSwitchLinear }
            }
            #expect(hasStreamedMACaQ)
            let streamedOut = try await Self.evaluateModel(streamed, prompt: prompt)
            let maxDiff = zip(residentOut.logits, streamedOut.logits).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
            #expect(maxDiff <= 1e-4, "cache=\(cacheBytes.rawValue) maxDiff=\(maxDiff)")
            #expect(streamedOut.tokens == residentOut.tokens)
        }
    }

    @Test("MoERWPipeline excludes shared_expert_gate and in_proj_ba and enforces a 4-bit floor on shared_expert (#642)")
    func moeRWPipelineExclusionsAndSharedExpertFloor() throws {
        for path in [
            "model.layers.0.mlp.shared_expert_gate",
            "model.layers.0.mlp.shared_expert_gate.weight",
            "model.layers.0.linear_attn.in_proj_ba",
            "model.layers.0.linear_attn.in_proj_ba.weight",
        ] {
            #expect(MACaQRefiner.isExcludedTargetPath(path))
            #expect(MoERWPipeline.isExcludedTargetPath(path))
        }
        #expect(RCOSensitivityAllocator.LayerRole.infer(from: "model.layers.0.mlp.shared_expert_gate.weight") == .router)
        #expect(RCOSensitivityAllocator.LayerRole.infer(from: "model.layers.0.mlp.shared_expert.gate_proj.weight") == .moeShared)

        let model = try TinyModel.make(.qwen3Next)
        let root = model as Module
        let candidates = MoERWPipeline.collectCandidateTargets(root, blocks: Set(0 ..< 4))
        let candidatePaths = Set(candidates.linears.map(\.path))
        #expect(!candidatePaths.contains { $0.contains("shared_expert_gate") || $0.contains("in_proj_ba") })
        #expect(candidatePaths.contains("model.layers.0.mlp.shared_expert.gate_proj"))
        #expect(candidatePaths.contains("model.layers.0.mlp.shared_expert.up_proj"))
        #expect(candidatePaths.contains("model.layers.0.mlp.shared_expert.down_proj"))

        var cfg = MACaQConfig()
        cfg.hadamardBlock = 32
        cfg.maxFlipIterations = 4
        let cal: [[Int32]] = [[5, 19, 42, 7, 13, 21, 33, 44]]
        let (summary, manifest) = try MoERWPipeline.quantizeBudgetModel(
            model, batches: cal, targetBPW: 2.5, estimator: MoERouterWeightedHessian(), config: cfg, onStep: nil)

        #expect(!manifest.keys.contains { $0.contains("shared_expert_gate") || $0.contains("in_proj_ba") })
        let sharedKeys = manifest.keys.filter { $0.contains(".shared_expert.") }
        #expect(sharedKeys.count == 12)
        for key in sharedKeys {
            #expect((manifest[key]?.bits ?? 0) >= 4, "expected >= 4 bits for \(key)")
        }
        let sharedAllocations = summary.plan.allocations.filter { $0.id.contains(".shared_expert.") }
        #expect(sharedAllocations.count == 12)
        #expect(sharedAllocations.allSatisfy { $0.bits >= 4 })

        let named = Dictionary(root.namedModules(), uniquingKeysWith: { first, _ in first })
        #expect(type(of: try #require(named["model.layers.0.mlp.shared_expert_gate"])) == Linear.self)
        #expect(type(of: try #require(named["model.layers.0.linear_attn.in_proj_ba"])) == Linear.self)
    }
}

extension Qwen3NextCompletionTests {
    private static func stockRouterReference(
        _ logits: MLXArray, k: Int, softmaxFirst: Bool
    ) -> (indices: MLXArray, weights: MLXArray) {
        let z = logits.asType(.float32)
        let indices = stopGradient(argSort(-z, axis: -1)[.ellipsis, ..<k]).asType(.int32)
        if softmaxFirst {
            let probs = softmax(z, axis: -1, precise: true)
            let picked = takeAlong(probs, indices, axis: -1)
            return (indices, picked / picked.sum(axis: -1, keepDims: true))
        }
        let selectedLogits = takeAlong(z, indices, axis: -1)
        return (indices, softmax(selectedLogits, axis: -1, precise: true))
    }

    private static func evaluateModel(
        _ container: ModelContainer, prompt: [Int]
    ) async throws -> (logits: [Float], tokens: [Int]) {
        try await container.perform { context in
            let input = MLXArray(prompt.map(Int32.init)).reshaped(1, -1)
            let logits = context.model(input, cache: try context.model.newCache(parameters: nil)).asType(.float32)
            eval(logits)
            let tokens = try CacheBlendQualityTests.greedy(prompt, count: 6, model: context.model)
            return (logits.flattened().asArray(Float.self), tokens)
        }
    }

    private static func exportTinyQwen3NextTensors(
        model: Module, layout: GGUFQwen3NextLayout
    ) throws -> [(name: String, type: GGMLType, dims: [Int], bytes: [UInt8])] {
        let params = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        var out: [(String, GGMLType, [Int], [UInt8])] = []
        let globals: [(String, String)] = [
            ("token_embd.weight", "model.embed_tokens.weight"),
            ("output_norm.weight", "model.norm.weight"),
            ("output.weight", "lm_head.weight"),
        ]
        for (gguf, key) in globals {
            out.append(try floatTensor(name: gguf, array: try #require(params[key])))
        }
        for layer in 0 ..< 4 {
            out.append(contentsOf: try exportLayerTensors(layer: layer, params: params, layout: layout))
        }
        return out
    }

    private static func exportLayerTensors(
        layer: Int, params: [String: MLXArray], layout: GGUFQwen3NextLayout
    ) throws -> [(String, GGMLType, [Int], [UInt8])] {
        let p = "model.layers.\(layer)"
        var list: [(String, GGMLType, [Int], [UInt8])] = [
            try floatTensor(name: "blk.\(layer).attn_norm.weight", array: try #require(params["\(p).input_layernorm.weight"])),
            try floatTensor(name: "blk.\(layer).post_attention_norm.weight", array: try #require(params["\(p).post_attention_layernorm.weight"])),
        ]
        if (layer + 1) % 4 == 0 {
            let attnPairs: [(String, String)] = [
                ("attn_q.weight", "self_attn.q_proj.weight"), ("attn_k.weight", "self_attn.k_proj.weight"),
                ("attn_v.weight", "self_attn.v_proj.weight"), ("attn_output.weight", "self_attn.o_proj.weight"),
                ("attn_q_norm.weight", "self_attn.q_norm.weight"), ("attn_k_norm.weight", "self_attn.k_norm.weight"),
            ]
            for (g, t) in attnPairs { list.append(try floatTensor(name: "blk.\(layer).\(g)", array: try #require(params["\(p).\(t)"]))) }
        } else {
            let qkvz = try #require(params["\(p).linear_attn.in_proj_qkvz.weight"])
            let (qkv, gate) = splitQKVZ(qkvz, layout: layout)
            let conv = try #require(params["\(p).linear_attn.conv1d.weight"]).squeezed(axis: -1)
            let aNeg = -exp(try #require(params["\(p).linear_attn.A_log"]).asType(.float32))
            list.append(contentsOf: [
                try floatTensor(name: "blk.\(layer).attn_qkv.weight", array: qkv),
                try floatTensor(name: "blk.\(layer).attn_gate.weight", array: gate),
                try floatTensor(name: "blk.\(layer).ssm_ba.weight", array: try #require(params["\(p).linear_attn.in_proj_ba.weight"])),
                try floatTensor(name: "blk.\(layer).ssm_conv1d.weight", array: conv),
                try floatTensor(name: "blk.\(layer).ssm_a", array: aNeg),
                try floatTensor(name: "blk.\(layer).ssm_dt.bias", array: try #require(params["\(p).linear_attn.dt_bias"])),
                try floatTensor(name: "blk.\(layer).ssm_norm.weight", array: try #require(params["\(p).linear_attn.norm.weight"])),
                try floatTensor(name: "blk.\(layer).ssm_out.weight", array: try #require(params["\(p).linear_attn.out_proj.weight"])),
            ])
        }
        let moePairs: [(String, String)] = [
            ("ffn_gate_inp.weight", "mlp.gate.weight"),
            ("ffn_gate_exps.weight", "mlp.switch_mlp.gate_proj.weight"),
            ("ffn_up_exps.weight", "mlp.switch_mlp.up_proj.weight"),
            ("ffn_down_exps.weight", "mlp.switch_mlp.down_proj.weight"),
            ("ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"),
            ("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
            ("ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight"),
        ]
        for (g, t) in moePairs { list.append(try floatTensor(name: "blk.\(layer).\(g)", array: try #require(params["\(p).\(t)"]))) }
        let shexpGate = try #require(params["\(p).mlp.shared_expert_gate.weight"]).squeezed(axis: 0)
        list.append(try floatTensor(name: "blk.\(layer).ffn_gate_inp_shexp.weight", array: shexpGate))
        return list
    }

    private static func splitQKVZ(_ qkvz: MLXArray, layout: GGUFQwen3NextLayout) -> (qkv: MLXArray, gate: MLXArray) {
        let (nk, dn, nv, dv) = (layout.keyHeads, layout.keyHeadDim, layout.valueHeads, layout.valueHeadDim)
        let vPerK = nv / nk
        let hidden = qkvz.dim(1)
        let grouped = qkvz.reshaped(nk, 2 * dn + 2 * vPerK * dv, hidden)
        let q = grouped[0..., 0 ..< dn, 0...].reshaped(nk * dn, hidden)
        let k = grouped[0..., dn ..< (2 * dn), 0...].reshaped(nk * dn, hidden)
        let v = grouped[0..., (2 * dn) ..< (2 * dn + vPerK * dv), 0...].reshaped(nv * dv, hidden)
        let z = grouped[0..., (2 * dn + vPerK * dv)..., 0...].reshaped(nv * dv, hidden)
        return (concatenated([q, k, v], axis: 0), z)
    }

    private static func floatTensor(name: String, array: MLXArray) throws -> (String, GGMLType, [Int], [UInt8]) {
        let f32 = contiguous(array.asType(.float32))
        eval(f32)
        let dims = f32.ndim == 1 ? f32.shape : Array(f32.shape.reversed())
        let bytes = f32.asArray(Float.self).withUnsafeBytes { Array($0) }
        return (name, .f32, dims, bytes)
    }

    private static func encodeGGUF(
        architecture: String,
        tensors: [(name: String, type: GGMLType, dims: [Int], bytes: [UInt8])]
    ) -> Data {
        encodeRawGGUF(
            architecture: architecture,
            tensors: tensors.map { ($0.name, $0.type.rawValue, $0.dims, $0.bytes) })
    }

    private static func encodeGGUFWithRawType(rawType: UInt32) -> Data {
        encodeRawGGUF(
            architecture: "qwen3_next",
            tensors: [("blk.0.attn_q.weight", rawType, [32, 32], [UInt8](repeating: 0, count: 64))])
    }

    private static func encodeRawGGUF(
        architecture: String,
        tensors: [(name: String, rawType: UInt32, dims: [Int], bytes: [UInt8])]
    ) -> Data {
        var data = Data()
        func put<T: FixedWidthInteger>(_ value: T) { withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) } }
        func putStr(_ text: String) { put(UInt64(text.utf8.count)); data.append(contentsOf: Array(text.utf8)) }
        put(GGUFFile.magic)
        put(UInt32(3))
        put(UInt64(tensors.count))
        put(UInt64(2))
        putStr("general.alignment"); put(UInt32(4)); put(UInt32(32))
        putStr("general.architecture"); put(UInt32(8)); putStr(architecture)
        var offset = 0
        for t in tensors {
            putStr(t.name)
            put(UInt32(t.dims.count))
            for d in t.dims { put(UInt64(d)) }
            put(t.rawType)
            put(UInt64(offset))
            offset += ((t.bytes.count + 31) / 32) * 32
        }
        data.append(contentsOf: [UInt8](repeating: 0, count: (32 - data.count % 32) % 32))
        for t in tensors {
            data.append(contentsOf: t.bytes)
            data.append(contentsOf: [UInt8](repeating: 0, count: (32 - t.bytes.count % 32) % 32))
        }
        return data
    }
}
