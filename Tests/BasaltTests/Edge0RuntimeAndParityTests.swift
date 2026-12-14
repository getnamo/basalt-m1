@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

@Suite("Edge0 GroupLatentMoEMixer (#228 parity) and synthetic pack runtime wiring (#643)", .serialized)
struct Edge0RuntimeAndParityTests {
    private static func naiveReference(
        mixer: GroupLatentMoEMixer,
        x: MLXArray
    ) -> (out: MLXArray, indices: MLXArray) {
        let scores = softmax(mixer.gate(x).asType(.float32), axis: -1, precise: true)
        let k = min(mixer.config.topK, scores.dim(-1))
        let indices = stopGradient(argSort(-scores, axis: -1)[.ellipsis, ..<k]).asType(.int32)
        var weights = takeAlong(scores, indices, axis: -1)
        if mixer.config.normTopkProb {
            weights = weights / (weights.sum(axis: -1, keepDims: true) + MLXArray(Float(1e-20)))
        }
        let d = mixer.config.hiddenSize
        let tokens = x.size / d
        let xFlat = x.reshaped(tokens, d).asType(.float32)
        let idxFlat = indices.reshaped(tokens, k).asArray(Int32.self).map(Int.init)
        let wFlat = weights.reshaped(tokens, k).asArray(Float.self)
        let labels = mixer.labels.asArray(Int32.self).map(Int.init)

        let gateW = Dictionary(uniqueKeysWithValues: mixer.switchMLP.gateProj.parameters().flattened())["weight"]!.asType(.float32)
        let upW = Dictionary(uniqueKeysWithValues: mixer.switchMLP.upProj.parameters().flattened())["weight"]!.asType(.float32)
        let downW = Dictionary(uniqueKeysWithValues: mixer.switchMLP.downProj.parameters().flattened())["weight"]!.asType(.float32)
        let dMats = mixer.downProjGroups.asType(.float32)
        let uMats = mixer.upProjGroups.asType(.float32)
        let colScale = mixer.colScale.asType(.float32)

        var tokenOuts: [MLXArray] = []
        for t in 0 ..< tokens {
            let xt = xFlat[t ..< (t + 1)]
            var acc = MLXArray.zeros([1, d], dtype: .float32)
            for slot in 0 ..< k {
                let e = idxFlat[t * k + slot]
                let g = labels[e]
                let w = wFlat[t * k + slot]
                let zin = matmul(xt, dMats[g].T) * colScale
                let gOut = matmul(zin, gateW[e].T)
                let uOut = matmul(zin, upW[e].T)
                let zout = matmul(MLXNN.silu(gOut) * uOut, downW[e].T)
                acc = acc + MLXArray(w) * matmul(zout, uMats[g].T)
            }
            tokenOuts.append(acc)
        }
        var out = concatenated(tokenOuts, axis: 0).reshaped(x.shape)
        if let shared = mixer.sharedExpert {
            var s = shared(x).asType(.float32)
            if let sg = mixer.sharedExpertGate {
                s = sigmoid(sg(x).asType(.float32)) * s
            }
            out = out + s
        }
        return (out.asType(x.dtype), indices)
    }

    @Test("GroupLatentMoEMixer matches naive graph-op reference within 1e-3 fp32 and produces exact expert indices across G=1,2,4", arguments: [1, 2, 4])
    func groupLatentMoEMixerMatchesReference(numGroups: Int) throws {
        let cfg = GroupLatentMoEConfig(
            dimensions: .init(
                hiddenSize: 32,
                latentSize: 16,
                moeIntermediateSize: 24,
                sharedExpertIntermediateSize: 20
            ),
            routing: .init(
                numExperts: 8,
                numGroups: numGroups,
                topK: 3,
                normTopkProb: true
            )
        )
        let customLabels = (0 ..< 8).map { ($0 * 3 + 1) % numGroups }
        withRandomState(MLXRandom.RandomState(seed: UInt64(64300 + numGroups))) {
            let mixer = GroupLatentMoEMixer(config: cfg, expertLabels: customLabels)
            let colScale = MLXRandom.uniform(low: 0.5, high: 1.5, [16])
            mixer.update(parameters: ModuleParameters.unflattened([("col_scale", colScale)]))

            for x in [MLXRandom.normal([2, 3, 32], dtype: .float32), MLXRandom.normal([1, 1, 32], dtype: .float32)] {
                let got = mixer(x)
                let routed = mixer.route(x)
                let ref = Self.naiveReference(mixer: mixer, x: x)
                eval(got, routed.indices, ref.out, ref.indices)

                #expect(got.shape == x.shape)
                #expect(routed.indices.asArray(Int32.self) == ref.indices.asArray(Int32.self))
                let maxDiff = abs(got - ref.out).max().item(Float.self)
                #expect(maxDiff <= 1e-3, "maxDiff \(maxDiff) exceeded 1e-3 for G=\(numGroups) shape=\(x.shape)")
            }
        }
    }

    @Test("Identity D=U=I (l=d) qwen4ExpLatent matches stock qwen4Exp exact greedy token ids and fp32 logits (#228)")
    func identityLatentMatchesStockQwen4Exp() throws {
        let stock = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel
        let latentCfgJSON = TinyModel.Family.qwen4Exp.config
            .replacingOccurrences(of: "\"model_type\": \"qwen4_exp\"", with: "\"model_type\": \"qwen4_exp_latent\"")
            .replacingOccurrences(of: "\"ple_num_shards\": 2,", with: "\"ple_num_shards\": 2, \"latent_size\": 64, \"latent_groups\": 2, \"expert_labels\": [0, 1, 0, 1, 1, 0, 1, 0],")
        let latent = try Qwen4ExpModel(configurationData: Data(latentCfgJSON.utf8))

        let stockParams = Dictionary(uniqueKeysWithValues: stock.parameters().flattened())
        var mapped: [(String, MLXArray)] = []
        for (key, value) in stockParams {
            mapped.append((key, value))
        }
        let eye = MLXArray.eye(64, dtype: .float32)
        let dGroup = MLX.stacked([eye, eye], axis: 0)
        for layerIdx in 0 ..< stock.configuration.base.numHiddenLayers {
            mapped.append(("model.layers.\(layerIdx).mlp.down_proj_groups", dGroup))
            mapped.append(("model.layers.\(layerIdx).mlp.up_proj_groups", dGroup))
        }
        latent.update(parameters: ModuleParameters.unflattened(mapped))

        let prompt = [3, 19, 41, 7, 128, 22]
        let stockTokens = try LookupFixture.baseline(stock, prompt: prompt, maxTokens: 12)
        let latentTokens = try LookupFixture.baseline(latent, prompt: prompt, maxTokens: 12)
        expectTokenSequence(stockTokens, latentTokens)

        let input = MLXArray(prompt.map(Int32.init)).reshaped(1, -1)
        let stockLogits = stock(input, cache: nil)
        let latentLogits = latent(input, cache: nil)
        eval(stockLogits, latentLogits)
        let diff = abs(stockLogits.asType(.float32) - latentLogits.asType(.float32)).max().item(Float.self)
        #expect(diff <= 1e-3, "identity latent vs stock qwen4Exp logit diff \(diff)")
    }

    @Test("G=1 GroupLatentMoEMixer reduces to NemotronLatentMoEMixer math with matching routing and shared projections")
    func singleGroupEqualsNemotronLatentMoEMixer() throws {
        let nemCfgJSON = """
            {"model_type": "nemotron_h", "vocab_size": 64, "hidden_size": 32, "num_hidden_layers": 1,
             "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "mamba_num_heads": 2,
             "mamba_head_dim": 16, "ssm_state_size": 8, "conv_kernel": 4, "n_groups": 1, "intermediate_size": 64,
             "n_routed_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 24, "n_shared_experts": 1,
             "moe_shared_expert_intermediate_size": 24, "n_group": 1, "topk_group": 1, "routed_scaling_factor": 1.0,
             "norm_topk_prob": true, "hybrid_override_pattern": "E", "layer_norm_epsilon": 1e-5, "tie_word_embeddings": true}
            """
        let nemCfg = try JSONDecoder.json5().decode(NemotronHConfiguration.self, from: Data(nemCfgJSON.utf8))
        let (d, l, h, e, k) = (32, 16, 24, 4, 2)
        withRandomState(MLXRandom.RandomState(seed: 64377)) {
            let nem = NemotronLatentMoEMixer(nemCfg, moeLatentSize: l)
            let fc1W = MLXRandom.normal([l, d], dtype: .float32)
            let fc2W = MLXRandom.normal([d, l], dtype: .float32)
            let gateW = MLXRandom.normal([e, d], dtype: .float32)
            let gateBias = MLXArray.zeros([e], dtype: .float32)
            let expFc1 = MLXRandom.normal([e, h, l], dtype: .float32)
            let expFc2 = MLXRandom.normal([e, l, h], dtype: .float32)
            nem.update(parameters: ModuleParameters.unflattened([
                "gate.weight": gateW,
                "gate.e_score_correction_bias": gateBias,
                "fc1_latent_proj.weight": fc1W,
                "fc2_latent_proj.weight": fc2W,
                "switch_mlp.fc1.weight": expFc1,
                "switch_mlp.fc2.weight": expFc2,
            ]))

            let x = MLXRandom.normal([2, 3, d], dtype: .float32)
            let routed = nem.gate(x)
            let zIn = LatentMoEReduction.projectDown(
                x,
                downProjGroups: fc1W.expandedDimensions(axis: 0),
                groupIndices: MLXArray.zeros(routed.indices.shape, dtype: .int32)
            )
            let h1 = nem.switchMLP.fc1(zIn, routed.indices, sortedIndices: false)
            let act = square(maximum(h1, MLXArray(0, dtype: h1.dtype)))
            let expOut = nem.switchMLP.fc2(act, routed.indices, sortedIndices: false).squeezed(axis: -2)
            let sharedPath = LatentMoEReduction.combineAndProjectUp(
                expertOut: expOut,
                weights: routed.weights,
                groupIndices: nil,
                numGroups: 1,
                upProjGroups: fc2W.expandedDimensions(axis: 0),
                outputDType: x.dtype
            )
            let sharedAdded = sharedPath + nem.sharedExperts!(x)
            let nemOut = nem(x)
            eval(sharedAdded, nemOut)

            let diff = abs(sharedAdded - nemOut).max().item(Float.self)
            #expect(diff <= 1e-5, "G=1 shared latent helper vs NemotronLatentMoEMixer diff \(diff)")
            #expect(routed.indices.dim(-1) == k)
        }
    }
}

enum Edge0SyntheticPackFixture {
    static func makeSyntheticPack(
        directory: URL,
        denseFormat: Int,
        model: Qwen4ExpModel
    ) throws -> (expectedLatentDown: [MLXArray], expectedLatentUp: [MLXArray], pleRows: MLXArray, pleScale: Float) {
        let cfg = model.configuration
        let (layers, experts, groups, d, l, h) = (
            cfg.base.numHiddenLayers, cfg.numExperts, cfg.latentGroups, cfg.base.hiddenSize, cfg.latentSize!, cfg.moeIntermediateSize
        )
        try writeManifestAndLabels(directory: directory, cfg: cfg, denseFormat: denseFormat)
        let (downArrays, upArrays, denseBin) = try makeSyntheticLatentDense(
            layers: layers, groups: groups, hidden: d, latent: l, format: denseFormat
        )
        let denseName = denseFormat == 4 ? "latent_dense_q4.bin" : "latent_dense_q8.bin"
        try denseBin.write(to: directory.appending(component: denseName))
        try writeScalesAndAux(
            directory: directory, layers: layers, experts: experts, l: l, h: h
        )
        try SyntheticGGUFWriter.writeSkeleton(from: model, to: directory.appending(component: "model-skeleton.gguf"))
        let pleRows = MLXRandom.normal([cfg.pleVocabSize, cfg.pleEmbeddingDim], dtype: .float32) * 0.5
        eval(pleRows)
        let pleScale = try SyntheticGGUFWriter.writePLEFP8(rows: pleRows, to: directory.appending(component: "ple-fp8.gguf"))
        return (downArrays, upArrays, pleRows, pleScale)
    }

    private static func writeManifestAndLabels(
        directory: URL,
        cfg: Qwen4ExpConfiguration,
        denseFormat: Int
    ) throws {
        let (layers, experts, groups, d, l, h) = (
            cfg.base.numHiddenLayers, cfg.numExperts, cfg.latentGroups, cfg.base.hiddenSize, cfg.latentSize!, cfg.moeIntermediateSize
        )
        let json: [String: Any] = [
            "model_name": "edge0-120b-q3k",
            "pack_format": "strata pack index v3",
            "build": "Q3_K",
            "layers": layers,
            "experts": experts,
            "num_groups": groups,
            "hidden_size": d,
            "latent_dim": l,
            "moe_intermediate_size": h,
            "env": ["STRATA_LATENT_DENSE_FMT": "\(denseFormat)"],
        ]
        try JSONSerialization.data(withJSONObject: json).write(to: directory.appending(component: "model.json"))
        let indexText = "# strata pack index v3\n# align 64 pool 64 tensors 1\nblk.0.attn_q.weight 0 0 0 64 0 64 64 64 0 0 1 0 0 0 0 0 0 0\n"
        try Data(indexText.utf8).write(to: directory.appending(component: "index.txt"))
        try Data(count: 64).write(to: directory.appending(component: "dense.bin"))
        let labels = cfg.expertLabels ?? (0 ..< experts).map { $0 % groups }
        var labelData = Data()
        for _ in 0 ..< layers {
            for label in labels {
                var le = Int32(label).littleEndian
                withUnsafeBytes(of: &le) { labelData.append(contentsOf: $0) }
            }
        }
        try labelData.write(to: directory.appending(component: "labels.bin"))
    }

    private static func writeScalesAndAux(
        directory: URL, layers: Int, experts: Int, l: Int, h: Int
    ) throws {
        try FileManager.default.createDirectory(at: directory.appending(component: "scales"), withIntermediateDirectories: true)
        for layerIdx in 0 ..< layers {
            var scaleData = Data()
            for col in 0 ..< l {
                var bits = Float(0.75 + 0.01 * Float((layerIdx + col) % 10)).bitPattern.littleEndian
                withUnsafeBytes(of: &bits) { scaleData.append(contentsOf: $0) }
            }
            try scaleData.write(to: directory.appending(component: "scales").appending(component: "l\(layerIdx).f32"))
        }
        try makeSyntheticExpertsBin(layers: layers, experts: experts, latent: l, moeInt: h)
            .write(to: directory.appending(component: "experts.bin"))
        let profileData = Edge0RoutingProfileFormat.encode(
            slots: 16, numLayers: layers, expertsPerLayer: experts,
            ranked: [(0, 1), (0, 3), (1, 2), (2, 0)]
        )
        try profileData.write(to: directory.appending(component: "profile.bin"))
    }

    private static func makeSyntheticLatentDense(
        layers: Int,
        groups: Int,
        hidden: Int,
        latent: Int,
        format: Int
    ) throws -> ([MLXArray], [MLXArray], Data) {
        var data = Data()
        var downs: [MLXArray] = []
        var ups: [MLXArray] = []
        for layerIdx in 0 ..< layers {
            var dFloats: [Float] = []
            var uFloats: [Float] = []
            for idx in 0 ..< (groups * latent * hidden) {
                dFloats.append(Float(((idx + layerIdx) % 7) - 3) * 0.125)
                uFloats.append(Float(((idx * 3 + layerIdx) % 7) - 3) * 0.125)
            }
            appendQuantizedBlocks(dFloats, format: format, to: &data)
            appendQuantizedBlocks(uFloats, format: format, to: &data)
            downs.append(MLXArray(dFloats, [groups, latent, hidden]))
            ups.append(MLXArray(uFloats, [groups, hidden, latent]))
        }
        return (downs, ups, data)
    }

    private static func appendQuantizedBlocks(_ values: [Float], format: Int, to out: inout Data) {
        if format == 8 {
            out.append(contentsOf: GSQRCOBlockEncoder.encodeMatrix(values, rows: 1, columns: values.count, type: .q8_0))
            return
        }
        for blk in 0 ..< (values.count / 32) {
            let base = blk * 32
            let d = Float16(0.125)
            var dBits = d.bitPattern.littleEndian
            withUnsafeBytes(of: &dBits) { out.append(contentsOf: $0) }
            for j in 0 ..< 16 {
                let lo = UInt8(min(15, max(0, Int((values[base + j] / Float(d)).rounded()) + 8)))
                let hi = UInt8(min(15, max(0, Int((values[base + j + 16] / Float(d)).rounded()) + 8)))
                out.append(lo | (hi << 4))
            }
        }
    }

    private static func makeSyntheticExpertsBin(layers: Int, experts: Int, latent: Int, moeInt: Int) throws -> Data {
        var data = Data()
        for layerIdx in 0 ..< layers {
            for expertIdx in 0 ..< experts {
                let gVals = (0 ..< moeInt * latent).map { Float((($0 + layerIdx + expertIdx) % 5) - 2) * 0.25 }
                let uVals = (0 ..< moeInt * latent).map { Float((($0 * 2 + layerIdx + expertIdx) % 5) - 2) * 0.25 }
                let dVals = (0 ..< latent * moeInt).map { Float((($0 * 3 + layerIdx + expertIdx) % 5) - 2) * 0.25 }
                data.append(contentsOf: GSQRCOBlockEncoder.encodeMatrix(gVals, rows: moeInt, columns: latent, type: .q3K))
                data.append(contentsOf: GSQRCOBlockEncoder.encodeMatrix(uVals, rows: moeInt, columns: latent, type: .q3K))
                data.append(contentsOf: GSQRCOBlockEncoder.encodeMatrix(dVals, rows: latent, columns: moeInt, type: .iq4NL))
            }
        }
        return data
    }
}

private enum SyntheticGGUFWriter {
    static func writeSkeleton(from model: Qwen4ExpModel, to url: URL) throws {
        var pairs: [(name: String, dims: [Int], floats: [Float])] = []
        let embed = model.model.embedTokens.weight.asType(.float32)
        eval(embed)
        pairs.append(("token_embd.weight", [embed.dim(1), embed.dim(0)], embed.asArray(Float.self)))
        let hcOut = model.model.hyperConnectionMixer.hcNorm.weight.asType(.float32)
        eval(hcOut)
        pairs.append(("hc_out_norm.weight", [hcOut.dim(0)], hcOut.asArray(Float.self)))
        if let mixer = model.model.layers.first?.mlp as? GroupLatentMoEMixer, let gate = mixer.sharedExpertGate {
            let gate1D = gate.weight.reshaped(-1).asType(.float32)
            eval(gate1D)
            pairs.append(("blk.0.ffn_gate_inp_shexp.weight", [gate1D.dim(0)], gate1D.asArray(Float.self)))
        }
        try writeGGUF(tensors: pairs, metadata: [("general.architecture", .string("qwen4_exp"))], to: url)
    }

    static func writePLEFP8(rows: MLXArray, to url: URL) throws -> Float {
        let rowCount = rows.dim(0)
        let width = rows.dim(1)
        let encoded = FP8NGramRowCodec.encodeRows(rows, blockSize: rowCount * width)
        let scale = encoded.scales[0]
        try writeGGUF(
            rawTensors: [("per_layer_token_embd.weight", Edge0PLEGGUFHeader.fp8RawType, [width, rowCount], Data(encoded.bytes))],
            metadata: [
                ("general.architecture", .string("strata-ple")),
                ("strata.ple.format", .string("f8_e4m3")),
                ("strata.ple.scale", .float(Double(scale))),
            ],
            to: url
        )
        return scale
    }

    private static func writeGGUF(
        tensors: [(name: String, dims: [Int], floats: [Float])],
        metadata: [(String, GGUFValue)],
        to url: URL
    ) throws {
        let rawTensors = tensors.map { item -> (String, UInt32, [Int], Data) in
            var payload = Data(capacity: item.floats.count * 4)
            for v in item.floats {
                var bits = v.bitPattern.littleEndian
                withUnsafeBytes(of: &bits) { payload.append(contentsOf: $0) }
            }
            return (item.name, GGMLType.f32.rawValue, item.dims, payload)
        }
        try writeGGUF(rawTensors: rawTensors, metadata: metadata, to: url)
    }

    private static func writeGGUF(
        rawTensors: [(name: String, rawType: UInt32, dims: [Int], payload: Data)],
        metadata: [(String, GGUFValue)],
        to url: URL
    ) throws {
        var out = Data()
        func appendLE<T: FixedWidthInteger>(_ value: T) {
            var le = value.littleEndian
            withUnsafeBytes(of: &le) { out.append(contentsOf: $0) }
        }
        func appendStr(_ text: String) {
            let bytes = Data(text.utf8)
            appendLE(UInt64(bytes.count))
            out.append(bytes)
        }
        appendLE(GGUFFile.magic)
        appendLE(UInt32(3))
        appendLE(UInt64(rawTensors.count))
        appendLE(UInt64(metadata.count))
        for (key, value) in metadata {
            appendStr(key)
            switch value {
            case .string(let s):
                appendLE(UInt32(8))
                appendStr(s)
            case .float(let f):
                appendLE(UInt32(6))
                appendLE(Float(f).bitPattern)
            default:
                break
            }
        }
        var relOffset: UInt64 = 0
        for t in rawTensors {
            appendStr(t.name)
            appendLE(UInt32(t.dims.count))
            for dim in t.dims { appendLE(UInt64(dim)) }
            appendLE(t.rawType)
            appendLE(relOffset)
            relOffset += UInt64(((t.payload.count + 31) / 32) * 32)
        }
        while !out.count.isMultiple(of: 32) { out.append(0) }
        for t in rawTensors {
            out.append(t.payload)
            while !out.count.isMultiple(of: 32) { out.append(0) }
        }
        try out.write(to: url)
    }
}

@Suite("Edge0 synthetic pack reader, ple-fp8.gguf NGramRowStore, profile.bin, and GGUFQwen4ExpLayout (#643)", .serialized)
struct Edge0SyntheticPackTests {
    @Test("Synthetic Edge0 pack wires Q4/Q8 D/U, labels.bin, scales, model-skeleton.gguf, ple-fp8.gguf, profile.bin, and streamed==resident parity", arguments: [4, 8])
    func syntheticEdge0PackEndToEnd(denseFormat: Int) throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "edge0-pack-\(denseFormat)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let baseJSON = TinyModel.Family.qwen4ExpLatent.config
            .replacingOccurrences(of: "\"latent_size\": 32", with: "\"latent_size\": 256")
            .replacingOccurrences(of: "\"hidden_size\": 64", with: "\"hidden_size\": 64")
        let streamedModel = try Qwen4ExpModel(configurationData: Data(baseJSON.utf8))
        let residentModel = try Qwen4ExpModel(configurationData: Data(baseJSON.utf8))
        residentModel.update(parameters: streamedModel.parameters())

        let fixture = try Edge0SyntheticPackFixture.makeSyntheticPack(directory: dir, denseFormat: denseFormat, model: streamedModel)
        let reader = try Edge0PackReader(directory: dir)
        defer { reader.close() }

        let parsedD0 = try reader.loadLatentDense(layer: 0)
        eval(parsedD0.down, parsedD0.up, fixture.expectedLatentDown[0], fixture.expectedLatentUp[0])
        #expect(abs(parsedD0.down - fixture.expectedLatentDown[0]).max().item(Float.self) <= 0.15)
        #expect(abs(parsedD0.up - fixture.expectedLatentUp[0]).max().item(Float.self) <= 0.15)

        let loadedProfile = try reader.loadRoutingProfile()
        let profileInfo = try #require(loadedProfile)
        #expect(profileInfo.slots == 16 && profileInfo.profile.layers.first?.rankedExperts.first?.expert == 1)

        let pleURL = dir.appending(component: "ple-fp8.gguf")
        let prefixHeader = try Edge0PLEGGUFHeader.parse(
            fromHeaderData: try FileHandle(forReadingFrom: pleURL).read(upToCount: 512)!,
            fileSize: nil
        )
        #expect(prefixHeader.embedDim == streamedModel.configuration.pleEmbeddingDim)
        #expect(prefixHeader.totalRows == streamedModel.configuration.pleVocabSize)

        let rowStore = try reader.openPLERowStore()
        defer { rowStore.close() }
        let fetched = try rowStore.lookup([0, 5, 17, 5])
        eval(fetched)
        let rawBytes = try (0 ..< 4).map { idx -> [UInt8] in
            let rowID = [0, 5, 17, 5][idx]
            return try rowStore.rawRowBytes(at: rowID)
        }.flatMap { $0 }
        let refDecoded = FP8NGramRowCodec.decodeRows(
            bytes: rawBytes,
            rowCount: 4,
            rowWidth: prefixHeader.embedDim,
            scales: [Float](repeating: fixture.pleScale, count: 4),
            blockSize: prefixHeader.embedDim,
            outputDType: .bfloat16
        )
        eval(refDecoded)
        #expect(abs(fetched.asType(.float32) - refDecoded.asType(.float32)).max().item(Float.self) == 0)

        try reader.install(into: streamedModel, mode: .streaming)
        try reader.install(into: residentModel, mode: .resident)
        streamedModel.attachNGramRowStore(rowStore)
        residentModel.attachNGramRowStore(rowStore)

        let prompt = [2, 11, 23, 7]
        let streamedTokens = try LookupFixture.baseline(streamedModel, prompt: prompt, maxTokens: 6)
        let residentTokens = try LookupFixture.baseline(residentModel, prompt: prompt, maxTokens: 6)
        expectTokenSequence(streamedTokens, residentTokens)
    }

    @Test("GGUFQwen4ExpLayout maps skeleton attention, GDN, hyper-connections, shared experts, and PLE tensors")
    func ggufQwen4ExpLayoutMapping() {
        let layout = GGUFQwen4ExpLayout()
        let tensors = [
            GGUFTensor(name: "token_embd.weight", type: .q8_0, dims: [64, 256], offset: 0),
            GGUFTensor(name: "hc_out_norm.weight", type: .f32, dims: [256], offset: 0),
            GGUFTensor(name: "blk.0.ssm_a", type: .f32, dims: [4], offset: 0),
            GGUFTensor(name: "blk.0.hc_attn_down.weight", type: .f16, dims: [256, 64], offset: 0),
            GGUFTensor(name: "blk.3.indexer.qk_proj.weight", type: .q8_0, dims: [64, 96], offset: 0),
            GGUFTensor(name: "blk.2.ple_proj.weight", type: .f16, dims: [16, 64], offset: 0),
            GGUFTensor(name: "blk.0.ffn_gate_shexp.weight", type: .q4K, dims: [64, 32], offset: 0),
        ]
        let mapped = tensors.compactMap { layout.plan($0) }
        #expect(mapped.count == tensors.count)
        #expect(mapped[0].target == "model.embed_tokens.weight")
        #expect(mapped[1].target == "model.hyper_connection_mixer.hc_norm.weight")
        #expect(mapped[2].target == "model.layers.0.linear_attn.A_log" && mapped[2].transform == .logOfNegated)
        #expect(mapped[3].target == "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight")
        #expect(mapped[4].target == "model.layers.3.self_attn.indexer.index_qk_proj.weight")
        #expect(mapped[5].target == "model.layers.2.ple.ple_proj.weight")
        #expect(mapped[6].target == "model.layers.0.mlp.shared_expert.gate_proj.weight")
    }
}

extension Edge0SyntheticPackTests {
    @Test("GroupLatentMoEMixer streamed single-token decode detects singleToken and LayerRouter guards latent zIn")
    func groupLatentSingleTokenAndLayerRouterGuard() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "latent-stream-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let model = try TinyModel.make(.qwen4ExpLatent) as! Qwen4ExpModel
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        eval(Array(flat.values))
        let shardURL = dir.appending(component: "model.safetensors")
        try MLX.save(arrays: flat, url: shardURL)

        let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        let resolved = LayerRouter.resolve(parent: "model.layers.0.mlp.switch_mlp", modules: modules, parameters: flat)
        let router = try #require(resolved.router)
        #expect(router.scores(MLXRandom.normal([1, 1, 2, 1, 32], dtype: .float32)) == nil)
        #expect(router.scores(MLXRandom.normal([1, 1, 32], dtype: .float32)) == nil)

        let shard = try SafetensorsShard(url: shardURL)
        let plan = try ExpertPlan(model: model, shards: [shard], quantization: nil)
        let store = try ExpertStore(files: [shardURL], layouts: plan.layouts, capacity: ByteCount(2) * 1_048_576)
        store.attachRouters(in: model)
        try ExpertStreamingLoader.install(store, in: model)
        model.invalidateCompiledTraces()

        let out = model(MLXArray([Int32(5)]).reshaped(1, 1), cache: nil)
        eval(out)
        #expect(store.groups.allSatisfy { $0.singleToken })
        let allFinite = out.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
        #expect(allFinite)
    }

    @Test("Edge0PackReader expands 1D shared_expert_gate, backfills PLE config, and rejects overflowing PLE GGUF dims")
    func edge0LoaderSkeletonGateAndOverflowGuards() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "edge0-backfill-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let baseJSON = TinyModel.Family.qwen4ExpLatent.config
            .replacingOccurrences(of: "\"latent_size\": 32", with: "\"latent_size\": 256")
            .replacingOccurrences(of: "\"model_type\": \"qwen4_exp_latent\"", with: "\"model_type\": \"qwen4_edge\"")
        let seedModel = try Qwen4ExpModel(configurationData: Data(baseJSON.utf8))
        _ = try Edge0SyntheticPackFixture.makeSyntheticPack(directory: dir, denseFormat: 8, model: seedModel)

        let strippedConfig = """
            {"model_type": "qwen4_edge", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4,
             "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
             "layer_types": ["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
             "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 32,
             "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4, "hc_count": 4, "hc_lowrank": 64,
             "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 32, "indexer_budget": 8,
             "indexer_compress_ratio": 2, "num_experts_per_token": 2, "ple_layer_idx": 2, "ple_ngram_size": 2}
            """
        try Data(strippedConfig.utf8).write(to: dir.appending(component: "config.json"))
        try Data(#"{"tokenizer_class": "LlamaTokenizerFast", "legacy": false}"#.utf8)
            .write(to: dir.appending(component: "tokenizer_config.json"))
        try Data(#"{"model": {"type": "BPE", "vocab": {"<unk>": 0, "a": 1}, "merges": [], "unk_token": "<unk>"}, "added_tokens": []}"#.utf8)
            .write(to: dir.appending(component: "tokenizer.json"))

        let expectedVocab = seedModel.configuration.pleVocabSize
        let expectedDim = seedModel.configuration.pleEmbeddingDim
        let container = try #require(await Edge0PackReader.loadContainer(from: dir, streaming: true))
        let backfilled = await container.perform { context in
            let q = context.model as? Qwen4ExpModel
            return q?.configuration.pleVocabSize == expectedVocab
                && q?.configuration.pleEmbeddingDim == expectedDim
        }
        #expect(backfilled)
        let reader = try Edge0PackReader(directory: dir)
        defer { reader.close() }
        #expect(try reader.loadSkeletonWeights()["model.layers.0.mlp.shared_expert_gate.weight"]?.shape == [1, 64])

        let badData = SyntheticGGUFWriter.makePLEHeaderData(dims: [Int.max, 2])
        #expect(throws: Edge0PackError.self) {
            _ = try Edge0PLEGGUFHeader.parse(fromHeaderData: badData, fileSize: nil)
        }
    }
}

private extension SyntheticGGUFWriter {
    static func makePLEHeaderData(dims: [Int]) -> Data {
        var out = Data()
        func appendLE<T: FixedWidthInteger>(_ v: T) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { out.append(contentsOf: $0) }
        }
        func appendStr(_ text: String) {
            let bytes = Data(text.utf8)
            appendLE(UInt64(bytes.count))
            out.append(bytes)
        }
        appendLE(GGUFFile.magic)
        appendLE(UInt32(3))
        appendLE(UInt64(1))
        appendLE(UInt64(0))
        appendStr(Edge0PLEGGUFHeader.tensorName)
        appendLE(UInt32(dims.count))
        for d in dims { appendLE(UInt64(d)) }
        appendLE(Edge0PLEGGUFHeader.fp8RawType)
        appendLE(UInt64(0))
        while !out.count.isMultiple(of: 32) { out.append(0) }
        return out
    }
}
