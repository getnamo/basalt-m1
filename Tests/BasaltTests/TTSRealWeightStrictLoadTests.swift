import Foundation
import Testing
import MLX
import MLXNN
import BasaltCore
@testable import BasaltInference

private enum StrictTTSFixtureHelper {
    static func writeExtensionlessSymlink(
        arrays: [String: MLXArray],
        blobsDir: URL,
        blobName: String,
        linkURL: URL
    ) throws {
        try FileManager.default.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: linkURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        let staging = blobsDir.appending(component: blobName + ".tmp.safetensors")
        let blob = blobsDir.appending(component: blobName)
        try MLX.save(arrays: arrays, url: staging)
        if FileManager.default.fileExists(atPath: blob.path) {
            try FileManager.default.removeItem(at: blob)
        }
        try FileManager.default.moveItem(at: staging, to: blob)
        try FileManager.default.createSymbolicLink(at: linkURL, withDestinationURL: blob)
    }

    static func writeShardedCheckpoint(
        arrays: [String: MLXArray],
        in directory: URL,
        blobsDir: URL? = nil
    ) throws {
        let sortedKeys = arrays.keys.sorted()
        let splitAt = max(1, sortedKeys.count / 2)
        var shard1: [String: MLXArray] = [:]
        var shard2: [String: MLXArray] = [:]
        var weightMap: [String: String] = [:]
        for (idx, key) in sortedKeys.enumerated() {
            guard let val = arrays[key] else { continue }
            if idx < splitAt {
                shard1[key] = val
                weightMap[key] = "model-00001-of-00002.safetensors"
            } else {
                shard2[key] = val
                weightMap[key] = "model-00002-of-00002.safetensors"
            }
        }
        let s1URL = directory.appending(component: "model-00001-of-00002.safetensors")
        let s2URL = directory.appending(component: "model-00002-of-00002.safetensors")
        if let blobsDir {
            try writeExtensionlessSymlink(arrays: shard1, blobsDir: blobsDir, blobName: "blob_shard_1", linkURL: s1URL)
            try writeExtensionlessSymlink(arrays: shard2, blobsDir: blobsDir, blobName: "blob_shard_2", linkURL: s2URL)
        } else {
            try MLX.save(arrays: shard1, url: s1URL)
            try MLX.save(arrays: shard2, url: s2URL)
        }
        let indexObj: [String: Any] = ["metadata": [:], "weight_map": weightMap]
        let indexData = try JSONSerialization.data(withJSONObject: indexObj, options: [.sortedKeys])
        try indexData.write(to: directory.appending(component: "model.safetensors.index.json"))
    }

    static func exportKokoroRaw(from model: KokoroStyleTTS2Model) -> [String: MLXArray] {
        var raw: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            let ckptKey = reverseKokoroKey(key)
            if value.ndim == 3 && key.hasSuffix(".weight") {
                let prefix = String(ckptKey.dropLast(7))
                let pt = key.contains(".ups.") ? value.transposed(2, 0, 1) : value.transposed(0, 2, 1)
                let norm = sqrt(pt.square().sum(axes: [1, 2], keepDims: true) + Float(1e-12))
                raw[prefix + ".weight_g"] = norm
                raw[prefix + ".weight_v"] = pt
            } else if value.ndim == 3 && (key.contains(".alpha1.") || key.contains(".alpha2.")) {
                raw[ckptKey] = value.transposed(0, 2, 1)
            } else {
                raw[ckptKey] = value
            }
        }
        return raw
    }

    static func exportCosyVoice3Raw(
        from module: CosyVoice3PipelineModule,
        pytorchLayout: Bool = true,
        aliasPrefixes: Bool = false
    ) -> [String: MLXArray] {
        var raw: [String: MLXArray] = [:]
        for (key, value) in module.parameters().flattened() {
            let outKey = aliasPrefixes ? aliasCosyKey(key) : key
            if pytorchLayout && value.ndim == 3 && key.hasSuffix(".weight") {
                if key.hasSuffix("mel_upsample.weight") {
                    let pt = value.transposed(2, 0, 1)
                    let prefix = String(outKey.dropLast(7))
                    let norm = sqrt(pt.square().sum(axes: [1, 2], keepDims: true) + Float(1e-12))
                    raw[prefix + ".weight_g"] = norm
                    raw[prefix + ".weight_v"] = pt
                } else {
                    raw[outKey] = value.transposed(0, 2, 1)
                }
            } else {
                raw[outKey] = value
            }
        }
        return raw
    }

    static func writeCosyVoice3Config(_ cfg: CosyVoice3Config, to directory: URL) throws {
        let obj: [String: Any] = [
            "model_id": cfg.modelID,
            "text_vocab_size": cfg.textVocabSize,
            "fsq_speech_tokens": cfg.fsqSpeechTokens,
            "talker_hidden_size": cfg.talkerHiddenSize,
            "dit_hidden_size": cfg.ditHiddenSize,
            "dit_heads": cfg.ditHeads,
            "mel_bins": cfg.melBins,
            "speaker_dim": cfg.speakerDim,
            "pre_lookahead_len": cfg.preLookaheadLen,
            "token_rate_hz": cfg.tokenRateHz,
            "mel_rate_hz": cfg.melRateHz,
            "ode_steps": cfg.odeSteps,
            "cfg_strength": Double(cfg.cfgStrength),
            "upsample_stride": cfg.upsampleStride,
            "n_fft": cfg.nFFT,
            "hop_length": cfg.hopLength,
            "sample_rate": cfg.sampleRate,
        ]
        let data = try JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])
        try data.write(to: directory.appending(component: "config.json"))
    }

    static func exportF5Raw(from model: F5DiTModel) -> [String: MLXArray] {
        var raw: [String: MLXArray] = ["initted": MLXArray(true), "step": MLXArray(Int32(1))]
        for (key, value) in model.parameters().flattened() {
            let ckptKey = reverseF5Key(key)
            if key.hasSuffix(".weight") && value.ndim == 3 {
                raw[ckptKey] = value.transposed(0, 2, 1)
            } else {
                raw[ckptKey] = value
            }
        }
        return raw
    }

    static func exportVocosRaw(from model: VocosModel) -> [String: MLXArray] {
        var raw: [String: MLXArray] = ["head.istft.window": MLXArray.ones([model.head.nFFT], dtype: .float32)]
        for (key, value) in model.parameters().flattened() {
            let ckptKey = key == "mel_fb" ? "feature_extractor.mel_spec.mel_scale.fb" : key
            if key.hasSuffix(".weight") && value.ndim == 3 {
                raw[ckptKey] = value.transposed(0, 2, 1)
            } else {
                raw[ckptKey] = value
            }
        }
        return raw
    }
}

private extension StrictTTSFixtureHelper {
    static func assertCorruptedError(_ error: BasaltError?, contains substring: String) {
        guard case .weightsCorrupted(_, let reason) = error else {
            Issue.record("expected BasaltError.weightsCorrupted naming '\(substring)', got \(String(describing: error))")
            return
        }
        #expect(reason.contains(substring))
    }

    private static func aliasCosyKey(_ key: String) -> String {
        if key.hasPrefix("talker.") { return "llm." + key.dropFirst("talker.".count) }
        if key.hasPrefix("dit.") { return "flow.decoder.estimator." + key.dropFirst("dit.".count) }
        if key.hasPrefix("hift.") { return "vocoder." + key.dropFirst("hift.".count) }
        return key
    }

    private static func reverseKokoroKey(_ key: String) -> String {
        if key.hasPrefix("bert.encoder.layer.") {
            return "bert.encoder.albert_layer_groups.0.albert_layers.0." + key.dropFirst("bert.encoder.layer.".count)
        }
        if key.hasPrefix("decoder.asr_res.") {
            return "decoder.asr_res.0." + key.dropFirst("decoder.asr_res.".count)
        }
        if key.hasPrefix("predictor.duration_proj.") {
            return "predictor.duration_proj.linear_layer." + key.dropFirst("predictor.duration_proj.".count)
        }
        if key.hasPrefix("text_encoder.cnn_conv.") {
            let parts = key.split(separator: ".")
            return "text_encoder.cnn.\(parts[2]).0.\(parts[3...].joined(separator: "."))"
        }
        if key.hasPrefix("text_encoder.cnn_norm.") {
            let parts = key.split(separator: ".")
            return "text_encoder.cnn.\(parts[2]).1.\(parts[3...].joined(separator: "."))"
        }
        if key.hasPrefix("predictor.text_encoder.lstms.") {
            let parts = key.split(separator: ".")
            let idx = (Int(parts[3]) ?? 0) * 2
            return "predictor.text_encoder.lstms.\(idx).\(parts[4...].joined(separator: "."))"
        }
        if key.hasPrefix("predictor.text_encoder.norms.") {
            let parts = key.split(separator: ".")
            let idx = (Int(parts[3]) ?? 0) * 2 + 1
            return "predictor.text_encoder.lstms.\(idx).\(parts[4...].joined(separator: "."))"
        }
        return key
    }

    private static func reverseF5Key(_ key: String) -> String {
        if key == "rotary_inv_freq" { return "ema_model.transformer.rotary_embed.inv_freq" }
        if key.hasPrefix("norm_out.") { return "ema_model.transformer.norm_out.linear." + key.dropFirst("norm_out.".count) }
        if key.hasPrefix("time_embed.fc1.") { return "ema_model.transformer.time_embed.time_mlp.0." + key.dropFirst("time_embed.fc1.".count) }
        if key.hasPrefix("time_embed.fc2.") { return "ema_model.transformer.time_embed.time_mlp.2." + key.dropFirst("time_embed.fc2.".count) }
        if key.hasPrefix("input_embed.conv0.") { return "ema_model.transformer.input_embed.conv_pos_embed.conv1d.0." + key.dropFirst("input_embed.conv0.".count) }
        if key.hasPrefix("input_embed.conv2.") { return "ema_model.transformer.input_embed.conv_pos_embed.conv1d.2." + key.dropFirst("input_embed.conv2.".count) }
        if key.hasPrefix("text_embed.text_blocks.") {
            return "ema_model.transformer." + key
                .replacingOccurrences(of: ".grn_gamma", with: ".grn.gamma")
                .replacingOccurrences(of: ".grn_beta", with: ".grn.beta")
        }
        if key.hasPrefix("blocks.") {
            let mapped = String(key.dropFirst("blocks.".count))
                .replacingOccurrences(of: ".attn_norm.", with: ".attn_norm.linear.")
                .replacingOccurrences(of: ".to_out.", with: ".attn.to_out.0.")
                .replacingOccurrences(of: ".to_q.", with: ".attn.to_q.")
                .replacingOccurrences(of: ".to_k.", with: ".attn.to_k.")
                .replacingOccurrences(of: ".to_v.", with: ".attn.to_v.")
                .replacingOccurrences(of: ".ff_in.", with: ".ff.ff.0.0.")
                .replacingOccurrences(of: ".ff_out.", with: ".ff.ff.2.")
            return "ema_model.transformer.transformer_blocks." + mapped
        }
        return "ema_model.transformer." + key
    }
}

@Suite("TTS real-weight strict loading for Kokoro-82M, CosyVoice 3, and F5-TTS (#821)", .serialized)
struct TTSRealWeightStrictLoadTests {
    @Test("Kokoro-82M loads 100% of weights strictly across direct, HF extensionless symlink, and sharded checkpoints")
    func kokoroStrictLoadCompleteSymlinkAndSharded() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "tts-strict-kokoro-\(UUID().uuidString)")
        let directDir = root.appending(component: "direct")
        let linkDir = root.appending(component: "hf-symlink")
        let shardDir = root.appending(component: "sharded")
        let blobsDir = root.appending(component: "blobs")
        try FileManager.default.createDirectory(at: directDir.appending(component: "voices"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: linkDir.appending(component: "voices"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: shardDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let src = withRandomState(MLXRandom.RandomState(seed: 101)) {
            KokoroStyleTTS2Model(vocabSize: 32, hiddenDim: 32, styleDim: 16, maxDur: 8, nFFT: 20, hopLength: 5)
        }
        eval(src)
        let raw = StrictTTSFixtureHelper.exportKokoroRaw(from: src)
        let expectedCount = src.parameters().flattened().count
        try MLX.save(arrays: raw, url: directDir.appending(component: "kokoro-v1_0.safetensors"))
        let style = withRandomState(MLXRandom.RandomState(seed: 102)) { MLXRandom.normal([8, 1, 32], dtype: .float32) }
        try MLX.save(arrays: ["voice": style], url: directDir.appending(component: "voices/af_heart.safetensors"))
        try StrictTTSFixtureHelper.writeExtensionlessSymlink(
            arrays: raw, blobsDir: blobsDir, blobName: "kokoro_sha256_blob",
            linkURL: linkDir.appending(component: "kokoro-v1_0.safetensors")
        )
        try StrictTTSFixtureHelper.writeExtensionlessSymlink(
            arrays: ["voice": style], blobsDir: blobsDir, blobName: "voice_sha256_blob",
            linkURL: linkDir.appending(component: "voices/af_heart.safetensors")
        )
        try StrictTTSFixtureHelper.writeShardedCheckpoint(arrays: raw, in: shardDir, blobsDir: blobsDir)

        let directModel = KokoroStyleTTS2Model(vocabSize: 32, hiddenDim: 32, styleDim: 16, maxDur: 8, nFFT: 20, hopLength: 5)
        let directReport = try KokoroWeightLoader.loadStrict(fromDirectory: directDir, into: directModel)
        let linkModel = KokoroStyleTTS2Model(vocabSize: 32, hiddenDim: 32, styleDim: 16, maxDur: 8, nFFT: 20, hopLength: 5)
        let linkReport = try KokoroWeightLoader.loadStrict(fromDirectory: linkDir, into: linkModel)
        let shardModel = KokoroStyleTTS2Model(vocabSize: 32, hiddenDim: 32, styleDim: 16, maxDur: 8, nFFT: 20, hopLength: 5)
        let shardReport = try KokoroWeightLoader.loadStrict(fromDirectory: shardDir, into: shardModel)
        #expect(directReport.modelParameterCount == expectedCount && directReport.fusedWeightNormCount > 0)
        #expect(linkReport.modelParameterCount == expectedCount && shardReport.modelParameterCount == expectedCount)

        let cfg = KokoroMLXConfig(modelID: "kokoro-strict", vocabSize: 32, hiddenDim: 32, styleDim: 16)
        let s1 = KokoroMLXSynthesizer(realModel: directModel, config: cfg, directory: directDir, report: directReport)
        let s2 = KokoroMLXSynthesizer(realModel: linkModel, config: cfg, directory: linkDir, report: linkReport)
        var w1: [Float] = []
        for try await chunk in await s1.synthesizeTokens([0, 2, 4, 6, 0], voice: "af_heart") { w1.append(contentsOf: chunk.samples) }
        var w2: [Float] = []
        for try await chunk in await s2.synthesizeTokens([0, 2, 4, 6, 0], voice: "af_heart") { w2.append(contentsOf: chunk.samples) }
        #expect(!w1.isEmpty && TTSWaveformMetrics.allFinite(w1) && TTSWaveformMetrics.rms(w1) > 1e-4)
        #expect(w1.count == w2.count && (zip(w1, w2).map { abs($0 - $1) }.max() ?? 1) < 1e-4)
        await s1.unload()
        await s2.unload()
    }

    @Test("Kokoro-82M strict load fails loudly naming any removed duration, decoder, or vocoder tensor")
    func kokoroStrictLoadRejectsMissingKeyNamingTensor() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "tts-strict-kokoro-err-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let src = withRandomState(MLXRandom.RandomState(seed: 103)) {
            KokoroStyleTTS2Model(vocabSize: 32, hiddenDim: 32, styleDim: 16, maxDur: 8, nFFT: 20, hopLength: 5)
        }
        eval(src)
        let raw = StrictTTSFixtureHelper.exportKokoroRaw(from: src)
        let dropCases: [(dropKeys: [String], expectedMissing: String)] = [
            (["predictor.duration_proj.linear_layer.weight"], "predictor.duration_proj.weight"),
            (["decoder.encode.conv1.weight_g", "decoder.encode.conv1.weight_v"], "decoder.encode.conv1.weight"),
            (["decoder.generator.conv_post.bias"], "decoder.generator.conv_post.bias"),
        ]
        for (idx, item) in dropCases.enumerated() {
            var partial = raw
            for key in item.dropKeys { partial.removeValue(forKey: key) }
            let url = root.appending(component: "kokoro-missing-\(idx).safetensors")
            try MLX.save(arrays: partial, url: url)
            let target = KokoroStyleTTS2Model(vocabSize: 32, hiddenDim: 32, styleDim: 16, maxDur: 8, nFFT: 20, hopLength: 5)
            let err = #expect(throws: BasaltError.self) {
                _ = try KokoroWeightLoader.loadStrict(from: url, into: target)
            }
            StrictTTSFixtureHelper.assertCorruptedError(err, contains: item.expectedMissing)
        }
    }

    @Test("CosyVoice 3 loads 100% of Talker, DiT, and HiFT weights strictly across direct, symlink, sharded, and multi-file checkpoints")
    func cosyVoice3StrictLoadCompleteSymlinkShardedAndMultiFile() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "tts-strict-cosy3-\(UUID().uuidString)")
        let directDir = root.appending(component: "direct")
        let linkDir = root.appending(component: "hf-symlink")
        let shardDir = root.appending(component: "sharded")
        let multiDir = root.appending(component: "multifile")
        let blobsDir = root.appending(component: "blobs")
        let cfg = CosyVoice3Config.tiny
        for d in [directDir, linkDir, shardDir, multiDir] {
            try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
            try StrictTTSFixtureHelper.writeCosyVoice3Config(cfg, to: d)
        }
        defer { try? FileManager.default.removeItem(at: root) }

        let src = withRandomState(MLXRandom.RandomState(seed: 201)) { CosyVoice3PipelineModule(cfg) }
        eval(src)
        let expectedCount = src.parameters().flattened().count
        let raw = StrictTTSFixtureHelper.exportCosyVoice3Raw(from: src, pytorchLayout: true, aliasPrefixes: true)
        try MLX.save(arrays: raw, url: directDir.appending(component: "model.safetensors"))
        try StrictTTSFixtureHelper.writeExtensionlessSymlink(
            arrays: raw, blobsDir: blobsDir, blobName: "cosy3_sha256_blob",
            linkURL: linkDir.appending(component: "cosyvoice3.safetensors")
        )
        try StrictTTSFixtureHelper.writeShardedCheckpoint(arrays: raw, in: shardDir, blobsDir: blobsDir)
        let llm = raw.filter { $0.key.hasPrefix("llm.") }
        let flow = raw.filter { $0.key.hasPrefix("flow.") }
        let hift = raw.filter { $0.key.hasPrefix("vocoder.") }
        try MLX.save(arrays: llm, url: multiDir.appending(component: "llm.safetensors"))
        try MLX.save(arrays: flow, url: multiDir.appending(component: "flow.safetensors"))
        try MLX.save(arrays: hift, url: multiDir.appending(component: "hift.safetensors"))

        let directSynth = try CosyVoice3Synthesizer(directory: directDir, modelID: cfg.modelID)
        let linkSynth = try CosyVoice3Synthesizer(directory: linkDir, modelID: cfg.modelID)
        let shardSynth = try CosyVoice3Synthesizer(directory: shardDir, modelID: cfg.modelID)
        let multiSynth = try CosyVoice3Synthesizer(directory: multiDir, modelID: cfg.modelID)
        #expect(directSynth.strictLoadReport?.modelParameterCount == expectedCount)
        #expect(directSynth.strictLoadReport?.fusedWeightNormCount == 1)
        #expect(linkSynth.strictLoadReport?.modelParameterCount == expectedCount)
        #expect(shardSynth.strictLoadReport?.modelParameterCount == expectedCount)
        #expect(multiSynth.strictLoadReport?.modelParameterCount == expectedCount)

        let req = try SpeechRequest(model: cfg.modelID, input: "Strict CosyVoice 3 check.", voice: "cosy_en")
        let w1 = try await Self.collectSamples(directSynth, req)
        let w2 = try await Self.collectSamples(linkSynth, req)
        let w3 = try await Self.collectSamples(shardSynth, req)
        let w4 = try await Self.collectSamples(multiSynth, req)
        #expect(!w1.isEmpty && TTSWaveformMetrics.allFinite(w1) && TTSWaveformMetrics.rms(w1) > 1e-4)
        #expect(w1.count == w2.count && (zip(w1, w2).map { abs($0 - $1) }.max() ?? 1) < 1e-4)
        #expect(w1.count == w3.count && (zip(w1, w3).map { abs($0 - $1) }.max() ?? 1) < 1e-4)
        #expect(w1.count == w4.count && (zip(w1, w4).map { abs($0 - $1) }.max() ?? 1) < 1e-4)
        await directSynth.unload()
        await linkSynth.unload()
        await shardSynth.unload()
        await multiSynth.unload()
    }

    @Test("CosyVoice 3 strict load rejects empty directories and fails loudly naming any removed Talker, DiT, or HiFT tensor")
    func cosyVoice3StrictLoadRejectsEmptyAndMissingKeyNamingTensor() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "tts-strict-cosy3-err-\(UUID().uuidString)")
        let emptyDir = root.appending(component: "empty")
        try FileManager.default.createDirectory(at: emptyDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let cfg = CosyVoice3Config.tiny
        try StrictTTSFixtureHelper.writeCosyVoice3Config(cfg, to: emptyDir)
        #expect(throws: BasaltError.self) {
            _ = try CosyVoice3Synthesizer(directory: emptyDir, modelID: cfg.modelID)
        }

        let src = withRandomState(MLXRandom.RandomState(seed: 202)) { CosyVoice3PipelineModule(cfg) }
        eval(src)
        let raw = StrictTTSFixtureHelper.exportCosyVoice3Raw(from: src, pytorchLayout: true, aliasPrefixes: true)
        let dropCases: [(dropKeys: [String], expectedMissing: String)] = [
            (["llm.llm_decoder.weight"], "talker.llm_decoder.weight"),
            (["flow.decoder.estimator.vel_out.weight"], "dit.vel_out.weight"),
            (["vocoder.mel_upsample.weight_g", "vocoder.mel_upsample.weight_v"], "hift.mel_upsample.weight"),
        ]
        for (idx, item) in dropCases.enumerated() {
            let badDir = root.appending(component: "cosy-missing-\(idx)")
            try FileManager.default.createDirectory(at: badDir, withIntermediateDirectories: true)
            try StrictTTSFixtureHelper.writeCosyVoice3Config(cfg, to: badDir)
            var partial = raw
            for key in item.dropKeys { partial.removeValue(forKey: key) }
            try MLX.save(arrays: partial, url: badDir.appending(component: "model.safetensors"))
            let err = #expect(throws: BasaltError.self) {
                _ = try CosyVoice3Synthesizer(directory: badDir, modelID: cfg.modelID)
            }
            StrictTTSFixtureHelper.assertCorruptedError(err, contains: item.expectedMissing)
        }
    }
}

extension TTSRealWeightStrictLoadTests {
    @Test("F5-TTS + Vocos load 100% of DiT and vocoder weights strictly across direct, HF symlink, and sharded checkpoints")
    func f5AndVocosStrictLoadCompleteSymlinkAndSharded() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "tts-strict-f5-\(UUID().uuidString)")
        let directDir = root.appending(component: "direct")
        let linkDir = root.appending(component: "hf-symlink")
        let shardDir = root.appending(component: "sharded")
        let blobsDir = root.appending(component: "blobs")
        for d in [directDir, linkDir, shardDir] {
            try FileManager.default.createDirectory(at: d.appending(component: "vocos"), withIntermediateDirectories: true)
        }
        defer { try? FileManager.default.removeItem(at: root) }

        let vocabData = Data(" \na\nb\nc\n".utf8)
        try vocabData.write(to: directDir.appending(component: "vocab.txt"))
        try FileManager.default.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        let vocabBlob = blobsDir.appending(component: "vocab_sha256_blob")
        try vocabData.write(to: vocabBlob)
        try FileManager.default.createSymbolicLink(at: linkDir.appending(component: "vocab.txt"), withDestinationURL: vocabBlob)

        let srcDiT = withRandomState(MLXRandom.RandomState(seed: 301)) { Self.makeTinyDiT() }
        let srcVocos = withRandomState(MLXRandom.RandomState(seed: 302)) { Self.makeTinyVocos() }
        eval(srcDiT, srcVocos)
        let f5Raw = StrictTTSFixtureHelper.exportF5Raw(from: srcDiT)
        let vocosRaw = StrictTTSFixtureHelper.exportVocosRaw(from: srcVocos)
        let expectedF5Count = srcDiT.parameters().flattened().count

        try MLX.save(arrays: f5Raw, url: directDir.appending(component: "model_v1.safetensors"))
        try MLX.save(arrays: vocosRaw, url: directDir.appending(component: "vocos/model.safetensors"))
        try StrictTTSFixtureHelper.writeExtensionlessSymlink(
            arrays: f5Raw, blobsDir: blobsDir, blobName: "f5_sha256_blob",
            linkURL: linkDir.appending(component: "model_v1.safetensors")
        )
        try StrictTTSFixtureHelper.writeExtensionlessSymlink(
            arrays: vocosRaw, blobsDir: blobsDir, blobName: "vocos_sha256_blob",
            linkURL: linkDir.appending(component: "vocos/model.safetensors")
        )
        try StrictTTSFixtureHelper.writeShardedCheckpoint(arrays: f5Raw, in: shardDir, blobsDir: blobsDir)

        let (s1, r1) = try Self.loadTinyF5Synthesizer(from: directDir)
        let (s2, r2) = try Self.loadTinyF5Synthesizer(from: linkDir)
        let rShard = try F5TTSWeightLoader.loadStrict(from: shardDir, into: Self.makeTinyDiT())
        #expect(r1.modelParameterCount == expectedF5Count && r2.modelParameterCount == expectedF5Count)
        #expect(rShard.modelParameterCount == expectedF5Count)

        let ref = (0 ..< 128).map { i in Float(0.25) * sin(Float(i) * 0.2) }
        let opts = F5SynthesisOptions(steps: 4, cfgStrength: 1.5, seed: 19)
        let w1 = await s1.synthesize(text: "ab", referenceAudio: ref, referenceText: "ba", options: opts)
        let w2 = await s2.synthesize(text: "ab", referenceAudio: ref, referenceText: "ba", options: opts)
        #expect(!w1.isEmpty && TTSWaveformMetrics.allFinite(w1) && TTSWaveformMetrics.rms(w1) > 1e-4)
        #expect(w1.count == w2.count && (zip(w1, w2).map { abs($0 - $1) }.max() ?? 1) < 1e-4)
        await s1.unload()
        await s2.unload()
    }

    @Test("F5-TTS + Vocos strict load fails loudly naming any removed DiT or Vocos vocoder tensor")
    func f5AndVocosStrictLoadRejectsMissingKeyNamingTensor() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "tts-strict-f5-err-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let srcDiT = withRandomState(MLXRandom.RandomState(seed: 303)) {
            F5DiTModel(vocabSize: 32, dim: 32, depth: 2, heads: 2, melDim: 8)
        }
        let srcVocos = withRandomState(MLXRandom.RandomState(seed: 304)) {
            VocosModel(nMels: 8, dim: 16, intermediateDim: 32, numLayers: 2, nFFT: 32, hopLength: 8)
        }
        eval(srcDiT, srcVocos)
        let f5Raw = StrictTTSFixtureHelper.exportF5Raw(from: srcDiT)
        let vocosRaw = StrictTTSFixtureHelper.exportVocosRaw(from: srcVocos)

        let f5DropCases: [(rawKey: String, expectedMissing: String)] = [
            ("ema_model.transformer.proj_out.weight", "proj_out.weight"),
            ("ema_model.transformer.transformer_blocks.0.attn.to_q.weight", "blocks.0.to_q.weight"),
        ]
        for (idx, item) in f5DropCases.enumerated() {
            let badDir = root.appending(component: "f5-missing-\(idx)")
            try FileManager.default.createDirectory(at: badDir, withIntermediateDirectories: true)
            var partial = f5Raw
            partial.removeValue(forKey: item.rawKey)
            try MLX.save(arrays: partial, url: badDir.appending(component: "model_v1.safetensors"))
            let target = F5DiTModel(vocabSize: 32, dim: 32, depth: 2, heads: 2, melDim: 8)
            let err = #expect(throws: BasaltError.self) {
                _ = try F5TTSWeightLoader.loadStrict(from: badDir, into: target)
            }
            StrictTTSFixtureHelper.assertCorruptedError(err, contains: item.expectedMissing)
        }

        let vocosDropCases: [(rawKey: String, expectedMissing: String)] = [
            ("head.out.weight", "head.out.weight"),
            ("feature_extractor.mel_spec.mel_scale.fb", "mel_fb"),
        ]
        for (idx, item) in vocosDropCases.enumerated() {
            let badDir = root.appending(component: "vocos-missing-\(idx)")
            try FileManager.default.createDirectory(at: badDir, withIntermediateDirectories: true)
            var partial = vocosRaw
            partial.removeValue(forKey: item.rawKey)
            try MLX.save(arrays: partial, url: badDir.appending(component: "model.safetensors"))
            let err = #expect(throws: BasaltError.self) {
                _ = try VocosModel.loadStrict(
                    from: badDir,
                    into: VocosModel(nMels: 8, dim: 16, intermediateDim: 32, numLayers: 2, nFFT: 32, hopLength: 8)
                )
            }
            StrictTTSFixtureHelper.assertCorruptedError(err, contains: item.expectedMissing)
        }
    }

    private static func makeTinyDiT() -> F5DiTModel {
        F5DiTModel(vocabSize: 32, dim: 32, depth: 2, heads: 2, melDim: 8)
    }

    private static func makeTinyVocos() -> VocosModel {
        VocosModel(nMels: 8, dim: 16, intermediateDim: 32, numLayers: 2, nFFT: 32, hopLength: 8)
    }

    private static func loadTinyF5Synthesizer(
        from directory: URL
    ) throws -> (F5TTSSynthesizer, F5TTSWeightLoader.StrictLoadReport) {
        let dit = makeTinyDiT()
        let report = try F5TTSWeightLoader.loadStrict(from: directory, into: dit)
        let vocos = try VocosModel.loadStrict(from: directory.appending(component: "vocos"), into: makeTinyVocos())
        let vocab = try F5TTSWeightLoader.loadVocab(from: directory)
        return (F5TTSSynthesizer(dit: dit, vocos: vocos, vocab: vocab, report: report), report)
    }

    private static func collectSamples(
        _ synthesizer: any SpeechSynthesizer,
        _ request: SpeechRequest
    ) async throws -> [Float] {
        var samples: [Float] = []
        for try await chunk in try await synthesizer.synthesize(request) {
            samples.append(contentsOf: chunk.samples)
        }
        return samples
    }
}

extension TTSRealWeightStrictLoadTests {
    @Test("TTSStrictWeightLoader.fuseWeightNorm clamps zero norm, stays exact at 1e-6, supports NHWC dim-2, and rejects shape mismatch")
    func weightNormZeroSmallNHWCAndMismatch() throws {
        let zeroV = MLXArray.zeros([2, 3, 4], dtype: .float32)
        let gOne = MLXArray.ones([2, 1, 1], dtype: .float32) * Float(2.0)
        let fusedZero = try TTSStrictWeightLoader.fuseWeightNorm(g: gOne, v: zeroV, key: "zero", family: "tts", path: "p")
        eval(fusedZero)
        let zeroVals = fusedZero.reshaped(-1).asArray(Float.self)
        #expect(TTSWaveformMetrics.allFinite(zeroVals) && zeroVals.allSatisfy { $0 == 0 })

        let smallV = MLXArray([Float(1e-6), 0, 0, 0, Float(1e-6), 0]).reshaped(2, 1, 3)
        let fusedSmall = try TTSStrictWeightLoader.fuseWeightNorm(g: gOne, v: smallV, key: "small", family: "tts", path: "p")
        eval(fusedSmall)
        let smallVals = fusedSmall.reshaped(-1).asArray(Float.self)
        #expect(abs(smallVals[0] - 2.0) < 1e-4 && abs(smallVals[4] - 2.0) < 1e-4)

        let vNHWC = MLXArray([Float(3.0), 0, 4.0, 0]).reshaped(2, 1, 2).asType(.bfloat16)
        let gDim2 = MLXArray([Float(5.0), 5.0]).reshaped(1, 1, 2).asType(.bfloat16)
        let fusedDim2 = try TTSStrictWeightLoader.fuseWeightNorm(g: gDim2, v: vNHWC, key: "nhwc", family: "tts", path: "p")
        eval(fusedDim2)
        let dim2Vals = fusedDim2.asType(.float32).reshaped(-1).asArray(Float.self)
        #expect(abs(dim2Vals[0] - 3.0) < 1e-2 && abs(dim2Vals[2] - 4.0) < 1e-2)

        let badG = MLXArray.ones([5, 1, 1], dtype: .float32)
        let err = #expect(throws: BasaltError.self) {
            _ = try TTSStrictWeightLoader.fuseWeightNorm(g: badG, v: zeroV, key: "bad", family: "tts", path: "p")
        }
        StrictTTSFixtureHelper.assertCorruptedError(err, contains: "incompatible weight_norm shapes")
    }

    @Test("Kokoro strict loader accepts already-NHWC MLX checkpoints, ignores directory named safetensors, and blocks voice path traversal")
    func kokoroNHWCLoadDirectoryGuardAndVoiceTraversal() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "tts-strict-kokoro-nhwc-\(UUID().uuidString)")
        let nhwcDir = root.appending(component: "nhwc")
        let fakeDir = root.appending(component: "fakedir")
        try FileManager.default.createDirectory(at: nhwcDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: fakeDir.appending(component: "kokoro-v1_0.safetensors"),
            withIntermediateDirectories: true
        )
        defer { try? FileManager.default.removeItem(at: root) }

        let src = withRandomState(MLXRandom.RandomState(seed: 401)) {
            KokoroStyleTTS2Model(vocabSize: 32, hiddenDim: 32, styleDim: 16, maxDur: 8, nFFT: 20, hopLength: 5)
        }
        eval(src)
        let nhwcRaw = Dictionary(uniqueKeysWithValues: src.parameters().flattened())
        try MLX.save(arrays: nhwcRaw, url: nhwcDir.appending(component: "kokoro-v1_0.safetensors"))

        let dst = KokoroStyleTTS2Model(vocabSize: 32, hiddenDim: 32, styleDim: 16, maxDur: 8, nFFT: 20, hopLength: 5)
        let report = try KokoroWeightLoader.loadStrict(fromDirectory: nhwcDir, into: dst)
        #expect(report.modelParameterCount == nhwcRaw.count && report.fusedWeightNormCount == 0)

        #expect(KokoroWeightLoader.findModelSafetensors(in: fakeDir) == nil)
        let dirErr = #expect(throws: BasaltError.self) {
            _ = try KokoroWeightLoader.loadStrict(fromDirectory: fakeDir, into: dst)
        }
        StrictTTSFixtureHelper.assertCorruptedError(dirErr, contains: "missing safetensors")

        let travErr = #expect(throws: BasaltError.self) {
            _ = try KokoroWeightLoader.loadVoiceStyle(voice: "../escape", in: nhwcDir)
        }
        StrictTTSFixtureHelper.assertCorruptedError(travErr, contains: "invalid voice identifier")
    }

    @Test("FP32 promotion prevents NaN/Inf in F5 GRN, Kokoro AdaIN, and Vocos iSTFT head under FP16 high-magnitude activations")
    func fp32PromotionPreventsFP16AudioAndGRNOverflow() throws {
        let block = withRandomState(MLXRandom.RandomState(seed: 402)) { F5ConvNeXtV2Block(dim: 8, intermediateDim: 16) }
        try block.update(
            parameters: ModuleParameters.unflattened([("pwconv1.bias", MLXArray.ones([16], dtype: .float16) * Float16(40.0))]),
            verify: .noUnusedKeys
        )
        block.update(parameters: block.parameters().mapValues { $0.asType(.float16) })
        eval(block)
        let ramp = MLXArray((0 ..< (128 * 8)).map { Float($0 % 17 - 8) }).reshaped(1, 128, 8).asType(.float16)
        let grnOut = block(ramp).asType(.float32)
        eval(grnOut)
        #expect(TTSWaveformMetrics.allFinite(grnOut.reshaped(-1).asArray(Float.self)))

        let adain = withRandomState(MLXRandom.RandomState(seed: 403)) { KokoroAdaIN1d(styleDim: 8, channels: 8) }
        eval(adain)
        let alt = MLXArray((0 ..< 32).map { $0.isMultiple(of: 2) ? Float(300) : Float(-300) }).reshaped(1, 32, 1)
        let highAct = broadcast(alt, to: [1, 32, 8]).asType(.float16)
        let style = MLXArray.ones([1, 8], dtype: .float16)
        let adainOut = adain(highAct, style: style).asType(.float32)
        eval(adainOut)
        let adainVals = adainOut.reshaped(-1).asArray(Float.self)
        #expect(TTSWaveformMetrics.allFinite(adainVals) && TTSWaveformMetrics.rms(adainVals) > 0.1)

        let head = withRandomState(MLXRandom.RandomState(seed: 404)) { VocosISTFTHead(dim: 8, nFFT: 32, hopLength: 8) }
        try head.update(
            parameters: ModuleParameters.unflattened([("out.bias", MLXArray.ones([34], dtype: .float32) * Float(50.0))]),
            verify: .noUnusedKeys
        )
        eval(head)
        let hugeLogits = (MLXArray.ones([1, 4, 8], dtype: .float32) * Float(80.0)).asType(.float16)
        let wave = head(hugeLogits).asType(.float32)
        eval(wave)
        let waveVals = wave.reshaped(-1).asArray(Float.self)
        #expect(!waveVals.isEmpty && TTSWaveformMetrics.allFinite(waveVals))
    }

    @Test("CosyVoice3 causal attention preserves strict multi-head causality, FP16 stability, non-divisible head fallback, and empty sequence safety")
    func cosyVoice3CausalAttentionAndEmptyEdgeCases() throws {
        let cfg = CosyVoice3Config.tiny
        let dit = withRandomState(MLXRandom.RandomState(seed: 405)) { CosyVoice3CausalDiTModule(cfg) }
        let hift = withRandomState(MLXRandom.RandomState(seed: 406)) { CosyVoice3CausalHiFTModule(cfg) }
        eval(dit, hift)

        let baseX = withRandomState(MLXRandom.RandomState(seed: 407)) {
            MLXRandom.normal([2, 5, cfg.ditHiddenSize], dtype: .float32).asType(.float16)
        }
        let pertTail = MLXArray.ones([2, 1, cfg.ditHiddenSize], dtype: .float16) * Float16(50.0)
        let perturbedX = concatenated([baseX[0..., ..<4, 0...], baseX[0..., 4..., 0...] + pertTail], axis: 1)

        let outA = dit.causalAttention(baseX).asType(.float32)
        let outB = dit.causalAttention(perturbedX).asType(.float32)
        eval(outA, outB)
        #expect(outA.shape == [2, 5, cfg.ditHiddenSize])
        let prefixDiff = abs(outA[0..., ..<4, 0...] - outB[0..., ..<4, 0...]).max().item(Float.self)
        let tailDiff = abs(outA[0..., 4..., 0...] - outB[0..., 4..., 0...]).max().item(Float.self)
        #expect(TTSWaveformMetrics.allFinite(outA.reshaped(-1).asArray(Float.self)))
        #expect(prefixDiff < 1e-5 && tailDiff > 1e-3)

        var oddCfg = cfg
        oddCfg.ditHeads = 3
        let oddDiT = withRandomState(MLXRandom.RandomState(seed: 408)) { CosyVoice3CausalDiTModule(oddCfg) }
        eval(oddDiT)
        let oddOut = oddDiT.causalAttention(baseX.asType(.float32))
        eval(oddOut)
        #expect(oddOut.shape == [2, 5, cfg.ditHiddenSize])

        let emptyMel = dit.solveCausalFlowMel(fsqTokens: [], speakerVec: Array(repeating: 0, count: cfg.speakerDim))
        let emptyWave = hift.synthesizeHiFT(mel: emptyMel)
        eval(emptyMel, emptyWave)
        #expect(emptyMel.shape == [1, 0, cfg.melBins] && emptyWave.shape == [0])
    }
}
