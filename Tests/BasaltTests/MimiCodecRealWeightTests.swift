import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltSpeech

private enum MimiTestFixtureExporter {
    static func exportKyutaiLayout(from codec: MimiStreamingCodec, to directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try JSONEncoder().encode(codec.config).write(to: directory.appending(component: "config.json"))
        var raw: [String: MLXArray] = [:]
        for (key, value) in codec.parameters().flattened() {
            if key.hasPrefix("quantizer.") && key.contains(".codebooks.") && key.hasSuffix(".weight") {
                let prefix = String(key.dropLast(".weight".count))
                    .replacingOccurrences(of: "quantizer.semantic.", with: "quantizer.rvq_first.vq.")
                    .replacingOccurrences(of: "quantizer.acoustic.", with: "quantizer.rvq_rest.vq.")
                    .replacingOccurrences(of: ".codebooks.", with: ".layers.")
                let usage = MLXArray.full([value.dim(0)], values: MLXArray(Float(4.0)), dtype: .float32)
                raw["mimi." + prefix + "._codebook.embed_sum"] = value.asType(.float32) * 4.0
                raw["mimi." + prefix + "._codebook.cluster_usage"] = usage
                continue
            }
            if key.contains(".conv.weight") && value.ndim == 3 {
                let isUpsample = key.contains(".upsample.") || key.hasPrefix("upsample.")
                let pt = isUpsample ? value.transposed(2, 0, 1) : value.transposed(0, 2, 1)
                let normAxes = [1, 2]
                let norm = sqrt(maximum(pt.square().sum(axes: normAxes, keepDims: true), MLXArray(Float(1e-12))))
                let base = "mimi." + String(key.dropLast(".weight".count))
                raw[base + ".weight_g"] = norm
                raw[base + ".weight_v"] = pt
                continue
            }
            raw["mimi." + key] = value.asType(.float32)
        }
        try MLX.save(arrays: raw, url: directory.appending(component: "tokenizer-e351c8d8-checkpoint125.safetensors"))
    }

    static func exportPocketTTS(codec: MimiStreamingCodec, to directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try JSONEncoder().encode(codec.config).write(to: directory.appending(component: "config.json"))
        var raw: [String: MLXArray] = [:]
        for (key, value) in codec.parameters().flattened() {
            raw["codec." + key] = value.asType(.float32)
        }
        let table = withRandomState(MLXRandom.RandomState(seed: 912)) {
            MLXRandom.normal([256, codec.config.numCodebooks], dtype: .float32)
        }
        eval(table)
        raw["token_table.weight"] = table
        try MLX.save(arrays: raw, url: directory.appending(component: "pocket_tts.safetensors"))
    }

    static func exportLFM25Audio(config: LFM25AudioDuplexConfig, to directory: URL) throws -> LFM25AudioSessionRunner {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try JSONEncoder().encode(config).write(to: directory.appending(component: "config.json"))
        let codec = MimiStreamingCodec(config: config.codecConfig, seed: 577)
        let backbone = LFM25AudioBackboneModule(config, seed: 578)
        var raw: [String: MLXArray] = [:]
        for (k, v) in codec.parameters().flattened() { raw["codec." + k] = v.asType(.float32) }
        for (k, v) in backbone.parameters().flattened() { raw["backbone." + k] = v.asType(.float32) }
        try MLX.save(arrays: raw, url: directory.appending(component: "lfm25_audio.safetensors"))
        return LFM25AudioSessionRunner(config: config, seed: 577)
    }
}

@Suite("Mimi codec SeaNet + Transformer + SplitRVQ streaming parity and strict safetensors loading (#826)", .serialized)
struct MimiCodecRealWeightTests {
    @Test("MimiStreamingCodec 12.5 Hz tinyReal matches offline vs chunk-by-chunk 80 ms streaming codes and waveforms")
    func streamingMatchesOfflineCausalForward() throws {
        let codec = MimiStreamingCodec(config: .tinyReal, seed: 826)
        #expect(codec.config.sampleRate == 24_000)
        #expect(codec.config.frameSamples == 1_920)
        #expect(abs(codec.config.frameStrideMs - 80.0) < 1e-6)

        let totalSamples = codec.config.frameSamples * 3
        let pcm = (0 ..< totalSamples).map { idx in
            Float(0.45 * sin(2.0 * .pi * 260.0 * Double(idx) / 24_000.0))
        }

        let offlineCodes = codec.encode(pcm)
        let offlineWave = codec.decode(offlineCodes)
        #expect(offlineCodes.count == 3)
        #expect(offlineCodes.allSatisfy { $0.count == codec.config.numCodebooks })
        #expect(offlineWave.count == totalSamples)

        var encodeState = codec.newStreamingState()
        var decodeState = codec.newStreamingState()
        var streamCodes: [[Int32]] = []
        var streamWave: [Float] = []
        for frameIdx in 0 ..< 3 {
            let start = frameIdx * codec.config.frameSamples
            let chunk = Array(pcm[start ..< (start + codec.config.frameSamples)])
            let codes = codec.encodeStreaming(chunk, state: &encodeState)
            streamCodes.append(contentsOf: codes)
            streamWave.append(contentsOf: codec.decodeStreaming(codes, state: &decodeState))
        }
        #expect(streamCodes == offlineCodes)
        #expect(streamWave.count == offlineWave.count)
        let maxDiff = zip(streamWave, offlineWave).map { abs($0 - $1) }.max() ?? 1.0
        #expect(maxDiff < 1e-4)
    }

    @Test("MimiWeightLoader loads Kyutai weight-norm and EMA safetensors with exact round-trip parity and rejects mismatches")
    func strictLoadWithWeightNormAndEMAAndRejectsCorruption() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "mimi-strict-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let reference = MimiStreamingCodec(config: .tinyReal, seed: 424)
        try MimiTestFixtureExporter.exportKyutaiLayout(from: reference, to: dir)
        let loaded = try MimiStreamingCodec(directory: dir)
        #expect(loaded.loadedTensorCount > 0)

        let wave = (0 ..< 3_840).map { Float(0.35 * sin(2.0 * .pi * 440.0 * Double($0) / 24_000.0)) }
        let refCodes = reference.encode(wave)
        let loadedCodes = loaded.encode(wave)
        #expect(loadedCodes == refCodes)

        let refOut = reference.decode(refCodes)
        let loadedOut = loaded.decode(loadedCodes)
        let diff = zip(refOut, loadedOut).map { abs($0 - $1) }.max() ?? 1.0
        #expect(diff < 1e-5)

        let corruptDir = FileManager.default.temporaryDirectory.appending(path: "mimi-bad-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: corruptDir) }
        try FileManager.default.createDirectory(at: corruptDir, withIntermediateDirectories: true)
        try JSONEncoder().encode(MimiCodecConfig.tinyReal).write(to: corruptDir.appending(component: "config.json"))
        try MLX.save(arrays: ["unexpected.tensor": MLXArray.zeros([4], dtype: .float32)], url: corruptDir.appending(component: "mimi.safetensors"))
        #expect(throws: BasaltError.self) { _ = try MimiStreamingCodec(directory: corruptDir) }
    }

    @Test("PocketTTSSynthesizer and LFM25AudioSessionRunner load strict safetensors without random-init fallback")
    func pocketTTSAndLFM25StrictDirectoryLoading() async throws {
        let pocketDir = FileManager.default.temporaryDirectory.appending(path: "pocket-strict-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: pocketDir) }
        let refCodec = MimiStreamingCodec(config: .tinyReal, seed: 580)
        try MimiTestFixtureExporter.exportPocketTTS(codec: refCodec, to: pocketDir)

        let pocket = try PocketTTSSynthesizer(directory: pocketDir, modelID: "kyutai/pocket-tts")
        #expect(pocket.codecConfig == .tinyReal)
        let stream = try await pocket.synthesize(try SpeechRequest(model: "kyutai/pocket-tts", input: "Hi"))
        var pocketSamples: [Float] = []
        for try await chunk in stream { pocketSamples.append(contentsOf: chunk.samples) }
        #expect(!pocketSamples.isEmpty && TTSWaveformMetrics.allFinite(pocketSamples))

        let emptyDir = FileManager.default.temporaryDirectory.appending(path: "pocket-empty-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: emptyDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: emptyDir) }
        #expect(throws: BasaltError.self) { _ = try PocketTTSSynthesizer(directory: emptyDir) }

        let lfmDir = FileManager.default.temporaryDirectory.appending(path: "lfm25-strict-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: lfmDir) }
        let baselineRunner = try MimiTestFixtureExporter.exportLFM25Audio(config: .tiny, to: lfmDir)
        let loadedRunner = try LFM25AudioSessionRunner(directory: lfmDir)
        #expect(loadedRunner.loadedTensorCount > 0)

        let pcm = (0 ..< 960).map { Float(0.4 * sin(2.0 * .pi * 300.0 * Double($0) / 24_000.0)) }
        let baseStep = try await baselineRunner.step(pcmFrame: pcm, vadOverride: 0.9, eotOverride: 0.1)
        let loadedStep = try await loadedRunner.step(pcmFrame: pcm, vadOverride: 0.9, eotOverride: 0.1)
        #expect(baseStep.inputAudioCodes == loadedStep.inputAudioCodes)
    }
}

extension MimiCodecRealWeightTests {
    @Test("MimiCodecConfig.from ignores Moshi and LFM2.5 backbone config fields and reads standalone mimi_config.json")
    func mimiConfigIgnoresBackboneConfigAndReadsStandalone() throws {
        let moshiDir = FileManager.default.temporaryDirectory.appending(path: "mimi-moshi-cfg-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: moshiDir) }
        try FileManager.default.createDirectory(at: moshiDir, withIntermediateDirectories: true)
        let moshiJSON = """
        {"model_type":"moshi","n_q":16,"dep_q":8,"hidden_size":4096,"num_hidden_layers":32,"depformer_dim":1024}
        """
        try Data(moshiJSON.utf8).write(to: moshiDir.appending(component: "config.json"))
        let resolved = try MimiCodecConfig.from(directory: moshiDir)
        #expect(resolved.latentDim == 512)
        #expect(resolved.architecture.transformerLayers == 8)
        #expect(resolved.numCodebooks == 8)

        let lfmDir = FileManager.default.temporaryDirectory.appending(path: "mimi-lfm-cfg-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: lfmDir) }
        try FileManager.default.createDirectory(at: lfmDir, withIntermediateDirectories: true)
        let lfmJSON = """
        {"model_type":"lfm2_audio","hidden_size":2048,"num_hidden_layers":24,"num_agent_codebooks":4}
        """
        try Data(lfmJSON.utf8).write(to: lfmDir.appending(component: "config.json"))
        let lfmCodec = try MimiCodecConfig.from(directory: lfmDir)
        #expect(lfmCodec.latentDim == 512 && lfmCodec.numCodebooks == 4)

        try JSONEncoder().encode(MimiCodecConfig.tinyReal).write(to: moshiDir.appending(component: "mimi_config.json"))
        let fromStandalone = try MimiCodecConfig.from(directory: moshiDir)
        #expect(fromStandalone == .tinyReal)
    }

    @Test("MimiWeightLoader prefers tokenizer safetensors before model.safetensors.index.json and remaps HF keys")
    func prefersStandaloneTokenizerOverIndexAndRemapsHFKeys() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "mimi-pref-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let reference = MimiStreamingCodec(config: .tinyReal, seed: 711)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try JSONEncoder().encode(reference.config).write(to: dir.appending(component: "config.json"))

        let indexJSON = #"{"weight_map":{"lm.text_emb.weight":"lm-shard.safetensors"}}"#
        try Data(indexJSON.utf8).write(to: dir.appending(component: "model.safetensors.index.json"))
        try MLX.save(arrays: ["lm.text_emb.weight": MLXArray.zeros([4, 4], dtype: .float32)], url: dir.appending(component: "lm-shard.safetensors"))

        var raw: [String: MLXArray] = [:]
        for (k, v) in reference.parameters().flattened() { raw[k] = v.asType(.float32) }
        try MLX.save(arrays: raw, url: dir.appending(component: "tokenizer-custom123.safetensors"))

        let loaded = try MimiStreamingCodec(directory: dir)
        #expect(loaded.loadedTensorCount == raw.count)

        #expect(MimiWeightLoader.remapKey("encoder.layers.0.conv.weight", config: .tinyReal) == "encoder.init_conv.conv.weight")
        #expect(MimiWeightLoader.remapKey("encoder.layers.1.block.1.conv.weight", config: .tinyReal) == "encoder.stages.0.residuals.0.conv1.conv.weight")
        #expect(MimiWeightLoader.remapKey("decoder.layers.2.conv.weight", config: .tinyReal) == "decoder.stages.0.upsample.conv.weight")
        #expect(MimiWeightLoader.remapKey("encoder_transformer.layers.0.mlp.fc1.weight", config: .tinyReal) == "encoder_transformer.layers.0.fc1.weight")
        #expect(MimiWeightLoader.remapKey("decoder_transformer.layers.0.mlp.fc2.weight", config: .tinyReal) == "decoder_transformer.layers.0.fc2.weight")
        #expect(MimiWeightLoader.remapKey("encoder_transformer.layers.0.self_attn_layer_scale.scale", config: .tinyReal) == "encoder_transformer.layers.0.self_attn_layer_scale")
        #expect(MimiWeightLoader.remapKey("decoder_transformer.layers.0.mlp_layer_scale.scale", config: .tinyReal) == "decoder_transformer.layers.0.mlp_layer_scale")
    }

    @Test("MimiWeightLoader rejects missing cluster_usage and PocketTTSSynthesizer rejects missing token_table.weight")
    func rejectsMissingClusterUsageAndMissingTokenTable() throws {
        let ref = MimiStreamingCodec(config: .tinyReal, seed: 515)
        var brokenMimi: [String: MLXArray] = [:]
        for (key, value) in ref.parameters().flattened() {
            if key == "quantizer.semantic.codebooks.0.weight" {
                brokenMimi["quantizer.rvq_first.vq.layers.0._codebook.embed_sum"] = value.asType(.float32)
            } else {
                brokenMimi[key] = value.asType(.float32)
            }
        }
        let targetCodec = MimiStreamingCodec(config: .tinyReal, seed: 516)
        #expect(throws: BasaltError.self) {
            _ = try MimiWeightLoader.applyStrictDictionary(brokenMimi, path: "broken-ema", into: targetCodec)
        }

        let pocketDir = FileManager.default.temporaryDirectory.appending(path: "pocket-no-table-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: pocketDir) }
        try FileManager.default.createDirectory(at: pocketDir, withIntermediateDirectories: true)
        try JSONEncoder().encode(ref.config).write(to: pocketDir.appending(component: "config.json"))
        var codecOnly: [String: MLXArray] = [:]
        for (k, v) in ref.parameters().flattened() { codecOnly["codec." + k] = v.asType(.float32) }
        try MLX.save(arrays: codecOnly, url: pocketDir.appending(component: "pocket_tts.safetensors"))
        #expect(throws: BasaltError.self) {
            _ = try PocketTTSSynthesizer(directory: pocketDir, modelID: "kyutai/pocket-tts")
        }
    }
}
