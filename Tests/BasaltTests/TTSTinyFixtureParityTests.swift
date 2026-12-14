import Foundation
import Testing
import MLX
import MLXNN
import BasaltCore
@testable import BasaltInference

private enum TTSTinyFixtures {
    static func exportKokoroCheckpoint(from model: KokoroStyleTTS2Model, to url: URL) throws {
        var raw: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            let ckptKey = reverseKokoroKey(key)
            if value.ndim == 3 && key.hasSuffix(".weight") {
                let prefix = String(ckptKey.dropLast(7))
                let pt = isKokoroTransposeConv(key) ? value.transposed(2, 0, 1) : value.transposed(0, 2, 1)
                let norm = sqrt(pt.square().sum(axes: [1, 2], keepDims: true) + Float(1e-12))
                raw[prefix + ".weight_g"] = norm
                raw[prefix + ".weight_v"] = pt
            } else if value.ndim == 3 && (key.contains(".alpha1.") || key.contains(".alpha2.")) {
                raw[ckptKey] = value.transposed(0, 2, 1)
            } else {
                raw[ckptKey] = value
            }
        }
        try MLX.save(arrays: raw, url: url)
    }

    static func exportVocosCheckpoint(from model: VocosModel, to dir: URL) throws {
        var raw: [String: MLXArray] = ["head.istft.window": MLXArray.ones([model.head.nFFT], dtype: .float32)]
        for (key, value) in model.parameters().flattened() {
            let ckptKey = key == "mel_fb" ? "feature_extractor.mel_spec.mel_scale.fb" : key
            if key.hasSuffix(".weight") && value.ndim == 3 {
                raw[ckptKey] = value.transposed(0, 2, 1)
            } else if value.ndim == 3 && (key.contains(".alpha1.") || key.contains(".alpha2.")) {
                raw[ckptKey] = value.transposed(0, 2, 1)
            } else {
                raw[ckptKey] = value
            }
        }
        try MLX.save(arrays: raw, url: dir.appending(component: "model.safetensors"))
    }

    static func exportF5Checkpoint(from model: F5DiTModel, to dir: URL) throws {
        var raw: [String: MLXArray] = ["initted": MLXArray(true), "step": MLXArray(Int32(1))]
        for (key, value) in model.parameters().flattened() {
            let ckptKey = reverseF5Key(key)
            if key.hasSuffix(".weight") && value.ndim == 3 {
                raw[ckptKey] = value.transposed(0, 2, 1)
            } else if value.ndim == 3 && (key.contains(".alpha1.") || key.contains(".alpha2.")) {
                raw[ckptKey] = value.transposed(0, 2, 1)
            } else {
                raw[ckptKey] = value
            }
        }
        try MLX.save(arrays: raw, url: dir.appending(component: "model_v1.safetensors"))
    }

    private static func isKokoroTransposeConv(_ key: String) -> Bool {
        key.contains(".ups.")
    }

    private static func reverseKokoroKey(_ key: String) -> String {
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

@Suite("TTS tiny-fixture strict load, forward parity, and rejection tests (#821, #228)")
struct TTSTinyFixtureParityTests {
    @Test("Kokoro tiny fixture strict load with weight_g/v fusion, forward determinism, and error paths")
    func kokoroTinyRoundTripAndErrors() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "kokoro-tiny-\(UUID().uuidString)")
        let voicesDir = dir.appending(component: "voices")
        try FileManager.default.createDirectory(at: voicesDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let ckpt = dir.appending(component: "kokoro-v1_0.safetensors")
        let src = withRandomState(MLXRandom.RandomState(seed: 11)) {
            KokoroStyleTTS2Model(vocabSize: 32, hiddenDim: 32, styleDim: 16, maxDur: 8, nFFT: 20, hopLength: 5)
        }
        eval(src)
        try TTSTinyFixtures.exportKokoroCheckpoint(from: src, to: ckpt)
        let style = withRandomState(MLXRandom.RandomState(seed: 12)) { MLXRandom.normal([8, 1, 32], dtype: .float32) }
        try MLX.save(arrays: ["voice": style], url: voicesDir.appending(component: "af_heart.safetensors"))

        let m1 = KokoroStyleTTS2Model(vocabSize: 32, hiddenDim: 32, styleDim: 16, maxDur: 8, nFFT: 20, hopLength: 5)
        let r1 = try KokoroWeightLoader.loadStrict(from: ckpt, into: m1)
        #expect(r1.fusedWeightNormCount > 0)
        let m2 = KokoroStyleTTS2Model(vocabSize: 32, hiddenDim: 32, styleDim: 16, maxDur: 8, nFFT: 20, hopLength: 5)
        _ = try KokoroWeightLoader.loadStrict(from: ckpt, into: m2)

        let cfg = KokoroMLXConfig(modelID: "tiny-kokoro", vocabSize: 32, hiddenDim: 32, styleDim: 16)
        let s1 = KokoroMLXSynthesizer(realModel: m1, config: cfg, directory: dir, report: r1)
        let s2 = KokoroMLXSynthesizer(realModel: m2, config: cfg, directory: dir, report: r1)
        var w1: [Float] = []
        for try await chunk in await s1.synthesizeTokens([0, 3, 5, 7, 0], voice: "af_heart") { w1.append(contentsOf: chunk.samples) }
        var w2: [Float] = []
        for try await chunk in await s2.synthesizeTokens([0, 3, 5, 7, 0], voice: "af_heart") { w2.append(contentsOf: chunk.samples) }
        #expect(!w1.isEmpty && TTSWaveformMetrics.allFinite(w1))
        #expect(w1.count == w2.count && zip(w1, w2).map { abs($0 - $1) }.max() ?? 1 < 1e-4)
        await s1.unload()
        await s2.unload()

        var withExtra = try MLX.loadArrays(url: ckpt)
        withExtra["extra.unexpected"] = MLXArray.zeros([1], dtype: .float32)
        let extraURL = dir.appending(component: "extra.safetensors")
        try MLX.save(arrays: withExtra, url: extraURL)
        let mErr = KokoroStyleTTS2Model(vocabSize: 32, hiddenDim: 32, styleDim: 16, maxDur: 8, nFFT: 20, hopLength: 5)
        #expect(throws: BasaltError.self) { _ = try KokoroWeightLoader.loadStrict(from: extraURL, into: mErr) }
        #expect(throws: BasaltError.self) { _ = try KokoroWeightLoader.loadVoiceStyle(voice: "missing", in: dir) }
    }

    @Test("KokoroPhonemizer.normalizeEspeakIPA strips ZWJ and maps Misaki diphthongs/affricates")
    func kokoroNormalizeIPATable() {
        let cases: [(String, String)] = [
            ("t\u{200D}ʃe\u{200D}ɪnd\u{200D}ʒ", "ʧAnʤ"),
            ("ba\u{200D}ʊnd", "bWnd"),
            ("fa\u{200D}ɪn", "fIn"),
            ("go\u{200D}ʊ", "ɡO"),
            ("bɔ\u{200D}ɪ", "bY"),
            ("bɝːd", "bɜɹd"),
        ]
        for (input, expected) in cases {
            #expect(KokoroPhonemizer.normalizeEspeakIPA(input) == expected)
        }
    }

    @Test("Vocos tiny fixture strict load, decode/logMel determinism, sine iSTFT peak, and error paths")
    func vocosTinyRoundTripAndSinePeak() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "vocos-tiny-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let src = withRandomState(MLXRandom.RandomState(seed: 21)) {
            VocosModel(nMels: 8, dim: 16, intermediateDim: 32, numLayers: 2, nFFT: 32, hopLength: 8)
        }
        eval(src)
        try TTSTinyFixtures.exportVocosCheckpoint(from: src, to: dir)

        let v1 = try VocosModel.loadStrict(from: dir, into: VocosModel(nMels: 8, dim: 16, intermediateDim: 32, numLayers: 2, nFFT: 32, hopLength: 8))
        let v2 = try VocosModel.loadStrict(from: dir, into: VocosModel(nMels: 8, dim: 16, intermediateDim: 32, numLayers: 2, nFFT: 32, hopLength: 8))
        let audio = MLXArray((0 ..< 128).map { i in sin(2.0 * Float.pi * 4.0 * Float(i) / 32.0) })
        let mel = v1.logMelSpectrogram(audio: audio).expandedDimensions(axis: 0)
        let o1 = v1.decode(mel: mel)
        let o2 = v2.decode(mel: mel)
        eval(o1, o2)
        let a1 = o1.asArray(Float.self)
        let a2 = o2.asArray(Float.self)
        #expect(!a1.isEmpty && TTSWaveformMetrics.allFinite(a1))
        #expect(a1.count == a2.count && zip(a1, a2).map { abs($0 - $1) }.max() ?? 1 < 1e-4)

        let mag = MLXArray.zeros([16, 17], dtype: .float32)
        let bin4 = MLXArray((0 ..< 17).map { $0 == 4 ? Float(1.0) : Float(0.0) }).reshaped(1, 17)
        let sineWave = ISTFTNetSynthesizer.mlxInverseSTFT(magnitude: mag + bin4, phase: MLXArray.zeros([16, 17], dtype: .float32), nFFT: 32, hopLength: 8)
        let spec = MLXFFT.rfft(sineWave[16 ..< 48], n: 32, axis: 0)
        let power = (spec.realPart().square() + spec.imaginaryPart().square()).asArray(Float.self)
        let peakBin = power.enumerated().max(by: { $0.element < $1.element })?.offset
        #expect(peakBin == 4)

        var bad = try MLX.loadArrays(url: dir.appending(component: "model.safetensors"))
        bad["extra.key"] = MLXArray.zeros([1], dtype: .float32)
        try MLX.save(arrays: bad, url: dir.appending(component: "model.safetensors"))
        #expect(throws: BasaltError.self) { _ = try VocosModel.loadStrict(from: dir, into: VocosModel(nMels: 8, dim: 16, intermediateDim: 32, numLayers: 2, nFFT: 32, hopLength: 8)) }
    }

    @Test("F5-TTS tiny fixture strict load, CRLF+combining vocab, RK4 ODE synthesis determinism, and error paths")
    func f5TinyRoundTripAndVocab() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "f5-tiny-\(UUID().uuidString)")
        let vocosDir = dir.appending(component: "vocos")
        try FileManager.default.createDirectory(at: vocosDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let vocabBytes = Array(" \r\na\r\nb\r\n\u{0301}\r\nА\r\nБ\r\n".utf8)
        try Data(vocabBytes).write(to: dir.appending(component: "vocab.txt"))
        let vocab = try F5TTSWeightLoader.loadVocab(from: dir)
        #expect(vocab[" "] == 0 && vocab["a"] == 1 && vocab["b"] == 2 && vocab["А"] == 4 && vocab["Б"] == 5)

        let srcDiT = withRandomState(MLXRandom.RandomState(seed: 31)) {
            F5DiTModel(vocabSize: 32, dim: 32, depth: 2, heads: 2, melDim: 8)
        }
        let srcVocos = withRandomState(MLXRandom.RandomState(seed: 32)) {
            VocosModel(nMels: 8, dim: 16, intermediateDim: 32, numLayers: 2, nFFT: 32, hopLength: 8)
        }
        eval(srcDiT, srcVocos)
        try TTSTinyFixtures.exportF5Checkpoint(from: srcDiT, to: dir)
        try TTSTinyFixtures.exportVocosCheckpoint(from: srcVocos, to: vocosDir)

        let d1 = F5DiTModel(vocabSize: 32, dim: 32, depth: 2, heads: 2, melDim: 8)
        let rep = try F5TTSWeightLoader.loadStrict(from: dir, into: d1)
        let v1 = try VocosModel.loadStrict(from: vocosDir, into: VocosModel(nMels: 8, dim: 16, intermediateDim: 32, numLayers: 2, nFFT: 32, hopLength: 8))
        let synth1 = F5TTSSynthesizer(dit: d1, vocos: v1, vocab: vocab, report: rep)
        let ref = (0 ..< 128).map { i in Float(0.05) * sin(Float(i) * 0.2) }
        let out1 = await synth1.synthesize(text: "ab", referenceAudio: ref, referenceText: "ba", options: F5SynthesisOptions(steps: 4, cfgStrength: 1.5, seed: 7))
        let out2 = await synth1.synthesize(text: "ab", referenceAudio: ref, referenceText: "ba", options: F5SynthesisOptions(steps: 4, cfgStrength: 1.5, seed: 7))
        #expect(!out1.isEmpty && TTSWaveformMetrics.allFinite(out1))
        #expect(out1.count == out2.count && zip(out1, out2).map { abs($0 - $1) }.max() ?? 1 < 1e-4)

        var bad = try MLX.loadArrays(url: dir.appending(component: "model_v1.safetensors"))
        bad["ema_model.transformer.unexpected"] = MLXArray.zeros([1], dtype: .float32)
        try MLX.save(arrays: bad, url: dir.appending(component: "model_v1.safetensors"))
        let dErr = F5DiTModel(vocabSize: 32, dim: 32, depth: 2, heads: 2, melDim: 8)
        #expect(throws: BasaltError.self) { _ = try F5TTSWeightLoader.loadStrict(from: dir, into: dErr) }

        let emptyOut = await synth1.synthesize(text: "ab", referenceAudio: [], referenceText: "ba")
        #expect(emptyOut.isEmpty)
        let refWavURL = dir.appending(component: "ref.wav")
        try WAVEncoder.encode(samples: ref, sampleRate: 24_000).write(to: refWavURL)
        var req = try SpeechRequest(model: "f5-tts", input: "ab", voice: "clone")
        await #expect(throws: BasaltError.self) { _ = try await synth1.synthesize(req) }
        req.referenceAudio = refWavURL.path
        await #expect(throws: BasaltError.self) { _ = try await synth1.synthesize(req) }
        req.instruct = "ba"
        var chunks: [AudioChunk] = []
        for try await chunk in try await synth1.synthesize(req) { chunks.append(chunk) }
        #expect(!chunks.isEmpty && chunks.last?.isFinal == true)
        #expect(TTSWaveformMetrics.allFinite(chunks.flatMap(\.samples)))
        var tooLong = req
        tooLong.input = String(repeating: "a", count: 800)
        await #expect(throws: BasaltError.self) { _ = try await synth1.synthesize(tooLong) }
        #expect(await !synth1.voices.isEmpty)
        #expect(await synth1.resolveRoute(req).selected.isAvailable)
        let resolvedVocos = try F5TTSSynthesizer.resolveVocosDirectory(for: dir)
        #expect(resolvedVocos == vocosDir)
        let inspected = try SpeechSynthesizerLoader.inspectOnDemand(identifier: "lucasnewman/f5-tts-mlx", directory: dir)
        #expect(!inspected.voices.isEmpty && inspected.candidate.estimatedTTFAMs == TTSModelFamily.f5TTS.estimatedTTFAMs)
        await synth1.unload()
        #expect(await !synth1.resolveRoute(req).selected.isAvailable)
        await #expect(throws: BasaltError.self) { _ = try await synth1.synthesize(req) }
    }

    @Test("TTSModelFamily detects F5-TTS and KokoroPhonemizer maps all 9 Kokoro-82M languages (#903)")
    func f5DetectionAndKokoroLanguages() {
        #expect(TTSModelFamily.detect(identifier: "lucasnewman/f5-tts-mlx") == .f5TTS)
        #expect(TTSModelFamily.detect(identifier: "Misha24-10/F5-TTS_RUSSIAN") == .f5TTS)
        let expected: [(String, String?, String)] = [
            ("af_heart", nil, "en-us"),
            ("bf_emma", nil, "en-gb"),
            ("ff_siwis", nil, "fr-fr"),
            ("ef_dora", nil, "es"),
            ("if_sara", nil, "it"),
            ("pf_dora", nil, "pt-br"),
            ("hf_alpha", nil, "hi"),
            ("jf_alpha", nil, "ja"),
            ("zf_xiaobei", nil, "cmn"),
        ]
        for (voice, lang, want) in expected {
            #expect(KokoroPhonemizer.resolveEspeakVoice(voice: voice, language: lang) == want)
        }
    }

    @Test("KokoroPhonemizer.requireEspeakBinary throws HTTP 500 inferenceError when espeak-ng is missing (#903)")
    func kokoroMissingEspeakThrowsInferenceError() throws {
        let error = #expect(throws: BasaltError.self) {
            _ = try KokoroPhonemizer.requireEspeakBinary(candidates: ["/nonexistent/espeak-ng-missing"])
        }
        let thrown = try #require(error)
        guard case .inferenceError(let message) = thrown else {
            Issue.record("expected inferenceError, got \(thrown)")
            return
        }
        #expect(thrown.httpStatus == 500)
        #expect(message.contains("espeak-ng"))
        #expect(thrown.errorDescription?.contains("espeak-ng") == true)
    }

    @Test("ISTFTNetSynthesizer.mlxForwardSTFT produces expected shape, sine peak bin, and matches Kokoro/Vocos callers (#903)")
    func forwardSTFTSinePeakAndCallerParity() {
        let nFFT = 32, hopLength = 8, bins = nFFT / 2 + 1, sampleCount = 96
        let expectedFrames = (sampleCount + 2 * (nFFT / 2) - nFFT) / hopLength + 1
        let wave = MLXArray((0 ..< sampleCount).map { i in sin(2.0 * Float.pi * 4.0 * Float(i) / Float(nFFT)) })
        let spec = ISTFTNetSynthesizer.mlxForwardSTFT(wave, nFFT: nFFT, hopLength: hopLength)
        let mag = sqrt(spec.realPart().square() + spec.imaginaryPart().square() + Float(1e-9))
        eval(spec, mag)
        #expect(spec.shape == [expectedFrames, bins])
        let midFrame = mag[expectedFrames / 2].asArray(Float.self)
        let peakBin = midFrame.enumerated().max(by: { $0.element < $1.element })?.offset
        #expect(peakBin == 4)
        let kokoroSpec = KokoroISTFTGenerator.forwardSTFT(wave.expandedDimensions(axis: 0), nFFT: nFFT, hopLength: hopLength)
        #expect(kokoroSpec.shape == [1, expectedFrames, bins * 2])
        let kokoroMag = kokoroSpec[0, 0..., ..<bins]
        #expect((abs(mag - kokoroMag) / maximum(abs(kokoroMag), MLXArray(Float(1)))).max().item(Float.self) < 1e-5)
        let vocos = VocosModel(nMels: bins, dim: 16, intermediateDim: 32, numLayers: 1, nFFT: nFFT, hopLength: hopLength)
        vocos.update(parameters: ModuleParameters.unflattened([("mel_fb", MLXArray.eye(bins, dtype: .float32))]))
        let logMel = vocos.logMelSpectrogram(audio: wave)
        #expect(logMel.shape == [expectedFrames, bins])
        let expectedLogMel = log(maximum(mag, MLXArray(Float(1e-5))))
        #expect((abs(logMel - expectedLogMel) / maximum(abs(expectedLogMel), MLXArray(Float(1)))).max().item(Float.self) < 1e-5)
    }
}

extension TTSTinyFixtureParityTests {
    @Test("KokoroMLXSynthesizer.availableVoices filters to installed voice packs when voices/ is a subset (#903)")
    func kokoroAvailableVoicesFiltersToInstalledPacks() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "kokoro-voices-\(UUID().uuidString)")
        let voicesDir = dir.appending(component: "voices")
        try FileManager.default.createDirectory(at: voicesDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data().write(to: voicesDir.appending(component: "af_heart.safetensors"))
        try Data().write(to: voicesDir.appending(component: "bf_emma.safetensors"))

        let filtered = KokoroMLXSynthesizer.availableVoices(model: "kokoro-test", directory: dir)
        #expect(filtered.map(\.id) == ["af_heart", "bf_emma"])

        let fallback = KokoroMLXSynthesizer.availableVoices(model: "kokoro-test", directory: nil)
        #expect(fallback.count == TTSVoiceCatalog.kokoroVoiceIDs.count)
    }
}
