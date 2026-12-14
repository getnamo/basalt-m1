import Foundation
import MLX
import MLXNN
import BasaltCore

package enum KokoroWeightLoader {
    package struct StrictLoadReport: Sendable, Equatable {
        package let checkpointKeyCount: Int
        package let modelParameterCount: Int
        package let fusedWeightNormCount: Int
    }

    package static func findModelSafetensors(in directory: URL) -> URL? {
        let preferred = ["kokoro-v1_0.safetensors", "model.safetensors"]
        for name in preferred {
            let candidate = directory.appending(component: name)
            if TTSStrictWeightLoader.isRegularFile(candidate) {
                return candidate
            }
        }
        return nil
    }

    package static func loadStrict(
        fromDirectory directory: URL,
        into model: KokoroStyleTTS2Model
    ) throws(BasaltError) -> StrictLoadReport {
        let (raw, sourcePath) = try TTSStrictWeightLoader.loadDirectoryTensors(
            in: directory,
            preferredSingleFiles: ["kokoro-v1_0.safetensors", "model.safetensors"],
            allowMultiFileFallback: false,
            family: "kokoro"
        )
        return try applyStrictTensors(raw, path: sourcePath, into: model)
    }

    package static func loadStrict(
        from fileURL: URL,
        into model: KokoroStyleTTS2Model
    ) throws(BasaltError) -> StrictLoadReport {
        let raw = try TTSStrictWeightLoader.loadSafetensors(at: fileURL, family: "kokoro")
        return try applyStrictTensors(raw, path: fileURL.path, into: model)
    }

    private static func applyStrictTensors(
        _ raw: [String: MLXArray],
        path: String,
        into model: KokoroStyleTTS2Model
    ) throws(BasaltError) -> StrictLoadReport {
        let expected = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let (mapped, fusedCount) = try collectMappedTensors(raw, expected: expected, path: path)
        try TTSStrictWeightLoader.applyStrictUpdates(
            expected: expected,
            mapped: mapped,
            into: model,
            family: "kokoro",
            path: path
        )
        return StrictLoadReport(
            checkpointKeyCount: raw.count,
            modelParameterCount: expected.count,
            fusedWeightNormCount: fusedCount
        )
    }

    private struct MappingContext {
        let raw: [String: MLXArray]
        let expected: [String: MLXArray]
        let path: String
        let interleavedDuration: Bool
    }

    private static func collectMappedTensors(
        _ raw: [String: MLXArray],
        expected: [String: MLXArray],
        path: String
    ) throws(BasaltError) -> (mapped: [String: MLXArray], fusedCount: Int) {
        let interleavedDuration = raw.keys.contains {
            $0.hasPrefix("predictor.text_encoder.lstms.") && $0.contains(".fc.")
        }
        let context = MappingContext(
            raw: raw,
            expected: expected,
            path: path,
            interleavedDuration: interleavedDuration
        )
        var consumed = Set<String>()
        var mapped: [String: MLXArray] = [:]
        var fusedCount = 0
        for key in raw.keys.sorted() where !consumed.contains(key) {
            if key.hasSuffix(".weight_g") {
                try consumeWeightNorm(gKey: key, context: context, consumed: &consumed, mapped: &mapped)
                fusedCount += 1
            } else if key.hasSuffix(".weight_v") {
                let prefix = String(key.dropLast(9))
                guard raw[prefix + ".weight_g"] != nil else {
                    throw .weightsCorrupted(path: path, reason: "kokoro: missing weight_g for '\(key)'")
                }
            } else if let tensor = raw[key] {
                consumed.insert(key)
                let targetKey = remapKey(key, interleavedDuration: interleavedDuration)
                try insertMapped(targetKey, tensor: tensor, context: context, mapped: &mapped)
            }
        }
        let unconsumed = Set(raw.keys).subtracting(consumed)
        guard unconsumed.isEmpty else {
            throw .weightsCorrupted(path: path, reason: "kokoro: \(unconsumed.count) unconsumed checkpoint tensors")
        }
        return (mapped, fusedCount)
    }

    private static func consumeWeightNorm(
        gKey: String,
        context: MappingContext,
        consumed: inout Set<String>,
        mapped: inout [String: MLXArray]
    ) throws(BasaltError) {
        let prefix = String(gKey.dropLast(9))
        let vKey = prefix + ".weight_v"
        guard let g = context.raw[gKey], let v = context.raw[vKey] else {
            throw .weightsCorrupted(path: context.path, reason: "kokoro: missing weight_v for '\(gKey)'")
        }
        consumed.insert(gKey)
        consumed.insert(vKey)
        let targetKey = remapKey(prefix + ".weight", interleavedDuration: context.interleavedDuration)
        let fused = try TTSStrictWeightLoader.fuseWeightNorm(
            g: g,
            v: v,
            key: prefix,
            family: "kokoro",
            path: context.path
        )
        try insertMapped(targetKey, tensor: fused, context: context, mapped: &mapped)
    }

    private static func insertMapped(
        _ targetKey: String,
        tensor: MLXArray,
        context: MappingContext,
        mapped: inout [String: MLXArray]
    ) throws(BasaltError) {
        guard mapped[targetKey] == nil else {
            throw .weightsCorrupted(path: context.path, reason: "kokoro: duplicate mapped tensor '\(targetKey)'")
        }
        if let target = context.expected[targetKey],
           targetKey.hasSuffix(".weight") || targetKey.contains(".alpha1.") || targetKey.contains(".alpha2.") {
            mapped[targetKey] = TTSStrictWeightLoader.alignConvWeight(
                tensor,
                targetShape: target.shape,
                isTransposedConv: isConvTranspose(targetKey)
            )
        } else {
            mapped[targetKey] = tensor.asType(.float32)
        }
    }
}

extension KokoroWeightLoader {
    package static func loadVoiceStyle(
        voice: String,
        in directory: URL
    ) throws(BasaltError) -> MLXArray {
        guard !voice.isEmpty, !voice.contains("/"), !voice.contains("\\"), !voice.contains("..") else {
            throw .weightsCorrupted(path: directory.path, reason: "kokoro: invalid voice identifier '\(voice)'")
        }
        let voicesDir = directory.appending(component: "voices")
        let candidate = voicesDir.appending(component: "\(voice).safetensors")
        let arrays = try TTSStrictWeightLoader.loadSafetensors(at: candidate, family: "kokoro")
        guard let tensor = arrays["voice"] ?? arrays.values.first else {
            throw .weightsCorrupted(path: candidate.path, reason: "kokoro: voice file has no tensors")
        }
        let f32 = tensor.asType(.float32)
        eval(f32)
        return f32
    }

    private static func isConvTranspose(_ keyPrefix: String) -> Bool {
        keyPrefix.contains(".ups.")
    }

    private static func remapKey(_ key: String, interleavedDuration: Bool) -> String {
        if key.hasPrefix("bert.encoder.albert_layer_groups.0.albert_layers.0.") {
            let suffix = key.dropFirst("bert.encoder.albert_layer_groups.0.albert_layers.0.".count)
            return "bert.encoder.layer.\(suffix)"
        }
        if key.hasPrefix("decoder.asr_res.0.") {
            return "decoder.asr_res." + key.dropFirst("decoder.asr_res.0.".count)
        }
        if key.hasPrefix("predictor.duration_proj.linear_layer.") {
            return "predictor.duration_proj." + key.dropFirst("predictor.duration_proj.linear_layer.".count)
        }
        if key.hasPrefix("text_encoder.cnn.") {
            let parts = key.split(separator: ".")
            if parts.count >= 5, let layerIdx = Int(parts[2]), let subIdx = Int(parts[3]) {
                let tail = parts[4...].joined(separator: ".")
                return subIdx == 0 ? "text_encoder.cnn_conv.\(layerIdx).\(tail)" : "text_encoder.cnn_norm.\(layerIdx).\(tail)"
            }
        }
        if interleavedDuration && key.hasPrefix("predictor.text_encoder.lstms.") {
            let parts = key.split(separator: ".")
            if parts.count >= 5, let rawIdx = Int(parts[3]) {
                let tail = parts[4...].joined(separator: ".")
                return rawIdx.isMultiple(of: 2)
                    ? "predictor.text_encoder.lstms.\(rawIdx / 2).\(tail)"
                    : "predictor.text_encoder.norms.\(rawIdx / 2).\(tail)"
            }
        }
        return key
    }
}

package enum KokoroPhonemizer {
    package static let maxPhonemeTokens = 510
    package static let defaultEspeakCandidates = [
        "/opt/homebrew/bin/espeak-ng",
        "/usr/local/bin/espeak-ng",
        "/usr/bin/espeak-ng",
    ]

    package static func requireEspeakBinary(
        candidates: [String] = defaultEspeakCandidates
    ) throws(BasaltError) -> String {
        guard let binary = candidates.first(where: { FileManager.default.isExecutableFile(atPath: $0) }) else {
            throw .inferenceError(
                "kokoro: espeak-ng binary not found (install via 'brew install espeak-ng')"
            )
        }
        return binary
    }

    package static func phonemize(
        _ text: String,
        voice: String,
        language: String?
    ) throws(BasaltError) -> String {
        let binary = try requireEspeakBinary()
        let espeakLang = resolveEspeakVoice(voice: voice, language: language)
        guard let ipa = runEspeak(binary: binary, lang: espeakLang, text: text), !ipa.isEmpty else {
            throw .inferenceError("kokoro: espeak-ng failed to phonemize input")
        }
        return normalizeEspeakIPA(ipa)
    }

    package static func normalizeEspeakIPA(_ raw: String) -> String {
        var s = String(raw.unicodeScalars.filter { $0 != "\u{200D}" && $0 != "\u{0361}" && $0 != "\u{035C}" })
        let replacements: [(String, String)] = [
            ("tʃ", "ʧ"), ("dʒ", "ʤ"),
            ("aɪ", "I"), ("aʊ", "W"), ("eɪ", "A"), ("oʊ", "O"), ("əʊ", "O"), ("ɔɪ", "Y"),
            ("ɝ", "ɜɹ"), ("ɚ", "əɹ"), ("r", "ɹ"), ("g", "ɡ"), ("ː", ""),
        ]
        for (from, to) in replacements {
            s = s.replacingOccurrences(of: from, with: to)
        }
        return s
    }

    package static func tokenize(_ phonemes: String, vocab: [String: Int]) throws(BasaltError) -> [Int32] {
        var ids: [Int32] = [0]
        ids.reserveCapacity(min(maxPhonemeTokens + 2, phonemes.count + 2))
        for ch in phonemes {
            guard let id = vocab[String(ch)] else { continue }
            if ids.count > maxPhonemeTokens {
                throw .invalidRequestStructure(
                    details: "kokoro: phonemized input exceeds maximum of \(maxPhonemeTokens) tokens"
                )
            }
            ids.append(Int32(id))
        }
        ids.append(0)
        return ids
    }

    private static let voicePrefixToEspeak: [(prefix: String, lang: String)] = [
        ("bf_", "en-gb"), ("bm_", "en-gb"),
        ("ff_", "fr-fr"),
        ("ef_", "es"), ("em_", "es"),
        ("if_", "it"), ("im_", "it"),
        ("pf_", "pt-br"), ("pm_", "pt-br"),
        ("hf_", "hi"), ("hm_", "hi"),
        ("jf_", "ja"), ("jm_", "ja"),
        ("zf_", "cmn"), ("zm_", "cmn"),
    ]

    private static let langPrefixToEspeak: [(prefix: String, lang: String)] = [
        ("en-gb", "en-gb"), ("fr", "fr-fr"), ("es", "es"),
        ("it", "it"), ("pt", "pt-br"), ("hi", "hi"),
        ("ja", "ja"), ("zh", "cmn"), ("cmn", "cmn"),
    ]

    package static func resolveEspeakVoice(voice: String, language: String?) -> String {
        if let lang = language?.lowercased(), let match = langPrefixToEspeak.first(where: { lang.hasPrefix($0.prefix) }) {
            return match.lang
        }
        if let match = voicePrefixToEspeak.first(where: { voice.hasPrefix($0.prefix) }) {
            return match.lang
        }
        return "en-us"
    }

    private static func runEspeak(binary: String, lang: String, text: String) -> String? {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: binary)
        proc.arguments = ["-q", "--ipa=3", "-v", lang, "--", text]
        let outPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = Pipe()
        do {
            try proc.run()
            let data = outPipe.fileHandleForReading.readDataToEndOfFile()
            proc.waitUntilExit()
            guard proc.terminationStatus == 0, let raw = String(data: data, encoding: .utf8) else { return nil }
            return raw
                .replacingOccurrences(of: "\n", with: " ")
                .replacingOccurrences(of: "_", with: "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
        } catch {
            return nil
        }
    }
}
