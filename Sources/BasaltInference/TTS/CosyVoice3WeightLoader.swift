import Foundation
import MLX
import MLXNN
import BasaltCore

package enum CosyVoice3WeightLoader {
    package struct StrictLoadReport: Sendable, Equatable {
        package let checkpointKeyCount: Int
        package let modelParameterCount: Int
        package let fusedWeightNormCount: Int
    }

    package static func loadStrict(
        from directory: URL,
        into model: CosyVoice3PipelineModule
    ) throws(BasaltError) -> StrictLoadReport {
        let (raw, sourcePath) = try TTSStrictWeightLoader.loadDirectoryTensors(
            in: directory,
            preferredSingleFiles: ["cosyvoice3.safetensors", "model.safetensors"],
            allowMultiFileFallback: true,
            family: "cosyvoice3"
        )
        let expected = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let (mapped, fusedCount) = try collectMappedTensors(raw, expected: expected, path: sourcePath)
        try TTSStrictWeightLoader.applyStrictUpdates(
            expected: expected,
            mapped: mapped,
            into: model,
            family: "cosyvoice3",
            path: sourcePath
        )
        return StrictLoadReport(
            checkpointKeyCount: raw.count,
            modelParameterCount: expected.count,
            fusedWeightNormCount: fusedCount
        )
    }

    private static func collectMappedTensors(
        _ raw: [String: MLXArray],
        expected: [String: MLXArray],
        path: String
    ) throws(BasaltError) -> (mapped: [String: MLXArray], fusedCount: Int) {
        var consumed = Set<String>()
        var mapped: [String: MLXArray] = [:]
        var fusedCount = 0
        for key in raw.keys.sorted() where !consumed.contains(key) {
            if isMetadataKey(key) {
                consumed.insert(key)
                continue
            }
            if key.hasSuffix(".weight_g") {
                try consumeWeightNorm(
                    gKey: key,
                    raw: raw,
                    expected: expected,
                    consumed: &consumed,
                    mapped: &mapped,
                    path: path
                )
                fusedCount += 1
            } else if key.hasSuffix(".weight_v") {
                let prefix = String(key.dropLast(9))
                guard raw[prefix + ".weight_g"] != nil else {
                    throw .weightsCorrupted(path: path, reason: "cosyvoice3: missing weight_g for '\(key)'")
                }
            } else if let tensor = raw[key] {
                consumed.insert(key)
                let targetKey = remapKey(key)
                try insertMapped(targetKey, tensor: tensor, expected: expected, mapped: &mapped, path: path)
            }
        }
        let unconsumed = Set(raw.keys).subtracting(consumed)
        guard unconsumed.isEmpty else {
            let sample = unconsumed.sorted().prefix(5).joined(separator: ", ")
            throw .weightsCorrupted(path: path, reason: "cosyvoice3: \(unconsumed.count) unconsumed tensors [\(sample)]")
        }
        return (mapped, fusedCount)
    }

    private static func consumeWeightNorm(
        gKey: String,
        raw: [String: MLXArray],
        expected: [String: MLXArray],
        consumed: inout Set<String>,
        mapped: inout [String: MLXArray],
        path: String
    ) throws(BasaltError) {
        let prefix = String(gKey.dropLast(9))
        let vKey = prefix + ".weight_v"
        guard let g = raw[gKey], let v = raw[vKey] else {
            throw .weightsCorrupted(path: path, reason: "cosyvoice3: missing weight_v for '\(gKey)'")
        }
        consumed.insert(gKey)
        consumed.insert(vKey)
        let targetKey = remapKey(prefix + ".weight")
        let fused = try TTSStrictWeightLoader.fuseWeightNorm(
            g: g,
            v: v,
            key: prefix,
            family: "cosyvoice3",
            path: path
        )
        try insertMapped(targetKey, tensor: fused, expected: expected, mapped: &mapped, path: path)
    }

    private static func insertMapped(
        _ targetKey: String,
        tensor: MLXArray,
        expected: [String: MLXArray],
        mapped: inout [String: MLXArray],
        path: String
    ) throws(BasaltError) {
        guard mapped[targetKey] == nil else {
            throw .weightsCorrupted(path: path, reason: "cosyvoice3: duplicate mapped tensor '\(targetKey)'")
        }
        let aligned: MLXArray
        if let target = expected[targetKey], targetKey.hasSuffix(".weight") {
            aligned = TTSStrictWeightLoader.alignConvWeight(
                tensor,
                targetShape: target.shape,
                isTransposedConv: isTransposedConv(targetKey)
            )
        } else {
            aligned = tensor.asType(.float32)
        }
        mapped[targetKey] = aligned
    }

    private static func isTransposedConv(_ key: String) -> Bool {
        key.hasSuffix("mel_upsample.weight")
    }

    private static func isMetadataKey(_ key: String) -> Bool {
        key == "initted" || key == "step" || key == "stft_window"
    }

    private static func remapKey(_ key: String) -> String {
        let prefixes: [(from: String, to: String)] = [
            ("llm.", "talker."),
            ("flow.decoder.estimator.", "dit."),
            ("flow.", "dit."),
            ("vocoder.", "hift."),
            ("generator.", "hift."),
        ]
        for mapping in prefixes where key.hasPrefix(mapping.from) {
            return mapping.to + key.dropFirst(mapping.from.count)
        }
        return key
    }
}
