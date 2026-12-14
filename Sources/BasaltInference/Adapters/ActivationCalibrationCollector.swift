import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

private final class CalibrationProbeBuffer {
    let inputDim: Int
    let covarianceThreshold: Int
    let maxSketchTokens: Int
    var covariance: MLXArray?
    var samples: [MLXArray] = []
    var tokenCount: Int = 0

    init(inputDim: Int, covarianceThreshold: Int = 512, maxSketchTokens: Int = 1024) {
        self.inputDim = inputDim
        self.covarianceThreshold = covarianceThreshold
        self.maxSketchTokens = maxSketchTokens
    }

    func record(_ x: MLXArray) {
        let flat = x.reshaped([-1, inputDim]).asType(.float32)
        let rows = flat.dim(0)
        guard rows > 0 else { return }
        if inputDim <= covarianceThreshold {
            let chunk = matmul(flat.T, flat)
            covariance = covariance.map { $0 + chunk } ?? chunk
            tokenCount += rows
            if let cov = covariance { eval(cov) }
            return
        }
        guard tokenCount < maxSketchTokens else { return }
        let takeCount = min(rows, maxSketchTokens - tokenCount)
        let kept = takeCount == rows ? flat : flat[..<takeCount, 0...]
        eval(kept)
        samples.append(kept)
        tokenCount += takeCount
    }

    func finalizeStats() -> ActivationStats? {
        if let cov = covariance, tokenCount > 0 {
            let normalized = cov / Float(tokenCount)
            eval(normalized)
            return .covariance(normalized, tokenCount: tokenCount)
        }
        guard !samples.isEmpty, tokenCount > 0 else { return nil }
        let stacked = samples.count == 1 ? samples[0] : concatenated(samples, axis: 0)
        eval(stacked)
        return .samples(stacked, tokenCount: tokenCount)
    }
}

private final class CalibrationProbeLinear: Linear {
    let original: Linear
    let buffer: CalibrationProbeBuffer

    init(wrapping linear: Linear, buffer: CalibrationProbeBuffer) {
        self.original = linear
        self.buffer = buffer
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        buffer.record(x)
        return super.callAsFunction(x.asType(weight.dtype))
    }
}

private final class CalibrationProbeQuantizedLinear: QuantizedLinear {
    let original: QuantizedLinear
    let buffer: CalibrationProbeBuffer

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        buffer.record(x)
        let targetDType = scales.dtype.isFloatingPoint ? scales.dtype : (x.dtype.isFloatingPoint ? x.dtype : .float32)
        return super.callAsFunction(x.asType(targetDType))
    }

    init(wrapping linear: QuantizedLinear, buffer: CalibrationProbeBuffer) {
        self.original = linear
        self.buffer = buffer
        super.init(
            weight: linear.weight,
            bias: linear.bias,
            scales: linear.scales,
            biases: linear.biases,
            groupSize: linear.groupSize,
            bits: linear.bits,
            mode: linear.mode,
            globalScale: linear.globalScale
        )
        train(linear.training)
        freeze()
    }
}

package enum ActivationCalibrationCollector {
    static let waveBlockSize = 4
    static let maxSequenceLength = 128

    package static func collectWaves(
        model: any LanguageModel,
        targetPaths: [String],
        sequences: [[Int]],
        maxSketchTokens: Int = 1024,
        onWave: ([String: ActivationStats]) throws(BasaltError) -> Void
    ) throws(BasaltError) {
        let validSeqs = sequences.filter { !$0.isEmpty }.map { Array($0.prefix(maxSequenceLength)) }
        guard !validSeqs.isEmpty, !targetPaths.isEmpty else { return }
        let pathWaves = groupedWaves(model: model, targetPaths: targetPaths)
        for wave in pathWaves {
            var waveStats: [String: ActivationStats] = [:]
            try collectWave(
                model: model,
                paths: wave,
                sequences: validSeqs,
                maxSketchTokens: maxSketchTokens,
                into: &waveStats
            )
            try onWave(waveStats)
            waveStats.removeAll()
            Memory.clearCache()
        }
    }

    package static func collect(
        model: any LanguageModel,
        targetPaths: [String],
        sequences: [[Int]],
        maxSketchTokens: Int = 1024
    ) throws(BasaltError) -> [String: ActivationStats] {
        var collected: [String: ActivationStats] = [:]
        try collectWaves(
            model: model,
            targetPaths: targetPaths,
            sequences: sequences,
            maxSketchTokens: maxSketchTokens
        ) { wave in
            collected.merge(wave) { _, newest in newest }
        }
        return collected
    }

    private static func groupedWaves(model: Module, targetPaths: [String]) -> [[String]] {
        let blocks = LeJEPABackbone.layers(of: model)
        guard !blocks.isEmpty else { return [targetPaths] }
        let blockPaths = Dictionary(
            model.namedModules().map { (ObjectIdentifier($0.1), $0.0) },
            uniquingKeysWith: { first, _ in first }
        )
        var blockGroups: [[String]] = []
        var assigned = Set<String>()
        for start in stride(from: 0, to: blocks.count, by: waveBlockSize) {
            let end = min(blocks.count, start + waveBlockSize)
            let prefixes = (start ..< end).compactMap { blockPaths[ObjectIdentifier(blocks[$0])] }
            let matched = targetPaths.filter { path in
                prefixes.contains { prefix in path == prefix || path.hasPrefix("\(prefix).") }
            }
            if !matched.isEmpty {
                blockGroups.append(matched)
                assigned.formUnion(matched)
            }
        }
        let remainder = targetPaths.filter { !assigned.contains($0) }
        if !remainder.isEmpty { blockGroups.append(remainder) }
        return blockGroups
    }

    private static func collectWave(
        model: any LanguageModel,
        paths: [String],
        sequences: [[Int]],
        maxSketchTokens: Int,
        into collected: inout [String: ActivationStats]
    ) throws(BasaltError) {
        let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        var probes: [(path: String, original: Linear, buffer: CalibrationProbeBuffer, wrapper: Module)] = []
        for path in paths {
            guard let linear = modules[path] as? Linear else { continue }
            let buf = CalibrationProbeBuffer(inputDim: linear.shape.1, maxSketchTokens: maxSketchTokens)
            let wrapper: Module = if let q = linear as? QuantizedLinear {
                CalibrationProbeQuantizedLinear(wrapping: q, buffer: buf)
            } else {
                CalibrationProbeLinear(wrapping: linear, buffer: buf)
            }
            probes.append((path, linear, buf, wrapper))
        }
        guard !probes.isEmpty else { return }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: probes.map { ($0.path, $0.wrapper) })
        MLXInferenceEngine.settle(model)
        defer {
            PHMAdapterApplicator.updateLeafModules(in: model, updates: probes.map { ($0.path, $0.original) })
            MLXInferenceEngine.settle(model)
        }
        for seq in sequences {
            if Task.isCancelled { throw .inferenceError("calibration cancelled") }
            let tokens = MLXArray(seq.map(Int32.init)).reshaped([1, seq.count])
            let logits = model(tokens, cache: nil)
            eval(logits)
        }
        for probe in probes {
            if let stats = probe.buffer.finalizeStats() {
                collected[probe.path] = stats
            }
        }
    }

    package static func protectedSequences(
        path: String?,
        limit: Int,
        context: ModelContext
    ) throws(BasaltError) -> [[Int]] {
        let prompts: [String]
        if let path {
            prompts = try loadPromptsFromFile(path, limit: limit)
        } else {
            prompts = Array(CorpusTrainRequest.defaultHeldOutPrompts.prefix(limit))
        }
        var sequences: [[Int]] = []
        for prompt in prompts {
            if let ids = try? MLXInferenceEngine.labPrompt(prompt, context), !ids.isEmpty {
                sequences.append(ids)
            }
        }
        return sequences
    }

    private static func loadPromptsFromFile(_ path: String, limit: Int) throws(BasaltError) -> [String] {
        let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        guard let raw = try? String(contentsOf: url, encoding: .utf8) else {
            throw .invalidRequestStructure(details: "corda: cannot read protected prompts file \(url.path)")
        }
        var prompts: [String] = []
        for line in raw.split(whereSeparator: \.isNewline) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            if let data = trimmed.data(using: .utf8),
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                if let text = PreferencePairsLoader.extractPrompt(from: obj) {
                    prompts.append(text)
                }
            } else {
                prompts.append(trimmed)
            }
            if prompts.count >= limit { break }
        }
        guard !prompts.isEmpty else {
            throw .invalidRequestStructure(details: "corda: protected prompts file \(url.path) contains no valid prompts")
        }
        return prompts
    }
}
