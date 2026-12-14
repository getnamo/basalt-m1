import Foundation
import MLX
import MLXLMCommon
@testable import BasaltInference

final class Raon1ProbeCapture: ForwardProbe {
    var residuals: [Int: [MLXArray]] = [:]
    var routerLogitsByLayer: [Int: [MLXArray]] = [:]
    var topKByLayer: [Int: [(indices: MLXArray, gates: MLXArray)]] = [:]
    var residualDeltaByLayer: [Int: Float] = [:]
    var masksByLayer: [Int: MLXArray] = [:]

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        residuals[layer, default: []].append(hidden)
        guard let delta = residualDeltaByLayer[layer] else { return hidden }
        return hidden + MLXArray(delta, dtype: hidden.dtype)
    }

    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) { routerLogitsByLayer[layer, default: []].append(logits) }
    func expertMask(layer: Int) -> MLXArray? { masksByLayer[layer] }
    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) { topKByLayer[layer, default: []].append((indices, gates)) }
}

struct Raon1TapInputs: Sendable {
    let inputIds: [Int32]
    let firstTok: Int32
    let alpha: Float?
    let enabled: Bool
}

enum Raon1ParityTapSupport {
    static func logLayerwiseIfPresent(
        dirURL: URL,
        model: any LanguageModel,
        inputs: Raon1TapInputs,
        log: ModelRunLog
    ) throws {
        let actURL = dirURL.appending(component: "activations.safetensors")
        let hasAct = FileManager.default.fileExists(atPath: actURL.path)
        guard inputs.enabled || hasAct, let probable = model as? any BasaltProbableModel else {
            return
        }
        var tensors = try MLX.loadArrays(url: dirURL.appending(component: "expected_logits.safetensors"))
        if hasAct {
            tensors.merge(try MLX.loadArrays(url: actURL)) { _, new in new }
        }
        let tapCache = try model.newCache(parameters: nil)
        if let alpha = inputs.alpha, let mini = model as? Raon1MiniModel {
            mini.setEffortAlpha(alpha, cache: tapCache)
        }
        let capture = Raon1ProbeCapture()
        _ = probable.forwardWithProbe(MLXArray(inputs.inputIds)[.newAxis], cache: tapCache, probe: capture)
        _ = probable.forwardWithProbe(MLXArray([inputs.firstTok])[.newAxis], cache: tapCache, probe: capture)
        eval(capture.residuals.values.flatMap { $0 })
        logResiduals(capture: capture, expected: tensors, model: model, log: log)
    }

    private static func logResiduals(
        capture: Raon1ProbeCapture,
        expected: [String: MLXArray],
        model: any LanguageModel,
        log: ModelRunLog
    ) {
        let sortedLayers = capture.residuals.keys.sorted()
        for layer in sortedLayers {
            guard let pair = capture.residuals[layer], pair.count >= 2,
                  let refPrefill = expected["layer.\(layer).prefill_hidden"],
                  let refDecode = expected["layer.\(layer).decode1_hidden"]
            else { continue }
            logTapLine("layer=\(layer)", actual: (pair[0], pair[1]), expected: (refPrefill, refDecode), log: log)
        }
        if let lastLayer = sortedLayers.last,
           let pair = capture.residuals[lastLayer], pair.count >= 2,
           let refPrefill = expected["final_norm.prefill_hidden"],
           let refDecode = expected["final_norm.decode1_hidden"],
           let norm = (model as? Raon1MiniModel)?.model.norm ?? (model as? Raon1NanoModel)?.model.norm
        {
            let normP = norm(pair[0])
            let normD = norm(pair[1])
            eval(normP, normD)
            logTapLine("final_norm", actual: (normP, normD), expected: (refPrefill, refDecode), log: log)
        }
    }

    private static func logTapLine(
        _ label: String,
        actual: (MLXArray, MLXArray),
        expected: (MLXArray, MLXArray),
        log: ModelRunLog
    ) {
        let pMax = Raon1ParitySupport.maxAbsDiff(actual.0, expected.0)
        let dMax = Raon1ParitySupport.maxAbsDiff(actual.1, expected.1)
        let pCos = Raon1ParitySupport.cosineSimilarity(actual.0, expected.0)
        let dCos = Raon1ParitySupport.cosineSimilarity(actual.1, expected.1)
        log.record("tap", "\(label) prefill_max=\(pMax) prefill_cos=\(pCos) decode1_max=\(dMax) decode1_cos=\(dCos)")
    }
}
