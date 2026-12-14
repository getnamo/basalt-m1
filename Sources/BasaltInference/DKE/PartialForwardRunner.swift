import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class PartialForwardRunner: PartialForwardCapable {
    private let model: any LanguageModel
    private let graph: CoDesignModelGraph?
    public let layerCount: Int?
    public let usesPrefixOnlyPath: Bool

    public convenience init(model: any LanguageModel, modelDirectory: URL? = nil) {
        let hints = modelDirectory.flatMap { ModelCache.config(at: $0) }.flatMap { CoDesignModelHints(configJSON: $0) }
        self.init(model: model, hints: hints)
    }

    package init(model: any LanguageModel, hints: CoDesignModelHints?) {
        self.model = model
        if model is any PartialForwardCapable {
            self.graph = nil
            let blocks = LeJEPABackbone.transformerBlocks(of: model)
            self.layerCount = blocks.isEmpty ? nil : blocks.count
            self.usesPrefixOnlyPath = true
        } else {
            let builtGraph = CoDesignModelGraph(model, hints: hints)
            self.graph = builtGraph
            if let builtGraph {
                self.layerCount = builtGraph.layers.count
                self.usesPrefixOnlyPath = true
            } else {
                let blocks = LeJEPABackbone.transformerBlocks(of: model)
                self.layerCount = blocks.isEmpty ? nil : blocks.count
                self.usesPrefixOnlyPath = false
            }
        }
    }

    public func partialForwardHiddenStates(
        tokens: MLXArray,
        throughLayer maxLayerIndex: Int
    ) throws -> [Int: MLXArray] {
        guard tokens.size > 0 else {
            throw BasaltError.invalidRequestStructure(details: "partialForward requires non-empty tokens")
        }
        guard maxLayerIndex >= 0 else {
            throw BasaltError.invalidRequestStructure(details: "partialForward requires non-negative maxLayerIndex, got \(maxLayerIndex)")
        }
        if let layerCount, maxLayerIndex >= layerCount {
            throw BasaltError.invalidRequestStructure(
                details: "partialForward layer \(maxLayerIndex) out of range 0..<\(layerCount)")
        }
        let batchTokens = tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
        if let direct = model as? any PartialForwardCapable, direct !== self {
            return try direct.partialForwardHiddenStates(tokens: batchTokens, throughLayer: maxLayerIndex)
        }
        if let graph {
            return graph.forwardPrefix(tokens: batchTokens, throughLayer: maxLayerIndex)
        }
        return try probeFallback(tokens: batchTokens, throughLayer: maxLayerIndex)
    }

    private func probeFallback(tokens: MLXArray, throughLayer maxLayerIndex: Int) throws -> [Int: MLXArray] {
        let probe = PrefixCaptureProbe(maxLayerIndex: maxLayerIndex)
        let cache = try model.newCache(parameters: nil)
        if let probable = model as? any BasaltProbableModel {
            _ = probable.forwardWithProbe(tokens, cache: cache, probe: probe)
        } else {
            _ = withBasaltForwardProbe(probe) {
                model(LMInput.Text(tokens: tokens), cache: cache, state: nil)
            }
        }
        guard probe.captured[maxLayerIndex] != nil else {
            throw BasaltError.invalidRequestStructure(
                details: "model \(type(of: model)) did not report layer \(maxLayerIndex) residual to ForwardProbe")
        }
        return probe.captured
    }

    public static func captureLastTokenResidual(
        runner: any PartialForwardCapable,
        tokens: [Int],
        layer: Int
    ) throws -> [Float] {
        guard !tokens.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "cannot capture DKE residual for empty token sequence")
        }
        let tokenArray = MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count)
        let hiddenByLayer = try runner.partialForwardHiddenStates(tokens: tokenArray, throughLayer: layer)
        guard let hidden = hiddenByLayer[layer] else {
            throw BasaltError.invalidRequestStructure(details: "partialForward did not return layer \(layer) hidden state")
        }
        let last = hidden.ndim == 3
            ? hidden[0, hidden.dim(1) - 1, 0...].asType(.float32)
            : hidden.reshaped(-1).asType(.float32)
        eval(last)
        return last.asArray(Float.self)
    }
}

private final class PrefixCaptureProbe: ForwardProbe {
    let maxLayerIndex: Int
    var captured: [Int: MLXArray] = [:]

    init(maxLayerIndex: Int) {
        self.maxLayerIndex = maxLayerIndex
    }

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        if layer >= 0, layer <= maxLayerIndex {
            captured[layer] = stopGradient(hidden)
        }
        return hidden
    }

    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func expertMask(layer: Int) -> MLXArray? { nil }
}
