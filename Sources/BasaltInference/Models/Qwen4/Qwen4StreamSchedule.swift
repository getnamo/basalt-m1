import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension Qwen4ExpSparseMoeBlock {
    static var overlapRequested: Bool {
        ProcessInfo.processInfo.environment["BASALT_QWEN4_STREAM_OVERLAP"] == "1"
    }

    func projectExperts(
        _ x: MLXArray, indices: MLXArray, weights: MLXArray, probe: (any ForwardProbe)?
    ) -> (MLXArray, MLXArray?, MLXArray?) {
        if overlapStreaming, !training, probe == nil, indices.size == topK, let sharedExpert {
            let full = decodeRoute?.projectBank(x, indices: indices)
            if full == nil {
                let packet = decodeRoute?.readback?.submit(indices) ?? indices
                asyncEval([packet, weights])
            }
            let shared = (Qwen4Dispatch.enabled ? sharedExpert.decodeShared(x) : nil) ?? sharedExpert(x)
            let gate = sharedExpertGate?(x)
            let work = gate.map { [shared, $0] } ?? [shared]
            if let full {
                asyncEval(work + [full])
                return (full, shared, gate)
            }
            if let route = decodeRoute, route.begin(x, indices: indices) {
                if Qwen4Resident.enabled, let projected = route.projectResident(work) {
                    return (projected, shared, gate)
                }
                route.readback?.flush()
                route.scheduleShared(work)
                let output = switchMLP(x, indices)
                route.submit(output)
                return (output, shared, gate)
            }
            decodeRoute?.readback?.flush()
            asyncEval(work)
            return (switchMLP(x, indices), shared, gate)
        }
        decodeRoute?.readback?.flush()
        let expertOut = switchMLP(x, indices)
        let sharedOut = sharedExpert?(x)
        return (expertOut, sharedOut, sharedOut != nil ? sharedExpertGate?(x) : nil)
    }
}

extension Qwen4ExpTextModel {
    private func canOverlapAttention(_ layer: Qwen4ExpDecoderLayer, _ cache: KVCache?, _ probe: (any ForwardProbe)?) -> Bool {
        guard layer.ple == nil else { return false }
        if layer.linearAttn != nil { return cache is Qwen4GDNCache }
        return Qwen4AttentionDecode.enabled && probe == nil && layer.selfAttn != nil && cache is Qwen4QSACache
    }

    func streamedLayers(
        _ input: MLXArray, cos: MLXArray, sin: MLXArray, tokenIds: MLXArray?, cache: [KVCache]?, probe: (any ForwardProbe)?
    ) -> MLXArray {
        var hyper = input
        let readback = Qwen4Arena.requested && probe == nil && input.dim(1) == 1 ? Qwen4Readback() : nil
        var previous: Qwen4DecodeRoute?
        for (index, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            let route = (layer.mlp as? Qwen4ExpSparseMoeBlock)?.decodeRoute
            if route == nil || !canOverlapAttention(layer, layerCache, probe) {
                previous?.finish()
                previous = nil
            }
            route?.readback = readback
            route?.inLoop = true
            hyper = layer(hyper, cos: cos, sin: sin, tokenIds: tokenIds, cache: layerCache, probe: probe, previous: previous)
            route?.inLoop = false
            route?.readback = nil
            previous = route?.pending == true ? route : nil
            if let probe { hyper = probe.residual(layer: index, hyper) }
        }
        previous?.finish()
        readback?.flush()
        return hyper
    }
}

extension Qwen4ExpSparseMoeBlock {
    func configureRoute(store: ExpertStore, state: LayerState, overlap: Bool, deferred: Bool) {
        overlapStreaming = overlap && sharedExpert != nil
        decodeRoute = overlapStreaming && deferred ? try? Qwen4DecodeRoute(store, state: state, k: topK) : nil
        state.decodeRoute = decodeRoute
    }
}
