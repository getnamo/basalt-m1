import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct Qwen4LoopBridgeConfig: Sendable, Equatable, Codable {
    public let coreStart: Int
    public let coreEnd: Int
    public let numPasses: Int
    public var maxPasses: Int = 8
    public var maxTrainedPasses: Int = 3
    public var hcCount: Int = 4
    public var hiddenSize: Int
    public var mixerLayers: [Int]
    public var mixerSource: String = "core_exit"
    public var sHatMode: String = "rms_match"
    public var deltaRMSMatch: Bool = true
    public var sushiCompat: Bool = false
    public var loopCDOmega: Float = 0.0
    public var loopCDRef: String = "first"
    public var loopCDRmsMode: String = "per_stream"
    public var loopCDRmsMatch: Bool = true
    public var loraRank: Int = 0
    public var codaLoraRank: Int = 0
    public var gateLoraRank: Int = 0
    public var codaGateLoraRank: Int = 0

    public init(
        coreStart: Int,
        coreEnd: Int,
        numPasses: Int,
        hiddenSize: Int,
        mixerLayers: [Int],
        hcCount: Int = 4
    ) {
        self.coreStart = coreStart
        self.coreEnd = coreEnd
        self.numPasses = numPasses
        self.hiddenSize = hiddenSize
        self.mixerLayers = mixerLayers
        self.hcCount = hcCount
        self.maxPasses = max(numPasses, 8)
        self.maxTrainedPasses = numPasses
    }

    public func passIndices(pass passIdx: Int, slotCount: Int) -> (pEff: Int, rEff: Int) {
        let cap = min(max(0, slotCount - 1), max(0, maxTrainedPasses - 2))
        let pRaw = max(0, passIdx - 1)
        let rRaw = max(0, numPasses - 1 - passIdx)
        return (min(pRaw, cap), min(rRaw, cap))
    }

    public func validated(
        numLayers: Int,
        modelHCCount: Int,
        modelHiddenSize: Int,
        pleLayerIndices: [Int]
    ) throws(BasaltError) {
        guard coreStart > 0, coreStart < coreEnd, coreEnd <= numLayers else {
            throw .invalidRequestStructure(
                details: "looped_qwen4: invalid core range \(coreStart)..<\(coreEnd) for \(numLayers)-layer model"
            )
        }
        guard numPasses >= 1 else {
            throw .invalidRequestStructure(details: "looped_qwen4: num_passes must be >= 1, got \(numPasses)")
        }
        guard hcCount == modelHCCount, hiddenSize == modelHiddenSize else {
            throw .invalidRequestStructure(
                details: "looped_qwen4: expects hc_count=\(hcCount) hidden_size=\(hiddenSize), model has \(modelHCCount)x\(modelHiddenSize)"
            )
        }
        guard mixerLayers.allSatisfy({ $0 >= coreStart && $0 < coreEnd }) else {
            throw .invalidRequestStructure(
                details: "looped_qwen4: mixer_layers \(mixerLayers) must fall within \(coreStart)..<\(coreEnd)"
            )
        }
        guard pleLayerIndices.allSatisfy({ $0 < coreStart }) else {
            throw .invalidRequestStructure(
                details: "looped_qwen4: PLE layers \(pleLayerIndices) must reside in prelude 0..<\(coreStart)"
            )
        }
    }
}

public struct Qwen4LoopBridge: Sendable {
    public struct WorkspacePass: Sendable {
        public let gsTanh: MaterializedArray
        public let gmEff: MaterializedArray
    }

    public struct MixerPass: Sendable {
        public let onePlusDKappa: MaterializedArray
        public let gammaEff: MaterializedArray
    }

    public struct MixerLayer: Sendable {
        public let normWeight: MaterializedArray
        public let mixAT: MaterializedArray
        public let mixBT: MaterializedArray
        public let passes: [Int: MixerPass]
    }

    public let config: Qwen4LoopBridgeConfig
    public let normSWeight: MaterializedArray
    public let normAWeight: MaterializedArray
    public let entryAT: MaterializedArray
    public let entryBT: MaterializedArray
    public let workspacePasses: [Int: WorkspacePass]
    public let mixers: [Int: MixerLayer]

    public var isLayerTapMixer: Bool { config.mixerSource == "layer_tap" }

    public func applyWorkspaceEntry(pass: Int, anchor: MLXArray, previous: MLXArray) -> MLXArray {
        guard let gates = workspacePasses[pass] else { return anchor }
        let prefix = Array(anchor.shape.dropLast())
        let streamShape = prefix + [config.hcCount, config.hiddenSize]
        let af = anchor.asType(.float32).reshaped(streamShape)
        let sf = previous.asType(.float32).reshaped(streamShape)
        let ns = Self.rmsNormOnePlus(sf, weight: normSWeight.asType(.float32))
        let na = Self.rmsNormOnePlus(af, weight: normAWeight.asType(.float32))
        let sHat: MLXArray
        if config.sHatMode == "mul_ref_rms" {
            let refRMS = sqrt((af * af).mean(axis: -1, keepDims: true) + Float(1e-6))
            sHat = ns * refRMS
        } else {
            sHat = Self.rmsMatch(ns, ref: af)
        }
        let flatDim = config.hcCount * config.hiddenSize
        let catIn = concatenated([ns.reshaped(prefix + [flatDim]), na.reshaped(prefix + [flatDim])], axis: -1)
            .asType(entryAT.dtype)
        let deltaFlat = matmul(matmul(catIn, entryAT.reshaped(entryAT.shape)), entryBT.reshaped(entryBT.shape))
        var delta4 = deltaFlat.asType(.float32).reshaped(streamShape)
        if config.deltaRMSMatch {
            delta4 = Self.rmsMatch(delta4, ref: af)
        }
        let gs = gates.gsTanh.asType(.float32)
        let gm = gates.gmEff.asType(.float32)
        let out4 = af + gs * (sHat - af) + gm * delta4
        return out4.reshaped(anchor.shape).asType(anchor.dtype)
    }

    public func applyMixer(pass: Int, layerIdx: Int, current: MLXArray, source: MLXArray) -> MLXArray {
        guard let mixer = mixers[layerIdx], let gates = mixer.passes[pass] else { return current }
        let prefix = Array(current.shape.dropLast())
        let streamShape = prefix + [config.hcCount, config.hiddenSize]
        let flatDim = config.hcCount * config.hiddenSize
        let m4 = source.asType(.float32).reshaped(streamShape)
        let uFlat = Self.rmsNormOnePlus(m4, weight: mixer.normWeight.asType(.float32))
            .reshaped(prefix + [flatDim])
            .asType(mixer.mixAT.dtype)
        let deltaFlat = matmul(
            matmul(uFlat, mixer.mixAT.reshaped(mixer.mixAT.shape)),
            mixer.mixBT.reshaped(mixer.mixBT.shape)
        )
        var delta4 = deltaFlat.asType(.float32).reshaped(streamShape)
        let x4 = current.asType(.float32).reshaped(streamShape)
        if config.deltaRMSMatch {
            delta4 = Self.rmsMatch(delta4, ref: x4)
        }
        let out4 = gates.onePlusDKappa.asType(.float32) * x4 + gates.gammaEff.asType(.float32) * delta4
        return out4.reshaped(current.shape).asType(current.dtype)
    }

    public func applyLoopCD(finalState: MLXArray, firstPass: MLXArray, penultimatePass: MLXArray) -> MLXArray {
        let omega = config.loopCDOmega
        guard omega != 0.0, config.numPasses >= 2 else { return finalState }
        let ref = config.loopCDRef == "first" ? firstPass : penultimatePass
        if config.loopCDRmsMode == "global" {
            let mf = finalState.asType(.float32)
            let rf = ref.asType(.float32)
            let shifted = mf + omega * (mf - rf)
            let res = config.loopCDRmsMatch ? Self.rmsMatch(shifted, ref: mf) : shifted
            return res.asType(finalState.dtype)
        }
        let streamShape = Array(finalState.shape.dropLast()) + [config.hcCount, config.hiddenSize]
        let mf4 = finalState.asType(.float32).reshaped(streamShape)
        let rf4 = ref.asType(.float32).reshaped(streamShape)
        let shifted4 = mf4 + omega * (mf4 - rf4)
        let res4 = config.loopCDRmsMatch ? Self.rmsMatch(shifted4, ref: mf4) : shifted4
        return res4.reshaped(finalState.shape).asType(finalState.dtype)
    }

    private static func rmsNormOnePlus(_ x4: MLXArray, weight: MLXArray, eps: Float = 1e-6) -> MLXArray {
        let inv = rsqrt((x4 * x4).mean(axis: -1, keepDims: true) + eps)
        return x4 * inv * (Float(1.0) + weight)
    }

    private static func rmsMatch(_ src: MLXArray, ref: MLXArray, eps: Float = 1e-6) -> MLXArray {
        let sRMS = sqrt((src * src).mean(axis: -1, keepDims: true) + eps)
        let rRMS = sqrt((ref * ref).mean(axis: -1, keepDims: true) + eps)
        return src * (rRMS / sRMS)
    }
}

package protocol Qwen4LoopedBridgeHost: AnyObject {
    var loopBaseConfiguration: Qwen4ExpConfiguration { get }
    func setLoopBridge(_ bridge: Qwen4LoopBridge?) throws(BasaltError)
}

extension Qwen4ExpTextModel {
    func firstPassCacheIndex(forLayer layerIdx: Int) -> Int {
        guard let bridge = loopBridge, bridge.config.numPasses > 1 else { return layerIdx }
        let coreCount = bridge.config.coreEnd - bridge.config.coreStart
        return layerIdx < bridge.config.coreEnd
            ? layerIdx
            : layerIdx + (bridge.config.numPasses - 1) * coreCount
    }

    func loopedLayerCaches(bridge: Qwen4LoopBridge) -> [any KVCache] {
        let coreStart = bridge.config.coreStart
        let coreEnd = bridge.config.coreEnd
        func makeCache(_ idx: Int) -> any KVCache {
            layers[idx].isLinear
                ? Qwen4GDNCache()
                : Qwen4QSACache(compressRatio: configuration.base.indexerCompressRatio)
        }
        var caches: [any KVCache] = (0 ..< coreStart).map(makeCache)
        for _ in 0 ..< bridge.config.numPasses {
            caches.append(contentsOf: (coreStart ..< coreEnd).map(makeCache))
        }
        caches.append(contentsOf: (coreEnd ..< layers.count).map(makeCache))
        return caches
    }

    struct LoopedForwardInputs {
        let cos: MLXArray
        let sin: MLXArray
        let tokenIds: MLXArray?
        let dtype: DType
        let cache: [KVCache]?
        let probe: (any ForwardProbe)?
    }

    func forwardLooped(
        _ bridge: Qwen4LoopBridge,
        initialHyper: MLXArray,
        inputs: LoopedForwardInputs
    ) -> MLXArray {
        let cfg = bridge.config
        let coreCount = cfg.coreEnd - cfg.coreStart
        var hyper = runRange(0 ..< cfg.coreStart, slotOffset: 0, hyper: initialHyper, inputs: inputs, useTokens: true)
        let anchor = hyper
        var prevTaps: [Int: MLXArray] = [:]
        for offset in 0 ..< coreCount {
            let lid = cfg.coreStart + offset
            if bridge.isLayerTapMixer { prevTaps[lid] = hyper }
            hyper = stepLoopedLayer(lid, slot: lid, hyper: hyper, inputs: inputs, useTokens: false)
        }
        let s0 = hyper
        var (sPrev, sPenultimate) = (hyper, hyper)
        for pass in 1 ..< cfg.numPasses {
            sPenultimate = sPrev
            (hyper, prevTaps) = runLoopPass(
                pass,
                bridge: bridge,
                anchor: anchor,
                sPrev: sPrev,
                prevTaps: prevTaps,
                inputs: inputs
            )
            sPrev = hyper
        }
        hyper = bridge.applyLoopCD(finalState: sPrev, firstPass: s0, penultimatePass: sPenultimate)
        let codaBase = cfg.coreStart + cfg.numPasses * coreCount
        return runRange(cfg.coreEnd ..< layers.count, slotOffset: codaBase - cfg.coreEnd, hyper: hyper, inputs: inputs, useTokens: false)
    }

    private func runLoopPass(
        _ pass: Int,
        bridge: Qwen4LoopBridge,
        anchor: MLXArray,
        sPrev: MLXArray,
        prevTaps: [Int: MLXArray],
        inputs: LoopedForwardInputs
    ) -> (MLXArray, [Int: MLXArray]) {
        let cfg = bridge.config
        let coreCount = cfg.coreEnd - cfg.coreStart
        var hyper = bridge.applyWorkspaceEntry(pass: pass, anchor: anchor, previous: sPrev)
        var nextTaps: [Int: MLXArray] = [:]
        let passBase = cfg.coreStart + pass * coreCount
        for offset in 0 ..< coreCount {
            let lid = cfg.coreStart + offset
            if bridge.isLayerTapMixer { nextTaps[lid] = hyper }
            let mSource = (bridge.isLayerTapMixer ? prevTaps[lid] : nil) ?? sPrev
            hyper = bridge.applyMixer(pass: pass, layerIdx: lid, current: hyper, source: mSource)
            hyper = stepLoopedLayer(lid, slot: passBase + offset, hyper: hyper, inputs: inputs, useTokens: false)
        }
        return (hyper, nextTaps)
    }

    private func runRange(
        _ range: Range<Int>,
        slotOffset: Int,
        hyper: MLXArray,
        inputs: LoopedForwardInputs,
        useTokens: Bool
    ) -> MLXArray {
        var state = hyper
        for lid in range {
            state = stepLoopedLayer(lid, slot: lid + slotOffset, hyper: state, inputs: inputs, useTokens: useTokens)
        }
        return state
    }

    private func stepLoopedLayer(
        _ layerIdx: Int,
        slot: Int,
        hyper: MLXArray,
        inputs: LoopedForwardInputs,
        useTokens: Bool
    ) -> MLXArray {
        let layerCache = inputs.cache.flatMap { slot < $0.count ? $0[slot] : nil }
        let out = layers[layerIdx](
            hyper,
            cos: inputs.cos,
            sin: inputs.sin,
            tokenIds: useTokens ? inputs.tokenIds : nil,
            cache: layerCache,
            probe: inputs.probe
        )
        return inputs.probe?.residual(layer: layerIdx, out) ?? out
    }
}
