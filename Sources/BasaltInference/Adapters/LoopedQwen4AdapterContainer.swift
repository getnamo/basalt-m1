import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public final class LoopedQwen4AdapterContainer: ModelAdapter, Sendable {
    public let bridge: Qwen4LoopBridge

    public init(bridge: Qwen4LoopBridge) {
        self.bridge = bridge
    }

    public static func isLoopedQwen4Directory(_ directory: URL) -> Bool {
        LoopedQwen4Manifest.resolveFiles(in: directory) != nil
    }

    public static func from(directory: URL) throws -> LoopedQwen4AdapterContainer {
        guard let files = LoopedQwen4Manifest.resolveFiles(in: directory) else {
            throw BasaltError.invalidRequestStructure(
                details: "looped_qwen4: no loop_adapter_mlx or ckpt_best pair found in \(directory.path)"
            )
        }
        let configData = try Data(contentsOf: files.config)
        let parsed = try LoopedQwen4Manifest.parseBridgeConfig(from: configData, isSidecar: files.isSidecar)
        let rawWeights = try MLX.loadArrays(url: files.weights)
        try LoopedQwen4Builder.rejectNonZeroLoRAs(rawWeights, config: parsed)
        let bridge = files.isSidecar
            ? try LoopedQwen4Builder.buildFromSidecar(config: parsed, raw: rawWeights)
            : try LoopedQwen4Builder.buildFromCheckpoint(config: parsed, raw: rawWeights)
        return LoopedQwen4AdapterContainer(bridge: bridge)
    }

    public func load(into model: any LanguageModel) throws {
        guard let host = model as? any Qwen4LoopedBridgeHost else {
            throw BasaltError.invalidRequestStructure(
                details: "looped_qwen4: base model \(type(of: model)) is not Qwen4ExpModel or Qwen4MoeVLModel"
            )
        }
        try host.setLoopBridge(bridge)
        model.invalidateCompiledTraces()
    }

    public func fuse(with model: any LanguageModel) throws {
        throw BasaltError.invalidRequestStructure(
            details: "looped_qwen4: pure-recurrence bridge cannot be fused into static weights"
        )
    }

    public func unload(from model: any LanguageModel) {
        if let host = model as? any Qwen4LoopedBridgeHost {
            try? host.setLoopBridge(nil)
        }
        model.invalidateCompiledTraces()
    }
}

private enum LoopedQwen4Manifest {
    struct FilePair {
        let config: URL
        let weights: URL
        let isSidecar: Bool
    }

    private struct SidecarJSON: Decodable {
        let format: String?
        let numPasses: Int
        let coreStart: Int
        let coreEnd: Int
        let hcCount: Int?
        let hiddenSize: Int
        let mixerLayers: [Int]?
        let mixerSource: String?
        let sHatMode: String?
        let deltaRMSMatch: Bool?
        let sushiCompat: Bool?
        let maxTrainedPasses: Int?
        let gateLoraRank: Int?
        let codaGateLoraRank: Int?
        let loopCDOmega: Float?
        let loopCDRef: String?
        let loopCDRmsMode: String?
        let loopCDRmsMatch: Bool?

        enum CodingKeys: String, CodingKey {
            case format
            case numPasses = "num_passes"
            case coreStart = "core_start"
            case coreEnd = "core_end"
            case hcCount = "hc_count"
            case hiddenSize = "hidden_size"
            case mixerLayers = "mixer_layers"
            case mixerSource = "mixer_source"
            case sHatMode = "s_hat_mode"
            case deltaRMSMatch = "delta_rms_match"
            case sushiCompat = "sushi_compat"
            case maxTrainedPasses = "max_trained_passes"
            case gateLoraRank = "gate_lora_rank"
            case codaGateLoraRank = "coda_gate_lora_rank"
            case loopCDOmega = "loop_cd_omega"
            case loopCDRef = "loop_cd_ref"
            case loopCDRmsMode = "loop_cd_rms_mode"
            case loopCDRmsMatch = "loop_cd_rms_match"
        }
    }

    private struct CheckpointJSON: Decodable {
        let format: String?
        let version: Int?
        let tMax: Int?
        let loopConfig: Inner

        struct Inner: Decodable {
            let coreStart: Int
            let coreEnd: Int
            let numPasses: Int
            let maxPasses: Int?
            let maxTrainedPasses: Int?
            let hcCount: Int?
            let hiddenSize: Int
            let mixerLayers: [Int]?
            let loraRank: Int?
            let codaLoraRank: Int?
            let gateLoraRank: Int?
            let codaGateLoraRank: Int?
            let routerLoraRank: Int?
            let codaRouterLoraRank: Int?
            let sHatMode: String?
            let mixerSource: String?
            let loopCDOmega: Float?
            let loopCDRef: String?
            let loopCDRmsMatch: Bool?
            let loopCDRmsMode: String?
            let deltaRMSMatch: Bool?

            enum CodingKeys: String, CodingKey {
                case coreStart = "core_start"
                case coreEnd = "core_end"
                case numPasses = "num_passes"
                case maxPasses = "max_passes"
                case maxTrainedPasses = "max_trained_passes"
                case hcCount = "hc_count"
                case hiddenSize = "hidden_size"
                case mixerLayers = "mixer_layers"
                case loraRank = "lora_rank"
                case codaLoraRank = "coda_lora_rank"
                case gateLoraRank = "gate_lora_rank"
                case codaGateLoraRank = "coda_gate_lora_rank"
                case routerLoraRank = "router_lora_rank"
                case codaRouterLoraRank = "coda_router_lora_rank"
                case sHatMode = "s_hat_mode"
                case mixerSource = "mixer_source"
                case loopCDOmega = "loop_cd_omega"
                case loopCDRef = "loop_cd_ref"
                case loopCDRmsMatch = "loop_cd_rms_match"
                case loopCDRmsMode = "loop_cd_rms_mode"
                case deltaRMSMatch = "delta_rms_match"
            }
        }

        enum CodingKeys: String, CodingKey {
            case format, version
            case tMax = "T_max"
            case loopConfig = "loop_config"
        }
    }

    static func resolveFiles(in directory: URL) -> FilePair? {
        let fm = FileManager.default
        let candidates: [(dir: URL, cfg: String, st: String, sidecar: Bool)] = [
            (directory, "loop_adapter_mlx.json", "loop_adapter_mlx.safetensors", true),
            (directory.appending(path: "mlx/default_t3"), "loop_adapter_mlx.json", "loop_adapter_mlx.safetensors", true),
            (directory, "ckpt_best.json", "ckpt_best.safetensors", false),
            (directory, "ckpt_best_alesha_v3.json", "ckpt_best_alesha_v3.safetensors", false),
        ]
        for entry in candidates {
            let cfgURL = entry.dir.appending(component: entry.cfg)
            let stURL = entry.dir.appending(component: entry.st)
            if fm.fileExists(atPath: cfgURL.path), fm.fileExists(atPath: stURL.path) {
                return FilePair(config: cfgURL, weights: stURL, isSidecar: entry.sidecar)
            }
        }
        return nil
    }

    static func parseBridgeConfig(from data: Data, isSidecar: Bool) throws -> Qwen4LoopBridgeConfig {
        let decoder = JSONDecoder.json5()
        if isSidecar { return parseSidecar(try decoder.decode(SidecarJSON.self, from: data)) }
        return parseCheckpoint(try decoder.decode(CheckpointJSON.self, from: data))
    }

    private static func parseSidecar(_ s: SidecarJSON) -> Qwen4LoopBridgeConfig {
        var cfg = Qwen4LoopBridgeConfig(
            coreStart: s.coreStart,
            coreEnd: s.coreEnd,
            numPasses: s.numPasses,
            hiddenSize: s.hiddenSize,
            mixerLayers: s.mixerLayers ?? Array(s.coreStart ..< s.coreEnd),
            hcCount: s.hcCount ?? 4
        )
        cfg.maxTrainedPasses = s.maxTrainedPasses ?? s.numPasses
        cfg.mixerSource = s.mixerSource ?? "core_exit"
        cfg.sHatMode = s.sHatMode ?? "rms_match"
        cfg.deltaRMSMatch = s.deltaRMSMatch ?? true
        cfg.sushiCompat = s.sushiCompat ?? false
        cfg.loopCDOmega = s.loopCDOmega ?? 0.0
        cfg.loopCDRef = s.loopCDRef ?? "first"
        cfg.loopCDRmsMode = s.loopCDRmsMode ?? "per_stream"
        cfg.loopCDRmsMatch = s.loopCDRmsMatch ?? true
        cfg.gateLoraRank = s.gateLoraRank ?? 0
        cfg.codaGateLoraRank = s.codaGateLoraRank ?? 0
        return cfg
    }

    private static func parseCheckpoint(_ c: CheckpointJSON) -> Qwen4LoopBridgeConfig {
        let lc = c.loopConfig
        var cfg = Qwen4LoopBridgeConfig(
            coreStart: lc.coreStart,
            coreEnd: lc.coreEnd,
            numPasses: lc.numPasses,
            hiddenSize: lc.hiddenSize,
            mixerLayers: lc.mixerLayers ?? Array(lc.coreStart ..< lc.coreEnd),
            hcCount: lc.hcCount ?? 4
        )
        cfg.maxPasses = lc.maxPasses ?? max(lc.numPasses, 8)
        cfg.maxTrainedPasses = lc.maxTrainedPasses ?? c.tMax ?? lc.numPasses
        cfg.mixerSource = lc.mixerSource ?? (c.version == 3 ? "core_exit" : "layer_tap")
        cfg.sHatMode = lc.sHatMode ?? (c.version == 3 ? "mul_ref_rms" : "rms_match")
        cfg.deltaRMSMatch = lc.deltaRMSMatch ?? false
        cfg.loopCDOmega = lc.loopCDOmega ?? 0.0
        cfg.loopCDRef = lc.loopCDRef ?? "first"
        cfg.loopCDRmsMode = lc.loopCDRmsMode ?? (c.version == 3 ? "global" : "per_stream")
        cfg.loopCDRmsMatch = lc.loopCDRmsMatch ?? true
        cfg.loraRank = lc.loraRank ?? 0
        cfg.codaLoraRank = lc.codaLoraRank ?? 0
        cfg.gateLoraRank = lc.gateLoraRank ?? lc.routerLoraRank ?? 0
        cfg.codaGateLoraRank = lc.codaGateLoraRank ?? lc.codaRouterLoraRank ?? 0
        return cfg
    }
}

private enum LoopedQwen4Builder {
    static func rejectNonZeroLoRAs(_ raw: [String: MLXArray], config: Qwen4LoopBridgeConfig) throws {
        for (key, tensor) in raw where key.hasSuffix(".lora_b") || key.hasSuffix(".b_eff_t") {
            let peak = abs(tensor.asType(.float32)).max()
            eval(peak)
            if peak.item(Float.self) > 0 {
                throw BasaltError.invalidRequestStructure(
                    details: "looped_qwen4: non-zero LoRA tensor '\(key)' is not supported; only zero-LoRA pure-recurrence adapters are supported"
                )
            }
        }
        let hasLoRAKeys = raw.keys.contains { $0.hasSuffix(".lora_a") || $0.hasSuffix(".a_t") }
        if !hasLoRAKeys, config.loraRank > 0 || config.codaLoraRank > 0 {
            throw BasaltError.invalidRequestStructure(
                details: "looped_qwen4: config declares lora_rank > 0 without LoRA weights"
            )
        }
    }

    static func buildFromSidecar(config: Qwen4LoopBridgeConfig, raw: [String: MLXArray]) throws -> Qwen4LoopBridge {
        var workspacePasses: [Int: Qwen4LoopBridge.WorkspacePass] = [:]
        for pass in 1 ..< max(1, config.numPasses) {
            let gs = try requireTensor(raw, key: "pass.\(pass).workspace_entry.gs_tanh").asType(.float32)
            let gm = try resolvedSidecarGate(raw, preKey: "pass.\(pass).workspace_entry.gm_tanh", rawKey: "pass.\(pass).workspace_entry.gm", applyTanh: config.deltaRMSMatch && !config.sushiCompat)
            workspacePasses[pass] = Qwen4LoopBridge.WorkspacePass(gsTanh: materialized(gs), gmEff: materialized(gm))
        }
        var mixers: [Int: Qwen4LoopBridge.MixerLayer] = [:]
        for lid in config.mixerLayers {
            let layerPasses = try buildSidecarMixerPasses(config: config, raw: raw, lid: lid)
            mixers[lid] = Qwen4LoopBridge.MixerLayer(
                normWeight: materialized(try requireTensor(raw, key: "mixer.\(lid).norm.weight")),
                mixAT: materialized(try requireTensor(raw, key: "mixer.\(lid).mix_a_t")),
                mixBT: materialized(try requireTensor(raw, key: "mixer.\(lid).mix_b_t")),
                passes: layerPasses
            )
        }
        return Qwen4LoopBridge(
            config: config,
            normSWeight: materialized(try requireTensor(raw, key: "workspace_entry.norm_s.weight")),
            normAWeight: materialized(try requireTensor(raw, key: "workspace_entry.norm_a.weight")),
            entryAT: materialized(try requireTensor(raw, key: "workspace_entry.entry_a_t")),
            entryBT: materialized(try requireTensor(raw, key: "workspace_entry.entry_b_t")),
            workspacePasses: workspacePasses,
            mixers: mixers
        )
    }

    static func buildFromCheckpoint(config: Qwen4LoopBridgeConfig, raw: [String: MLXArray]) throws -> Qwen4LoopBridge {
        let workspacePasses = try buildCheckpointWorkspacePasses(config: config, raw: raw)
        var mixers: [Int: Qwen4LoopBridge.MixerLayer] = [:]
        for lid in config.mixerLayers {
            let pfx = "cross_pass_mixers.\(lid)"
            let layerPasses = try buildCheckpointMixerPasses(config: config, raw: raw, pfx: pfx)
            mixers[lid] = Qwen4LoopBridge.MixerLayer(
                normWeight: materialized(try requireTensor(raw, key: "\(pfx).norm.weight")),
                mixAT: materialized(try requireTensor(raw, key: "\(pfx).mix_a").transposed()),
                mixBT: materialized(try requireTensor(raw, key: "\(pfx).mix_b").transposed()),
                passes: layerPasses
            )
        }
        return Qwen4LoopBridge(
            config: config,
            normSWeight: materialized(try requireTensor(raw, key: "workspace_entry.norm_s.weight")),
            normAWeight: materialized(try requireTensor(raw, key: "workspace_entry.norm_a.weight")),
            entryAT: materialized(try requireTensor(raw, key: "workspace_entry.entry_a").transposed()),
            entryBT: materialized(try requireTensor(raw, key: "workspace_entry.entry_b").transposed()),
            workspacePasses: workspacePasses,
            mixers: mixers
        )
    }

    private static func buildSidecarMixerPasses(
        config: Qwen4LoopBridgeConfig, raw: [String: MLXArray], lid: Int
    ) throws -> [Int: Qwen4LoopBridge.MixerPass] {
        var layerPasses: [Int: Qwen4LoopBridge.MixerPass] = [:]
        let tanhGates = config.deltaRMSMatch && !config.sushiCompat
        for pass in 1 ..< max(1, config.numPasses) {
            let gamma = try resolvedSidecarGate(raw, preKey: "pass.\(pass).mixer.\(lid).gamma_tanh", rawKey: "pass.\(pass).mixer.\(lid).gamma", applyTanh: tanhGates)
            let onePlusDK: MLXArray
            if let dkTanh = raw["pass.\(pass).mixer.\(lid).one_plus_dkappa_tanh"] {
                onePlusDK = dkTanh.asType(.float32)
            } else {
                let dkRaw = try requireTensor(raw, key: "pass.\(pass).mixer.\(lid).one_plus_dkappa").asType(.float32)
                onePlusDK = tanhGates ? (Float(1.0) + tanh(dkRaw - Float(1.0))) : dkRaw
            }
            layerPasses[pass] = Qwen4LoopBridge.MixerPass(onePlusDKappa: materialized(onePlusDK), gammaEff: materialized(gamma))
        }
        return layerPasses
    }

    private static func buildCheckpointWorkspacePasses(
        config: Qwen4LoopBridgeConfig, raw: [String: MLXArray]
    ) throws -> [Int: Qwen4LoopBridge.WorkspacePass] {
        let gsBase = try requireTensor(raw, key: "workspace_entry.g_state_base").asType(.float32)
        let gmBase = try requireTensor(raw, key: "workspace_entry.g_mix_base").asType(.float32)
        let gsPass = raw["workspace_entry.g_state_pass"]?.asType(.float32)
        let gsRem = raw["workspace_entry.g_state_rem"]?.asType(.float32)
        let gmPass = raw["workspace_entry.g_mix_pass"]?.asType(.float32)
        let gmRem = raw["workspace_entry.g_mix_rem"]?.asType(.float32)
        var out: [Int: Qwen4LoopBridge.WorkspacePass] = [:]
        for pass in 1 ..< max(1, config.numPasses) {
            let gs = combinePassGate(gsBase, passTable: gsPass, remTable: gsRem, config: config, pass: pass)
            let gm = combinePassGate(gmBase, passTable: gmPass, remTable: gmRem, config: config, pass: pass)
            out[pass] = Qwen4LoopBridge.WorkspacePass(gsTanh: materialized(tanh(gs)), gmEff: materialized(config.deltaRMSMatch ? tanh(gm) : gm))
        }
        return out
    }

    private static func buildCheckpointMixerPasses(
        config: Qwen4LoopBridgeConfig, raw: [String: MLXArray], pfx: String
    ) throws -> [Int: Qwen4LoopBridge.MixerPass] {
        let gBase = try requireTensor(raw, key: "\(pfx).gamma").asType(.float32)
        let dkBase = try requireTensor(raw, key: "\(pfx).delta_kappa").asType(.float32)
        let gPass = raw["\(pfx).gamma_pass"]?.asType(.float32)
        let gRem = raw["\(pfx).gamma_rem"]?.asType(.float32)
        let dkPass = raw["\(pfx).dkappa_pass"]?.asType(.float32)
        let dkRem = raw["\(pfx).dkappa_rem"]?.asType(.float32)
        var out: [Int: Qwen4LoopBridge.MixerPass] = [:]
        for pass in 1 ..< max(1, config.numPasses) {
            let g = combinePassGate(gBase, passTable: gPass, remTable: gRem, config: config, pass: pass)
            let dk = combinePassGate(dkBase, passTable: dkPass, remTable: dkRem, config: config, pass: pass)
            let gEff = config.deltaRMSMatch ? tanh(g) : g
            let onePlusDK = Float(1.0) + (config.deltaRMSMatch ? tanh(dk) : dk)
            out[pass] = Qwen4LoopBridge.MixerPass(onePlusDKappa: materialized(onePlusDK), gammaEff: materialized(gEff))
        }
        return out
    }

    private static func combinePassGate(
        _ base: MLXArray, passTable: MLXArray?, remTable: MLXArray?, config: Qwen4LoopBridgeConfig, pass: Int
    ) -> MLXArray {
        guard let passTable, let remTable else { return base }
        let (pEff, rEff) = config.passIndices(pass: pass, slotCount: passTable.dim(0))
        return base + passTable[pEff] + remTable[rEff]
    }

    private static func resolvedSidecarGate(
        _ raw: [String: MLXArray], preKey: String, rawKey: String, applyTanh: Bool
    ) throws -> MLXArray {
        if let pre = raw[preKey] { return pre.asType(.float32) }
        let value = try requireTensor(raw, key: rawKey).asType(.float32)
        return applyTanh ? tanh(value) : value
    }

    private static func requireTensor(_ raw: [String: MLXArray], key: String) throws -> MLXArray {
        guard let arr = raw[key] else {
            throw BasaltError.invalidRequestStructure(details: "looped_qwen4: missing tensor '\(key)'")
        }
        return arr
    }

    private static func materialized(_ array: MLXArray) -> MaterializedArray {
        let contiguousArr = contiguous(array)
        eval(contiguousArr)
        return MLX.materialize(contiguousArr)
    }
}
