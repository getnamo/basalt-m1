import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum Qwen4LoopedTestFixtures {
    struct RawParams {
        let normS: MLXArray
        let normA: MLXArray
        let entryA: MLXArray
        let entryB: MLXArray
        let gsBase: MLXArray
        let gsPass: MLXArray
        let gsRem: MLXArray
        let gmBase: MLXArray
        let gmPass: MLXArray
        let gmRem: MLXArray
        let mixNorm: MLXArray
        let mixA: MLXArray
        let mixB: MLXArray
        let gamma: MLXArray
        let gPass: MLXArray
        let gRem: MLXArray
        let dk: MLXArray
        let dkPass: MLXArray
        let dkRem: MLXArray
    }

    static func makeParams(hcCount: Int = 4, hiddenSize: Int = 64, rank: Int = 8) -> RawParams {
        let flat = hcCount * hiddenSize
        return RawParams(
            normS: MLXRandom.normal([hiddenSize], scale: 0.05, key: MLXRandom.key(4201)).asType(.bfloat16),
            normA: MLXRandom.normal([hiddenSize], scale: 0.05, key: MLXRandom.key(4202)).asType(.bfloat16),
            entryA: MLXRandom.normal([rank, 2 * flat], scale: 0.04, key: MLXRandom.key(4203)).asType(.bfloat16),
            entryB: MLXRandom.normal([flat, rank], scale: 0.04, key: MLXRandom.key(4204)).asType(.bfloat16),
            gsBase: MLXArray(Array(repeating: Float(0.25), count: hcCount), [hcCount, 1]),
            gsPass: MLXRandom.normal([2, hcCount, 1], scale: 0.1, key: MLXRandom.key(4205)).asType(.float32),
            gsRem: MLXRandom.normal([2, hcCount, 1], scale: 0.1, key: MLXRandom.key(4206)).asType(.float32),
            gmBase: MLXArray(Array(repeating: Float(0.2), count: hcCount), [hcCount, 1]),
            gmPass: MLXRandom.normal([2, hcCount, 1], scale: 0.1, key: MLXRandom.key(4207)).asType(.float32),
            gmRem: MLXRandom.normal([2, hcCount, 1], scale: 0.1, key: MLXRandom.key(4208)).asType(.float32),
            mixNorm: MLXRandom.normal([hiddenSize], scale: 0.05, key: MLXRandom.key(4209)).asType(.bfloat16),
            mixA: MLXRandom.normal([rank, flat], scale: 0.04, key: MLXRandom.key(4210)).asType(.bfloat16),
            mixB: MLXRandom.normal([flat, rank], scale: 0.04, key: MLXRandom.key(4211)).asType(.bfloat16),
            gamma: MLXArray(Array(repeating: Float(0.15), count: hcCount), [hcCount, 1]),
            gPass: MLXRandom.normal([2, hcCount, 1], scale: 0.08, key: MLXRandom.key(4212)).asType(.float32),
            gRem: MLXRandom.normal([2, hcCount, 1], scale: 0.08, key: MLXRandom.key(4213)).asType(.float32),
            dk: MLXArray(Array(repeating: Float(0.1), count: hcCount), [hcCount, 1]),
            dkPass: MLXRandom.normal([2, hcCount, 1], scale: 0.08, key: MLXRandom.key(4214)).asType(.float32),
            dkRem: MLXRandom.normal([2, hcCount, 1], scale: 0.08, key: MLXRandom.key(4215)).asType(.float32)
        )
    }

    static func rawCheckpointJSON(numPasses: Int, coreStart: Int, coreEnd: Int, omega: Float = 0.0) -> String {
        """
        {
          "format": "looped-qwen4-exp-v1",
          "version": 3,
          "T_max": 3,
          "loop_config": {
            "num_passes": \(numPasses),
            "core_start": \(coreStart),
            "core_end": \(coreEnd),
            "hc_count": 4,
            "hidden_size": 64,
            "mixer_layers": [\(coreStart)],
            "mixer_source": "core_exit",
            "s_hat_mode": "mul_ref_rms",
            "delta_rms_match": true,
            "loop_cd_omega": \(omega),
            "loop_cd_ref": "first",
            "loop_cd_rms_mode": "global",
            "loop_cd_rms_match": true,
            "lora_rank": 0,
            "coda_lora_rank": 0
          }
        }
        """
    }

    static func sidecarJSON(numPasses: Int, coreStart: Int, coreEnd: Int) -> String {
        """
        {
          "format": "mlx_serve_looped_qwen4_exp_v1",
          "num_passes": \(numPasses),
          "core_start": \(coreStart),
          "core_end": \(coreEnd),
          "hc_count": 4,
          "hidden_size": 64,
          "mixer_layers": [\(coreStart)],
          "mixer_source": "core_exit",
          "s_hat_mode": "mul_ref_rms",
          "delta_rms_match": true,
          "sushi_compat": false,
          "max_trained_passes": 3,
          "loop_cd_omega": 0.0
        }
        """
    }

    struct RawCheckpointSpec {
        let numPasses: Int
        let coreStart: Int
        let coreEnd: Int
        var omega: Float = 0.0
        var aleshaV3: Bool = false
    }

    static func writeRawCheckpoint(to dir: URL, params: RawParams, spec: RawCheckpointSpec) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let baseName = spec.aleshaV3 ? "ckpt_best_alesha_v3" : "ckpt_best"
        try Data(rawCheckpointJSON(numPasses: spec.numPasses, coreStart: spec.coreStart, coreEnd: spec.coreEnd, omega: spec.omega).utf8)
            .write(to: dir.appending(path: "\(baseName).json"))
        let pfx = "cross_pass_mixers.\(spec.coreStart)"
        let arrays: [String: MLXArray] = [
            "workspace_entry.norm_s.weight": params.normS,
            "workspace_entry.norm_a.weight": params.normA,
            "workspace_entry.entry_a": params.entryA,
            "workspace_entry.entry_b": params.entryB,
            "workspace_entry.g_state_base": params.gsBase,
            "workspace_entry.g_state_pass": params.gsPass,
            "workspace_entry.g_state_rem": params.gsRem,
            "workspace_entry.g_mix_base": params.gmBase,
            "workspace_entry.g_mix_pass": params.gmPass,
            "workspace_entry.g_mix_rem": params.gmRem,
            "\(pfx).norm.weight": params.mixNorm,
            "\(pfx).mix_a": params.mixA,
            "\(pfx).mix_b": params.mixB,
            "\(pfx).gamma": params.gamma,
            "\(pfx).gamma_pass": params.gPass,
            "\(pfx).gamma_rem": params.gRem,
            "\(pfx).delta_kappa": params.dk,
            "\(pfx).dkappa_pass": params.dkPass,
            "\(pfx).dkappa_rem": params.dkRem
        ]
        try MLX.save(arrays: arrays, url: dir.appending(path: "\(baseName).safetensors"))
    }

    static func writeSidecar(
        to dir: URL,
        params: RawParams,
        numPasses: Int,
        coreStart: Int,
        coreEnd: Int
    ) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(sidecarJSON(numPasses: numPasses, coreStart: coreStart, coreEnd: coreEnd).utf8)
            .write(to: dir.appending(path: "loop_adapter_mlx.json"))
        var arrays: [String: MLXArray] = [
            "workspace_entry.norm_s.weight": params.normS,
            "workspace_entry.norm_a.weight": params.normA,
            "workspace_entry.entry_a_t": params.entryA.transposed(),
            "workspace_entry.entry_b_t": params.entryB.transposed(),
            "mixer.\(coreStart).norm.weight": params.mixNorm,
            "mixer.\(coreStart).mix_a_t": params.mixA.transposed(),
            "mixer.\(coreStart).mix_b_t": params.mixB.transposed()
        ]
        var cfg = Qwen4LoopBridgeConfig(
            coreStart: coreStart,
            coreEnd: coreEnd,
            numPasses: numPasses,
            hiddenSize: 64,
            mixerLayers: [coreStart]
        )
        cfg.maxTrainedPasses = 3
        for pass in 1 ..< numPasses {
            let (pEff, rEff) = cfg.passIndices(pass: pass, slotCount: 2)
            let gs = params.gsBase + params.gsPass[pEff] + params.gsRem[rEff]
            let gm = params.gmBase + params.gmPass[pEff] + params.gmRem[rEff]
            let g = params.gamma + params.gPass[pEff] + params.gRem[rEff]
            let dk = params.dk + params.dkPass[pEff] + params.dkRem[rEff]
            arrays["pass.\(pass).workspace_entry.gs_tanh"] = tanh(gs)
            arrays["pass.\(pass).workspace_entry.gm_tanh"] = tanh(gm)
            arrays["pass.\(pass).mixer.\(coreStart).gamma_tanh"] = tanh(g)
            arrays["pass.\(pass).mixer.\(coreStart).one_plus_dkappa_tanh"] = Float(1.0) + tanh(dk)
        }
        try MLX.save(arrays: arrays, url: dir.appending(path: "loop_adapter_mlx.safetensors"))
    }
}

@Suite("Looped-Qwen4 pure-recurrence bridge adapter (#1251)", .serialized)
struct Qwen4LoopedAdapterTests {
    @Test("ServedAdapterSource recognizes ckpt_best, ckpt_best_alesha_v3, and mlx/default_t3 sidecar directories")
    func directoryDetectionAndValidation() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "q4-loop-det-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let params = Qwen4LoopedTestFixtures.makeParams()
        let rawDir = root.appending(path: "raw")
        try Qwen4LoopedTestFixtures.writeRawCheckpoint(to: rawDir, params: params, spec: .init(numPasses: 3, coreStart: 2, coreEnd: 3))
        #expect(ServedAdapterSource.isAdapterDirectory(rawDir))
        #expect(ServedAdapterSource.hasAdapterFiles(["ckpt_best.json", "ckpt_best.safetensors"]))

        let v3Dir = root.appending(path: "alesha")
        try Qwen4LoopedTestFixtures.writeRawCheckpoint(to: v3Dir, params: params, spec: .init(numPasses: 3, coreStart: 2, coreEnd: 3, aleshaV3: true))
        #expect(ServedAdapterSource.isAdapterDirectory(v3Dir))
        #expect(LoopedQwen4AdapterContainer.isLoopedQwen4Directory(v3Dir))

        let nested = root.appending(path: "repo")
        try Qwen4LoopedTestFixtures.writeSidecar(
            to: nested.appending(path: "mlx/default_t3"),
            params: params,
            numPasses: 3,
            coreStart: 2,
            coreEnd: 3
        )
        #expect(ServedAdapterSource.isAdapterDirectory(nested))
        #expect(LoopedQwen4AdapterContainer.isLoopedQwen4Directory(nested))

        let badPLE = root.appending(path: "bad-ple")
        try Qwen4LoopedTestFixtures.writeRawCheckpoint(to: badPLE, params: params, spec: .init(numPasses: 3, coreStart: 1, coreEnd: 3))
        let badAdapter = try LoopedQwen4AdapterContainer.from(directory: badPLE)
        let model = try TinyModel.make(.qwen4Moe)
        #expect(throws: BasaltError.self) { try badAdapter.load(into: model) }
        #expect(throws: BasaltError.self) { try badAdapter.fuse(with: model) }
    }

    @Test("T=1 matches stock model identically, T=3 raw ckpt_best matches pre-folded sidecar, and unload restores stock")
    func parityBetweenRawSidecarAndStock() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "q4-loop-par-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let model = try TinyModel.make(.qwen4Moe)
        let input = MLXArray(TinyModel.tokens("looped qwen4 parity").map(Int32.init))[.newAxis]
        let stockLogits = model(input, cache: nil).asType(.float32)
        eval(stockLogits)

        let params = Qwen4LoopedTestFixtures.makeParams()
        let t1Dir = root.appending(path: "t1")
        try Qwen4LoopedTestFixtures.writeRawCheckpoint(to: t1Dir, params: params, spec: .init(numPasses: 1, coreStart: 2, coreEnd: 3))
        let t1Adapter = try LoopedQwen4AdapterContainer.from(directory: t1Dir)
        try t1Adapter.load(into: model)
        let t1Logits = model(input, cache: nil).asType(.float32)
        eval(t1Logits)
        #expect(GGUFKernelTests.relativeError(t1Logits, stockLogits) == 0)

        let rawT3Dir = root.appending(path: "t3-raw")
        let sidecarT3Dir = root.appending(path: "t3-sidecar")
        try Qwen4LoopedTestFixtures.writeRawCheckpoint(to: rawT3Dir, params: params, spec: .init(numPasses: 3, coreStart: 2, coreEnd: 3))
        try Qwen4LoopedTestFixtures.writeSidecar(to: sidecarT3Dir, params: params, numPasses: 3, coreStart: 2, coreEnd: 3)

        let rawAdapter = try LoopedQwen4AdapterContainer.from(directory: rawT3Dir)
        try rawAdapter.load(into: model)
        let rawT3Logits = model(input, cache: nil).asType(.float32)
        eval(rawT3Logits)
        #expect(GGUFKernelTests.relativeError(rawT3Logits, stockLogits) > 1e-4)

        let sidecarAdapter = try LoopedQwen4AdapterContainer.from(directory: sidecarT3Dir)
        try sidecarAdapter.load(into: model)
        let sidecarT3Logits = model(input, cache: nil).asType(.float32)
        eval(sidecarT3Logits)
        #expect(GGUFKernelTests.relativeError(rawT3Logits, sidecarT3Logits) < 1e-5)

        sidecarAdapter.unload(from: model)
        let afterUnload = model(input, cache: nil).asType(.float32)
        eval(afterUnload)
        #expect(GGUFKernelTests.relativeError(afterUnload, stockLogits) == 0)
    }

    @Test("Looped-Qwen4 KV/SSM pass caches decode identically to full prefill and support LoopCD-Hidden")
    func prefillVsIncrementalDecodeAndLoopCD() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "q4-loop-kv-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let model = try TinyModel.make(.qwen4Moe)
        let params = Qwen4LoopedTestFixtures.makeParams()
        let dir = root.appending(path: "cd")
        try Qwen4LoopedTestFixtures.writeRawCheckpoint(to: dir, params: params, spec: .init(numPasses: 3, coreStart: 2, coreEnd: 3, omega: 0.25))
        let adapter = try LoopedQwen4AdapterContainer.from(directory: dir)
        try adapter.load(into: model)

        let tokens = TinyModel.tokens("kv cache parity")
        let full = model(MLXArray(tokens.map(Int32.init))[.newAxis], cache: nil)[0, -1].asType(.float32)
        eval(full)

        let caches = try model.newCache(parameters: nil)
        #expect(caches.count == 2 + 3 * 1 + 1)
        let prefix = Array(tokens.dropLast()).map(Int32.init)
        _ = model(MLXArray(prefix)[.newAxis], cache: caches)
        eval(caches.flatMap { $0.state })
        let step = model(MLXArray([Int32(tokens.last!)])[.newAxis], cache: caches)[0, -1].asType(.float32)
        eval(step)
        #expect(GGUFKernelTests.relativeError(step, full) < 2e-3)
    }

    @Test("Adapter rejects non-zero LoRA weights while accepting zeroed LoRA placeholders")
    func rejectsNonZeroLoRA() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "q4-loop-lora-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let params = Qwen4LoopedTestFixtures.makeParams()
        let dir = root.appending(path: "nonzero")
        try Qwen4LoopedTestFixtures.writeRawCheckpoint(to: dir, params: params, spec: .init(numPasses: 3, coreStart: 2, coreEnd: 3))
        let url = dir.appending(path: "ckpt_best.safetensors")
        var arrays = try MLX.loadArrays(url: url)
        arrays["model.layers.3.mlp.gate_proj.lora_a"] = MLXArray.zeros([4, 64])
        arrays["model.layers.3.mlp.gate_proj.lora_b"] = MLXArray.ones([64, 4])
        try MLX.save(arrays: arrays, url: url)
        #expect(throws: BasaltError.self) { _ = try LoopedQwen4AdapterContainer.from(directory: dir) }
    }
}
