import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

private final class TappedHostModel: Module {
    @ModuleInfo(key: "layers") var layers: [TappedLayerBlock]

    init(switchLinear: SwitchLinear) {
        self._layers.wrappedValue = [TappedLayerBlock(gateProj: switchLinear)]
        super.init()
    }
}

private final class TappedLayerBlock: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: SwitchLinear

    init(gateProj: SwitchLinear) {
        self._gateProj.wrappedValue = gateProj
        super.init()
    }
}

@Suite("Resident expert routing tap follow-ups: byte-capped buffer, decode-only capture, dynamic weights, and compose wiring (#905)", .serialized)
struct ResidentExpertRoutingFollowUpTests {
    @Test("ResidentExpertRoutingStore caps pending arrays by byte budget and auto-drains before exceeding the cap")
    func byteCappedPendingQueueAutoDrains() {
        let store = ResidentExpertRoutingStore(expertCountsByLayer: [0: 8], maxPendingBytes: 16)
        let fourBytes = MLXArray([Int32(1)])
        let twelveBytes = MLXArray([Int32(2), 3, 4])

        store.record(layer: 0, indices: fourBytes)
        #expect(store.pendingCount == 1 && store.pendingBytes == 4)

        store.record(layer: 0, indices: twelveBytes)
        #expect(store.pendingCount == 0 && store.pendingBytes == 0)

        store.record(layer: 0, indices: MLXArray([Int32(5), 6]))
        #expect(store.pendingCount == 1 && store.pendingBytes == 8)

        store.record(layer: 0, indices: twelveBytes)
        #expect(store.pendingCount == 1 && store.pendingBytes == 12)

        let snap = store.snapshot()
        #expect(store.pendingCount == 0 && store.pendingBytes == 0)
        #expect(snap.layers.first?.loadBalance?.totalDispatches == 9)
    }

    @Test("TappedSwitchLinear skips multi-token prefill recording, records single-token decode, and reflects live model.update weights")
    func prefillSkipAndDynamicWeightUpdateParity() throws {
        let dense = SwitchLinear(inputDims: 4, outputDims: 3, numExperts: 4, bias: true)
        let w1 = MLXArray.ones([4, 3, 4], dtype: .float32)
        let b1 = MLXArray.zeros([4, 3], dtype: .float32)
        dense.update(parameters: ModuleParameters.unflattened([("weight", w1), ("bias", b1)]))
        let host = TappedHostModel(switchLinear: dense)
        ResidentExpertRoutingTap.installIfNeeded(in: host)

        let tapped = try #require(host.layers.first?.gateProj as? TappedSwitchLinear)
        let store = try #require(ResidentExpertRoutingTap.store(in: host))

        let prefillX = MLXArray.ones([1, 4, 1, 4], dtype: .float32)
        let prefillIdx = MLXArray([Int32(0), 1, 2, 3]).reshaped(1, 4, 1)
        _ = tapped(prefillX, prefillIdx)
        #expect(store.pendingCount == 0)
        #expect((store.snapshot().layers.first?.loadBalance?.totalDispatches ?? 0) == 0)

        let decodeX = MLXArray([Float(1), 2, 3, 4]).reshaped(1, 1, 1, 4)
        let decodeIdx = MLXArray([Int32(2)]).reshaped(1, 1, 1)
        let before = tapped(decodeX, decodeIdx)
        eval(before)
        #expect(MLX.abs(before - MLXArray(Float(10))).max().item(Float.self) < 1e-5)

        let w2 = MLXArray.ones([4, 3, 4], dtype: .float32) * Float(3)
        let b2 = MLXArray.ones([4, 3], dtype: .float32) * Float(5)
        try host.update(
            parameters: ModuleParameters.unflattened([
                ("layers.0.gate_proj.weight", w2),
                ("layers.0.gate_proj.bias", b2),
            ]),
            verify: [.noUnusedKeys]
        )
        let after = tapped(decodeX, decodeIdx)
        eval(after)
        #expect(MLX.abs(after - MLXArray(Float(35))).max().item(Float.self) < 1e-5)
        #expect(store.snapshot().layers.first?.loadBalance?.totalDispatches == 2)
    }

    @Test("Quantized TappedSwitchLinear reflects live quantized weight and scale updates after model.update")
    func quantizedTappedSwitchLinearUpdatesDynamically() throws {
        let raw = SwitchLinear(inputDims: 64, outputDims: 64, numExperts: 4, bias: false)
        let w1 = withRandomState(MLXRandom.RandomState(seed: 9051)) {
            MLXRandom.normal([4, 64, 64], scale: 0.2).asType(.bfloat16)
        }
        raw.update(parameters: ModuleParameters.unflattened([("weight", w1)]))
        let q1 = QuantizedSwitchLinear(raw, groupSize: 64, bits: 4, mode: .affine)
        let host = TappedHostModel(switchLinear: q1)
        ResidentExpertRoutingTap.installIfNeeded(in: host)
        let tapped = try #require(host.layers.first?.gateProj as? TappedQuantizedSwitchLinear)

        let x = withRandomState(MLXRandom.RandomState(seed: 9052)) {
            MLXRandom.normal([1, 1, 1, 64], scale: 0.5).asType(.bfloat16)
        }
        let idx = MLXArray([Int32(1)]).reshaped(1, 1, 1)
        let y1 = tapped(x, idx).asType(.float32)
        let ref1 = q1(x, idx).asType(.float32)
        eval(y1, ref1)
        #expect(MLX.abs(y1 - ref1).max().item(Float.self) < 1e-4)

        let raw2 = SwitchLinear(inputDims: 64, outputDims: 64, numExperts: 4, bias: false)
        let w2 = withRandomState(MLXRandom.RandomState(seed: 9053)) {
            MLXRandom.normal([4, 64, 64], scale: 0.2).asType(.bfloat16)
        }
        raw2.update(parameters: ModuleParameters.unflattened([("weight", w2)]))
        let q2 = QuantizedSwitchLinear(raw2, groupSize: 64, bits: 4, mode: .affine)
        let q2Params = Dictionary(q2.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        try host.update(
            parameters: ModuleParameters.unflattened([
                ("layers.0.gate_proj.weight", try #require(q2Params["weight"])),
                ("layers.0.gate_proj.scales", try #require(q2Params["scales"])),
                ("layers.0.gate_proj.biases", try #require(q2Params["biases"])),
            ]),
            verify: [.noUnusedKeys]
        )
        let y2 = tapped(x, idx).asType(.float32)
        let ref2 = q2(x, idx).asType(.float32)
        eval(y2, ref2)
        #expect(MLX.abs(y2 - ref2).max().item(Float.self) < 1e-4)
        #expect(MLX.abs(y2 - y1).max().item(Float.self) > 1e-3)
    }

    @Test("Compose experimental.expert_routing_telemetry and ServeConfigFile serve.expert_routing_telemetry wire --expert-routing-telemetry")
    func composeAndServeConfigWiring() throws {
        let yaml = """
        version: 2
        name: routing-telemetry
        models:
          main:
            source: mlx-community/Qwen3-30B-A3B-4bit
        pipeline:
          answer: main
        experimental:
          expert_routing_telemetry: true
        """
        let spec = try ComposeFile.parse(yaml, file: "basalt.yaml")
        #expect(spec.experimental.expertRoutingTelemetry)
        #expect(spec.optionArguments.contains("--expert-routing-telemetry"))

        var off = spec
        off.experimental.expertRoutingTelemetry = false
        #expect(spec.experimentalRestartReason(to: off)?.contains("expert_routing_telemetry") == true)

        let serveYAML = """
        version: 1
        defaults:
          serve:
            expert_routing_telemetry: true
        """
        let tokens = try ServeConfigFile.tokens(yaml: serveYAML, file: "basalt.yaml", cli: [])
        #expect(tokens.contains("--expert-routing-telemetry"))
    }
}
