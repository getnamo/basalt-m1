@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXNN
import Testing

@Suite("Qwen4 Metal decode parity", .serialized)
struct Qwen4DecodeMetalTests {
    private func random(_ shape: [Int], _ seed: UInt64, scale: Float = 1) -> MLXArray {
        MLXRandom.normal(shape, scale: scale, key: MLXRandom.key(seed)).asType(.bfloat16)
    }

    private func checkBits(_ actual: MLXArray, _ expected: MLXArray) throws {
        try #require(actual.shape == expected.shape)
        try #require(actual.dtype == .bfloat16)
        try #require(expected.dtype == .bfloat16)
        let errors = actual.view(dtype: .uint16) .!= expected.view(dtype: .uint16)
        #expect(errors.asType(.int32).sum().item(Int.self) == 0)
    }

    @Test("Original IDs select scales even for repeated experts and noncontiguous input", arguments: [512, 2048])
    func expertRotation(width: Int) throws {
        let ids = MLXArray([UInt32(255), 17, 64, 2, 13, 17, 224, 0]).reshaped(1, 1, 8)
        let pre = random([256, width], 983)
        for rows in [1, 8] {
            let x = random([width, rows], 1501).T.reshaped(1, 1, rows, 1, width)
            let stock = MACaQFusedKernels.switchBlockHadamard(x, indices: ids, preScale: pre, blockSize: 64, numExperts: 256)
            let actual = try #require(Qwen4DecodeMetal.rotate(x, ids: ids, pre: pre))
            try checkBits(actual, stock)
            #expect(Qwen4DecodeMetal.rotate(x, ids: ids.asType(.int64), pre: pre) == nil)
            #expect(Qwen4DecodeMetal.rotate(x, ids: ids, pre: pre[0]) == nil)
        }
    }

    private func linear(_ width: Int, _ rows: Int, seed: UInt64) -> MACaQQuantizedLinear {
        let raw = random([rows, width], seed, scale: 0.02)
        let (w, s, b) = MLX.quantized(raw, groupSize: 64, bits: 4, mode: .affine)
        let spec = MACaQLayerSpec(bits: 4, groupSize: 64, mode: .affine, hadamardBlock: 64)
        return MACaQQuantizedLinear(
            packed: MACaQPackedWeights(weight: w, scales: s, biases: b),
            bias: nil, preScale: random([width], seed + 1), spec: spec, activationMode: .fp16)
    }

    private func projection(_ layer: MACaQQuantizedLinear, _ x: MLXArray) -> MLXArray {
        let rotated = MACaQFusedKernels.blockHadamard(x, scaleVector: layer.preScale, blockSize: 64)
        return quantizedMM(rotated, layer.weight, scales: layer.scales, biases: layer.biases,
                           transpose: true, groupSize: 64, bits: 4, mode: .affine)
    }

    @Test("The mixer uses fresh layer parameters and preserves both outputs bit for bit")
    func mixer() throws {
        let data = TinyModel.Family.qwen4MoeConfig
            .replacingOccurrences(of: "\"hidden_size\": 64", with: "\"hidden_size\": 2048")
            .replacingOccurrences(of: "\"hc_lowrank\": 64", with: "\"hc_lowrank\": 256")
        let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: Data(data.utf8))
        for seed: UInt64 in [27, 83] {
            let layer = Qwen4GatedResidual(config.base)
            let down = linear(8192, 256, seed: seed)
            let up = linear(256, 8192, seed: seed + 2)
            let inject = Linear(weight: random([4, 8192], seed + 4, scale: 0.01))
            let children: [(String, Module)] = [
                ("input_mix_weight_down", down), ("input_mix_weight_up", up), ("block_inject_weight", inject),
            ]
            layer.update(modules: ModuleChildren.unflattened(children))
            layer.update(parameters: ModuleParameters.unflattened([("hc_norm.weight", random([8192], seed + 5))]))
            layer.train(false)
            for scale: Float in [0, 0.0001, 1, 100] {
                let x = random([1, 1, 8192], seed + 6, scale: scale)
                let n = layer.hcNorm(x)
                let d = projection(down, n)
                let v = try #require(Qwen4FusedOps.siluScaleGPU(d, scale: 0.25))
                let u = projection(up, v)
                let mixed = try #require(Qwen4FusedOps.hcMixReduceGPU(upRaw: u, normed: n, hcCount: 4, hiddenSize: 2048))
                let weights = try #require(Qwen4FusedOps.scaledTwoSigmoidGPU(inject(n), scale: 0.25))
                let result = try #require(layer.decodeMix(x))
                try checkBits(result.mixed, mixed)
                try checkBits(try #require(result.injectionWeights), weights)
            }
            #expect(layer.decodeMix(random([1, 2, 8192], seed)) == nil)
            layer.train(true)
            #expect(layer.decodeMix(random([1, 1, 8192], seed)) == nil)
        }
    }

    @Test("Unmatched Qwen4 shapes keep the existing path")
    func fallback() throws {
        let model = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        model.train(false)
        let layer = model.model.layers[0].attnHyperConnection
        let x = random([1, 1, layer.hcCount * layer.hiddenSize], 103)
        #expect(layer.decodeMix(x) == nil)
        #expect(Qwen4DecodeMetal.rotate(x, ids: MLXArray.zeros([1, 1, 2], dtype: .uint32), pre: x) == nil)
    }
}

extension Qwen4DecodeMetalTests {
    @Test("Fused convolution and gated rotation preserve the original BF16 rounding points")
    func deltaIntermediates() throws {
        for scale: Float in [0, 1e-5, 1e-3, 1, 10, 500] {
            let x = random([1, 1, 8192], 30, scale: scale)
            let prior = random([1, 3, 8192], 31, scale: scale)
            let weight = random([8192, 4, 1], 32)
            let step = try #require(Qwen4FusedOps.depthwiseConv1dStepGPU(
                prior: prior, stepInput: x, weight: weight, kernelSize: 4, dilation: 1, applySilu: true))
            let parts = MLX.split(step.out, indices: [2048, 4096], axis: -1)
            let fused = Qwen4DeltaFusion.prepare(x, prior, weight)
            for i in 0 ..< 2 {
                let expected = try #require(Qwen4FusedOps.l2NormScaledGPU(
                    parts[i].reshaped(1, 1, 16, 128), scale: i == 0 ? pow(Float(128), -0.5) : 1, outDType: .bfloat16))
                try checkBits(fused[i], expected)
            }
            try checkBits(fused[2], parts[2].reshaped(1, 1, 32, 128))
            try checkBits(fused[3], step.nextState)
            let y = random([1, 1, 32, 128], 33, scale: scale)
            let z = random(y.shape, 34, scale: scale)
            let norm = random([128], 35)
            let pre = random([4096], 36)
            let gated = try #require(Qwen4FusedOps.rmsNormGatedGPU(y, gate: z, weight: norm, eps: 1e-6, useSigmoid: true))
            let rotated = MACaQFusedKernels.blockHadamard(gated.reshaped(1, 1, 4096), scaleVector: pre, blockSize: 64)
            try checkBits(Qwen4DeltaFusion.rotate(y, z, norm, pre), rotated)
        }
    }

    @Test("The shared expert graph uses the current projection tensors")
    func sharedExpert() throws {
        for seed: UInt64 in [202, 901] {
            let layer = Qwen4MLP(hiddenSize: 2048, intermediateSize: 512)
            let children: [(String, Module)] = [
                ("gate_proj", linear(2048, 512, seed: seed)), ("up_proj", linear(2048, 512, seed: seed + 2)),
                ("down_proj", linear(512, 2048, seed: seed + 4)),
            ]
            layer.update(modules: ModuleChildren.unflattened(children))
            layer.train(false)
            let x = random([1, 1, 2048], 401)
            try checkBits(try #require(layer.decodeShared(x)), layer(x))
            #expect(layer.decodeShared(x.asType(.float32)) == nil)
            layer.train(true)
            #expect(layer.decodeShared(x) == nil)
        }
    }

    private func deltaLayer() throws -> Qwen4GatedDeltaNet {
        var data = try #require(try JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen4MoeConfig.utf8)) as? [String: Any])
        data["hidden_size"] = 2048
        data["linear_num_key_heads"] = 16
        data["linear_num_value_heads"] = 32
        data["linear_key_head_dim"] = 128
        data["linear_value_head_dim"] = 128
        let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: JSONSerialization.data(withJSONObject: data))
        let layer = Qwen4GatedDeltaNet(config.base)
        let children: [(String, Module)] = [
            ("in_proj_qkv", linear(2048, 8192, seed: 60)), ("in_proj_z", linear(2048, 4096, seed: 62)),
            ("out_proj", linear(4096, 2048, seed: 64)),
        ]
        layer.update(modules: ModuleChildren.unflattened(children))
        let parameters: [(String, MLXArray)] = [
            ("conv1d.weight", random([8192, 4, 1], 66)), ("norm.weight", random([128], 67)),
            ("in_proj_a.weight", random([32, 2048], 68, scale: 0.02)), ("in_proj_b.weight", random([32, 2048], 69, scale: 0.02)),
            ("dt_bias", random([32], 70)), ("A_log", random([32], 71)),
        ]
        layer.update(parameters: ModuleParameters.unflattened(parameters))
        layer.train(false)
        return layer
    }

    @Test("Replaying the compiled graph preserves decode outputs and FP32 recurrent state across rewind")
    func deltaState() throws {
        let layer = try deltaLayer()
        let reference = Qwen4GDNCache()
        let candidate = Qwen4GDNCache()
        let x = random([1, 1, 2048], 104)
        #expect(layer.decodeDelta(x, cache: candidate) == nil)
        reference.state = [random([1, 3, 8192], 105), MLXArray.zeros([1, 32, 128, 128], dtype: .float32)]
        candidate.state = reference.state
        #expect(layer.decodeDelta(random([1, 2, 2048], 106), cache: candidate) == nil)
        for seed: UInt64 in [107, 108] {
            let input = random(x.shape, seed)
            let expected = layer.forwardStep(input, cache: reference, mask: nil, useKernel: true)
            let output = try #require(layer.decodeDelta(input, cache: candidate))
            try checkBits(output, expected)
            try checkBits(try #require(candidate[0]), try #require(reference[0]))
            let state = try #require(candidate[1])
            let stock = try #require(reference[1])
            try #require(state.dtype == .float32 && state.shape == stock.shape)
            #expect((state.view(dtype: .uint32) .!= stock.view(dtype: .uint32)).asType(.int32).sum().item(Int.self) == 0)
            #expect(candidate.offset == reference.offset)
        }
        let offset = candidate.offset
        let first = layer(x, cache: candidate)
        eval(first)
        try #require(candidate.trim(1) == 1)
        #expect(candidate.offset == offset)
        try checkBits(layer(x, cache: candidate), first)
        layer.train(true)
        #expect(layer.decodeDelta(x, cache: candidate) == nil)
    }
}

extension Qwen4DecodeMetalTests {
    private func attentionFixture() throws -> Qwen4Attention {
        let data = TinyModel.Family.qwen4MoeConfig
        var config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: Data(data.utf8)).base
        config.hiddenSize = 2048
        config.numAttentionHeads = 16
        config.headDim = 256
        config.indexerNHeads = 4
        config.indexerHeadDim = 128
        config.indexerCompressRatio = 4
        config.indexerBudget = 2048
        let layer = Qwen4Attention(config)
        let children: [(String, Module)] = [
            ("q_proj", linear(2048, 8192, seed: 1)), ("k_proj", linear(2048, 512, seed: 3)),
            ("v_proj", linear(2048, 512, seed: 5)), ("o_proj", linear(4096, 2048, seed: 7)),
            ("indexer.index_qk_proj", linear(2048, 640, seed: 9)),
        ]
        layer.update(modules: ModuleChildren.unflattened(children))
        layer.update(parameters: ModuleParameters.unflattened([
            ("q_norm.weight", random([256], 11)), ("k_norm.weight", random([256], 12)),
            ("indexer.q_layernorm.weight", random([128], 13)), ("indexer.k_layernorm.weight", random([128], 14)),
        ]))
        layer.train(false)
        return layer
    }

    private func referenceAttention(
        _ layer: Qwen4Attention, _ x: MLXArray, _ cos: MLXArray, _ sin: MLXArray, _ cache: Qwen4QSACache
    ) -> MLXArray {
        let qg = layer.qProj(x).reshaped(1, 1, 16, 512)
        let gate = qg[.ellipsis, 256...].reshaped(1, 1, 4096)
        let q = layer.qNorm(qg[.ellipsis, ..<256]).transposed(0, 2, 1, 3)
        let k = layer.kNorm(layer.kProj(x).reshaped(1, 1, 2, 256)).transposed(0, 2, 1, 3)
        let qr = Qwen4RotaryEmbedding.apply(to: q, cos: cos, sin: sin, unsqueezeAxis: 1)
        let kr = Qwen4RotaryEmbedding.apply(to: k, cos: cos, sin: sin, unsqueezeAxis: 1)
        let past = cache.offset
        cache.prepareStepCheckpoints(tokenCount: 1, pastOffset: past)
        let (keys, values) = cache.update(keys: kr, values: layer.vProj(x).reshaped(1, 2, 1, 256))
        let mask = layer.indexer.selectMask(
            hiddenStates: x, cos: cos, sin: sin, pastOffset: past, kvLength: past + 1, cache: cache)
        let out = MLXFast.scaledDotProductAttention(
            queries: qr, keys: keys, values: values, scale: layer.scale, mask: mask)
        return layer.oProj(out.reshaped(1, 1, 4096) * sigmoid(gate))
    }

    @Test("Cached 4-bit attention matches MLX across the 8K boundary and after rewind")
    func attentionDecode() throws {
        let layer = try attentionFixture()
        let a = Qwen4QSACache(compressRatio: 4)
        let b = Qwen4QSACache(compressRatio: 4)
        a.state = [random([1, 2, 8188, 256], 100), random([1, 2, 8188, 256], 101), random([1, 2047, 128], 102)]
        b.state = a.state.map { $0[.ellipsis] }
        for step: UInt64 in 0 ..< 11 {
            if step == 8 {
                try #require(a.trim(5) == 5)
                try #require(b.trim(5) == 5)
            }
            let x = random([1, 1, 2048], 200 + step)
            let cos = random([1, 1, 64], 300 + step)
            let sin = random([1, 1, 64], 400 + step)
            let expected = referenceAttention(layer, x, cos, sin, a)
            let actual = try #require(layer.decodeAttention(x, cos: cos, sin: sin, cache: b))
            try checkBits(actual, expected)
            try #require(a.offset == b.offset && a.state.count == b.state.count)
            for (left, right) in zip(a.state, b.state) { try checkBits(left, right) }
        }
        let x = random([1, 1, 2048], 17)
        let invalid = random([1, 1, 32], 18)
        #expect(layer.decodeAttention(x, cos: invalid, sin: invalid, cache: b) == nil)
    }
}

extension Qwen4DecodeMetalTests {
    @Test("M1 sparse attention preserves MLX's two-pass BF16 result for strided caches and partial tails")
    func sparseVector() throws {
        guard Qwen4SparseAttention.enabled else { return }
        for n in [2052, 2055, 3000, 4095, 4096, 4353, 6115, 8189, 8190, 8191, 8192, 8193, 8286, 16384] {
            let seed = UInt64(n)
            let keys = random([1, 2, n + 17, 256], seed)[.ellipsis, ..<n, 0...]
            let values = random([1, 2, n + 6, 256], seed + 1)[.ellipsis, ..<n, 0...]
            let q = random([1, 16, 1, 256], seed + 2)
            let scores = random([1, 1, n / 4], seed + 3).asType(.float32)
            let mask = Qwen4DecodeMask.mask(scores: scores, length: n)
            let expected = MLXFast.scaledDotProductAttention(
                queries: q, keys: keys, values: values, scale: 0.0625, mask: .array(mask))
            let actual = Qwen4SparseAttention.run(q, keys: keys, values: values, selected: mask)
            try checkBits(actual, expected)
        }
    }
}

extension Qwen4DecodeMetalTests {
    @Test("M1 indexer dot products, tied ranks and incomplete groups match the MLX sort exactly")
    func indexSelection() throws {
        guard Qwen4SparseAttention.enabled else { return }
        for length in [2052, 2053, 4095, 4096, 4099, 4100, 8189, 8192, 8195, 8196, 8286, 16384] {
            let groups = length / 4
            let q = random([1, 1, 4, 128], UInt64(length))
            let k = random([1, groups, 130], UInt64(length + 1))[.ellipsis, ..<128]
            let raw = matmul(q.asType(.float32), k.asType(.float32).swappedAxes(-1, -2).expandedDimensions(axis: 1))
            let scores = maximum(raw, 0).sum(axis: -2) * (1 / Float(128).squareRoot())
            let actual = Qwen4IndexSelection.scores(q, keys: k)
            try #require(actual.shape == scores.shape)
            #expect((actual.view(dtype: .uint32) .!= scores.view(dtype: .uint32)).sum().item(Int.self) == 0)
            for input in [scores, scores.asType(.bfloat16).asType(.float32), MLXArray.zeros(scores.shape)] {
                let reference = Qwen4DecodeMask.mask(scores: input, length: length)
                let selected = Qwen4IndexSelection.mask(input, length: length)
                #expect((reference .!= selected).sum().item(Int.self) == 0)
                #expect(selected.sum().item(Int.self) == 2048 + length % 4)
            }
            #expect(Qwen4IndexSelection.select(q.asType(.float32), keys: k, length: length) == nil)
            #expect(Qwen4IndexSelection.select(q, keys: k, length: length + 4) == nil)
        }
    }
}

extension Qwen4DecodeMetalTests {
    @Test("Final index group uses the first angle and preserves signed zeros")
    func indexPool() throws {
        guard Qwen4SparseAttention.enabled else { return }
        let norm = Qwen4RMSNorm(dimensions: 128)
        norm.update(parameters: ModuleParameters.unflattened([("weight", random([128], 3))]))
        let cos = random([1, 3, 64], 4)
        let sin = random([1, 3, 64], 5)
        for scale: Float in [0, 0.00001, 1, 50] {
            let prior = random([1, 3, 128], 1, scale: scale)
            let key = random([1, 1, 128], 2, scale: scale)
            let full = concatenated([prior, key], axis: 1)
            let mean = full.asType(.float32).mean(axis: 1, keepDims: true).asType(.bfloat16)
            let expected = Qwen4RotaryEmbedding.apply(
                to: norm(mean).expandedDimensions(axis: 2), cos: cos[0..., ..<1, 0...],
                sin: sin[0..., ..<1, 0...], unsqueezeAxis: 2)
            let actual = Qwen4IndexSelection.compress(prior, key, norm.weight, cos, sin)
            try checkBits(actual, expected.squeezed(axis: 2))
        }
    }
}
