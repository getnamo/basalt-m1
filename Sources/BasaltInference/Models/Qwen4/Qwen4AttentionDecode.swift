import Foundation
import MLX
import MLXNN

enum Qwen4AttentionDecode {
    static let enabled = ProcessInfo.processInfo.environment["BASALT_QWEN4_ATTENTION"] == "1"

    static func prepare(_ q: MLXArray, _ k: MLXArray, _ index: MLXArray, parameters: [MLXArray]) -> [MLXArray] {
        normalize([q, k, index] + parameters, template: [("T", q.dtype)],
                  grid: (32, 22, 1), threadGroup: (32, 2, 1),
                  outputShapes: [[1, 16, 1, 256], [1, 2, 1, 256], [1, 1, 4, 128], [1, 1, 4096]],
                  outputDTypes: Array(repeating: q.dtype, count: 4))
    }

    private static let normalize = MLXFast.metalKernel(
        name: "qwen4_attention_norm_rope",
        inputNames: ["q", "k", "index", "qw", "kw", "iw", "cs", "sn"],
        outputNames: ["queries", "keys", "lookup", "gate"],
        source: """
            uint lane = thread_index_in_simdgroup;
            uint h = thread_position_in_grid.y;
            uint d = h < 18 ? 256 : 128;
            uint row = h < 16 ? h : h < 18 ? h - 16 : h - 18;
            auto x = h < 16 ? q + row * 512 : h < 18 ? k + row * 256 : index + row * 128;
            auto w = h < 16 ? qw : h < 18 ? kw : iw;
            auto out = (h < 16 ? queries : h < 18 ? keys : lookup) + row * d;
            float ss = 0;
            for (uint i = lane; i < d; i += 32) {
                float v = float(x[i]);
                ss = fma(v, v, ss);
                if (h < 16) gate[row * 256 + i] = x[256 + i];
            }
            float inv = rsqrt(simd_sum(ss) / float(d) + 1e-6f);
            T a = T(float(x[lane]) * inv * (1.0f + float(w[lane])));
            T b = T(float(x[lane+32]) * inv * (1.0f + float(w[lane+32])));
            out[lane] = T(float(T(a * cs[lane])) + float(T(-b * sn[lane])));
            out[lane+32] = T(float(T(b * cs[lane+32])) + float(T(a * sn[lane+32])));
            for (uint i = lane + 64; i < d; i += 32) {
                out[i] = T(float(x[i]) * inv * (1.0f + float(w[i])));
            }
            """)
}

extension Qwen4AttentionDecode {
    static let project: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile { a in
        let q = Qwen4Dispatch.Projection(a, at: 6)(a[0])
        let k = Qwen4Dispatch.Projection(a, at: 10)(a[0])
        let v = Qwen4Dispatch.Projection(a, at: 14)(a[0])
        let index = Qwen4Dispatch.Projection(a, at: 18)(a[0])
        let heads = prepare(q, k, index, parameters: Array(a[1 ... 5]))
        return heads + [v.reshaped(1, 2, 1, 256), index[.ellipsis, 512...]]
    }
}

extension Qwen4Attention {
    private var supportsDecodeHeads: Bool {
        func compatible(_ norm: Qwen4RMSNorm, width: Int) -> Bool {
            norm.eps == 1e-6 && norm.groupSize == nil && norm.weight.dtype == .bfloat16 && norm.weight.shape == [width]
        }
        return numHeads == 16 && numKVHeads == 2 && headDim == 256 && indexer.nHeads == 4 &&
            indexer.kvHeads == 1 && indexer.headDim == 128 && indexer.compressRatio == 4 &&
            compatible(qNorm, width: 256) && compatible(kNorm, width: 256) && compatible(indexer.qLayerNorm, width: 128)
    }

    func decodeAttention(_ x: MLXArray, cos: MLXArray, sin: MLXArray, cache: Qwen4QSACache) -> MLXArray? {
        guard !training, !indexer.training, x.shape == [1, 1, 2048], x.dtype == .bfloat16,
              cos.shape == [1, 1, 64], sin.shape == cos.shape, cos.dtype == x.dtype, sin.dtype == x.dtype,
              Device.defaultDevice() == .gpu, supportsDecodeHeads,
              let q = (qProj as? MACaQQuantizedLinear)?.affineDecodeWeights(width: 2048, rows: 8192),
              let k = (kProj as? MACaQQuantizedLinear)?.affineDecodeWeights(width: 2048, rows: 512),
              let v = (vProj as? MACaQQuantizedLinear)?.affineDecodeWeights(width: 2048, rows: 512),
              let i = (indexer.indexQKProj as? MACaQQuantizedLinear)?.affineDecodeWeights(width: 2048, rows: 640)
        else { return nil }
        let fixed = [x, qNorm.weight, kNorm.weight, indexer.qLayerNorm.weight, cos, sin]
        let p = Qwen4AttentionDecode.project(fixed + q + k + v + i)
        cache.prepareStepCheckpoints(tokenCount: 1, pastOffset: cache.offset)
        let (keys, values) = cache.update(keys: p[1], values: p[4])
        let mask = indexer.decodeMask(queries: p[2], keys: p[5], cos: cos, sin: sin, cache: cache)
        let attended = Qwen4SparseAttention.attend(p[0], keys: keys, values: values, mask: mask, storage: cache.attentionStorage)
        return oProj(attended.reshaped(1, 1, 4096) * sigmoid(p[3]))
    }
}
