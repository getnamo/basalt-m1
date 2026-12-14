import Foundation
import MLX

enum Qwen4ResidentMetal {
    static let wide = ProcessInfo.processInfo.environment["BASALT_QWEN4_WIDE"] == "1"

    static func project(_ input: MLXArray, weights: ArraySlice<MLXArray>, ids: MLXArray, slots: MLXArray, shift: Int, prior: MLXArray?) -> MLXArray {
        let width = input.dim(-1)
        let rows = weights[weights.startIndex].dim(1)
        let tile = wide && width == 512 && prior == nil ? 8 : 4
        return multiply(
            [input] + weights + [ids, slots, prior ?? input],
            template: [("K", width), ("N", rows), ("R", tile), ("SHIFT", shift), ("KEEP", prior != nil), ("T", input.dtype)],
            grid: (32, rows / tile, 8), threadGroup: (32, 2, 1),
            outputShapes: [[1, 1, 8, 1, rows]], outputDTypes: [input.dtype])[0]
    }

    private static let multiply = MLXFast.metalKernel(
        name: "qwen4_resident_qmv", inputNames: ["inp", "packed", "scale", "bias", "ids", "slots", "prior"],
        outputNames: ["out"], source: """
            uint lane = thread_index_in_simdgroup;
            uint task = thread_position_in_grid.z;
            uint first = thread_position_in_grid.y * R;
            uint expert = ids[task];
            uint entry = expert < 256 ? slots[expert] : 0;
            uint offsetOut = task * N + first;
            if (!(entry & 255) || !(entry & 65280) || !(entry & 16711680)) {
                if (lane < R) out[offsetOut + lane] = KEEP ? prior[offsetOut + lane] : T(0);
                return;
            }
            uint base = (((entry >> SHIFT) & 255u) - 1) * N + first;
            float y[R] = {};
            for (int start = 0; start < K; start += 512) {
                uint col = start + lane * 16;
                float x[16];
                float total = 0;
                for (int i = 0; i < 16; ++i) x[i] = float(inp[task * K + col + i]);
                for (int i = 0; i < 16; i += 8) {
                    total += x[i]+x[i+1]+x[i+2]+x[i+3]+x[i+4]+x[i+5]+x[i+6]+x[i+7];
                    x[i+1]/=8.0f; x[i+2]/=64.0f; x[i+3]/=2.0f; x[i+4]/=16.0f;
                    x[i+5]/=128.0f; x[i+6]/=4.0f; x[i+7]/=32.0f;
                }
                for (int r = 0; r < R; ++r) {
                    uint offset = (base+r)*K + col;
                    auto p = reinterpret_cast<const device uchar*>(packed) + offset*3/8;
                    float dot = 0;
                    for (int j = 0; j < 2; ++j) {
                        uint a = p[3*j], b = p[3*j+1], c = p[3*j+2];
                        int i = j*8;
                        dot += (a&7)*x[i]; dot += (a&56)*x[i+1];
                        dot += (a&192)*x[i+2]; dot += (b&1)*(x[i+2]*256.0f);
                        dot += (b&14)*x[i+3]; dot += (b&112)*x[i+4];
                        dot += (b&128)*x[i+5]; dot += (c&3)*(x[i+5]*256.0f);
                        dot += (c&28)*x[i+6]; dot += (c&224)*x[i+7];
                    }
                    y[r] += float(scale[offset/64])*dot + total*float(bias[offset/64]);
                }
            }
            for (int r = 0; r < R; ++r) {
                float v = simd_sum(y[r]);
                if (lane == 0) out[offsetOut+r] = T(v);
            }
            """)
}
