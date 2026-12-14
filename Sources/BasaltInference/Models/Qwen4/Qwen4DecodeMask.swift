import Foundation
import MLX

enum Qwen4DecodeMask {
    static let enabled = ProcessInfo.processInfo.environment["BASALT_QWEN4_DECODE_MASK"] == "1"

    static func mask(scores: MLXArray, length: Int) -> MLXArray {
        let sorted = argSort(-scores, axis: -1)
        return expand(
            [sorted, MLXArray(Int32(length))], grid: (256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[1, 1, 1, length]], outputDTypes: [.bool])[0]
    }

    private static let expand = MLXFast.metalKernel(
        name: "qwen4_decode_group_mask",
        inputNames: ["order", "length"],
        outputNames: ["mask"],
        source: """
            uint t = thread_position_in_grid.x;
            uint n = uint(length);
            threadgroup uchar chosen[4096];
            for (uint i = t; i < n / 4; i += 256) chosen[i] = 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            chosen[order[t]] = 1;
            chosen[order[t + 256]] = 1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = t; i < n; i += 256) mask[i] = (i >= (n & ~3u)) || chosen[i / 4] != 0;
            """)
}
