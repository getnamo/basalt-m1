import Foundation
import MLX

package enum MACaQFlipKernel {
    static let threadgroupSize = 256

    package struct StepContext {
        package var hDiag: MLXArray
        package var hessian: MLXArray
        package var levelTable: MLXArray?
        package var maxLevel: Int32
        package var rtol: Float

        package init(
            hDiag: MLXArray,
            hessian: MLXArray,
            levelTable: MLXArray?,
            maxLevel: Int32,
            rtol: Float
        ) {
            self.hDiag = hDiag
            self.hessian = hessian
            self.levelTable = levelTable
            self.maxLevel = maxLevel
            self.rtol = rtol
        }
    }

    package static func supports(rows: Int, cols: Int) -> Bool {
        Device.defaultDevice() == .gpu && rows > 0 && cols > 0 && rows <= Int(Int32.max / 2)
    }

    package static func step(
        q: MLXArray,
        g: MLXArray,
        scaleElem: MLXArray,
        context: StepContext
    ) -> (q: MLXArray, g: MLXArray, improving: MLXArray) {
        let rows = q.dim(0)
        let cols = q.dim(1)
        let qInt = q.asType(.int32)
        let gF = g.asType(.float32)
        let seF = scaleElem.asType(.float32)
        let hdF = context.hDiag.reshaped(cols).asType(.float32)
        let hfF = context.hessian.asType(.float32)
        let hasTable = context.levelTable != nil
        let tableF = context.levelTable?.asType(.float32) ?? MLXArray([Float(0)])
        let params = MLXArray([Int32(cols), context.maxLevel])
        let rtolArr = MLXArray([context.rtol])
        let outputs = flipStepKernel(
            [qInt, gF, seF, hdF, hfF, tableF, params, rtolArr],
            template: [("HAS_TABLE", hasTable)],
            grid: (threadgroupSize, rows, 1),
            threadGroup: (threadgroupSize, 1, 1),
            outputShapes: [[rows, cols], [rows, cols], [rows]],
            outputDTypes: [.int32, .float32, .bool]
        )
        return (outputs[0], outputs[1], outputs[2])
    }
}

private enum MACaQFlipKernelMSL {
    static let header = "#include <metal_simdgroup>\n"

    static let source = """
        const int row = int(threadgroup_position_in_grid.y);
        const int tid = int(thread_position_in_threadgroup.x);
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int n = params[0];
        const int max_level = params[1];
        const float rtol = rtolp[0];
        const size_t row_off = size_t(row) * size_t(n);
        const device int* qr = q + row_off;
        const device float* gr = g + row_off;
        const device float* sr = se + row_off;

        float best = -INFINITY;
        int bj = 0x7fffffff;
        float bd = 0.0f;
        int bdir = 0;

        for (int c = tid; c < n; c += 256) {
            const int l = clamp(qr[c], 0, max_level);
            const float s = sr[c];
            const float gc = gr[c];
            const float h = hd[c];
            const bool up_ok = l < max_level;
            const bool dn_ok = l > 0;
            float up = 0.0f;
            float dn = 0.0f;
            if (HAS_TABLE) {
                const float cur = table[l];
                up = up_ok ? (table[min(l + 1, max_level)] - cur) * s : 0.0f;
                dn = dn_ok ? (table[max(l - 1, 0)] - cur) * s : 0.0f;
            } else {
                up = up_ok ? s : 0.0f;
                dn = dn_ok ? -s : 0.0f;
            }
            const float gu = up_ok ? (2.0f * up * gc - up * up * h) : -INFINITY;
            const float gd = dn_ok ? (2.0f * dn * gc - dn * dn * h) : -INFINITY;
            const bool use_up = gu >= gd;
            const float gain = use_up ? gu : gd;
            if (gain > best) {
                best = gain;
                bj = c;
                bd = use_up ? up : dn;
                bdir = use_up ? 1 : -1;
            }
        }

        for (ushort off = 16; off > 0; off >>= 1) {
            const float og = simd_shuffle_down(best, off);
            const int oj = simd_shuffle_down(bj, off);
            const float od = simd_shuffle_down(bd, off);
            const int odir = simd_shuffle_down(bdir, off);
            if (og > best || (og == best && oj < bj)) {
                best = og;
                bj = oj;
                bd = od;
                bdir = odir;
            }
        }

        threadgroup float sg_gain[8];
        threadgroup int sg_j[8];
        threadgroup float sg_d[8];
        threadgroup int sg_dir[8];
        if (lane == 0) {
            sg_gain[sg] = best;
            sg_j[sg] = bj;
            sg_d[sg] = bd;
            sg_dir[sg] = bdir;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            float g0 = (lane < 8) ? sg_gain[lane] : -INFINITY;
            int j0 = (lane < 8) ? sg_j[lane] : 0x7fffffff;
            float d0 = (lane < 8) ? sg_d[lane] : 0.0f;
            int dir0 = (lane < 8) ? sg_dir[lane] : 0;
            for (ushort off = 4; off > 0; off >>= 1) {
                const float og = simd_shuffle_down(g0, off);
                const int oj = simd_shuffle_down(j0, off);
                const float od = simd_shuffle_down(d0, off);
                const int odir = simd_shuffle_down(dir0, off);
                if (og > g0 || (og == g0 && oj < j0)) {
                    g0 = og;
                    j0 = oj;
                    d0 = od;
                    dir0 = odir;
                }
            }
            if (lane == 0) {
                sg_gain[0] = g0;
                sg_j[0] = j0;
                sg_d[0] = d0;
                sg_dir[0] = dir0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int j = sg_j[0];
        const float best_gain = sg_gain[0];
        float delta = sg_d[0];
        int dir = sg_dir[0];
        const bool valid_j = (j >= 0 && j < n);
        const float hjj = valid_j ? hd[j] : 0.0f;
        const bool accept = valid_j
            && isfinite(best_gain)
            && (best_gain > rtol * delta * delta * hjj)
            && (best_gain > 0.0f)
            && (delta != 0.0f);
        if (!accept) {
            delta = 0.0f;
            dir = 0;
        }
        device int* qo = q_out + row_off;
        device float* go = g_out + row_off;
        const device float* hj = valid_j ? (hf + size_t(j) * size_t(n)) : hf;
        for (int c = tid; c < n; c += 256) {
            go[c] = accept ? (gr[c] - delta * hj[c]) : gr[c];
            qo[c] = qr[c] + ((c == j) ? dir : 0);
        }
        if (tid == 0) {
            ok[row] = accept;
        }
        """
}

private let flipStepKernel = MLXFast.metalKernel(
    name: "macaq_flip_step",
    inputNames: ["q", "g", "se", "hd", "hf", "table", "params", "rtolp"],
    outputNames: ["q_out", "g_out", "ok"],
    source: MACaQFlipKernelMSL.source,
    header: MACaQFlipKernelMSL.header
)
