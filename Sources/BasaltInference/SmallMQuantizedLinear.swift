import Foundation
import MLX
import MLXNN
import BasaltCore

enum SmallMQuantizedMatmul {
    static let environmentKey = "BASALT_SMALLM_KERNEL"
    static let rows = 5 ... 16
    static let groupSizes: Set<Int> = [32, 64, 128]
    static let chunk = 64
    static let splitK = 4
    static let tilesPerSimdgroup = 4
    static let dtypes: Set<DType> = [.bfloat16, .float16, .float32]

    static var enabled: Bool { ProcessInfo.processInfo.environment[environmentKey] == "1" }

    static func fits(_ layer: QuantizedLinear) -> Bool {
        if let mac = layer as? MACaQQuantizedLinear, mac.levels != nil || mac.codebook != nil { return false }
        let (outputs, inputs) = layer.shape
        guard outputs > 0, inputs > 0, layer.mode == .affine, layer.bits == 4,
              let biases = layer.biases, layer.globalScale == nil
        else { return false }
        return fitsGeometry(
            inputs: inputs, outputs: outputs, groupSize: layer.groupSize,
            weight: layer.weight, scales: layer.scales, biases: biases)
    }

    private static func fitsGeometry(
        inputs: Int, outputs: Int, groupSize: Int, weight: MLXArray, scales: MLXArray, biases: MLXArray
    ) -> Bool {
        guard outputs > 0, inputs > 0, groupSizes.contains(groupSize), weight.ndim == 2, weight.dtype == .uint32,
              inputs % chunk == 0, inputs % groupSize == 0, outputs % (8 * tilesPerSimdgroup) == 0,
              weight.dim(1) == inputs / 8
        else { return false }
        let expected = [outputs, inputs / groupSize]
        return scales.shape == expected && biases.shape == expected
    }

    static func handles(_ x: MLXArray, layer: QuantizedLinear) -> Bool {
        guard Device.defaultDevice() == .gpu, !layer.training, x.ndim >= 1, fits(layer) else { return false }
        let inputs = x.dim(-1)
        guard inputs == layer.shape.1, rows.contains(x.size / inputs) else { return false }
        return dtypes.contains(x.dtype) && layer.scales.dtype == x.dtype && layer.biases?.dtype == x.dtype
    }

    static func matmul(_ x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray, groupSize: Int) -> MLXArray {
        if Device.defaultDevice() == .gpu, [x, weight, scales, biases].contains(where: { $0.dtype == .float64 }) {
            return Device.withDefaultDevice(.cpu) {
                matmul(x, weight: weight, scales: scales, biases: biases, groupSize: groupSize)
            }
        }
        let inputs = x.ndim > 0 ? x.dim(-1) : 0
        let outputs = weight.ndim > 0 ? weight.dim(0) : 0
        let outShape = (x.ndim > 0 ? Array(x.shape.dropLast()) : []) + [outputs]
        guard inputs > 0, outputs > 0, x.size > 0 else {
            return MLXArray.zeros(outShape, dtype: x.dtype)
        }
        let rowCount = x.size / inputs
        guard Device.defaultDevice() == .gpu,
              rows.contains(rowCount),
              dtypes.contains(x.dtype),
              scales.dtype == x.dtype,
              biases.dtype == x.dtype,
              fitsGeometry(inputs: inputs, outputs: outputs, groupSize: groupSize, weight: weight, scales: scales, biases: biases)
        else {
            let hasF64 = x.dtype == .float64 || scales.dtype == .float64 || biases.dtype == .float64
            let raw = MLX.quantizedMM(
                dtypes.contains(x.dtype) ? x : x.asType(.float32), weight,
                scales: dtypes.contains(scales.dtype) ? scales : scales.asType(.float32),
                biases: dtypes.contains(biases.dtype) ? biases : biases.asType(.float32),
                transpose: true, groupSize: groupSize, bits: 4, mode: .affine)
            if hasF64 { return raw.asType(.float64) }
            return dtypes.contains(x.dtype) ? raw : raw.asType(x.dtype)
        }
        let mTiles = (rowCount + 7) / 8
        let result = kernel(
            [x.reshaped(rowCount, inputs), weight, scales, biases],
            template: [
                ("T", x.dtype), ("M", rowCount), ("MT", mTiles),
                ("G", groupSize), ("S", splitK), ("NT", tilesPerSimdgroup),
                ("HALF_MMA", x.dtype != .float32),
            ],
            grid: (32, splitK * outputs / (8 * tilesPerSimdgroup), 1),
            threadGroup: (32, splitK, 1),
            outputShapes: [[rowCount, outputs]],
            outputDTypes: [x.dtype])[0]
        return result.reshaped(outShape)
    }

    static let source = """
        constexpr int CH = 64;
        using MatEl = typename sm_if<HALF_MMA, half, float>::type;
        using MatTile = typename sm_if<HALF_MMA, simdgroup_half8x8, simdgroup_float8x8>::type;
        const int K = int(x_shape[1]);
        const int N = int(w_shape[0]);
        const int KW = K / 8;
        const int KG = K / G;
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int n0 = int(threadgroup_position_in_grid.y) * (8 * NT);
        const int qid = lane / 4;
        const int sm = (qid & 4) + (lane / 2) % 4;
        const int sn = (qid & 2) * 2 + (lane % 2) * 2;
        simdgroup_float8x8 acc[MT][NT];
        for (int mt = 0; mt < MT; mt++) {
            for (int j = 0; j < NT; j++) {
                acc[mt][j] = simdgroup_float8x8(0.0f);
            }
        }
        for (int c = sg * CH; c < K; c += S * CH) {
            const int kx = c + 16 * (sm / 2) + (sm % 2);
            const int kw = c + 16 * (sn / 2);
            MatEl xa[MT][8];
            MatEl xb[MT][8];
            for (int mt = 0; mt < MT; mt++) {
                const int r0 = mt * 8 + sn;
                const bool hasR0 = r0 < M;
                const bool hasR1 = (r0 + 1) < M;
                auto p0 = x + size_t(hasR0 ? r0 : 0) * size_t(K) + size_t(kx);
                auto p1 = x + size_t(hasR1 ? (r0 + 1) : 0) * size_t(K) + size_t(kx);
                for (int t = 0; t < 8; t++) {
                    xa[mt][t] = hasR0 ? MatEl(p0[2 * t]) : MatEl(0);
                    xb[mt][t] = hasR1 ? MatEl(p1[2 * t]) : MatEl(0);
                }
            }
            for (int j = 0; j < NT; j++) {
                const int n = n0 + 8 * j + sm;
                const size_t wBase = size_t(n) * size_t(KW) + size_t(c / 8) + size_t((qid & 2) * 2);
                const uint4 w4 = *(device const packed_uint4*)(w + wBase);
                const uint q0 = (lane & 1) ? w4.z : w4.x;
                const uint q1 = (lane & 1) ? w4.w : w4.y;
                const size_t gIdx = size_t(n) * size_t(KG) + size_t(kw / G);
                const float s = float(scales[gIdx]);
                const float b_eff = fma(-1024.0f, s, float(biases[gIdx]));
                for (int t = 0; t < 8; t++) {
                    const uint word = t < 4 ? q0 : q1;
                    const uint byteVal = (word >> (8u * uint(t & 3))) & 0xFFu;
                    const uint packedHalf2 = (byteVal & 0x0Fu) | ((byteVal & 0xF0u) << 12u) | 0x64006400u;
                    const float2 wf = float2(as_type<half2>(packedHalf2));
                    MatTile wt;
                    wt.thread_elements()[0] = MatEl(fma(s, wf.x, b_eff));
                    wt.thread_elements()[1] = MatEl(fma(s, wf.y, b_eff));
                    for (int mt = 0; mt < MT; mt++) {
                        MatTile xt;
                        xt.thread_elements()[0] = xa[mt][t];
                        xt.thread_elements()[1] = xb[mt][t];
                        simdgroup_multiply_accumulate(acc[mt][j], wt, xt, acc[mt][j]);
                    }
                }
            }
        }
        threadgroup float partial[S * MT * NT * 64];
        for (int mt = 0; mt < MT; mt++) {
            for (int j = 0; j < NT; j++) {
                const int base = ((sg * MT + mt) * NT + j) * 64 + sm * 8 + sn;
                partial[base] = acc[mt][j].thread_elements()[0];
                partial[base + 1] = acc[mt][j].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (int mt = 0; mt < MT; mt++) {
                for (int j = 0; j < NT; j++) {
                    for (int e = 0; e < 2; e++) {
                        float v = 0.0f;
                        for (int p = 0; p < S; p++) {
                            v += partial[((p * MT + mt) * NT + j) * 64 + sm * 8 + sn + e];
                        }
                        const int row = mt * 8 + sn + e;
                        if (row < M) {
                            out[size_t(row) * size_t(N) + size_t(n0 + 8 * j + sm)] = static_cast<T>(v);
                        }
                    }
                }
            }
        }
        """
}

private let kernel = MLXFast.metalKernel(
    name: "smallm_affine4_mma", inputNames: ["x", "w", "scales", "biases"], outputNames: ["out"],
    source: SmallMQuantizedMatmul.source,
    header: """
        #include <metal_simdgroup_matrix>
        template <bool B, typename T1, typename T2> struct sm_if { using type = T2; };
        template <typename T1, typename T2> struct sm_if<true, T1, T2> { using type = T1; };
        """)

final class SmallMQuantizedLinear: QuantizedLinear {
    private let cachedInputs: Int
    private let cachedFits: Bool
    private let cachedScaleDType: DType?
    private let hasStaticFloat64: Bool
    private let hasStaticNonStandardDType: Bool

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let xd = x.dtype
        if hasStaticFloat64 || xd == .float64 {
            return Device.defaultDevice() == .gpu ? Device.withDefaultDevice(.cpu) { float64Fallback(x) } : float64Fallback(x)
        }
        let ndim = x.ndim
        guard !training, ndim > 0, x.size > 0, let expectedScaleDType = cachedScaleDType,
              xd == expectedScaleDType else {
            if x.size == 0 {
                let outputs = weight.ndim > 0 ? weight.dim(0) : 0
                let outShape = (ndim > 0 ? Array(x.shape.dropLast()) : []) + [outputs]
                let zeros = MLXArray.zeros(outShape, dtype: xd)
                return bias.map { zeros + $0 } ?? zeros
            }
            if !SmallMQuantizedMatmul.dtypes.contains(xd) || hasStaticNonStandardDType {
                return float64Fallback(x)
            }
            return super.callAsFunction(x)
        }
        let inputs = x.dim(-1)
        let rowCount = inputs > 0 ? x.size / inputs : 0
        guard SmallMQuantizedMatmul.rows.contains(rowCount),
              inputs == cachedInputs, cachedFits,
              let biases, Device.defaultDevice() == .gpu else {
            return super.callAsFunction(x)
        }
        let result = SmallMQuantizedMatmul.matmul(x, weight: weight, scales: scales, biases: biases, groupSize: groupSize)
        return bias.map { result + $0 } ?? result
    }

    private static func safeFloatOperand(_ array: MLXArray) -> MLXArray {
        SmallMQuantizedMatmul.dtypes.contains(array.dtype) ? array : array.asType(.float32)
    }

    private func float64Fallback(_ x: MLXArray) -> MLXArray {
        let inputs = x.ndim > 0 ? x.dim(-1) : 0
        let outputs = weight.ndim > 0 ? weight.dim(0) : 0
        let outShape = (x.ndim > 0 ? Array(x.shape.dropLast()) : []) + [outputs]
        guard inputs > 0, outputs > 0, x.size > 0 else {
            let zeros = MLXArray.zeros(outShape, dtype: x.dtype)
            return bias.map { zeros + $0 } ?? zeros
        }
        let mmF64 = [x, scales, biases, globalScale].contains(where: { $0?.dtype == .float64 })
        let xIn = Self.safeFloatOperand(x)
        let sIn = mode == .affine ? Self.safeFloatOperand(scales) : scales
        let bIn = mode == .affine ? biases.map(Self.safeFloatOperand) : nil
        var raw = MLX.quantizedMM(xIn, weight, scales: sIn, biases: bIn, transpose: true, groupSize: groupSize, bits: bits, mode: mode)
        if let gs = globalScale {
            raw = (raw * (gs.asType(.float32) / Float(448 * 6))).asType(raw.dtype)
        }
        let out = mmF64 ? raw.asType(.float64) : (SmallMQuantizedMatmul.dtypes.contains(x.dtype) ? raw : raw.asType(x.dtype))
        return bias.map { out + $0 } ?? out
    }

    static let logger = BasaltLogger(module: "SmallMQuantizedLinear")

    static func installIfEnabled(in model: Module, enabled: Bool = false) {
        let diffusionAuto = model is any DiffusionLanguageModel
            && ProcessInfo.processInfo.environment["BASALT_DISABLE_SMALLM_KERNEL"] != "1"
        guard enabled || SmallMQuantizedMatmul.enabled || diffusionAuto else { return }
        logger.info("Experimental small-M kernel (#208): \(install(in: model)) 4-bit affine linear layers run 5-16 rows through it, the rest stay on stock quantizedMatmul")
    }

    @discardableResult
    static func install(in model: Module) -> Int {
        if let macaq = model as? MACaQQuantizedLinear, SmallMQuantizedMatmul.fits(macaq) {
            macaq.useSmallMKernel = true
            return 1
        }
        var macaqCount = 0
        let updates = model.leafModules().flattened().compactMap { path, module -> (String, Module)? in
            if let macaq = module as? MACaQQuantizedLinear, SmallMQuantizedMatmul.fits(macaq) {
                macaq.useSmallMKernel = true
                macaqCount += 1
                return nil
            }
            guard let layer = module as? QuantizedLinear, type(of: layer) == QuantizedLinear.self,
                  SmallMQuantizedMatmul.fits(layer) else { return nil }
            return (path, SmallMQuantizedLinear(replacing: layer))
        }
        if !updates.isEmpty {
            model.update(modules: ModuleChildren.unflattened(updates))
            model.invalidateCompiledTraces()
        }
        return updates.count + macaqCount
    }

    init(replacing layer: QuantizedLinear) {
        let dts = SmallMQuantizedMatmul.dtypes
        let sDType = layer.scales.dtype
        let bDType = layer.biases?.dtype
        self.cachedInputs = layer.shape.1
        self.cachedFits = SmallMQuantizedMatmul.fits(layer)
        self.cachedScaleDType = (dts.contains(sDType) && bDType == sDType) ? sDType : nil
        self.hasStaticFloat64 = [layer.weight, layer.scales, layer.biases, layer.bias, layer.globalScale]
            .contains { $0?.dtype == .float64 }
        self.hasStaticNonStandardDType = layer.mode == .affine
            && (!dts.contains(sDType) || bDType.map { !dts.contains($0) } == true)
        super.init(
            weight: layer.weight, bias: layer.bias, scales: layer.scales, biases: layer.biases,
            groupSize: layer.groupSize, bits: layer.bits, mode: layer.mode, globalScale: layer.globalScale)
        freeze()
        train(false)
    }
}
