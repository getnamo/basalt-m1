import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("GSQ-RCO routed-expert Metal gather kernel and GSQRCOSwitchLinear #228 parity (#639)", .serialized)
struct GSQRCOExpertKernelTests {
    static func deterministicWeights(experts: Int, outputs: Int, inputs: Int, scale: Float = 0.18) -> MLXArray {
        let count = experts * outputs * inputs
        let values = (0 ..< count).map { idx -> Float in
            let a = Float((idx &* 17) &+ 3) * 0.013
            let b = Float((idx &* 7) &+ 1) * 0.019
            return Foundation.sin(a) * scale + Foundation.cos(b) * (scale * 0.3)
        }
        return MLXArray(values, [experts, outputs, inputs])
    }

    static func deterministicInput(shape: [Int], scale: Float = 0.18, seedOffset: Int = 5) -> MLXArray {
        let count = shape.reduce(1, *)
        let values = (0 ..< count).map { idx -> Float in
            let a = Float((idx &* 13) &+ seedOffset) * 0.017
            let b = Float((idx &* 11) &+ 2) * 0.023
            return Foundation.sin(a) * scale - Foundation.cos(b) * (scale * 0.25)
        }
        return MLXArray(values, shape)
    }

    static func maxAbsError(_ actual: MLXArray, _ reference: MLXArray) -> Float {
        abs(actual.asType(.float32) - reference.asType(.float32)).max().item(Float.self)
    }

    static func stockGatherMM(
        _ x: MLXArray,
        denseWeights: MLXArray,
        indices: MLXArray,
        computeDType: DType = .float32
    ) -> MLXArray {
        let leading = Array(x.shape.dropLast())
        let xExp = x.asType(computeDType).reshaped(leading + [1, 1, x.dim(-1)])
        let wT = denseWeights.asType(computeDType).swappedAxes(-1, -2)
        return MLX.gatherMM(xExp, wT, rhsIndices: indices.asType(.uint32), sortedIndices: false)
            .squeezed(axis: -2)
            .asType(x.dtype)
    }

    static func tolerance(for dtype: DType, inputDims: Int) -> Float {
        let scale = max(1.0, Float(inputDims / 256).squareRoot())
        switch dtype {
        case .float32: return 1e-3
        case .float16: return 2e-2 * scale
        case .bfloat16: return 1e-1 * scale
        default: return 1e-3
        }
    }

    @Test("GSQRCOSwitchSpec validates geometry and rejects unaligned dimensions, mismatched block sizes, and unsupported formats")
    func specValidation() throws {
        let valid = try GSQRCOSwitchSpec(numExperts: 8, outputDims: 64, inputDims: 512, type: .iq3S, blockSize: 256)
        #expect(valid.blockSize == 256)
        #expect(valid.blockBytes == 110)
        #expect(valid.packedRowBytes == 220)
        #expect(valid.packedShape == [8, 64, 220])

        let validNL = try GSQRCOSwitchSpec(numExperts: 4, outputDims: 32, inputDims: 64, type: .iq4NL)
        #expect(validNL.blockSize == 32 && validNL.packedRowBytes == 36)

        #expect(throws: BasaltError.self) {
            _ = try GSQRCOSwitchSpec(numExperts: 0, outputDims: 32, inputDims: 256, type: .iq3S)
        }
        #expect(throws: BasaltError.self) {
            _ = try GSQRCOSwitchSpec(numExperts: 4, outputDims: 0, inputDims: 256, type: .iq3S)
        }
        #expect(throws: BasaltError.self) {
            _ = try GSQRCOSwitchSpec(numExperts: 4, outputDims: 32, inputDims: 200, type: .iq3S)
        }
        #expect(throws: BasaltError.self) {
            _ = try GSQRCOSwitchSpec(numExperts: 4, outputDims: 32, inputDims: 256, type: .iq3S, blockSize: 128)
        }
        #expect(throws: BasaltError.self) {
            _ = try GSQRCOSwitchSpec(numExperts: 4, outputDims: 32, inputDims: 256, type: .f32)
        }
        #expect(throws: BasaltError.self) {
            _ = try GSQRCOSwitchSpec(numExperts: 4, outputDims: 32, inputDims: 256, type: .q6K)
        }
    }

    @Test("GSQRCOExpertEncoder and GSQRCOExpertMetal match stock MLX gatherMM across all 10 encodable GSQ-RCO formats",
          arguments: GSQRCOBlockEncoder.encodableTypes)
    func allEncodableFormatsParity(type: GGMLType) throws {
        let (experts, outputs, inputs) = (6, 29, 256)
        let source = Self.deterministicWeights(experts: experts, outputs: outputs, inputs: inputs)
        let (packed, spec) = try GSQRCOExpertEncoder.encodeExperts(source, type: type)
        #expect(packed.dtype == .uint8 && packed.shape == spec.packedShape)

        let dequant = try GSQRCOExpertEncoder.dequantizeExperts(packed, spec: spec, dtype: .float32)
        #expect(dequant.shape == [experts, outputs, inputs])
        let mse = mean(square(source - dequant)).item(Float.self)
        #expect(mse < 0.02, "\(type.name) mse=\(mse)")

        let indices = MLXArray([UInt32(4), 1, 5, 0, 2, 3], [2, 3])
        for dtype in [DType.float32, .float16] {
            let x = Self.deterministicInput(shape: [2, inputs]).asType(dtype)
            let gpu = GSQRCOExpertMetal.gatherMatmul(x, packed: packed, indices: indices, spec: spec)
            let ref = Self.stockGatherMM(x, denseWeights: dequant, indices: indices, computeDType: .float32)
            eval(gpu, ref)
            #expect(gpu.shape == [2, 3, outputs] && gpu.dtype == dtype)
            let tol = Self.tolerance(for: dtype, inputDims: inputs)
            let gap = Self.maxAbsError(gpu, ref)
            #expect(gap < tol, "\(type.name) \(dtype) gap=\(gap)")
        }
    }

    @Test("IQ3_S gatherMatmul matches stock MLX gatherMM for decode M=1, prefill [2,5,D], and duplicate top-K expert indices across dtypes",
          arguments: [DType.float32, .float16, .bfloat16])
    func iq3sDecodePrefillAndDuplicatesParity(dtype: DType) throws {
        let inputs = 256
        let tol = Self.tolerance(for: dtype, inputDims: inputs)

        let (packDec, specDec) = try GSQRCOExpertEncoder.encodeExperts(
            Self.deterministicWeights(experts: 8, outputs: 29, inputs: inputs), type: .iq3S)
        let deqDec = try GSQRCOExpertEncoder.dequantizeExperts(packDec, spec: specDec)
        let xDec = Self.deterministicInput(shape: [1, inputs], seedOffset: 11).asType(dtype)
        let idxDec = MLXArray([UInt32(6), 2], [1, 2])
        let gpuDec = GSQRCOExpertMetal.gatherMatmul(xDec, packed: packDec, indices: idxDec, spec: specDec)
        let refDec = Self.stockGatherMM(xDec, denseWeights: deqDec, indices: idxDec, computeDType: dtype)
        eval(gpuDec, refDec)
        #expect(gpuDec.shape == [1, 2, 29] && gpuDec.dtype == dtype)
        #expect(Self.maxAbsError(gpuDec, refDec) < tol, "decode \(dtype)")

        let (packPre, specPre) = try GSQRCOExpertEncoder.encodeExperts(
            Self.deterministicWeights(experts: 16, outputs: 37, inputs: inputs), type: .iq3S)
        let deqPre = try GSQRCOExpertEncoder.dequantizeExperts(packPre, spec: specPre)
        let xPre = Self.deterministicInput(shape: [2, 5, inputs], seedOffset: 23).asType(dtype)
        let preIds: [Int32] = (0 ..< 40).map { Int32(($0 * 5 + 3) % 16) }
        let idxPre = MLXArray(preIds, [2, 5, 4])
        let gpuPre = GSQRCOExpertMetal.gatherMatmul(xPre, packed: packPre, indices: idxPre, spec: specPre)
        let refPre = Self.stockGatherMM(xPre, denseWeights: deqPre, indices: idxPre, computeDType: dtype)
        eval(gpuPre, refPre)
        #expect(gpuPre.shape == [2, 5, 4, 37] && gpuPre.dtype == dtype)
        #expect(Self.maxAbsError(gpuPre, refPre) < tol, "prefill \(dtype)")

        let dupIdx = MLXArray([Int32(3), 3, 1, 3, 0, 5, 5, 0], [2, 4])
        let xDup = Self.deterministicInput(shape: [2, inputs], seedOffset: 31).asType(dtype)
        let gpuDup = GSQRCOExpertMetal.gatherMatmul(xDup, packed: packDec, indices: dupIdx, spec: specDec)
        let refDup = Self.stockGatherMM(xDup, denseWeights: deqDec, indices: dupIdx, computeDType: dtype)
        eval(gpuDup, refDup)
        #expect(gpuDup.shape == [2, 4, 29] && gpuDup.dtype == dtype)
        #expect(Self.maxAbsError(gpuDup, refDup) < tol, "duplicates \(dtype)")
        #expect(Self.maxAbsError(gpuDup[0, 0], gpuDup[0, 1]) == 0)
        #expect(Self.maxAbsError(gpuDup[0, 0], gpuDup[0, 3]) == 0)
        #expect(Self.maxAbsError(gpuDup[1, 1], gpuDup[1, 2]) == 0)
    }

    @Test("IQ3_S gatherMatmul matches stock MLX gatherMM across multi-stride reduction widths 256, 512, 1024, and 2048",
          arguments: [256, 512, 1024, 2048])
    func multiStrideLargeInDimParity(inputs: Int) throws {
        let (experts, outputs) = (8, 35)
        let (packed, spec) = try GSQRCOExpertEncoder.encodeExperts(
            Self.deterministicWeights(experts: experts, outputs: outputs, inputs: inputs, scale: 0.14), type: .iq3S)
        let dequant = try GSQRCOExpertEncoder.dequantizeExperts(packed, spec: spec)
        let indices = MLXArray([UInt32(7), 0, 4, 2, 5, 5], [2, 3])

        for dtype in [DType.float32, .float16, .bfloat16] {
            let x = Self.deterministicInput(shape: [2, inputs], scale: 0.14, seedOffset: inputs).asType(dtype)
            let gpu = GSQRCOExpertMetal.gatherMatmul(x, packed: packed, indices: indices, spec: spec)
            let refF32 = Self.stockGatherMM(x, denseWeights: dequant, indices: indices, computeDType: .float32)
            let refNative = Self.stockGatherMM(x, denseWeights: dequant, indices: indices, computeDType: dtype)
            eval(gpu, refF32, refNative)
            #expect(gpu.shape == [2, 3, outputs] && gpu.dtype == dtype)
            let tol = Self.tolerance(for: dtype, inputDims: inputs)
            #expect(Self.maxAbsError(gpu, refF32) < tol, "K=\(inputs) \(dtype) vs f32")
            #expect(Self.maxAbsError(gpu, refNative) < tol, "K=\(inputs) \(dtype) vs native")
        }
    }
}

extension GSQRCOExpertKernelTests {
    @Test("Empty batch short-circuit, out-of-bounds expert masking, bias addition, and parameter reload round-trip cleanly")
    func edgeCasesBiasAndReload() throws {
        let (experts, outputs, inputs) = (8, 24, 256)
        let dense = Self.deterministicWeights(experts: experts, outputs: outputs, inputs: inputs)
        let bias = Self.deterministicInput(shape: [experts, outputs], scale: 0.2, seedOffset: 41)
        let layer = try GSQRCOSwitchLinear(denseWeights: dense, bias: bias, type: .iq3S)

        let empty2D = layer(MLXArray.zeros([0, inputs], dtype: .float16), indices: MLXArray.zeros([0, 4], dtype: .uint32))
        #expect(empty2D.shape == [0, 4, outputs] && empty2D.dtype == .float16)
        let empty3D = layer(MLXArray.zeros([2, 0, inputs], dtype: .bfloat16), indices: MLXArray.zeros([2, 0, 4], dtype: .uint32))
        #expect(empty3D.shape == [2, 0, 4, outputs] && empty3D.dtype == .bfloat16)
        let emptyK = layer(MLXArray.zeros([2, 3, inputs], dtype: .float32), indices: MLXArray.zeros([2, 3, 0], dtype: .uint32))
        #expect(emptyK.shape == [2, 3, 0, outputs] && emptyK.dtype == .float32)
        let emptySwitch = layer(MLXArray.zeros([0, 1, 1, inputs], dtype: .float32), MLXArray.zeros([0, 2], dtype: .uint32))
        #expect(emptySwitch.shape == [0, 2, 1, outputs] && emptySwitch.dtype == .float32)

        let oobIndices = MLXArray([Int32(-1), 2, 7, 99], [1, 4])
        let x = Self.deterministicInput(shape: [1, inputs], seedOffset: 53)
        let gpu = layer(x, indices: oobIndices)
        let ref = layer.referenceForward(x, indices: oobIndices)
        eval(gpu, ref)
        #expect(gpu.shape == [1, 4, outputs])
        #expect(abs(gpu[0, 0]).max().item(Float.self) == 0)
        #expect(abs(gpu[0, 3]).max().item(Float.self) == 0)
        #expect(Self.maxAbsError(gpu, ref) < 1e-3)

        let reloaded = try GSQRCOSwitchLinear(spec: layer.spec, hasBias: true, biasDType: .float32)
        let flat = Dictionary(uniqueKeysWithValues: layer.parameters().flattened())
        try reloaded.update(parameters: ModuleParameters.unflattened(flat), verify: .all)
        let gpuReloaded = reloaded(x, indices: oobIndices)
        eval(gpuReloaded)
        #expect(Self.maxAbsError(gpuReloaded, gpu) == 0)

        let cpuOut = Device.withDefaultDevice(.cpu) {
            GSQRCOExpertMetal.gatherMatmul(x, packed: layer.packedWeight, indices: oobIndices, spec: layer.spec, bias: bias)
        }
        eval(cpuOut)
        #expect(Self.maxAbsError(cpuOut, ref) < 1e-3)

        let multiRowX = Self.deterministicInput(shape: [3, 4, inputs], seedOffset: 61)
        let multiRowIdx = MLXArray([UInt32(5), 1, 7])
        let gpuMulti = layer(multiRowX, multiRowIdx)
        let refMulti = layer.referenceForward(multiRowX, multiRowIdx)
        eval(gpuMulti, refMulti)
        #expect(gpuMulti.shape == [3, 4, outputs] && Self.maxAbsError(gpuMulti, refMulti) < 1e-3)

        let stockSW = SwitchLinear(inputDims: inputs, outputDims: outputs, numExperts: experts, weight: dense, bias: bias)
        let replaced = try GSQRCOSwitchLinear(replacing: stockSW, type: .iq3S)
        let gpuReplaced = replaced(x, indices: oobIndices)
        eval(gpuReplaced)
        #expect(Self.maxAbsError(gpuReplaced, gpu) == 0)
    }

    @Test("GGUF-only IQ1_S, IQ1_M, and IQ2_S routed kernels match CPU dequantized gatherMM (#228)",
          arguments: [GGMLType.iq1S, .iq1M, .iq2S])
    func ggufOnlyIQFormatsParity(type: GGMLType) throws {
        let (experts, outputs, inputs) = (4, 19, 256)
        let spec = try GSQRCOSwitchSpec(numExperts: experts, outputDims: outputs, inputDims: inputs, type: type)
        let blocksPerExpert = (outputs * inputs) / type.block.elements
        let raw = GGUFKernelTests.blocks(type, count: experts * blocksPerExpert, seed: UInt64(type.rawValue) &+ 639, scale: 0.002)
        let packed = MLXArray(raw, spec.packedShape)
        let dequant = try GSQRCOExpertEncoder.dequantizeExperts(packed, type: type, inputDims: inputs)
        let x = Self.deterministicInput(shape: [2, inputs], scale: 0.2, seedOffset: Int(type.rawValue))
        let indices = MLXArray([UInt32(3), 0, 2, 1], [2, 2])
        let gpu = GSQRCOExpertMetal.gatherMatmul(x, packed: packed, indices: indices, type: type)
        let ref = Self.stockGatherMM(x, denseWeights: dequant, indices: indices, computeDType: .float32)
        eval(gpu, ref)
        #expect(gpu.shape == [2, 2, outputs] && Self.maxAbsError(gpu, ref) < 1e-3, "\(type.name)")
    }
}

extension GSQRCOExpertKernelTests {
    @Test("End-to-end GSQRCOSwitchLinear SwiGLU matches stock dense SwitchGLU across decode, unsorted prefill, and sorted prefill (#228)")
    func endToEndSwitchGLUParity() throws {
        let (experts, inputs, hidden) = (8, 256, 256)
        let gsqGate = try GSQRCOSwitchLinear(
            denseWeights: Self.deterministicWeights(experts: experts, outputs: hidden, inputs: inputs, scale: 0.12), type: .iq3S)
        let gsqUp = try GSQRCOSwitchLinear(
            denseWeights: Self.deterministicWeights(experts: experts, outputs: hidden, inputs: inputs, scale: 0.14), type: .iq3S)
        let gsqDown = try GSQRCOSwitchLinear(
            denseWeights: Self.deterministicWeights(experts: experts, outputs: inputs, inputs: hidden, scale: 0.13), type: .iq3S)

        let gsqGLU = SwitchGLU(inputDims: inputs, hiddenDims: hidden, numExperts: experts, bias: false)
        let childModules: [(String, Module)] = [("gate_proj", gsqGate), ("up_proj", gsqUp), ("down_proj", gsqDown)]
        try gsqGLU.update(modules: ModuleChildren.unflattened(childModules), verify: .noUnusedKeys)

        let refGLU = SwitchGLU(inputDims: inputs, hiddenDims: hidden, numExperts: experts, bias: false)
        try refGLU.update(
            parameters: ModuleParameters.unflattened([
                ("gate_proj.weight", try gsqGate.dequantizedWeights(dtype: .float32)),
                ("up_proj.weight", try gsqUp.dequantizedWeights(dtype: .float32)),
                ("down_proj.weight", try gsqDown.dequantizedWeights(dtype: .float32)),
            ]),
            verify: .all)

        let cases: [(tokens: Int, topK: Int, label: String)] = [
            (1, 2, "decode"), (4, 4, "unsorted-prefill"), (20, 4, "sorted-prefill"),
        ]
        for (tokens, topK, label) in cases {
            let x = Self.deterministicInput(shape: [tokens, inputs], scale: 0.16, seedOffset: tokens * 7)
            let ids = (0 ..< (tokens * topK)).map { UInt32(($0 * 3 + 1) % experts) }
            let indices = MLXArray(ids, [tokens, topK])
            let ySwitch = gsqGLU(x, indices)
            let yRef = refGLU(x, indices)
            let directHidden = MLXNN.silu(gsqGate(x, indices: indices)) * gsqUp(x, indices: indices)
            let yDirect = gsqDown(directHidden, indices: indices)
            eval(ySwitch, yRef, yDirect)
            #expect(ySwitch.shape == [tokens, topK, inputs] && yDirect.shape == yRef.shape)
            #expect(Self.maxAbsError(ySwitch, yRef) < 1e-3, "\(label) SwitchGLU gap")
            #expect(Self.maxAbsError(yDirect, yRef) < 1e-3, "\(label) direct SwiGLU gap")
        }
    }

    static func greedy(
        _ model: any LanguageModel, prompt: [Int32], steps: Int
    ) throws -> (tokens: [Int32], prefillLogits: MLXArray, stepLogits: [MLXArray]) {
        let cache = try model.newCache(parameters: nil)
        var out = model(LMInput.Text(tokens: MLXArray(prompt)[.newAxis]), cache: cache, state: nil)
        let prefillLogits = out.logits.asType(.float32)
        eval(prefillLogits)
        var tokens: [Int32] = []
        var stepLogits: [MLXArray] = []
        for _ in 0 ..< steps {
            let last = out.logits[0, -1].asType(.float32)
            let next = argMax(last, axis: -1).item(Int32.self)
            tokens.append(next)
            stepLogits.append(last)
            out = model(LMInput.Text(tokens: MLXArray([next])[.newAxis]), cache: cache, state: out.state)
        }
        return (tokens, prefillLogits, stepLogits)
    }

    @Test("TinyModel(.qwen35Moe) routed SwitchLinear replacement with GSQRCOSwitchLinear produces finite logits and exact greedy parity (#228, #639)")
    func tinyQwen35MoeParity() throws {
        let model = try TinyModel.make(.qwen35Moe)
        var denseUpdates: [(String, MLXArray)] = []
        var swaps: [(String, GSQRCOSwitchLinear)] = []
        for (path, mod) in model.namedModules() {
            guard let sw = mod as? SwitchLinear else { continue }
            let flat = Dictionary(uniqueKeysWithValues: sw.parameters().flattened())
            let w = try #require(flat["weight"])
            let (packed, spec) = try GSQRCOExpertEncoder.encodeExperts(w, type: .iq4NL)
            let dequant = try GSQRCOExpertEncoder.dequantizeExperts(packed, spec: spec, dtype: w.dtype)
            denseUpdates.append((path + ".weight", dequant))
            swaps.append((path, try GSQRCOSwitchLinear(spec: spec, packedWeight: packed, bias: flat["bias"])))
        }
        #expect(swaps.count == 12)

        model.update(parameters: ModuleParameters.unflattened(denseUpdates))
        model.invalidateCompiledTraces()
        model.train(false)
        eval(model)

        let prompt: [Int32] = [5, 19, 42, 7, 88, 13]
        let refRun = try Self.greedy(model, prompt: prompt, steps: 6)

        let root = model as Module
        for (path, gsq) in swaps {
            try PVTuner.swapModule(path, with: gsq, in: root)
        }
        model.invalidateCompiledTraces()
        model.train(false)
        eval(model)

        let gsqRun = try Self.greedy(model, prompt: prompt, steps: 6)
        #expect(isFinite(gsqRun.prefillLogits).all().item(Bool.self))
        let prefillGap = Self.maxAbsError(gsqRun.prefillLogits, refRun.prefillLogits)
        let decodeGap = zip(gsqRun.stepLogits, refRun.stepLogits).map(Self.maxAbsError).max() ?? 0
        #expect(prefillGap < 1e-3, "qwen35Moe prefill logit gap=\(prefillGap)")
        #expect(decodeGap < 1e-3, "qwen35Moe decode logit gap=\(decodeGap)")
        #expect(gsqRun.tokens == refRun.tokens)
    }
}
