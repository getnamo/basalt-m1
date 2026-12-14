import ArgumentParser
import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("MACaQ e-means codebooks (macaq-lv + macaq-vq): Metal kernels, PV polish, TinyModel end-to-end, and #546 converter parity (#929, #228)", .serialized)
struct MACaQCodebookTests {
    static func detMatrix(rows: Int, cols: Int, scale: Float = 0.35, offset: Float = 0.04) -> MLXArray {
        let vals = (0 ..< rows * cols).map { i in sin(Float(i * 19 + 5) * 0.017) * scale + offset }
        return MLXArray(vals, [rows, cols])
    }

    static func sampleCodebook(size: Int, dtype: DType) -> MLXArray {
        let vals = (0 ..< size * 4).map { i in cos(Float(i * 11 + 3) * 0.031) * 1.1 }
        return MLXArray(vals, [size, 4]).asType(dtype)
    }

    @Test("macaq-vq dense gather-qmv (M=1) and tiled gather-qmm (M>=2, M>16) match dequantized reference across dtypes, group sizes, unaligned N=37, and uint16/uint32 codes (#929, #228)",
          arguments: [DType.float32, .float16, .bfloat16])
    func vqDenseKernelParity(dtype: DType) {
        let outputs = 37
        let inputs = 256
        let cb = Self.sampleCodebook(size: 128, dtype: dtype)
        let tol: Float = dtype == .float32 ? 2e-3 : (dtype == .float16 ? 2.5e-2 : 0.2)
        for groupSize in [32, 64, 128] {
            let w = Self.detMatrix(rows: outputs, cols: inputs)
            let raw = VectorCodebookMetal.quantized(w, codebook: cb, groupSize: groupSize)
            let packed = VectorCodebookWeights(
                codes: raw.codes, scales: raw.scales.asType(dtype), codebook: cb, groupSize: groupSize)
            let unpacked16 = VectorCodebookWeights(
                codes: VectorCodebookMetal.unpackCodes(raw.codes),
                scales: raw.scales.asType(dtype), codebook: cb, groupSize: groupSize)
            #expect(unpacked16.codes.dtype == .uint16 && unpacked16.codes.shape == [outputs, inputs / 4])
            #expect(VectorCodebookMetal.packCodes(unpacked16.codes).asArray(UInt32.self) == raw.codes.asArray(UInt32.self))
            for m in [1, 2, 5, 8, 9, 17, 25] {
                let x = Self.detMatrix(rows: m, cols: inputs, scale: 0.35, offset: -0.02).asType(dtype)
                let gpu = VectorCodebookMetal.matmul(x, weights: packed, training: false)
                let gpu16 = VectorCodebookMetal.matmul(x, weights: unpacked16, training: false)
                let ref = VectorCodebookMetal.matmul(x, weights: packed, training: true)
                eval(gpu, gpu16, ref)
                #expect(gpu.shape == [m, outputs] && gpu.dtype == dtype)
                let gap = abs(gpu.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                let gap16 = abs(gpu16.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                #expect(gap <= tol, "vq dense \(dtype) G=\(groupSize) M=\(m) gap=\(gap)")
                #expect(gap16 <= tol, "vq dense u16 \(dtype) G=\(groupSize) M=\(m) gap=\(gap16)")
            }
        }
    }

    @Test("macaq-vq MoE gatherMatmul matches dequantized reference across dtypes, M=1/5/17, unaligned N=37, shared/per-expert codebooks, and invalid indices (#929, #228)",
          arguments: [DType.float32, .float16, .bfloat16])
    func vqMoEGatherParity(dtype: DType) {
        let experts = 4
        let outputs = 37
        let inputs = 128
        let sharedCB = Self.sampleCodebook(size: 64, dtype: dtype)
        let perExpertCB = stacked((0 ..< experts).map { e in
            (Self.sampleCodebook(size: 64, dtype: .float32) * (0.85 + 0.08 * Float(e))).asType(dtype)
        }, axis: 0)
        let tol: Float = dtype == .float32 ? 2e-3 : (dtype == .float16 ? 2.5e-2 : 0.2)
        let indices = MLXArray([Int32(2), Int32(0), Int32(3), Int32(-1), Int32(99)])
        for groupSize in [32, 64, 128] {
            let slices = (0 ..< experts).map { e in
                VectorCodebookMetal.quantized(
                    Self.detMatrix(rows: outputs, cols: inputs, scale: 0.3, offset: Float(e) * 0.02),
                    codebook: sharedCB, groupSize: groupSize)
            }
            let codes = stacked(slices.map(\.codes), axis: 0)
            let scales = stacked(slices.map { $0.scales.asType(dtype) }, axis: 0)
            let variants: [(VectorCodebookWeights, String)] = [
                (VectorCodebookWeights(codes: codes, scales: scales, codebook: sharedCB, groupSize: groupSize), "shared"),
                (VectorCodebookWeights(codes: codes, scales: scales, codebook: perExpertCB, groupSize: groupSize), "perExpert"),
            ]
            for (weights, label) in variants {
                for m in [1, 5, 17] {
                    let x = Self.detMatrix(rows: 5 * m, cols: inputs, scale: 0.3, offset: 0.01)
                        .reshaped(5, m, inputs).asType(dtype)
                    let gpu = VectorCodebookMetal.gatherMatmul(x, weights: weights, rhsIndices: indices, training: false)
                    let ref = VectorCodebookMetal.gatherMatmul(x, weights: weights, rhsIndices: indices, training: true)
                    eval(gpu, ref)
                    #expect(gpu.shape == [5, m, outputs] && gpu.dtype == dtype)
                    let gap = abs(gpu.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                    #expect(gap <= tol, "vq moe \(dtype) G=\(groupSize) M=\(m) \(label) gap=\(gap)")
                }
            }
        }
    }

    @Test("macaq-lv tiled qmm/gatherQmm handles M>16 and unaligned N=37 across dtypes, and PV polish improves or preserves MSE (#929, #228)",
          arguments: [DType.float32, .float16, .bfloat16])
    func lvTiledPrefillAndPVPolish(dtype: DType) {
        let outputs = 37
        let inputs = 128
        let w = Self.detMatrix(rows: outputs, cols: inputs, scale: 0.4, offset: 0.03)
        let levels = LearnedLevelsMetal.fitLevels(w, groupSize: 32, seed: 7)
        let raw = LearnedLevelsMetal.quantized(w, levels: levels, groupSize: 32)
        let polished = LearnedLevelsMetal.pvPolish(w, initial: raw, steps: 2)
        let mse0 = mean((LearnedLevelsMetal.dequantized(raw, dtype: .float32) - w).square()).item(Float.self)
        let mse1 = mean((LearnedLevelsMetal.dequantized(polished, dtype: .float32) - w).square()).item(Float.self)
        #expect(mse1.isFinite && mse1 <= mse0 * 1.0001 + 1e-9, "lv pvPolish mse1=\(mse1) mse0=\(mse0)")

        let weights = LearnedLevelsWeights(
            codes: polished.codes, scales: polished.scales.asType(dtype),
            biases: polished.biases?.asType(dtype), levels: polished.levels.asType(dtype), groupSize: 32)
        let tol: Float = dtype == .float32 ? 2e-3 : (dtype == .float16 ? 2.5e-2 : 0.2)
        let x = Self.detMatrix(rows: 25, cols: inputs, scale: 0.3, offset: -0.01).asType(dtype)
        let gpu = LearnedLevelsMetal.matmul(x, weights: weights, training: false)
        let ref = LearnedLevelsMetal.matmul(x, weights: weights, training: true)
        eval(gpu, ref)
        let gap = abs(gpu.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
        #expect(gpu.shape == [25, outputs] && gap <= tol, "lv M=25 N=37 \(dtype) gap=\(gap)")
    }
}

extension MACaQCodebookTests {
    @Test("macaq-vq EMeans trainer + PV polish reduces MSE and preserves MACaQQuantizedLinear bias!=nil parity (#929, #228)")
    func vqTrainerPolishAndBiasedLayerParity() {
        let rows = 64
        let cols = 128
        let w = Self.detMatrix(rows: rows, cols: cols, scale: 0.45, offset: -0.02)
        let cb = VectorCodebookMetal.fitCodebook(w, groupSize: 32, codebookSize: 64, seed: 11)
        #expect(cb.shape == [64, 4] && cb.dtype == .bfloat16)
        let initQ = VectorCodebookMetal.quantized(w, codebook: cb, groupSize: 32)
        let polished = VectorCodebookMetal.pvPolish(w, initial: initQ, steps: 2)
        let mse0 = mean((VectorCodebookMetal.dequantized(initQ, dtype: .float32) - w).square()).item(Float.self)
        let mse1 = mean((VectorCodebookMetal.dequantized(polished, dtype: .float32) - w).square()).item(Float.self)
        #expect(mse1.isFinite && mse1 <= mse0 * 1.0001 + 1e-9, "vq pvPolish mse1=\(mse1) mse0=\(mse0)")

        var spec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
        spec.codebookSize = polished.codebook.dim(0)
        spec.hasBias = true
        let bias = MLXArray((0 ..< rows).map { Float($0) * 0.01 - 0.3 }).asType(.bfloat16)
        let preScale = MLXArray((0 ..< cols).map { 0.8 + 0.003 * Float($0) }).asType(.bfloat16)
        let layer = MACaQQuantizedLinear(
            packed: MACaQPackedWeights(weight: polished.codes, scales: polished.scales, codebook: polished.codebook),
            bias: bias, preScale: preScale, spec: spec)
        layer.train(false)
        let x = Self.detMatrix(rows: 17, cols: cols, scale: 0.3, offset: 0.02).asType(.bfloat16)
        layer.useVectorCodebookKernel = false
        let refY = layer(x).asType(.float32)
        layer.useVectorCodebookKernel = true
        let gpuY = layer(x).asType(.float32)
        let denseY = (matmul(x.asType(.float32), layer.unrotatedDenseWeight().T) + bias.asType(.float32))
        eval(refY, gpuY, denseY)
        let kernelGap = abs(gpuY - refY).max().item(Float.self)
        let unrotGap = abs(gpuY - denseY).max().item(Float.self)
        #expect(kernelGap < 0.05, "vq biased layer kernelGap=\(kernelGap)")
        #expect(unrotGap < 0.12, "vq biased layer unrotatedGap=\(unrotGap)")
    }

    @Test("MACaQRefiner and MoERWPipeline quantize TinyModel(.qwen3) and TinyModel(.qwen3Moe) to macaq-vq with strict reload and forward parity (#929, #228)")
    func tinyModelsVQConvertAndStrictReload() throws {
        let tokens = MLXArray([Int32(5), 19, 42, 7])[.newAxis]
        let cal: [[Int32]] = [[5, 19, 42, 7, 88, 13, 64, 21]]
        var cfg = MACaQConfig()
        cfg.hadamardBlock = 32
        cfg.pvPolishSteps = 2

        let dense = try TinyModel.make(.qwen3)
        let (summary, manifest) = try MACaQRefiner.quantizeModel(
            dense, targetMode: .vectorCodebook(codebookSize: 128, groupSize: 32), calibrationTokenBatches: cal, config: cfg)
        #expect(summary.refinedLayers > 0 && !manifest.isEmpty)
        #expect(manifest.values.allSatisfy { ($0.codebookSize ?? 0) > 0 && $0.bits == 4 && $0.groupSize == 32 })
        dense.train(false)
        let refLogits = dense(tokens, cache: nil).asType(.float32)
        eval(refLogits)
        let refFinite = refLogits.asArray(Float.self).allSatisfy(\.isFinite)
        #expect(refFinite)

        let reloaded = try TinyModel.make(.qwen3)
        try MACaQNativeLoader.install(manifest, in: reloaded)
        try reloaded.update(parameters: ModuleParameters.unflattened(Dictionary(uniqueKeysWithValues: dense.parameters().flattened())), verify: .all)
        reloaded.train(false)
        let gotLogits = reloaded(tokens, cache: nil).asType(.float32)
        eval(gotLogits)
        #expect(abs(gotLogits - refLogits).max().item(Float.self) < 1e-4)
        #expect(argMax(gotLogits, axis: -1).asArray(Int32.self) == argMax(refLogits, axis: -1).asArray(Int32.self))

        for useMoERW in [false, true] {
            let moe = try TinyModel.make(.qwen3Moe)
            let (mSum, mMan) = useMoERW
                ? try MoERWPipeline.quantizeUniformMACaQ(
                    moe, targetMode: .vectorCodebook(codebookSize: 128, groupSize: 32), batches: cal,
                    estimator: MoERouterWeightedHessian(), config: cfg, onStep: nil)
                : try MACaQRefiner.quantizeModel(
                    moe, targetMode: .vectorCodebook(codebookSize: 128, groupSize: 32), calibrationTokenBatches: cal, config: cfg)
            #expect(mSum.refinedLayers > 0 && mMan.values.allSatisfy { ($0.codebookSize ?? 0) > 0 })
            moe.train(false)
            let moeRef = moe(tokens, cache: nil).asType(.float32)
            let moeReload = try TinyModel.make(.qwen3Moe)
            try MACaQNativeLoader.install(mMan, in: moeReload)
            try moeReload.update(parameters: ModuleParameters.unflattened(Dictionary(uniqueKeysWithValues: moe.parameters().flattened())), verify: .all)
            moeReload.train(false)
            let moeGot = moeReload(tokens, cache: nil).asType(.float32)
            eval(moeRef, moeGot)
            #expect(abs(moeGot - moeRef).max().item(Float.self) < 1e-4)
            #expect(argMax(moeGot, axis: -1).asArray(Int32.self) == argMax(moeRef, axis: -1).asArray(Int32.self))
        }
    }

    @Test("End-to-end UniversalModelConverter converts TinyModel through dense -> macaq-vq -> macaq-lv -> dense:bf16 with intact models inspect and native reload parity (#929, #546)")
    func endToEndUniversalConvertInspectAndReload() async throws {
        let rootDir = FileManager.default.temporaryDirectory.appending(path: "macaq-cb-e2e-\(UUID().uuidString)")
        let srcDir = rootDir.appending(component: "dense-src")
        let vqDir = rootDir.appending(component: "macaq-vq")
        let lvDir = rootDir.appending(component: "macaq-lv")
        let backDense = rootDir.appending(component: "dense-recovered")
        defer { try? FileManager.default.removeItem(at: rootDir) }
        try Self.writeTinyCheckpoint(to: srcDir)

        let calText = String(repeating: "a b ab ", count: 160)
        var vqReq = ModelConversionRequest(
            source: srcDir.path, outputId: "local/tiny-vq",
            target: .macaqVectorCodebook(codebookSize: 64, groupSize: 32), stream: false)
        vqReq.hadamardBlock = 32
        vqReq.calibrationText = calText
        _ = try await UniversalModelConverter.convertToDirectory(request: vqReq, sourceURL: srcDir, outputURL: vqDir) { _ in }

        let inspector = ModelInspector()
        let vqInspect = await inspector.inspect(modelIdOrPath: vqDir.path)
        #expect(vqInspect.intact && vqInspect.errors.isEmpty && vqInspect.detectedBitWidth == 4, "vq inspect errors=\(vqInspect.errors)")
        let detVQ = try UniversalSourceReader.detect(at: vqDir)
        #expect(detVQ.format.hasPrefix("macaq-vq:") && detVQ.requiresCanonicalDecode)
        try await Self.assertMACaQContainerKernelParity(at: vqDir)

        var lvReq = ModelConversionRequest(
            source: vqDir.path, outputId: "local/tiny-lv",
            target: .macaqLearnedLevels(groupSize: 32), stream: false)
        lvReq.hadamardBlock = 32
        lvReq.calibrationText = calText
        _ = try await UniversalModelConverter.convertToDirectory(request: lvReq, sourceURL: vqDir, outputURL: lvDir) { _ in }

        let lvInspect = await inspector.inspect(modelIdOrPath: lvDir.path)
        #expect(lvInspect.intact && lvInspect.errors.isEmpty && lvInspect.detectedBitWidth == 4, "lv inspect errors=\(lvInspect.errors)")
        let detLV = try UniversalSourceReader.detect(at: lvDir)
        #expect(detLV.format == "macaq-lv:4:32" && detLV.requiresCanonicalDecode)
        try await Self.assertMACaQContainerKernelParity(at: lvDir)

        let denseReq = ModelConversionRequest(source: lvDir.path, outputId: "local/tiny-bf16", target: .denseBF16, stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: denseReq, sourceURL: lvDir, outputURL: backDense) { _ in }
        let detDense = try UniversalSourceReader.detect(at: backDense)
        #expect(detDense.format == "dense:bf16" && !detDense.requiresCanonicalDecode)
    }
}

extension MACaQCodebookTests {
    @Test("QuantizationTarget, MACaQTargetMode, CLI, REST, GUI draft, L10n, and Compose wire macaq-vq/macaq-lv and enforce conflicts (#929, #546)")
    func universalSurfaceAndConflictMatrix() async throws {
        try Self.assertParsingAndDraft()
        try Self.assertCLIConflictsAndCompose()
        try await Self.assertRESTPlanAndConflicts()
        try Self.assertL10nAndDiTRefusal()
    }

    private static func assertParsingAndDraft() throws {
        #expect(try QuantizationTarget.parse("macaq-vq") == .macaqVectorCodebook(codebookSize: 65_536, groupSize: 64))
        #expect(try QuantizationTarget.parse("macaq-vq:32") == .macaqVectorCodebook(codebookSize: 65_536, groupSize: 32))
        #expect(try QuantizationTarget.parse("macaq-vq:4096") == .macaqVectorCodebook(codebookSize: 4096, groupSize: 64))
        #expect(try QuantizationTarget.parse("macaq-vq:4096:128") == .macaqVectorCodebook(codebookSize: 4096, groupSize: 128))
        #expect(QuantizationTarget.macaqVectorCodebook(codebookSize: 65_536, groupSize: 64).specString == "macaq-vq:65536:64")
        #expect(QuantizationTarget.macaqVectorCodebook(codebookSize: 65_536, groupSize: 64).suggestedTag == "MACaQ-VQ-g64")
        #expect(QuantizationTarget.macaqVectorCodebook(codebookSize: 4096, groupSize: 64).suggestedTag == "MACaQ-VQ-4096-g64")
        #expect(QuantizationTarget.standardCatalogSpecs.contains("macaq-vq:65536:64"))
        #expect(!QuantizationTarget.macaqVectorCodebook(codebookSize: 65_536, groupSize: 64).supportsPVTune)
        #expect(!QuantizationTarget.macaqVectorCodebook(codebookSize: 65_536, groupSize: 64).supportsQAT)
        #expect(abs(QuantizationTarget.macaqVectorCodebook(codebookSize: 65_536, groupSize: 64).effectiveBitsPerWeight - 4.33) < 1e-6)
        for bad in ["macaq-vq:0:64", "macaq-vq:65537:64", "macaq-vq:256:48", "macaq-vq:4:64:1"] {
            #expect(throws: BasaltError.self) { _ = try QuantizationTarget.parse(bad) }
        }
        #expect(try MACaQTargetMode.parse("vq") == .vectorCodebook(codebookSize: 65_536, groupSize: 64))
        #expect(try MACaQTargetMode.parse("macaq-vq:4096:32") == .vectorCodebook(codebookSize: 4096, groupSize: 32))

        var draft = ConversionDraft(sourceId: "goodmai/demo-bf16", sourceBytes: 1_000_000)
        draft.bits = 2
        draft.family = .macaqVectorCodebook
        draft.vqCodebookSize = 4096
        draft.groupSize = 64
        draft.hadamardBlock = 32
        #expect(draft.supportedBits == [4])
        #expect(draft.resolvedTarget == .macaqVectorCodebook(codebookSize: 4096, groupSize: 64))
        let req = draft.toRequest()
        #expect(req.target == .macaqVectorCodebook(codebookSize: 4096, groupSize: 64))
        #expect(req.hadamardBlock == 32 && !req.pvTune && !req.qatRefine)
    }

    private static func assertCLIConflictsAndCompose() throws {
        _ = try ConvertSubcommand.parse(["src", "--out", "/tmp/vq-out", "--to", "macaq-vq:4096:64"])
        for badArgs in [
            ["src", "--out", "/tmp/vq-out", "--to", "macaq-vq:4096:64", "--pv-tune"],
            ["src", "--out", "/tmp/vq-out", "--to", "macaq-vq:4096:64", "--qat-refine"],
            ["src", "--out", "/tmp/vq-out", "--to", "macaq-vq:4096:64", "--quant-recipe", "loftq"],
            ["src", "--out", "/tmp/lv-out", "--to", "macaq-lv:4:64", "--pv-tune"],
            ["src", "--out", "/tmp/lv-out", "--to", "macaq-lv:4:64", "--quant-recipe", "loftq"],
        ] {
            #expect(throws: (any Error).self) {
                _ = try ConvertSubcommand.parse(badArgs)
            }
        }

        let serveOpts = try ExperimentalServeOptions.parse(["--experimental-vector-codebook-kernel", "--experimental-learned-levels-kernel"])
        #expect(serveOpts.vectorCodebookKernel && serveOpts.learnedLevelsKernel)
        let baseSpec = ComposeSpec(name: "test", models: ["m": .init(source: .local("a"))], answer: "m")
        var spec = baseSpec
        spec.experimental.vectorCodebookKernel = true
        #expect(spec.optionArguments.contains("--experimental-vector-codebook-kernel"))
        #expect(spec.experimentalRestartReason(to: baseSpec)?.contains("vector_codebook_kernel") == true)
    }

    private static func assertRESTPlanAndConflicts() async throws {
        let orch = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orch.loadModel(path: "mock")
        let hub = ModelHubOperations(converter: UniversalConverterTests.StubConversionService()) { _, _ in URL(fileURLWithPath: "/tmp") }
        let server = RESTServer(orchestrator: orch, config: try ServerConfig(modelPath: "mock")).withModelHub(hub)
        let app = Application(router: server.makeRouter())

        try await app.test(.router) { client in
            for spec in ["macaq-vq:4096:64", "macaq-lv:4:64"] {
                try await client.execute(uri: "/v1/models/convert/plan?source=goodmai/demo-bf16&target=\(spec)", method: .get) { res in
                    #expect(res.status == .ok)
                    let plan = try JSONDecoder().decode(ModelConversionPlan.self, from: Data(res.body.readableBytesView))
                    #expect(plan.target == spec && !plan.supportsPVTune)
                }
            }
            var badQAT = ModelConversionRequest(
                source: "goodmai/demo-bf16", outputId: "local/demo-vq",
                target: .macaqVectorCodebook(codebookSize: 4096, groupSize: 64), stream: false)
            badQAT.qatRefine = true
            try await client.execute(
                uri: "/v1/models/convert", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(bytes: try JSONEncoder().encode(badQAT))
            ) { res in
                #expect(res.status == .badRequest)
            }
            let badRecipe = ModelConversionRequest(
                source: "goodmai/demo-bf16", outputId: "local/demo-vq",
                target: .macaqVectorCodebook(codebookSize: 4096, groupSize: 64), recipe: "loftq", stream: false)
            try await client.execute(
                uri: "/v1/models/convert", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(bytes: try JSONEncoder().encode(badRecipe))
            ) { res in
                #expect(res.status == .badRequest)
            }
        }
    }

    private static func assertL10nAndDiTRefusal() throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let en = try #require(NSDictionary(contentsOf: repoRoot.appending(path: "Localization/en.lproj/Localizable.strings")) as? [String: String])
        let ru = try #require(NSDictionary(contentsOf: repoRoot.appending(path: "Localization/ru.lproj/Localizable.strings")) as? [String: String])
        #expect(Set(en.keys) == Set(ru.keys))
        for key in ["MACaQ Learned Levels (16-LUT)", "MACaQ Vector Codebook (4D VQ)", "Codebook Size"] {
            #expect(en[key]?.isEmpty == false && ru[key]?.isEmpty == false)
        }
        let tmp = FileManager.default.temporaryDirectory
        #expect(throws: BasaltError.self) {
            _ = try DiTBlockQuantizer.convertMACaQDirectory(
                source: tmp, output: tmp.appending(component: "dit-vq-out-\(UUID().uuidString)"),
                targetMode: .vectorCodebook(codebookSize: 4096, groupSize: 64))
        }
    }

    private static func writeTinyCheckpoint(to directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let model = try TinyModel.make(.qwen3Small)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: flat, url: directory.appending(component: "model.safetensors"))
        var cfg = try JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen3Small.config.utf8)) as? [String: Any] ?? [:]
        cfg["model_type"] = "qwen3"
        try JSONSerialization.data(withJSONObject: cfg).write(to: directory.appending(component: "config.json"))
        try Data(#"{"tokenizer_class": "LlamaTokenizerFast", "legacy": false}"#.utf8)
            .write(to: directory.appending(component: "tokenizer_config.json"))
        try Data(#"{"model": {"type": "BPE", "vocab": {"<unk>": 0, "a": 1, "b": 2, "ab": 3, " ": 4}, "merges": ["a b"], "unk_token": "<unk>"}, "added_tokens": []}"#.utf8)
            .write(to: directory.appending(component: "tokenizer.json"))
    }

    private static func assertMACaQContainerKernelParity(at directory: URL) async throws {
        let loaded = try #require(try await MACaQNativeLoader.loadContainer(from: directory, tokenizerLoader: ByteTokenizerLoader()))
        let (gap, relGap, sameArgMax, allFinite) = await loaded.perform { ctx -> (Float, Float, Bool, Bool) in
            let prompt = MLXArray([Int32(1), 2, 3, 4], [1, 4])
            _ = LearnedLevelsMetal.install(in: ctx.model, enabled: false)
            _ = VectorCodebookMetal.install(in: ctx.model, enabled: false)
            let ref = ctx.model(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits.asType(.float32)
            _ = LearnedLevelsMetal.install(in: ctx.model, enabled: true)
            _ = VectorCodebookMetal.install(in: ctx.model, enabled: true)
            let gpu = ctx.model(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits.asType(.float32)
            eval(ref, gpu)
            let maxGap = abs(gpu - ref).max().item(Float.self)
            let maxMag = max(Float(1.0), abs(ref).max().item(Float.self))
            let same = argMax(gpu, axis: -1).asArray(Int32.self) == argMax(ref, axis: -1).asArray(Int32.self)
            let finite = gpu.asArray(Float.self).allSatisfy(\.isFinite)
            return (maxGap, maxGap / maxMag, same, finite)
        }
        #expect(allFinite && sameArgMax && relGap <= 5e-2, "native container kernel gap=\(gap) relGap=\(relGap)")
    }
}

extension MACaQCodebookTests {
    @Test("macaq-vq odd-width uint16 packing, empty weights, N<K, dead clusters, NaN/Inf sanitization, and clamped pvPolish (#929)")
    func vqOddWidthEmptyAndNonFiniteEdgeCases() {
        let cb = Self.sampleCodebook(size: 16, dtype: .float32)
        let oddCodes = MLXArray([UInt16(0), 3, 7, 1, 5, 12, 2, 9, 15, 4, 8, 11], [4, 3])
        let packedOdd = VectorCodebookMetal.packCodes(oddCodes)
        #expect(packedOdd.dtype == .uint16 && packedOdd.shape == [4, 3])
        #expect(VectorCodebookMetal.unpackCodes(packedOdd).asArray(UInt16.self) == oddCodes.asArray(UInt16.self))
        let oddScales = MLXArray([Float(0.5), 0.75, 1.0, 0.25], [4, 1])
        let oddWeights = VectorCodebookWeights(codes: packedOdd, scales: oddScales, codebook: cb, groupSize: 12)
        let denseOdd = VectorCodebookMetal.dequantized(oddWeights, dtype: .float32)
        let xOdd = Self.detMatrix(rows: 3, cols: 12, scale: 0.4, offset: 0.01)
        let yOdd = VectorCodebookMetal.matmul(xOdd, weights: oddWeights, training: false)
        let refOdd = matmul(xOdd, denseOdd.T)
        eval(yOdd, refOdd)
        #expect(yOdd.shape == [3, 4] && abs(yOdd - refOdd).max().item(Float.self) < 1e-4)

        let moeOdd = VectorCodebookWeights(
            codes: stacked([packedOdd, packedOdd], axis: 0),
            scales: stacked([oddScales, oddScales], axis: 0), codebook: cb, groupSize: 12)
        let gOut = VectorCodebookMetal.gatherMatmul(
            xOdd.reshaped(1, 3, 12), weights: moeOdd, rhsIndices: MLXArray([Int32(1)]), training: false)
        eval(gOut)
        #expect(gOut.shape == [1, 3, 4] && abs(gOut.squeezed(axis: 0) - refOdd).max().item(Float.self) < 1e-4)

        let emptyW = MLXArray.zeros([0, 64], dtype: .float32)
        let lvEmpty = LearnedLevelsMetal.quantized(emptyW, levels: LearnedLevelsMetal.fitLevels(emptyW, groupSize: 64), groupSize: 64)
        let vqEmpty = VectorCodebookMetal.quantized(emptyW, codebook: VectorCodebookMetal.fitCodebook(emptyW, groupSize: 64, codebookSize: 16), groupSize: 64)
        #expect(lvEmpty.codes.shape == [0, 8] && vqEmpty.codes.shape == [0, 8])
        #expect(LearnedLevelsMetal.pvPolish(emptyW, initial: lvEmpty, steps: 2).codes.shape == [0, 8])
        #expect(VectorCodebookMetal.pvPolish(emptyW, initial: vqEmpty, steps: 2).codes.shape == [0, 8])

        let smallW = Self.detMatrix(rows: 2, cols: 32)
        let smallCB = VectorCodebookMetal.fitCodebook(smallW, groupSize: 32, codebookSize: 64, seed: 3)
        #expect(smallCB.shape == [16, 4] && smallCB.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite))
        let zeroCB = VectorCodebookMetal.fitCodebook(MLXArray.zeros([16, 32], dtype: .float32), groupSize: 32, codebookSize: 32, seed: 5)
        #expect(zeroCB.shape == [32, 4] && zeroCB.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite))

        var poisoned = Self.detMatrix(rows: 16, cols: 32).asArray(Float.self)
        poisoned[0] = .nan
        poisoned[1] = .infinity
        let poisonedW = MLXArray(poisoned, [16, 32])
        let cleanCB = VectorCodebookMetal.fitCodebook(poisonedW, groupSize: 32, codebookSize: 16, seed: 9).asType(.float32)
        let cleanLV = LearnedLevelsMetal.fitLevels(poisonedW, groupSize: 32, seed: 9).asType(.float32)
        eval(cleanCB, cleanLV)
        #expect(cleanCB.asArray(Float.self).allSatisfy(\.isFinite) && abs(cleanCB).max().item(Float.self) > 1e-3)
        #expect(cleanLV.asArray(Float.self).allSatisfy(\.isFinite) && (cleanLV.max().item(Float.self) - cleanLV.min().item(Float.self)) > 1e-3)

        let oobCodes = VectorCodebookMetal.packCodes(MLXArray(Array(repeating: UInt16(999), count: 16 * 8), [16, 8]))
        let oobInit = VectorCodebookWeights(codes: oobCodes, scales: MLXArray.ones([16, 1], dtype: .bfloat16), codebook: cb.asType(.bfloat16), groupSize: 32)
        let oobPolished = VectorCodebookMetal.pvPolish(Self.detMatrix(rows: 16, cols: 32), initial: oobInit, steps: 1)
        let oobFinite = VectorCodebookMetal.dequantized(oobPolished, dtype: .float32).asArray(Float.self).allSatisfy(\.isFinite)
        #expect(oobFinite)
    }

    @Test("MACaQSwitchLinear masks bias on invalid expert indices and MACaQNativeLoader validates levels/VQ specs and symmetric language_model prefix (#929)")
    func switchBiasedInvalidExpertsAndLoaderValidation() throws {
        let experts = 2
        let outputs = 16
        let inputs = 32
        let w = Self.detMatrix(rows: outputs, cols: inputs)
        let lv = LearnedLevelsMetal.quantized(w, levels: LearnedLevelsMetal.fitLevels(w, groupSize: 32), groupSize: 32)
        let vq = VectorCodebookMetal.quantized(w, codebook: Self.sampleCodebook(size: 16, dtype: .bfloat16), groupSize: 32)
        let bias = MLXArray(Array(repeating: Float(2.5), count: experts * outputs), [experts, outputs]).asType(.bfloat16)
        let pre = MLXArray.ones([experts, inputs], dtype: .bfloat16)
        let geo = MACaQSwitchGeometry(experts: experts, outputs: outputs, inputs: inputs)
        var lvSpec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
        lvSpec.levels = true
        lvSpec.hasBias = true
        var vqSpec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
        vqSpec.codebookSize = 16
        vqSpec.hasBias = true
        let lvSwitch = MACaQSwitchLinear(
            geometry: geo,
            packed: MACaQPackedWeights(
                weight: stacked([lv.codes, lv.codes], axis: 0), scales: stacked([lv.scales, lv.scales], axis: 0),
                biases: stacked([lv.biases!, lv.biases!], axis: 0), levels: lv.levels),
            bias: bias, preScale: pre, spec: lvSpec)
        let vqSwitch = MACaQSwitchLinear(
            geometry: geo,
            packed: MACaQPackedWeights(
                weight: stacked([vq.codes, vq.codes], axis: 0), scales: stacked([vq.scales, vq.scales], axis: 0),
                codebook: vq.codebook),
            bias: bias, preScale: pre, spec: vqSpec)
        let x = Self.detMatrix(rows: 3, cols: inputs).reshaped(3, 1, inputs).asType(.bfloat16)
        let idx = MLXArray([Int32(0), Int32(-1), Int32(99)])
        for sw in [lvSwitch, vqSwitch] {
            let y = sw(x, idx).asType(.float32)
            eval(y)
            #expect(abs(y[1]).max().item(Float.self) == 0 && abs(y[2]).max().item(Float.self) == 0)
            #expect(abs(y[0]).max().item(Float.self) > 0.1)
        }

        let model = try TinyModel.make(.qwen3)
        let targetPath = try #require(model.namedModules().first(where: { $0.0.contains(".mlp.down_proj") })?.0)
        var badLVBits = MACaQLayerSpec(bits: 2, groupSize: 32, mode: .affine, hadamardBlock: 32)
        badLVBits.levels = true
        var badLVMode = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .mxfp4, hadamardBlock: 32)
        badLVMode.levels = true
        var badVQMode = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .mxfp4, hadamardBlock: 32)
        badVQMode.codebookSize = 16
        for bad in [badLVBits, badLVMode, badVQMode] {
            #expect(throws: BasaltError.self) { try MACaQNativeLoader.install([targetPath: bad], in: model) }
        }
        try MACaQNativeLoader.install(["language_model.\(targetPath)": vqSpec], in: model)
        #expect(model.namedModules().first(where: { $0.0 == targetPath })?.1 is MACaQQuantizedLinear)
    }
}

extension MACaQCodebookTests {
    @Test("MACaQ CLI/Converter knob validation, draft zero-dequant clamping, deterministic VQ detection, and DiT symlink sidecars (#929, #546)")
    func validationDeterministicDetectAndDiTSymlinks() async throws {
        for badArgs in [
            ["src", "--out", "/tmp/x", "--experimental-macaq", "vq:4096:64", "--pv-tune"],
            ["src", "--out", "/tmp/x", "--experimental-macaq", "lv:4:64", "--pv-tune"],
            ["src", "--out", "/tmp/x", "--to", "macaq-vq:4096:64", "--macaq-block", "17"],
            ["src", "--out", "/tmp/x", "--to", "macaq-lv:4:64", "--macaq-alpha", "2.0"],
        ] {
            #expect(throws: (any Error).self) { _ = try ConvertSubcommand.parse(badArgs) }
        }
        let tmpRoot = FileManager.default.temporaryDirectory.appending(path: "macaq-r3-audit-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpRoot) }
        var badReq = ModelConversionRequest(source: tmpRoot.path, outputId: "local/bad", target: .macaqLearnedLevels(groupSize: 64), stream: false)
        badReq.hadamardBlock = 17
        await #expect(throws: (any Error).self) {
            _ = try await UniversalModelConverter.convertToDirectory(request: badReq, sourceURL: tmpRoot, outputURL: tmpRoot.appending(component: "out")) { _ in }
        }

        var draft = ConversionDraft(sourceId: "goodmai/demo", sourceBytes: 1000)
        draft.adapterRepoId = "org/lora"
        draft.adapterMergeMode = .zeroDequant
        draft.family = .macaqVectorCodebook
        draft.vqCodebookSize = 4
        let clamped = draft.clampingBits()
        #expect(clamped.vqCodebookSize == 16 && clamped.adapterMergeMode == .auto)

        let detDir = tmpRoot.appending(component: "det-vq")
        try FileManager.default.createDirectory(at: detDir, withIntermediateDirectories: true)
        let cfg: [String: Any] = [
            "model_type": "qwen3",
            "macaq_quantization": [
                "version": 1, "alpha": 0.75,
                "modules": [
                    "a_small": ["bits": 4, "group_size": 64, "mode": "affine", "hadamard_block": 64, "codebook_size": 1024],
                    "z_large": ["bits": 4, "group_size": 64, "mode": "affine", "hadamard_block": 64, "codebook_size": 65536],
                ],
            ],
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: detDir.appending(component: "config.json"))
        #expect(try UniversalSourceReader.detect(at: detDir).format == "macaq-vq:65536:64")

        let ditSrc = tmpRoot.appending(component: "dit-src")
        let ditOut = tmpRoot.appending(component: "dit-out")
        let blobDir = tmpRoot.appending(component: "blobs")
        try FileManager.default.createDirectory(at: ditSrc, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: blobDir, withIntermediateDirectories: true)
        let blob = blobDir.appending(component: "abcdef0123456789")
        try Data(#"{"_class_name":"FluxPipeline"}"#.utf8).write(to: blob)
        try FileManager.default.createSymbolicLink(at: ditSrc.appending(component: "model_index.json"), withDestinationURL: blob)
        try Data(#"{"model_type":"flux_klein"}"#.utf8).write(to: ditSrc.appending(component: "config.json"))
        try save(arrays: ["blocks.0.proj.weight": Self.detMatrix(rows: 32, cols: 64)], url: ditSrc.appending(component: "model.safetensors"))
        _ = try DiTBlockQuantizer.convertMACaQDirectory(source: ditSrc, output: ditOut, targetMode: .affine(bits: 4, groupSize: 32), hadamardBlock: 32)
        #expect(FileManager.default.fileExists(atPath: ditOut.appending(component: "model_index.json").path))
    }
}
