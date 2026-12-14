@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Static W4A8 kernel, calibration & loader", .serialized)
struct StaticW4A8LinearTests {
    private static func deterministicFloats(count: Int, scale: Float = 0.75, seed: UInt64 = 0x9E3779B97F4A7C15) -> [Float] {
        var state = seed
        var out = [Float](repeating: 0, count: count)
        for i in 0 ..< count {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            let unit = Float((state >> 40) & 0xFFFF) / 65535.0
            out[i] = (unit * 2.0 - 1.0) * scale
        }
        return out
    }

    private static func cpuStaticW4A8Reference(
        x: MLXArray,
        layer: QuantizedLinear,
        actScales: MLXArray,
        granularity: QATActivationGranularity,
        groupSize: Int
    ) -> [Float] {
        let k = x.dim(-1)
        let rows = x.size / k
        let nOut = layer.shape.0
        let xHost = x.reshaped(rows, k).asType(.float32).asArray(Float.self)
        let sHost = actScales.asType(.float32).asArray(Float.self)
        let wHost = dequantized(
            layer.weight, scales: layer.scales, biases: layer.biases,
            groupSize: layer.groupSize, bits: layer.bits, mode: layer.mode, dtype: .float32
        ).asArray(Float.self)
        let bHost = layer.bias?.asType(.float32).asArray(Float.self)
        var out = [Float](repeating: 0, count: rows * nOut)
        for r in 0 ..< rows {
            for n in 0 ..< nOut {
                var acc: Float = 0
                for col in 0 ..< k {
                    let sc: Float = switch granularity {
                    case .perTensor: sHost[0]
                    case .perChannel: sHost[col]
                    case .perGroup: sHost[col / groupSize]
                    }
                    let xq = BasaltMetalSubstrate.cpuFP8E4M3QuantDequant(xHost[r * k + col], scale: sc)
                    acc += xq * wHost[n * k + col]
                }
                if let bHost { acc += bHost[n] }
                out[r * nOut + n] = acc
            }
        }
        return out
    }

    private static func makeDenseTinyQwen3Directory(at denseDir: URL) throws {
        try FileManager.default.createDirectory(at: denseDir, withIntermediateDirectories: true)
        let model = try TinyModel.make(.qwen3Small)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: flat, url: denseDir.appending(component: "model.safetensors"))
        var cfg = try JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen3Small.config.utf8)) as! [String: Any]
        cfg["model_type"] = "qwen3"
        try JSONSerialization.data(withJSONObject: cfg).write(to: denseDir.appending(component: "config.json"))
        try Data(#"{"tokenizer_class": "LlamaTokenizerFast", "legacy": false}"#.utf8)
            .write(to: denseDir.appending(component: "tokenizer_config.json"))
        try Data(#"{"model": {"type": "BPE", "vocab": {"<unk>": 0, "a": 1, "b": 2, "ab": 3, " ": 4}, "merges": ["a b"], "unk_token": "<unk>"}, "added_tokens": []}"#.utf8)
            .write(to: denseDir.appending(component: "tokenizer.json"))
    }

    @Test("QATStaticActivationSpec validates granularities and refuses invalid shapes or scales")
    func specValidationAndRefusals() throws {
        let ch = QATStaticActivationSpec(granularity: .perChannel, groupSize: 32, activationBits: 8)
        try ch.validateShape([128], inputs: 128)
        #expect(throws: BasaltError.self) { try ch.validateShape([64], inputs: 128) }
        #expect(throws: BasaltError.self) {
            try QATStaticActivationSpec(granularity: .perTensor, groupSize: 32, activationBits: 4).validate()
        }
        #expect(throws: BasaltError.self) {
            try QATStaticActivationSpec(granularity: .perGroup, groupSize: 16, activationBits: 8).validate()
        }
        let grp = QATStaticActivationSpec(granularity: .perGroup, groupSize: 64, activationBits: 8)
        try grp.validateShape([4], inputs: 256)
        #expect(try QATStaticActivationSpec.inferredGranularity(shape: [1], inputs: 256).granularity == .perTensor)
        #expect(try QATStaticActivationSpec.inferredGranularity(shape: [256], inputs: 256).granularity == .perChannel)
        #expect(try QATStaticActivationSpec.inferredGranularity(shape: [4], inputs: 256).granularity == .perGroup)
        #expect(throws: BasaltError.self) { try QATStaticActivationSpec.validateScaleValues([]) }
        #expect(throws: BasaltError.self) { try QATStaticActivationSpec.validateScaleValues([1.0, 0.0]) }
        #expect(throws: BasaltError.self) { try QATStaticActivationSpec.validateScaleValues([1.0, .nan]) }
        #expect(throws: BasaltError.self) { try QATStaticActivationSpec.validateScaleValues([1.0, .infinity]) }
    }

    @Test(
        "StaticW4A8Matmul matches CPU FP8 E4M3 reference across granularities, bit widths, dtypes, and MTILEs",
        arguments: [
            (QATActivationGranularity.perTensor, 4, 32, DType.float16, 1, false),
            (QATActivationGranularity.perChannel, 4, 128, DType.bfloat16, 2, true),
            (QATActivationGranularity.perChannel, 4, 32, DType.bfloat16, 4, true),
            (QATActivationGranularity.perGroup, 4, 64, DType.float32, 8, false),
            (QATActivationGranularity.perChannel, 8, 64, DType.bfloat16, 16, true),
        ]
    )
    func metalKernelMatchesCPUReference(
        granularity: QATActivationGranularity,
        bits: Int,
        groupSize: Int,
        dtype: DType,
        rows: Int,
        withBias: Bool
    ) throws {
        let inputs = 128
        let outputs = 64
        let denseW = MLXArray(Self.deterministicFloats(count: outputs * inputs, scale: 0.5, seed: 0x11), [outputs, inputs])
            .asType(dtype == .float32 ? .float32 : .bfloat16)
        let bias = withBias
            ? MLXArray(Self.deterministicFloats(count: outputs, scale: 0.25, seed: 0x22), [outputs]).asType(dtype)
            : nil
        let linear = Linear(weight: denseW, bias: bias)
        let qLinear = QuantizedLinear(linear, groupSize: groupSize, bits: bits, mode: .affine)
        let x = MLXArray(Self.deterministicFloats(count: rows * inputs, scale: 3.0, seed: 0x33), [rows, inputs]).asType(dtype)

        let scaleCount: Int = switch granularity {
        case .perTensor: 1
        case .perChannel: inputs
        case .perGroup: inputs / groupSize
        }
        let rawScales = Self.deterministicFloats(count: scaleCount, scale: 0.005, seed: 0x44).map { abs($0) + 0.004 }
        let actScales = MLXArray(rawScales, [scaleCount]).asType(.float32)

        let staticLayer = StaticW4A8Linear(replacing: qLinear, actScales: actScales)
        try staticLayer.validateActScales()
        #expect(StaticW4A8Matmul.supports(x, layer: staticLayer, actScales: actScales))

        let actual = staticLayer(x)
        eval(actual)
        #expect(actual.shape == [rows, outputs])
        #expect(actual.dtype == dtype)

        let actualHost = actual.asType(.float32).asArray(Float.self)
        let refHost = Self.cpuStaticW4A8Reference(
            x: x, layer: qLinear, actScales: actScales, granularity: granularity, groupSize: groupSize)
        var maxErr: Float = 0
        for i in 0 ..< actualHost.count {
            #expect(actualHost[i].isFinite)
            maxErr = max(maxErr, abs(actualHost[i] - refHost[i]))
        }
        let tol: Float = dtype == .float32 ? 1e-3 : 0.25
        #expect(maxErr < tol, "maxErr=\(maxErr) exceeded tol=\(tol)")
    }

    @Test("StaticW4A8Linear rejects corrupt scales on validation and executes fallback without NaN")
    func validationAndFallbackSafety() throws {
        let qLinear = QuantizedLinear(
            Linear(weight: MLXArray(Self.deterministicFloats(count: 32 * 64), [32, 64]).asType(.bfloat16)),
            groupSize: 32, bits: 4, mode: .affine)
        let missing = StaticW4A8Linear(replacing: qLinear, actScales: nil)
        #expect(throws: BasaltError.self) { try missing.validateActScales() }

        let zero = StaticW4A8Linear(replacing: qLinear, actScales: MLXArray([Float](repeating: 0, count: 64)))
        #expect(throws: BasaltError.self) { try zero.validateActScales() }

        let wrongShape = StaticW4A8Linear(replacing: qLinear, actScales: MLXArray([Float](repeating: 0.01, count: 7)))
        #expect(throws: BasaltError.self) { try wrongShape.validateActScales() }

        let x = MLXArray(Self.deterministicFloats(count: 2 * 64), [2, 64]).asType(.bfloat16)
        let out = wrongShape(x)
        eval(out)
        #expect(out.shape == [2, 32])
        let outFinite = out.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite }
        #expect(outFinite)
    }
}

extension StaticW4A8LinearTests {
    @Test("QAT w4a8 conversion exports static act_scales, loads via StaticW4A8NativeLoader, passes ModelDeepCheck, and round-trips to BF16")
    func qatW4A8EndToEndLoadInspectAndRoundTrip() async throws {
        let rootDir = FileManager.default.temporaryDirectory.appending(path: "static-w4a8-\(UUID().uuidString)")
        let denseDir = rootDir.appending(component: "dense")
        let outDir = rootDir.appending(component: "w4a8")
        let bf16Dir = rootDir.appending(component: "bf16")
        defer { try? FileManager.default.removeItem(at: rootDir) }

        try Self.makeDenseTinyQwen3Directory(at: denseDir)
        var req = ModelConversionRequest(source: denseDir.path, outputId: "local/w4a8", target: .affine(bits: 4, groupSize: 32), stream: false)
        req.qatRefine = true
        req.qatSteps = 2
        req.qatLoss = .forwardKL
        req.qatActMode = .w4a8
        req.calibrationText = String(repeating: "ab a b ab ", count: 48)
        _ = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: denseDir, outputURL: outDir) { _ in }

        let manifest = try #require(try StaticW4A8NativeLoader.manifest(in: outDir))
        #expect(manifest.granularity == .perChannel)
        #expect(manifest.activationBits == 8)
        let actKeys = StaticW4A8NativeLoader.actScaleKeys(in: outDir)
        #expect(!actKeys.isEmpty)

        let detected = try UniversalSourceReader.detect(at: outDir)
        #expect(detected.format == "qat-static-w4a8:4:32")
        #expect(detected.requiresCanonicalDecode)

        let container = try #require(
            try await StaticW4A8NativeLoader.loadContainer(from: outDir, tokenizerLoader: DefaultTokenizerLoader()))
        let checkResult: (Int, [Float]) = await container.performEvaluating(nonSendable: ()) { ctx, _ in
            let staticCount = ctx.model.leafModules().flattened().filter { $0.1 is StaticW4A8Linear }.count
            let tokens = MLXArray([Int32(1), Int32(2), Int32(3), Int32(4)])[.newAxis]
            let logits = ctx.model(LMInput.Text(tokens: tokens), cache: nil, state: nil).logits[0].asType(.float32)
            eval(logits)
            return (staticCount, logits.asArray(Float.self))
        }
        #expect(checkResult.0 > 0)
        let logitsFinite = checkResult.1.allSatisfy { $0.isFinite }
        #expect(logitsFinite)

        let cfgData = try Data(contentsOf: outDir.appending(component: "config.json"))
        let shardURL = outDir.appending(component: "model.safetensors")
        let shardSize = (try FileManager.default.attributesOfItem(atPath: shardURL.path)[.size] as? Int64) ?? 0
        guard case .success(let header) = ModelInspector.readSafetensors(at: shardURL, fileSize: shardSize) else {
            Issue.record("missing safetensors header")
            return
        }
        let deepIssues = await ModelDeepCheck.loadProblems(configuration: cfgData, tensors: header.tensors, metadata: header.metadata)
        #expect(deepIssues.isEmpty, "unexpected ModelDeepCheck issues: \(deepIssues)")

        let engine = MLXInferenceEngine(.conversion)
        defer { await engine.unload() }
        try await engine.load(modelPath: outDir.path)
        let loaded = try #require(await engine.container)
        let loadedStaticCount: Int = await loaded.perform { $0.model.leafModules().flattened().filter { $0.1 is StaticW4A8Linear }.count }
        #expect(loadedStaticCount == checkResult.0)

        let rtReq = ModelConversionRequest(source: outDir.path, outputId: "local/rt", target: .denseBF16, stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: rtReq, sourceURL: outDir, outputURL: bf16Dir) { _ in }
        #expect(StaticW4A8NativeLoader.actScaleKeys(in: bf16Dir).isEmpty)
        let rtCfgData = try Data(contentsOf: bf16Dir.appending(component: "config.json"))
        let rtCfg = try JSONSerialization.jsonObject(with: rtCfgData) as! [String: Any]
        #expect(rtCfg[StaticW4A8NativeLoader.configKey] == nil)
    }

    @Test("StaticW4A8NativeLoader refuses tampered zero act_scales")
    func loaderRefusesCorruptActScales() async throws {
        let rootDir = FileManager.default.temporaryDirectory.appending(path: "bad-w4a8-\(UUID().uuidString)")
        let denseDir = rootDir.appending(component: "dense")
        let outDir = rootDir.appending(component: "w4a8")
        defer { try? FileManager.default.removeItem(at: rootDir) }

        try Self.makeDenseTinyQwen3Directory(at: denseDir)
        var req = ModelConversionRequest(source: denseDir.path, outputId: "local/w4a8-bad", target: .affine(bits: 4, groupSize: 32), stream: false)
        req.qatRefine = true
        req.qatSteps = 2
        req.qatActMode = .w4a8
        req.calibrationText = String(repeating: "ab a b ab ", count: 48)
        _ = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: denseDir, outputURL: outDir) { _ in }

        let shard = outDir.appending(component: "model.safetensors")
        var arrays = try loadArrays(url: shard)
        let targetKey = try #require(arrays.keys.sorted().first(where: { $0.hasSuffix(".act_scales") }))
        arrays[targetKey] = MLXArray.zeros(arrays[targetKey]!.shape, dtype: .float32)
        eval(arrays[targetKey]!)
        try save(arrays: arrays, metadata: ["format": "mlx"], url: shard)

        await #expect(throws: BasaltError.self) {
            _ = try await StaticW4A8NativeLoader.loadContainer(from: outDir, tokenizerLoader: DefaultTokenizerLoader())
        }
    }
}
