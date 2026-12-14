import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum VideoDiTCheckpointCompat {
    package static let supportedModelTypes: Set<String> = [
        "video_dit",
        "wan_video_dit",
        "ltx2_video",
        "ltx_video",
        "ltx_2_5_av",
        "ltx-2.5",
        "ltx_2_5",
        "ltx2.5",
        "ltx-2.5-av",
        "ltx_2_5_av_dit",
        "kandinsky_cross_dit",
        "moe_video_dit",
        "hunyuan_video",
        "cogvideox",
        "mochi_video",
        "sana_video",
    ]

    package static func isVideoDiTDirectory(_ directory: URL) -> Bool {
        for cfgURL in [directory.appending(component: "config.json"), directory.appending(path: "transformer/config.json")] {
            if let data = try? Data(contentsOf: cfgURL),
               let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] {
                if ViduS3Scope.isViduS3(identifier: directory.lastPathComponent, configJSON: json) { return false }
                if (json["video_dit"] as? Bool) == true { return true }
                if let modelType = (json["model_type"] as? String)?.lowercased(),
                   supportedModelTypes.contains(modelType) {
                    return true
                }
            }
        }
        return LTX25ComponentLayout.discover(in: directory).isLTX25Layout
    }

    package static func loadWeightsIfPresent(in directory: URL, into module: CausalVideoDiTModule) throws(BasaltError) {
        let layout = LTX25ComponentLayout.discover(in: directory)
        let files = layout.transformerFiles
        guard !files.isEmpty else { return }
        let weightDir = files[0].deletingLastPathComponent()
        let rawTensors = try loadShardTensors(files, directory: directory)
        try installQuantizersIfPresent(
            weightDir: weightDir,
            rootDir: directory,
            rawTensors: rawTensors,
            into: module,
            mapPath: LTX25CheckpointSanitizer.mapCausalModulePath
        )
        let existing = Dictionary(uniqueKeysWithValues: module.parameters().flattened())
        let sanitized = LTX25CheckpointSanitizer.sanitizeForCausalVideoDiT(rawTensors, expected: existing)
        if !sanitized.isEmpty {
            module.update(parameters: ModuleParameters.unflattened(Array(sanitized)))
        }
        eval(module)
    }

    package static func loadWeightsIfPresent(in directory: URL, into module: LTX25AVDiTModel) throws(BasaltError) {
        let layout = LTX25ComponentLayout.discover(in: directory)
        let files = layout.transformerFiles
        guard !files.isEmpty else { return }
        let weightDir = files[0].deletingLastPathComponent()
        let rawTensors = try loadShardTensors(files, directory: directory)
        try installQuantizersIfPresent(
            weightDir: weightDir,
            rootDir: directory,
            rawTensors: rawTensors,
            into: module,
            mapPath: LTX25CheckpointSanitizer.mapAVDiTModulePath
        )
        let sanitized = module.sanitize(weights: rawTensors)
        if !sanitized.isEmpty {
            module.update(parameters: ModuleParameters.unflattened(Array(sanitized)))
        }
        eval(module)
    }

    private static func loadShardTensors(_ files: [URL], directory: URL) throws(BasaltError) -> [String: MLXArray] {
        do {
            var rawTensors: [String: MLXArray] = [:]
            for file in files {
                for (key, value) in try MLX.loadArrays(url: file) {
                    rawTensors[key] = value
                }
            }
            return rawTensors
        } catch {
            throw .weightsCorrupted(path: directory.path, reason: error.localizedDescription)
        }
    }

    private static func installQuantizersIfPresent(
        weightDir: URL,
        rootDir: URL,
        rawTensors: [String: MLXArray],
        into module: Module,
        mapPath: (String) -> String
    ) throws(BasaltError) {
        let macaq: MACaQNativeLoader.Manifest?
        if let local = try MACaQNativeLoader.manifest(in: weightDir) {
            macaq = local
        } else {
            macaq = try MACaQNativeLoader.manifest(in: rootDir)
        }
        if let macaq {
            let filtered = filterMACaQModules(macaq.modules, rawTensors: rawTensors, into: module, mapPath: mapPath)
            if !filtered.isEmpty {
                try MACaQNativeLoader.install(filtered, in: module)
            }
        } else if let qtip = QTIPNativeLoader.manifest(in: weightDir) ?? QTIPNativeLoader.manifest(in: rootDir) {
            try QTIPNativeLoader.install(qtip, in: module)
        } else {
            LTX25CheckpointSanitizer.installStandardQuantizedIfPresent(in: [weightDir, rootDir], module: module)
        }
    }

    private static func filterMACaQModules(
        _ rawModules: [String: MACaQLayerSpec],
        rawTensors: [String: MLXArray],
        into module: Module,
        mapPath: (String) -> String
    ) -> [String: MACaQLayerSpec] {
        let named = Dictionary(module.namedModules(), uniquingKeysWith: { first, _ in first })
        var filtered: [String: MACaQLayerSpec] = [:]
        for (rawPath, spec) in rawModules.sorted(by: { $0.key < $1.key }) {
            let resolvedPath = named[rawPath] != nil ? rawPath : mapPath(rawPath)
            guard filtered[resolvedPath] == nil,
                  let target = named[resolvedPath],
                  isCompatibleMACaQTarget(target, rawPath: rawPath, resolvedPath: resolvedPath, spec: spec, rawTensors: rawTensors) else {
                continue
            }
            filtered[resolvedPath] = spec
        }
        return filtered
    }

    private static func isCompatibleMACaQTarget(
        _ target: Module,
        rawPath: String,
        resolvedPath: String,
        spec: MACaQLayerSpec,
        rawTensors: [String: MLXArray]
    ) -> Bool {
        guard spec.hadamardBlock > 0, spec.groupSize > 0 else { return false }
        if let linear = target as? Linear, !(linear is any Quantized) {
            let (outF, inF) = linear.shape
            guard inF.isMultiple(of: spec.hadamardBlock), inF.isMultiple(of: spec.groupSize) else { return false }
            if let packed = rawTensors["\(rawPath).weight"] ?? rawTensors["\(resolvedPath).weight"] {
                return packed.shape == [outF, (inF * spec.bits) / 32]
            }
            return true
        }
        if let sw = target as? SwitchLinear, !(sw is any Quantized) {
            let inDim = sw.parameters().flattened().first(where: { $0.0 == "weight" })?.1.dim(-1) ?? 0
            return inDim > 0 && inDim.isMultiple(of: spec.hadamardBlock) && inDim.isMultiple(of: spec.groupSize)
        }
        return false
    }

    static func safetensorsFiles(in directory: URL) -> [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension == "safetensors" && !$0.lastPathComponent.hasPrefix(".") }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }
}

extension VideoDiTCheckpointCompat {
    package static func convertCalibrated(
        request: ModelConversionRequest,
        workingSource: URL,
        outputURL: URL,
        onProgress: @escaping @Sendable (BasaltCore::ModelConversionProgress) -> Void
    ) throws -> (shards: Int, bytesAfter: Int64) {
        let (_, cfg) = try VideoDiTConfig.load(from: workingSource, identifier: request.source)
        let module = CausalVideoDiTModule(config: cfg)
        try loadWeightsIfPresent(in: workingSource, into: module)
        switch request.target {
        case .macaqMXFP4:
            return try convertToMACaQ(
                module: module, mode: .mxfp4, request: request, source: workingSource, output: outputURL, onProgress: onProgress
            )
        case .macaqAffine(let bits, let groupSize):
            return try convertToMACaQ(
                module: module, mode: .affine(bits: bits, groupSize: groupSize),
                request: request, source: workingSource, output: outputURL, onProgress: onProgress)
        case .macaqLearnedLevels(let groupSize):
            return try convertToMACaQ(
                module: module, mode: .learnedLevels(groupSize: groupSize),
                request: request, source: workingSource, output: outputURL, onProgress: onProgress)
        case .macaqVectorCodebook(let cbSize, let groupSize):
            return try convertToMACaQ(
                module: module, mode: .vectorCodebook(codebookSize: cbSize, groupSize: groupSize),
                request: request, source: workingSource, output: outputURL, onProgress: onProgress)
        case .qtip(let bpw), .qtipBudget(let bpw), .gsqRCO(let bpw):
            let resolvedBPW = QTIPRate(bpw: bpw) != nil ? bpw : 2.0
            return try convertToQTIP(
                module: module, bpw: resolvedBPW, source: workingSource, output: outputURL, onProgress: onProgress
            )
        default:
            throw BasaltError.invalidRequestStructure(details: "video-dit convert: unsupported calibrated target \(request.target.specString)")
        }
    }

    private static func convertToMACaQ(
        module: CausalVideoDiTModule,
        mode: MACaQTargetMode,
        request: ModelConversionRequest,
        source: URL,
        output: URL,
        onProgress: @escaping @Sendable (BasaltCore::ModelConversionProgress) -> Void
    ) throws -> (shards: Int, bytesAfter: Int64) {
        let align = max(mode.groupSize, request.hadamardBlock ?? 32)
        let hadamard = request.hadamardBlock ?? 32
        let alpha = request.alpha ?? 0.5
        var manifest: [String: MACaQLayerSpec] = [:]
        for (path, sub) in module.namedModules() {
            guard let lin = denseLinear(from: sub),
                  lin.shape.1.isMultiple(of: align) else { continue }
            let built = try quantizeLinearToMACaQ(lin, mode: mode, hadamardBlock: hadamard, alpha: alpha)
            try PVTuner.swapModule(path, with: built.layer, in: module)
            manifest[path] = built.spec
        }
        onProgress(.init(phase: "quantizing", completed: 2, total: 4, message: "MACaQ quantized \(manifest.count) Video DiT layer(s)"))
        let written = try MACaQRefiner.writeMACaQDirectory(
            model: module, manifest: manifest, alpha: alpha, source: source, output: output
        )
        return (written.shards, Int64(written.bytes))
    }
}

extension VideoDiTCheckpointCompat {
    fileprivate static func quantizeLinearToMACaQ(
        _ linear: Linear,
        mode: MACaQTargetMode,
        hadamardBlock: Int,
        alpha: Float
    ) throws -> (layer: MACaQQuantizedLinear, spec: MACaQLayerSpec) {
        let dense = linear.weight.asType(.float32)
        let inF = dense.dim(1)
        let rawH = eye(inF, dtype: .float32)
        let pre = MACaQMath.balancePreScale(weight: dense, meanSquareActivation: diagonal(rawH), alpha: alpha).asType(.bfloat16)
        eval(pre)
        let frame = MACaQMath.transformFrame(weight: dense, hessian: rawH, preScale: pre, blockSize: hadamardBlock, ridge: 1e-4)
        let packed: MACaQPackedWeights
        switch mode {
        case .mxfp4:
            let scr = MACaQMath.screenMXFP4Exponents(weight: frame.weight, hessianDiag: diagonal(frame.hessian))
            var grid = MACaQGridState(
                codes: scr.sidx, scaleElem: scr.scaleElem, biasElem: nil,
                levelTable: MLXArray(MACaQMath.mxfp4SignedLevels), maxLevel: 14
            )
            _ = MACaQMath.flipRefine(state: &grid, targetWeight: frame.weight, hessian: frame.hessian, maxIterations: 2)
            let pk = MACaQMath.packMXFP4(sidx: grid.codes, e8m0: scr.e8m0)
            packed = MACaQPackedWeights(weight: pk.weight, scales: pk.scales, biases: nil)
        case .affine(let bits, let groupSize):
            let (wq, sc, bi) = MLX.quantized(frame.weight.asType(.bfloat16), groupSize: groupSize, bits: bits, mode: .affine)
            packed = MACaQPackedWeights(weight: wq, scales: sc, biases: bi)
        case .learnedLevels(let groupSize):
            packed = LearnedLevelsMetal.quantizeWithFlipRefine(frame: frame, groupSize: groupSize, maxIters: 2).packed
        case .vectorCodebook(let cbSize, let groupSize):
            packed = VectorCodebookMetal.quantizeWithPVPolish(
                frame: frame, groupSize: groupSize, codebookSize: cbSize, pvPolishSteps: 2).packed
        }
        var spec = MACaQLayerSpec(bits: mode.bits, groupSize: mode.groupSize, mode: mode.quantizationMode, hadamardBlock: hadamardBlock)
        spec.scaleDType = "\(packed.scales.dtype)"
        spec.hasBias = linear.bias != nil
        if packed.levels != nil { spec.levels = true }
        if let cb = packed.codebook { spec.codebookSize = cb.dim(0) }
        let qLayer = MACaQQuantizedLinear(packed: packed, bias: linear.bias, preScale: pre, spec: spec)
        eval(qLayer)
        return (qLayer, spec)
    }

    private static func convertToQTIP(
        module: CausalVideoDiTModule,
        bpw: Double,
        source: URL,
        output: URL,
        onProgress: @escaping @Sendable (BasaltCore::ModelConversionProgress) -> Void
    ) throws -> (shards: Int, bytesAfter: Int64) {
        guard let rate = QTIPRate(bpw: bpw) else {
            throw BasaltError.invalidRequestStructure(details: "video-dit qtip: invalid bpw \(bpw)")
        }
        let seed: UInt64 = 0x5170_2026
        let tlut = MLXArray(QTIPCodebook.baseLUTValues(rate: rate), [512, 2]).asType(.float16)
        eval(tlut)
        var entries: [String: QTIPNativeLoader.LayerEntry] = [:]
        for (path, sub) in module.namedModules() {
            guard let lin = denseLinear(from: sub) else { continue }
            let (outF, inF) = lin.shape
            let inKey = QTIPQuantizer.sharedInputGroupKey(path: path, inFeatures: inF, sharedMoERHT: false)
            let outKey = QTIPQuantizer.sharedOutputKey(path: path, sharedMoERHT: false)
            guard let rhtIn = KroneckerRHT(dimension: inF, seed: QTIPQuantizer.hashString(inKey, seed: seed)),
                  let rhtOut = KroneckerRHT(dimension: outF, seed: QTIPQuantizer.hashString(outKey, seed: seed)) else {
                continue
            }
            let spec = QTIPLayerSpec(rate: rate, rhtIn: rhtIn, rhtOut: rhtOut)
            let qLayer = QTIPQuantizer.quantizeMatrix(
                weight: lin.weight.asType(.float32), bias: lin.bias, spec: spec, choleskyFactors: nil, tlut: tlut
            )
            eval(qLayer)
            try PVTuner.swapModule(path, with: qLayer, in: module)
            entries[path] = QTIPNativeLoader.LayerEntry(outFeatures: outF, inFeatures: inF, hasBias: lin.bias != nil, bpw: rate.bpw)
        }
        onProgress(.init(phase: "quantizing", completed: 2, total: 4, message: "QTIP quantized \(entries.count) Video DiT layer(s)"))
        return try writeQTIPVideoDirectory(module: module, rate: rate, seed: seed, entries: entries, source: source, output: output)
    }

    private static func writeQTIPVideoDirectory(
        module: CausalVideoDiTModule,
        rate: QTIPRate,
        seed: UInt64,
        entries: [String: QTIPNativeLoader.LayerEntry],
        source: URL,
        output: URL
    ) throws -> (shards: Int, bytesAfter: Int64) {
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        var writer = ShardWriter(directory: output, maxBytes: 4_500_000_000, metadata: ["format": "mlx"])
        var bytesAfter: Int64 = 0
        for (key, arr) in module.parameters().flattened().sorted(by: { $0.0 < $1.0 }) {
            bytesAfter += Int64(arr.nbytes)
            try writer.add([key: arr])
        }
        let shards = try writer.finish()
        let cfgURL = source.appending(component: "config.json")
        var cfg = (try? JSONSerialization.jsonObject(with: Data(contentsOf: cfgURL)) as? [String: Any]) ?? [:]
        cfg.removeValue(forKey: "quantization")
        cfg.removeValue(forKey: "quantization_config")
        let manifest = QTIPNativeLoader.Manifest(bpw: rate.bpw, seed: seed, layers: entries, sharedMoERHT: false)
        cfg["qtip_quantization"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(manifest))
        try JSONSerialization.data(withJSONObject: cfg, options: [.prettyPrinted, .sortedKeys])
            .write(to: output.appending(component: "config.json"))
        return (shards, bytesAfter)
    }
}

private extension VideoDiTCheckpointCompat {
    static func denseLinear(from sub: Module) -> Linear? {
        if type(of: sub) == Linear.self, let lin = sub as? Linear {
            return lin
        }
        if let mac = sub as? MACaQQuantizedLinear {
            let deq = mac.unrotatedDenseWeight()
            eval(deq)
            return Linear(weight: deq, bias: mac.bias)
        }
        if let ql = sub as? QuantizedLinear {
            let q = BaseConfiguration.Quantization(groupSize: ql.groupSize, bits: ql.bits, mode: ql.mode)
            let deq = UniversalSourceReader.dequantizeWithGlobalScale(
                ql.weight, scales: ql.scales, biases: ql.biases,
                globalScale: ql.globalScale, quantization: q, dtype: .float32)
            eval(deq)
            return Linear(weight: deq, bias: ql.bias)
        }
        return nil
    }
}

extension VideoDiTCheckpointCompat {
    package static func exportCanonicalDense(
        from source: URL,
        to output: URL,
        dtype: DType,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        let (_, cfg) = try VideoDiTConfig.load(from: source, identifier: source.lastPathComponent)
        let module = CausalVideoDiTModule(config: cfg)
        try loadWeightsIfPresent(in: source, into: module)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let cfgURL = source.appending(component: "config.json")
        var json = (try JSONSerialization.jsonObject(with: Data(contentsOf: cfgURL)) as? [String: Any]) ?? [:]
        for key in UniversalSourceReader.customConfigKeys { json[key] = nil }
        json["torch_dtype"] = dtype == .float16 ? "float16" : "bfloat16"
        try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
            .write(to: output.appending(component: "config.json"))
        var writer = ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(UniversalSourceReader.directoryWeightBytes(source))
        var handled: Set<String> = []
        for (path, sub) in module.namedModules() {
            guard let decoded = UniversalSourceReader.decodeModule(path: path, module: sub, dtype: dtype, handledKeys: &handled) else {
                continue
            }
            summary.tensors += decoded.count
            summary.outputTensors += decoded.count
            summary.bytesAfter += decoded.values.reduce(0) { $0 + $1.nbytes }
            try writer.add(decoded)
        }
        for (paramKey, arr) in module.parameters().flattened() where !handled.contains(paramKey) {
            let casted = arr.dtype.isFloatingPoint ? arr.asType(dtype) : arr
            eval(casted)
            summary.tensors += 1
            summary.outputTensors += 1
            summary.bytesAfter += casted.nbytes
            try writer.add([paramKey: casted])
        }
        summary.shards = try writer.finish()
        onStep?("canonical Video DiT decode wrote \(summary.outputTensors) tensor(s)")
        return summary
    }

    package static func pvTuneDirectory(
        output: URL,
        teacher: URL,
        onProgress: @escaping @Sendable (BasaltCore::ModelConversionProgress) -> Void
    ) throws -> ModelConversionPVSummary {
        let (_, cfg) = try VideoDiTConfig.load(from: teacher, identifier: teacher.lastPathComponent)
        let teacherMod = CausalVideoDiTModule(config: cfg)
        try loadWeightsIfPresent(in: teacher, into: teacherMod)
        let studentMod = CausalVideoDiTModule(config: cfg)
        try loadWeightsIfPresent(in: output, into: studentMod)

        let noise = PhasedVideoRunnerActor.makeInitialNoise(seed: 0xC0FFEE, seqLen: 16, channels: cfg.latentChannels)
        let cond = PhasedVideoRunnerActor.makeInitialNoise(seed: 0xBAD5EED, seqLen: 1, channels: cfg.hiddenSize).reshaped(1, cfg.hiddenSize)
        let teacherVel = teacherMod.predictVelocity(
            teacherMod.modulatedInput(noise, timestep: 0.5, pooledCond: cond), pooledCond: cond, staWindow: nil
        ).velocity
        eval(teacherVel)

        let lossBefore = velocityDivergence(student: studentMod, noise: noise, cond: cond, target: teacherVel)
        var bestLoss = lossBefore
        var updatedCount = 0
        let evalLoss = { velocityDivergence(student: studentMod, noise: noise, cond: cond, target: teacherVel) }
        for (path, sub) in studentMod.namedModules() {
            if refineContinuousScale(path: path, module: sub, root: studentMod, evalLoss: evalLoss, currentBest: &bestLoss) {
                updatedCount += 1
            }
        }
        _ = try PVTuner.writeTunedShards(from: studentMod, into: output)
        onProgress(.init(
            phase: "pv_tune", completed: 3, total: 4,
            message: "Video DiT PV-Tuning refined \(updatedCount) scale group(s)",
            valKLBefore: Double(lossBefore), valKLCurrent: Double(bestLoss)
        ))
        return ModelConversionPVSummary(
            valKLBefore: Double(lossBefore),
            valKLAfter: Double(bestLoss),
            updatedCodes: updatedCount
        )
    }

    private static func velocityDivergence(
        student: CausalVideoDiTModule,
        noise: MLXArray,
        cond: MLXArray,
        target: MLXArray
    ) -> Float {
        let pred = student.predictVelocity(
            student.modulatedInput(noise, timestep: 0.5, pooledCond: cond), pooledCond: cond, staWindow: nil
        ).velocity
        let diff = pred.asType(.float32) - target.asType(.float32)
        let mse = mean(diff * diff)
        eval(mse)
        let val = mse.item(Float.self)
        return val.isFinite ? max(0.0, val) : 1.0
    }

    private static func refineContinuousScale(
        path: String,
        module: Module,
        root: CausalVideoDiTModule,
        evalLoss: () -> Float,
        currentBest: inout Float
    ) -> Bool {
        let paramName: String
        let original: MLXArray
        if let macaq = module as? MACaQQuantizedLinear {
            paramName = "\(path).pre_scale"
            original = macaq.preScale + MLXArray(Float(0), dtype: macaq.preScale.dtype)
        } else if let qtip = module as? QTIPLinear {
            paramName = "\(path).row_scales"
            original = qtip.rowScales + MLXArray(Float(0), dtype: qtip.rowScales.dtype)
        } else {
            return false
        }
        eval(original)
        var improved = false
        for factor in [Float(0.985), Float(1.015), Float(0.97), Float(1.03)] {
            let candidate = (original.asType(.float32) * factor).asType(original.dtype)
            eval(candidate)
            root.update(parameters: ModuleParameters.unflattened([(paramName, candidate)]))
            let candidateLoss = evalLoss()
            if candidateLoss + 1e-7 < currentBest {
                currentBest = candidateLoss
                improved = true
                return true
            }
        }
        if !improved {
            root.update(parameters: ModuleParameters.unflattened([(paramName, original)]))
        }
        return false
    }
}
