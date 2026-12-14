import BasaltCore
import Foundation
import MLX

package struct UniversalModelConverter: ModelConversionService, Sendable {
    package init() {}

    package static func resolveDirectory(_ spec: String, cacheRoot: URL = ModelCache.root) throws(BasaltError) -> URL {
        let expanded = (spec as NSString).expandingTildeInPath
        if FileManager.default.fileExists(atPath: expanded) {
            return URL(fileURLWithPath: expanded)
        }
        if !spec.hasPrefix("/"), !spec.hasPrefix("."), !spec.hasPrefix("~") {
            if let resolved = ModelCache.resolve(repoId: spec, root: cacheRoot) {
                return resolved
            }
            let folder = cacheRoot.appending(path: "models--" + spec.replacingOccurrences(of: "/", with: "--"))
            let snaps = folder.appending(component: "snapshots")
            if let names = try? FileManager.default.contentsOfDirectory(atPath: snaps.path).filter({ !$0.hasPrefix(".") }).sorted(),
               let last = names.last {
                return snaps.appending(component: last)
            }
        }
        throw .modelNotFound(identifier: spec)
    }

    package static func cacheSnapshotDirectory(for repoId: String, cacheRoot: URL = ModelCache.root) throws(BasaltError) -> URL {
        let parts = repoId.split(separator: "/", omittingEmptySubsequences: false)
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "._-"))
        let valid = parts.count == 2 && parts.allSatisfy { part in
            !part.isEmpty && part != "." && part != ".." && part.unicodeScalars.allSatisfy(allowed.contains)
        }
        guard valid else {
            throw .invalidRequestStructure(details: "convert: output_id '\(repoId)' must be org/name")
        }
        return cacheRoot
            .appending(path: "models--" + repoId.replacingOccurrences(of: "/", with: "--"))
            .appending(component: "snapshots")
            .appending(component: "local")
    }

    package func plan(
        source: String,
        target: QuantizationTarget,
        budgetGB: Double?,
        pvTune: Bool,
        qatRefine: Bool = false,
        cacheRoot: URL = ModelCache.root
    ) async throws -> ModelConversionPlan {
        let srcURL = try Self.resolveDirectory(source, cacheRoot: cacheRoot)
        let detected = try UniversalSourceReader.detect(at: srcURL)
        let srcBPW = max(1.0, detected.effectiveBPW)
        let estBytes: Int64
        if case .mixed = target, let budgetGB, budgetGB > 0 {
            estBytes = Int64(budgetGB * 1_000_000_000)
        } else {
            let isSurgery = if case .tucker3dGaugeRoPE = target { true } else { false }
            let ratio = (target == .gaugeRoPE || isSurgery) ? 1 : target.effectiveBitsPerWeight / srcBPW
            estBytes = max(1_048_576, Int64((Double(detected.totalBytes) * ratio).rounded()))
        }
        let resources = await SystemProfiler().detectResources()
        let availBytes = resources.availableRAM
        let calibrated = pvTune || qatRefine
        let readiness = Self.assessConversionReadiness(
            detected: detected, target: target, calibrated: calibrated, totalRAMBytes: resources.totalRAM)
        let resident = Self.isResidentConversion(detected: detected, target: target, calibrated: calibrated)
        let working = readiness.mode == .streamingCanonicalDecode ? readiness.denseWorkingBytes : detected.totalBytes
        let peakRAM: Int64 = if resident {
            max(estBytes, Int64(Double(max(working, estBytes)) * (calibrated ? 2.1 : 1.35)))
        } else {
            min(max(working, estBytes), Int64(8_589_934_592))
        }
        let fitsConv = peakRAM <= Int64(Double(resources.totalRAM) * 0.88)
        let fitsInf = estBytes <= Int64(Double(resources.totalRAM) * 0.80)
        let warnings = Self.buildPlanWarnings(
            target: target, pvTune: pvTune, qatRefine: qatRefine, fitsConv: fitsConv, readiness: readiness)
        let footprint = ModelConversionPlan.MemoryFootprint(
            sourceBytes: detected.totalBytes, estimatedOutputBytes: estBytes,
            peakConversionRAMBytes: peakRAM, availableRAMBytes: availBytes,
            fitsConversionOnThisMac: fitsConv, outputFitsInference: fitsInf)
        var plan = ModelConversionPlan(
            sourceId: source, sourceFormat: detected.format, target: target.specString,
            supportsPVTune: target.supportsPVTune, footprint: footprint, warnings: warnings)
        plan.supportsQAT = target.supportsQAT
        return plan
    }

    private static func buildPlanWarnings(
        target: QuantizationTarget,
        pvTune: Bool,
        qatRefine: Bool,
        fitsConv: Bool,
        readiness: ConversionReadiness
    ) -> [String] {
        var warnings: [String] = []
        if pvTune && !target.supportsPVTune { warnings.append("PV-Tuning is skipped for target \(target.specString)") }
        if qatRefine && !target.supportsQAT { warnings.append("QAT refinement is not supported for target \(target.specString)") }
        if !fitsConv { warnings.append("Peak conversion RAM exceeds safe Unified Memory headroom on this Mac") }
        if let blocker = readiness.stagingBlocker { warnings.append(blocker) }
        if let note = readiness.advisoryNote { warnings.append(note) }
        return warnings
    }

    package func convert(
        _ request: ModelConversionRequest,
        cacheRoot: URL = ModelCache.root,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> ModelConversionResult {
        let srcURL = try Self.resolveDirectory(request.source, cacheRoot: cacheRoot)
        let outURL = try Self.cacheSnapshotDirectory(for: request.outputId, cacheRoot: cacheRoot)
        if FileManager.default.fileExists(atPath: outURL.path) {
            throw BasaltError.invalidRequestStructure(details: "convert: output '\(request.outputId)' already exists")
        }
        try FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        let refsDir = outURL.deletingLastPathComponent().deletingLastPathComponent().appending(component: "refs")
        let result = try await Self.convertToDirectory(
            request: request, sourceURL: srcURL, outputURL: outURL, cacheRoot: cacheRoot, onProgress: onProgress)
        try? FileManager.default.createDirectory(at: refsDir, withIntermediateDirectories: true)
        try? Data("local\n".utf8).write(to: refsDir.appending(component: "main"))
        return result
    }
}

extension UniversalModelConverter {
    package static func convertToDirectory(
        request: ModelConversionRequest,
        sourceURL: URL,
        outputURL: URL,
        cacheRoot: URL = ModelCache.root,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> ModelConversionResult {
        if let unwired = request.unwiredOptions.first { throw BasaltError.invalidRequestStructure(details: "convert: \(unwired) is not wired to the converter yet (#616)") }
        if request.qatRefine && !request.target.supportsQAT {
            throw BasaltError.invalidRequestStructure(details: "convert: --qat-refine is not supported for target '\(request.target.specString)'")
        }
        try validateMACaQParameters(request)
        try validateSurgeryRequest(request)
        let detected = try UniversalSourceReader.detect(at: sourceURL)
        try validateConversionRecipeAndMerge(request: request, detected: detected)
        let validatedPeers = try validateClusterPeers(request.clusterPeers)
        if !validatedPeers.isEmpty {
            onProgress(.init(phase: "cluster", completed: 0, total: 4, message: "Validated \(validatedPeers.count) cluster peer(s) for distributed calibration"))
        }
        let teacherURL = try request.pvTeacher.map { try resolveDirectory($0, cacheRoot: cacheRoot) } ?? sourceURL
        var resolvedRequest = request
        if let rawAdapter = request.adapter?.trimmingCharacters(in: .whitespacesAndNewlines), !rawAdapter.isEmpty {
            resolvedRequest.adapter = try await resolveAdapterDirectory(rawAdapter, cacheRoot: cacheRoot).path
        } else {
            resolvedRequest.adapter = nil
        }
        let existedBefore = FileManager.default.fileExists(atPath: outputURL.path)
        var stagingURL: URL?
        defer {
            if let stagingURL {
                try? FileManager.default.removeItem(at: stagingURL)
            }
        }

        do {
            let effectiveOut: URL
            var bsltStage: URL?
            if resolvedRequest.containerFormat == .bslt {
                let stage = FileManager.default.temporaryDirectory.appending(path: "basalt-bslt-stage-\(UUID().uuidString)")
                bsltStage = stage
                effectiveOut = stage
            } else {
                effectiveOut = outputURL
            }
            defer {
                if let bsltStage { try? FileManager.default.removeItem(at: bsltStage) }
            }
            let innerResult = try await executeConversion(
                request: resolvedRequest, detected: detected,
                paths: ConversionPaths(source: sourceURL, output: effectiveOut, teacher: teacherURL),
                stagingURL: &stagingURL, onProgress: onProgress)
            if resolvedRequest.containerFormat == .bslt {
                return try packageDirectoryAsBSLT(
                    from: effectiveOut, sourceURL: sourceURL, to: outputURL,
                    request: resolvedRequest, innerResult: innerResult, onProgress: onProgress)
            }
            return innerResult
        } catch {
            if !existedBefore, outputURL != sourceURL {
                try? FileManager.default.removeItem(at: outputURL)
            }
            throw error
        }
    }

    private struct ConversionPaths {
        let source, output, teacher: URL
    }

    private static func executeConversion(
        request: ModelConversionRequest,
        detected: DetectedSourceCheckpoint,
        paths: ConversionPaths,
        stagingURL: inout URL?,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> ModelConversionResult {
        let isRTN = (request.recipe ?? QuantizationRecipe.rtn.rawValue).lowercased() == QuantizationRecipe.rtn.rawValue
        if detected.format.hasPrefix("modelopt:"), request.target == .nvfp4, isRTN, !request.pvTune, !request.macaqRefine, !request.qatRefine, request.adapter == nil {
            return try await importModelOpt(request: request, detected: detected, sourceURL: paths.source, outputURL: paths.output, onProgress: onProgress)
        }
        if request.target == .gaugeRoPE {
            return try await exportGaugeRoPE(request: request, detected: detected, sourceURL: paths.source, outputURL: paths.output, onProgress: onProgress)
        }
        if request.target.isDense {
            return try await exportDenseTarget(request: request, detected: detected, sourceURL: paths.source, outputURL: paths.output, onProgress: onProgress)
        }
        if let direct = try tryDirectGGUFQ4Repack(request: request, detected: detected, sourceURL: paths.source, outputURL: paths.output, onProgress: onProgress) {
            return direct
        }
        return try await runQuantizedPipeline(
            request: request, detected: detected, sourceURL: paths.source, outputURL: paths.output,
            teacherURL: paths.teacher, stagingURL: &stagingURL, onProgress: onProgress)
    }

    private static func exportDenseTarget(
        request: ModelConversionRequest,
        detected: DetectedSourceCheckpoint,
        sourceURL: URL,
        outputURL: URL,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> ModelConversionResult {
        let dt: DType = request.target == .denseFP16 ? .float16 : .bfloat16
        if let adapterPath = request.adapter {
            let summary = try await fuseAdapterIntoDense(
                sourceURL: sourceURL,
                adapter: AdapterFuseInput(
                    url: URL(fileURLWithPath: adapterPath),
                    moeFuseMean: request.moeFuseMean,
                    assumeResidualBase: request.assumeResidualBase
                ),
                outputURL: outputURL, dtype: dt, detected: detected, onProgress: onProgress)
            onProgress(.init(phase: "writing", completed: 2, total: 2, message: "Completed fused dense export"))
            return ModelConversionResult(
                outputId: request.outputId,
                bytesBefore: Int64(summary.bytesBefore),
                bytesAfter: Int64(summary.bytesAfter),
                shards: summary.shards)
        }
        onProgress(.init(phase: "decoding", completed: 1, total: 2, message: "Decoding \(detected.format) to \(request.target.specString)"))
        let summary = try await UniversalSourceReader.exportCanonicalDense(from: sourceURL, to: outputURL, dtype: dt) { msg in
            onProgress(.init(phase: "writing", completed: 1, total: 2, message: msg))
        }
        onProgress(.init(phase: "writing", completed: 2, total: 2, message: "Completed dense export"))
        return ModelConversionResult(
            outputId: request.outputId,
            bytesBefore: Int64(summary.bytesBefore),
            bytesAfter: Int64(summary.bytesAfter),
            shards: summary.shards)
    }

    private static func importModelOpt(
        request: ModelConversionRequest,
        detected: DetectedSourceCheckpoint,
        sourceURL: URL,
        outputURL: URL,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> ModelConversionResult {
        onProgress(.init(phase: "importing", completed: 1, total: 2, message: "Lossless \(detected.format) to nvfp4 import"))
        let importer = try ModelOptImporter(source: sourceURL)
        let summary = try importer.run(output: outputURL, model: try await ModelOptImporter.skeleton(source: sourceURL))
        let message = "Imported \(summary.nvfp4) nvfp4, \(summary.fp8) fp8 and \(summary.plain) plain tensors, \(summary.stackedExperts) expert groups"
        onProgress(.init(phase: "writing", completed: 2, total: 2, message: message))
        let shards = (try? FileManager.default.contentsOfDirectory(atPath: outputURL.path).filter { $0.hasSuffix(".safetensors") }.count) ?? 1
        return ModelConversionResult(
            outputId: request.outputId, bytesBefore: detected.totalBytes, bytesAfter: Int64(summary.bytes), shards: shards)
    }
}

extension UniversalModelConverter {
    fileprivate static func runQuantizedPipeline(
        request: ModelConversionRequest,
        detected: DetectedSourceCheckpoint,
        sourceURL: URL,
        outputURL: URL,
        teacherURL: URL,
        stagingURL: inout URL?,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> ModelConversionResult {
        var activeRequest = request
        let calibrated = request.pvTune || request.macaqRefine || request.qatRefine
        let resident = Self.isResidentConversion(
            detected: detected, target: request.target, recipe: request.recipe, calibrated: calibrated)
        let workingSource: URL
        if let adapterPath = request.adapter, needsAdapterPreFuse(target: request.target) {
            try checkStaging(detected, residentConversion: true)
            let tmp = FileManager.default.temporaryDirectory.appending(path: "basalt-fused-\(UUID().uuidString)")
            stagingURL = tmp
            _ = try await fuseAdapterIntoDense(
                sourceURL: sourceURL,
                adapter: AdapterFuseInput(
                    url: URL(fileURLWithPath: adapterPath),
                    moeFuseMean: request.moeFuseMean,
                    assumeResidualBase: request.assumeResidualBase
                ),
                outputURL: tmp, dtype: .bfloat16, detected: detected, onProgress: onProgress)
            activeRequest.adapter = nil
            workingSource = tmp
        } else if needsCanonicalStaging(detected: detected, target: request.target) {
            try checkStaging(detected, residentConversion: resident)
            onProgress(.init(phase: "decoding", completed: 1, total: 4, message: "Unrotating & decoding \(detected.format) source"))
            let tmp = FileManager.default.temporaryDirectory.appending(path: "basalt-canon-\(UUID().uuidString)")
            stagingURL = tmp
            _ = try await UniversalSourceReader.exportCanonicalDense(from: sourceURL, to: tmp, dtype: .bfloat16)
            workingSource = tmp
        } else {
            workingSource = sourceURL
        }
        onProgress(.init(phase: "quantizing", completed: 2, total: 4, message: "Quantizing to \(activeRequest.target.specString)"))
        let encoded = try await encodeTarget(
            request: activeRequest, workingSource: workingSource, outputURL: outputURL, onProgress: onProgress)
        let effectiveTeacher = refinementTeacher(teacherURL, source: sourceURL, working: workingSource)
        let postOut = try await applyPostRefinements(
            request: activeRequest, outputURL: outputURL, teacherURL: effectiveTeacher, onProgress: onProgress)
        if activeRequest.expertPack {
            onProgress(.init(phase: "expert_pack", completed: 3, total: 4, message: "Writing 16 KiB aligned contiguous expert pack"))
            _ = try await ExpertPackWriter.write(from: outputURL)
        }
        let finalBytes = UniversalSourceReader.directoryWeightBytes(outputURL)
        onProgress(.init(
            phase: "writing", completed: 4, total: 4, message: "Finished \(request.outputId)",
            valKLBefore: postOut.pv?.valKLBefore ?? postOut.qat?.valKLBefore,
            valKLCurrent: postOut.pv?.valKLAfter ?? postOut.qat?.valKLAfter))
        var result = ModelConversionResult(
            outputId: request.outputId,
            bytesBefore: detected.totalBytes,
            bytesAfter: finalBytes > 0 ? finalBytes : encoded.bytesAfter,
            shards: encoded.shards,
            pvTune: postOut.pv)
        result.qat = postOut.qat
        result.zeroDequantMergedLayers = encoded.zeroDequantMergedLayers > 0 ? encoded.zeroDequantMergedLayers : nil
        result.adapterInitPath = encoded.adapterInitPath
        return result
    }

    private struct EncodedTargetSummary {
        let shards: Int
        let bytesAfter: Int64
        var zeroDequantMergedLayers: Int = 0
        var adapterInitPath: String?
    }
}

extension UniversalModelConverter {
    private static func applyPostRefinements(
        request: ModelConversionRequest,
        outputURL: URL,
        teacherURL: URL,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> (pv: ModelConversionPVSummary?, qat: ModelConversionQATSummary?) {
        if VideoDiTCheckpointCompat.isVideoDiTDirectory(teacherURL) {
            guard request.pvTune, request.target.supportsPVTune else { return (nil, nil) }
            let pv = try VideoDiTCheckpointCompat.pvTuneDirectory(output: outputURL, teacher: teacherURL, onProgress: onProgress)
            return (pv, nil)
        }
        if DiTBlockQuantizer.isDiTCheckpoint(outputURL) { return (nil, nil) }
        if request.macaqRefine {
            onProgress(.init(phase: "macaq_refine", completed: 3, total: 4, message: "Running MACaQ-R Hessian flip-refinement"))
            _ = try await MACaQRefiner.refineConvertedDirectory(
                output: outputURL, teacher: teacherURL, calibrationText: request.calibrationText
            ) { step in
                onProgress(.init(phase: "macaq_refine", completed: 3, total: 4, message: step))
            }
        }
        var qatSummary: ModelConversionQATSummary?
        if request.qatRefine, request.target.supportsQAT {
            var qatCfg = QATRefineConfig(
                stepsPerWindow: request.qatSteps ?? 8,
                lossKind: request.qatLoss ?? .forwardKL,
                activationMode: request.qatActMode ?? .w4a16)
            let expertCount = max(configExpertCount(at: outputURL), configExpertCount(at: teacherURL))
            if expertCount > qatCfg.maxSwitchExperts { qatCfg.maxSwitchExperts = expertCount }
            onProgress(.init(phase: "qat_refine", completed: 3, total: 4, message: "Running windowed STE QAT refinement"))
            qatSummary = try await QATDirectoryRefiner.refineConvertedDirectory(
                output: outputURL, teacher: teacherURL, target: request.target,
                calibrationText: request.calibrationText, config: qatCfg
            ) { prog in onProgress(prog) }
        }
        guard request.pvTune, request.target.supportsPVTune else { return (nil, qatSummary) }
        onProgress(.init(phase: "pv_tune", completed: 3, total: 4, message: "Running PV-Tuning (\(request.pvPreset.rawValue))"))
        let expertCount = max(configExpertCount(at: outputURL), configExpertCount(at: teacherURL))
        var pvCfg = PVTuneConfig(
            preset: request.pvPreset,
            maxContinuousSwitchExperts: expertCount > PVTuneConfig.defaultMaxContinuousSwitchExperts
                ? PVTuneConfig.largeMoEMaxContinuousSwitchExperts
                : nil)
        if expertCount > PVTuneConfig.defaultMaxContinuousSwitchExperts {
            pvCfg.groupSizeBlocks = min(pvCfg.groupSizeBlocks, PVTuneConfig.largeMoEContinuousWindowStride)
        }
        let pv = try await PVTuner.tuneConvertedDirectory(
            output: outputURL, teacher: teacherURL, calibrationText: request.calibrationText, config: pvCfg
        ) { step in
            onProgress(.init(phase: "pv_tune", completed: 3, total: 4, message: step))
        }
        let pvSummary = ModelConversionPVSummary(
            valKLBefore: Double(pv.valKLBefore),
            valKLAfter: Double(pv.valKLAfter),
            updatedCodes: pv.totalUpdatedCodes)
        return (pvSummary, qatSummary)
    }

    private static func configExpertCount(at directory: URL) -> Int {
        guard let cfg = ModelCache.config(at: directory) else { return 0 }
        let text = cfg["text_config"] as? [String: Any]
        let moe = cfg["moe_config"] as? [String: Any] ?? text?["moe_config"] as? [String: Any]
        return cfg["num_experts"] as? Int
            ?? text?["num_experts"] as? Int
            ?? cfg["n_routed_experts"] as? Int
            ?? text?["n_routed_experts"] as? Int
            ?? cfg["num_local_experts"] as? Int
            ?? text?["num_local_experts"] as? Int
            ?? moe?["num_experts"] as? Int
            ?? 0
    }
}

extension UniversalModelConverter {
    fileprivate static func validateSurgeryRequest(_ request: ModelConversionRequest) throws(BasaltError) {
        try request.validateSurgery()
    }

    fileprivate static func validateMACaQParameters(_ request: ModelConversionRequest) throws(BasaltError) {
        if let block = request.hadamardBlock, ![32, 64].contains(block) {
            throw .invalidRequestStructure(details: "convert: hadamard_block must be 32 or 64, got \(block)")
        }
        if let alpha = request.alpha, !alpha.isFinite || !(Float(0) ... Float(1)).contains(alpha) {
            throw .invalidRequestStructure(details: "convert: alpha must be finite in [0, 1], got \(alpha)")
        }
    }

    fileprivate static func validateClusterPeers(_ specs: [String]) throws(BasaltError) -> [ClusterPeerEndpoint] {
        guard !specs.isEmpty else { return [] }
        do {
            return try ClusterPeerEndpoint.parseList(specs)
        } catch {
            throw .invalidRequestStructure(details: "convert: \(error.localizedDescription)")
        }
    }

    package static func needsCanonicalStaging(detected: DetectedSourceCheckpoint, target: QuantizationTarget) -> Bool {
        if detected.requiresCanonicalDecode { return true }
        switch target {
        case .nf4:
            return detected.format.hasPrefix("affine:") && !detected.format.hasPrefix("affine:4:")
        default:
            return false
        }
    }

    private static func encodeTarget(
        request: ModelConversionRequest,
        workingSource: URL,
        outputURL: URL,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> EncodedTargetSummary {
        switch request.target {
        case .denseBF16, .denseFP16, .gaugeRoPE:
            return EncodedTargetSummary(shards: 1, bytesAfter: 0)
        case .affine, .mixed, .mxfp4, .nvfp4, .nf4:
            return try await encodeSINQTarget(request: request, workingSource: workingSource, outputURL: outputURL)
        case .macaqAffine, .macaqLearnedLevels, .macaqVectorCodebook, .macaqMXFP4, .macaqMoEBudget, .flatQuant, .lirQuant, .qtip, .qtipBudget, .gsqRCO, .ggufQ2_0, .tucker3dGaugeRoPE:
            let res = try await encodeCalibratedTarget(
                request: request, workingSource: workingSource, outputURL: outputURL, onProgress: onProgress)
            return EncodedTargetSummary(shards: res.shards, bytesAfter: res.bytesAfter)
        }
    }

    private static func encodeSINQTarget(
        request: ModelConversionRequest,
        workingSource: URL,
        outputURL: URL
    ) async throws -> EncodedTargetSummary {
        let rawRecipe = SINQRecipe(rawValue: (request.recipe ?? "rtn").lowercased()) ?? .rtn
        let isDiT = DiTBlockQuantizer.isDiTCheckpoint(workingSource)
        let recipe: SINQRecipe = (isDiT && rawRecipe == .asinq) ? .sinq : rawRecipe
        let sinqSource: URL = if isDiT,
            !FileManager.default.fileExists(atPath: workingSource.appending(component: "config.json").path),
            FileManager.default.fileExists(atPath: workingSource.appending(path: "transformer/config.json").path) {
            workingSource.appending(component: "transformer")
        } else {
            workingSource
        }
        let adapterURL = request.adapter.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
        let prec: WeightConverter.Precision
        switch request.target {
        case .affine(let b, let g):
            prec = .affine(bits: b, groupSize: g)
        case .mixed(let lo, let hi, let g):
            guard let gb = request.budgetGB, gb.isFinite, gb > 0 else {
                throw BasaltError.invalidRequestStructure(details: "convert: mixed target requires a positive budget_gb")
            }
            prec = try WeightConverter.precision(quantize: "mixed:\(lo):\(hi):\(g)", dequantize: nil, format: .mlx, budgetGB: gb)
        case .mxfp4:
            prec = .mxfp4
        case .nvfp4:
            prec = .nvfp4
        case .nf4(let g):
            prec = .nf4(groupSize: g)
        default:
            return EncodedTargetSummary(shards: 1, bytesAfter: 0)
        }
        var conv = WeightConverter(precision: prec, adapter: adapterURL, recipe: recipe, moeFuseMean: request.moeFuseMean)
        conv.adapterMergeMode = request.adapterMergeMode
        conv.loftqConfig = LoftQConfig(
            iterations: recipe == .qpissa ? 1 : (request.loftqIterations ?? 5),
            rank: request.loftqRank ?? 16
        )
        conv.adapterInitOutput = request.adapterInitOutput
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
        conv.baseContext = PEFTBaseContext(assumeResidualBase: request.assumeResidualBase)
        let sum = try await conv.runWithSINQ(source: sinqSource, output: outputURL, calibrationText: request.calibrationText)
        return EncodedTargetSummary(
            shards: sum.shards,
            bytesAfter: Int64(sum.bytesAfter),
            zeroDequantMergedLayers: sum.zeroDequantMergedLayers,
            adapterInitPath: sum.adapterInitPath
        )
    }
}

extension UniversalModelConverter {
    private static func encodeCalibratedTarget(
        request: ModelConversionRequest,
        workingSource: URL,
        outputURL: URL,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> (shards: Int, bytesAfter: Int64) {
        if VideoDiTCheckpointCompat.isVideoDiTDirectory(workingSource) {
            return try VideoDiTCheckpointCompat.convertCalibrated(
                request: request, workingSource: workingSource, outputURL: outputURL, onProgress: onProgress
            )
        }
        switch request.target {
        case .macaqAffine(let b, let g):
            return try await encodeMACaQTarget(
                request: request, workingSource: workingSource, outputURL: outputURL,
                targetMode: .affine(bits: b, groupSize: g), onProgress: onProgress)
        case .macaqLearnedLevels(let g):
            return try await encodeMACaQTarget(
                request: request, workingSource: workingSource, outputURL: outputURL,
                targetMode: .learnedLevels(groupSize: g), onProgress: onProgress)
        case .macaqVectorCodebook(let cb, let g):
            return try await encodeMACaQTarget(
                request: request, workingSource: workingSource, outputURL: outputURL,
                targetMode: .vectorCodebook(codebookSize: cb, groupSize: g), onProgress: onProgress)
        case .macaqMXFP4:
            return try await encodeMACaQTarget(
                request: request, workingSource: workingSource, outputURL: outputURL,
                targetMode: .mxfp4, onProgress: onProgress)
        case .flatQuant, .lirQuant:
            let res = try await BasisTransformConverter.convertDirectory(
                source: workingSource, output: outputURL, target: request.target,
                calibrationText: request.calibrationText, alpha: request.alpha
            ) { onProgress(.init(phase: "quantizing", completed: 2, total: 4, message: $0)) }
            return (res.shards, Int64(res.bytesAfter))
        case .macaqMoEBudget(let bpw):
            return try await encodeMoERWBudgetDirectory(
                request: request, workingSource: workingSource, outputURL: outputURL,
                targetBPW: bpw, onProgress: onProgress)
        case .tucker3dGaugeRoPE(let rH, let rr, let rv):
            let cfg = Tucker3DGaugeConfig(
                latentHeads: request.surgeryLatentHeads ?? rH,
                ropeRank: request.surgeryRopeRank ?? rr,
                nopeRank: request.surgeryNopeRank,
                valueRank: request.surgeryValueRank ?? rv,
                inputRank: request.surgeryInputRank
            )
            let res = try await Tucker3DSurgeryConverter.convertDirectory(
                source: workingSource, output: outputURL, config: cfg,
                calibrationText: request.calibrationText
            ) { onProgress(.init(phase: "quantizing", completed: 2, total: 4, message: $0)) }
            return (res.shards, Int64(res.bytesAfter))
        default:
            return try await encodeTrellisOrGSQTarget(
                request: request, workingSource: workingSource, outputURL: outputURL, onProgress: onProgress)
        }
    }
}

extension UniversalModelConverter {
    package static func refinementTeacher(_ teacher: URL, source: URL, working: URL) -> URL {
        teacher == source ? working : teacher
    }
}
