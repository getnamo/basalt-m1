import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum QATDirectoryRefiner {
    package static let configKey = "qat_refined"

    package static func refineConvertedDirectory(
        output: URL,
        teacher: URL,
        target: QuantizationTarget,
        calibrationText: String? = nil,
        config: QATRefineConfig = QATRefineConfig(),
        onStep: (@Sendable (BasaltCore::ModelConversionProgress) -> Void)? = nil
    ) async throws -> ModelConversionQATSummary {
        guard target.supportsQAT else {
            throw BasaltError.invalidRequestStructure(details: "convert: --qat-refine is not supported for target '\(target.specString)'")
        }
        try config.validate()
        try await validateDirectory(output)
        let corpus = (calibrationText?.isEmpty == false ? calibrationText : nil) ?? PVTuner.defaultCalibrationCorpus
        let allBatches = try await collectCalibrationBatches(teacher: teacher, corpus: corpus, config: config)
        let studentEngine = MLXInferenceEngine(.conversion)
        defer {
            await withTaskCancellationShield {
                await studentEngine.unload()
                Memory.clearCache()
            }
        }
        try await studentEngine.load(modelPath: output.path)
        guard let studentContainer = await studentEngine.container else {
            throw BasaltError.modelNotLoaded
        }
        return try await refineLoadedStudent(
            studentContainer, into: output, allBatches: allBatches, config: config, onStep: onStep)
    }

    package static func refineLoadedStudent(
        _ studentContainer: ModelContainer,
        into output: URL,
        allBatches: [PVTeacherBatch],
        config: QATRefineConfig = QATRefineConfig(),
        onStep: (@Sendable (BasaltCore::ModelConversionProgress) -> Void)? = nil
    ) async throws -> ModelConversionQATSummary {
        guard allBatches.count >= 2 else {
            throw BasaltError.invalidRequestStructure(details: "qat-refine: calibration text produced fewer than 2 teacher batches")
        }
        let valCount = max(1, allBatches.count / 5)
        let trainBatches = Array(allBatches.dropLast(valCount))
        let valBatches = Array(allBatches.suffix(valCount))
        return try await studentContainer.performEvaluating(nonSendable: ()) { ctx, _ in
            let summary = try refine(ctx.model, train: trainBatches, val: valBatches, config: config, onStep: onStep)
            if summary.acceptedWindows > 0 {
                try withTaskCancellationShield {
                    _ = try PVTuner.writeTunedShards(from: ctx.model as Module, into: output)
                    try writeProvenance(summary: summary, config: config, into: output)
                }
            }
            if config.activationMode == .w4a8 {
                let calBatches = trainBatches.prefix(min(8, trainBatches.count)).map { MLXArray($0.tokens)[.newAxis] }
                _ = try withTaskCancellationShield {
                    try StaticW4A8Calibrator.calibrateAndExport(
                        model: ctx.model, tokenBatches: calBatches, granularity: .perChannel, into: output)
                }
            }
            return summary
        }
    }

    private static func collectCalibrationBatches(
        teacher: URL,
        corpus: String,
        config: QATRefineConfig
    ) async throws -> [PVTeacherBatch] {
        let teacherEngine = MLXInferenceEngine(.conversion)
        defer {
            await withTaskCancellationShield {
                await teacherEngine.unload()
                Memory.clearCache()
            }
        }
        try await teacherEngine.load(modelPath: teacher.path)
        guard let container = await teacherEngine.container else {
            throw BasaltError.modelNotLoaded
        }
        let targetCount = max(4, config.calibrationBatches)
        let primary = await PVTuner.collectTeacherBatches(
            container, texts: corpus, count: targetCount, seqLen: config.seqLen, topK: 64)
        if primary.count >= 2 { return primary }
        let fallbackSeq = await container.performEvaluating(nonSendable: ()) { ctx, _ in
            let tokenCount = ctx.tokenizer.encode(text: corpus, addSpecialTokens: false).count
            return max(4, min(config.seqLen, tokenCount / 4 - 1))
        }
        return await PVTuner.collectTeacherBatches(
            container, texts: corpus, count: targetCount, seqLen: fallbackSeq, topK: 64)
    }

    package static func validateDirectory(_ directory: URL) async throws {
        let cfgURL = directory.appending(component: "config.json")
        guard let raw = try? Data(contentsOf: cfgURL),
              let json = try? JSONSerialization.jsonObject(with: raw) as? [String: Any],
              let modelType = (json["model_type"] as? String)
                  ?? ((json["text_config"] as? [String: Any])?["model_type"] as? String) else {
            throw BasaltError.invalidRequestStructure(details: "qat-refine: missing or invalid config.json in \(directory.path)")
        }
        let unsupported = [
            BasisTransformNativeLoader.flatQuantConfigKey,
            BasisTransformNativeLoader.lirQuantConfigKey,
            "qtip_quantization",
            "gguf_quantization",
            Tucker3DGaugeConfig.configKey,
        ]
        for key in unsupported where json[key] != nil {
            throw BasaltError.invalidRequestStructure(details: "qat-refine: unsupported checkpoint layout (\(key))")
        }
        if let macaq = try MACaQNativeLoader.manifest(in: directory),
           macaq.modules.values.contains(where: { $0.codebookSize != nil }) {
            throw BasaltError.invalidRequestStructure(details: "qat-refine: unsupported checkpoint layout (macaq-vq)")
        }
        await MLXInferenceEngine.registerAliases()
        var supported = false
        for family in ExpertStreamingLoader.families where await family.types.contains(modelType) {
            supported = true
            break
        }
        guard supported else {
            throw BasaltError.invalidRequestStructure(details: "qat-refine: model_type '\(modelType)' is not a supported causal LanguageModel")
        }
    }

    private static func writeProvenance(
        summary: ModelConversionQATSummary,
        config: QATRefineConfig,
        into directory: URL
    ) throws {
        let cfgURL = directory.appending(component: "config.json")
        guard let raw = try? Data(contentsOf: cfgURL),
              var json = try? JSONSerialization.jsonObject(with: raw) as? [String: Any] else { return }
        json[configKey] = [
            "loss_kind": config.lossKind.rawValue,
            "activation_mode": config.activationMode.rawValue,
            "steps_per_window": config.stepsPerWindow,
            "val_kl_before": summary.valKLBefore,
            "val_kl_after": summary.valKLAfter,
            "refined_layers": summary.refinedLayers,
            "accepted_windows": summary.acceptedWindows,
            "rolled_back_windows": summary.rolledBackWindows,
        ]
        let encoded = try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
        let tmpURL = directory.appending(component: ".config.qat.tmp.json")
        defer { try? FileManager.default.removeItem(at: tmpURL) }
        try encoded.write(to: tmpURL, options: .atomic)
        _ = try FileManager.default.replaceItemAt(cfgURL, withItemAt: tmpURL)
    }
}
