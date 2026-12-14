import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

enum CoDesignPEFTTrainer {
    static func attachExternalModule(
        to model: LanguageModel,
        method: AdapterMethod,
        hints: CoDesignModelHints? = nil
    ) throws(BasaltError) -> (config: ConfiguredAdapter, module: Module) {
        let graph = try ClassicPEFTCompatibility.validateCoDesignSupport(
            model: model,
            hints: hints,
            methodLabel: method.fineTuneTypeIdentifier
        )
        switch method {
        case .softPrompt(let config):
            let cfg = SoftPromptForward.makeConfiguration(graph: graph, config: config)
            let module: Module = config.variant == .prefixTuning
                ? try PrefixTuningModule(graph: graph, config: config)
                : try SoftPromptModule(hiddenDim: graph.hiddenDim, config: config)
            return (.softPrompt(cfg), module)
        case .bottleneck(let config):
            guard config.variant == .mam || config.variant == .unipelt else {
                throw .invalidRequestStructure(details: "CoDesignPEFTTrainer: expected mam or unipelt variant")
            }
            let cfg = MAMUniPELTForward.makeConfiguration(graph: graph, config: config)
            let module = try MAMUniPELTModule(graph: graph, config: config)
            return (.mamAndUniPELT(cfg), module)
        default:
            throw .invalidRequestStructure(details: "CoDesignPEFTTrainer: unsupported method \(method.fineTuneTypeIdentifier)")
        }
    }

    package static func forwardLogits(
        inputs: MLXArray,
        graph: CoDesignModelGraph,
        module: Module
    ) -> MLXArray {
        if let promptMod = module as? SoftPromptModule {
            return SoftPromptForward.forward(
                tokens: inputs,
                cache: nil,
                graph: graph,
                softPrompt: promptMod.materializedPrompt()
            )
        }
        if let prefixMod = module as? PrefixTuningModule {
            return SoftPromptForward.forwardPrefix(
                tokens: inputs,
                cache: nil,
                graph: graph,
                prefixKV: prefixMod.materializedSlices()
            )
        }
        if let mamMod = module as? MAMUniPELTModule {
            return MAMUniPELTForward.forward(
                tokens: inputs,
                cache: nil,
                graph: graph,
                module: mamMod
            )
        }
        return graph.forward(tokens: inputs, cache: nil)
    }

    struct StepContext {
        let model: any LanguageModel
        let optimizer: TrainingOptimizer
        let configuration: ConfiguredAdapter
        let module: Module
    }

    struct TrainBatchInput {
        let rows: [DistillRow]
        let batch: DistillBatchSlice
        let ulmfit: ULMFiTController?
        let monitor: TrainingStabilityMonitor
    }

    static func trainStep(
        _ input: TrainBatchInput,
        stepContext: StepContext
    ) throws -> DistillStepOutput {
        let graph = try ClassicPEFTCompatibility.validateCoDesignSupport(
            model: stepContext.model,
            hints: nil,
            methodLabel: "codesign"
        )
        let module = stepContext.module
        let optimizer = stepContext.optimizer
        let peftKeys = Set(module.trainableParameters().flattened().map(\.0))
        input.ulmfit?.prepareStep(input.batch.index, model: module, optimizer: optimizer, peftKeys: peftKeys)
        defer { input.ulmfit?.restorePEFTUnfrozen(model: module, peftKeys: peftKeys) }
        let sample = input.monitor.shouldSample(step: input.batch.index)
        let before = sample ? TrainingStabilityMonitor.snapshotWeights(module.trainableParameters()) : [:]
        let step = valueAndGrad(model: module) { _, arrays in
            let logits = forwardLogits(inputs: arrays[0], graph: graph, module: module).asType(.float32)
            let taskLoss = (crossEntropy(logits: logits, targets: arrays[1], reduction: .none) * arrays[2]).sum()
                / maximum(arrays[2].sum(), 1)
            var out = [taskLoss, stopGradient(taskLoss)]
            if sample { out.append(stopGradient(logits)) }
            return out
        }
        let size = min(input.batch.size, input.rows.count)
        let batchRows = (0..<size).map { input.rows[(input.batch.index * size + $0) % input.rows.count] }
        let (inputs, targets, mask) = MLXInferenceEngine.distillBatch(batchRows)
        let (values, gradients) = step(module, [inputs, targets, mask])
        optimizer.update(model: module, gradients: gradients)
        eval(module, optimizer, values)
        let telemetry = sample ? TrainingStabilityMonitor.computeStepTelemetry(
            step: input.batch.index,
            before: before,
            after: module.trainableParameters(),
            gradients: gradients,
            logitObservation: values.count > 2 ? .init(logits: values[2], mask: mask) : nil,
            topK: input.monitor.topK
        ) : nil
        let reportedLoss = values[0].item(Float.self).isFinite ? values[1].item(Float.self) : Float.nan
        return DistillStepOutput(loss: reportedLoss, telemetry: telemetry, qkClip: nil, adaLoRASensitivities: [:])
    }

    static func nll(
        _ rows: [DistillRow],
        model: any LanguageModel,
        module: Module
    ) throws -> Float {
        let graph = try ClassicPEFTCompatibility.validateCoDesignSupport(
            model: model,
            hints: nil,
            methodLabel: "codesign"
        )
        let (inputs, targets, mask) = MLXInferenceEngine.distillBatch(rows)
        let logits = forwardLogits(inputs: inputs, graph: graph, module: module).asType(.float32)
        let total = (crossEntropy(logits: logits, targets: targets, reduction: .none) * mask).sum()
        let count = maximum(mask.sum(), 1)
        let loss = total / count
        eval(loss)
        return loss.item(Float.self)
    }

    static func stepThroughExternalAdapter(
        state: inout AdapterState,
        context: ModelContext,
        steps: AdapterSteps,
        body: (StepContext) throws -> DistillStepOutput
    ) throws -> DistillStepOutput {
        let configuration: ConfiguredAdapter
        let module: Module
        if let existing = state.externalCoDesignModule, let attached = state.attachedConfiguration {
            configuration = attached
            module = existing
        } else {
            let made = try attachExternalModule(to: context.model, method: steps.method)
            configuration = made.config
            module = made.module
            state.attachedConfiguration = configuration
            state.externalCoDesignModule = module
            if !state.weights.isEmpty {
                module.update(parameters: .unflattened(state.weights))
            }
        }
        let stepCtx = StepContext(
            model: context.model,
            optimizer: state.optimizer,
            configuration: configuration,
            module: module
        )
        let result = try body(stepCtx)
        let updated = module.trainableParameters().flattened()
        state.weights = updated
        eval(updated.map(\.1))
        return result
    }
}

extension MLXInferenceEngine {
    static func runLabTrainingBody(
        method: AdapterMethod,
        texts: [String],
        parameters: LoRATrain.Parameters,
        optimizer: TrainingOptimizer,
        request: TrainRequest,
        context: ModelContext
    ) throws -> (losses: [Float], emaApplied: Bool?) {
        let (losses, nonFiniteStep, ema) = if case .adalora = method {
            try AdaLoRALoopSupport.runAdaLoRASFTLoop(
                texts: texts,
                config: AdaLoRALoopSupport.makeSFTConfig(method: method, request: request, batchSize: parameters.batchSize),
                optimizer: optimizer,
                context: context
            )
        } else {
            try runLoRALoop(
                texts: texts, parameters: parameters, optimizer: optimizer, emaDecay: request.emaDecay, context: context
            )
        }
        try Task.checkCancellation()
        if let step = nonFiniteStep {
            throw BasaltError.modelInferenceError(details: "adapter training diverged with non-finite loss at step \(step)")
        }
        var emaApplied: Bool?
        if let ema, ema.updates > 0 {
            ema.apply(to: context.model)
            emaApplied = true
        }
        return (losses, emaApplied)
    }
}
