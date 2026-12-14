import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXOptimizers
import BasaltCore

final class PPOActorCritic: Module {
    @ModuleInfo(key: "backbone") var backbone: Module
    @ModuleInfo(key: "value_head") var valueHead: ScalarProjectionHead

    init(backbone: Module, valueHead: ScalarProjectionHead) {
        _backbone.wrappedValue = backbone
        _valueHead.wrappedValue = valueHead
        super.init()
    }
}

struct PPORollout: Sendable {
    let promptIds: [Int]
    let responseIds: [Int]
    let oldLogProbs: [Float]
    let refLogProbs: [Float]
    var advantages: [Float]
    let returns: [Float]
    let oldValues: [Float]
    let reward: Float
    let kl: Float
}

struct PPORoundStats: Sendable {
    var losses: [Float] = []
    var policyLosses: [Float] = []
    var valueLosses: [Float] = []
    var ptxLosses: [Float] = []
    var meanRewards: [Float] = []
    var klSum: Float = 0
    var klCount: Int = 0
}

struct PPOEnvironment {
    let promptCache: [[Int]]
    let rewardHead: any RewardScoringHead
    let ptxRows: [DistillRow]
    let norm: any UnaryLayer
    let hiddenDim: Int
}

public enum PPOTrainer {
    public static func clippedSurrogateLoss(
        logPolicy: MLXArray,
        logOld: MLXArray,
        advantages: MLXArray,
        clipEpsilon: Float
    ) -> MLXArray {
        let logRatio = clip(logPolicy - stopGradient(logOld), min: Float(-20.0), max: Float(20.0))
        let ratio = exp(logRatio)
        let clipped = clip(ratio, min: Float(1.0) - clipEpsilon, max: Float(1.0) + clipEpsilon)
        let adv = stopGradient(advantages)
        return -minimum(ratio * adv, clipped * adv).mean()
    }

    public static func valueCriticLoss(
        predicted: MLXArray,
        returns: MLXArray,
        oldValues: MLXArray? = nil,
        clipEpsilon: Float? = nil
    ) -> MLXArray {
        let diff = predicted - stopGradient(returns)
        let unclipped = diff * diff
        if let oldValues, let clipEpsilon {
            let old = stopGradient(oldValues)
            let clippedPred = clip(predicted, min: old - MLXArray(clipEpsilon), max: old + MLXArray(clipEpsilon))
            let clippedDiff = clippedPred - stopGradient(returns)
            return MLXArray(Float(0.5)) * maximum(unclipped, clippedDiff * clippedDiff).mean()
        }
        return MLXArray(Float(0.5)) * unclipped.mean()
    }

    static func train(
        config: PPOConfig,
        directory: URL,
        family: String?,
        context: ModelContext
    ) throws -> PPOReport {
        try config.effectiveOptimizerOptions.validateAdapterCompatible(prefix: "ppo")
        let (norm, hiddenDim) = try ForwardHiddenExtractor.validateSupport(model: context.model, prefix: "ppo")
        let usesQKClip = config.effectiveOptimizerOptions.kind == .muonclip
        if usesQKClip { try QKClipController.validateModelSupport(for: context.model, prefix: "ppo") }
        let promptCache = try loadPromptCache(config: config, context: context)
        let (rewardHead, rmReport) = try resolveRewardHead(config: config, hiddenDim: hiddenDim, context: context)
        let ptxRows = try loadPTXRows(config: config, context: context)
        let keys = QKClipController.targetKeysIfNeeded(for: context.model, usesQKClip: usesQKClip)
        let method = MLXInferenceEngine.configuredMethod(explicit: config.method, fallbackRank: config.rank)
        let configuration = try withRandomState(MLXRandom.RandomState(seed: config.seed)) {
            try MLXInferenceEngine.attachConfiguredAdapter(to: context.model, layers: config.layers, method: method, keys: keys)
        }
        var qkRestore: QKClipTrainableRestore?
        defer {
            withTaskCancellationShield {
                qkRestore?.restore()
                _ = PHMAdapterApplicator.revert(in: context.model)
            }
        }
        if usesQKClip { qkRestore = try QKClipController.prepareTrainableTargets(in: context.model, prefix: "ppo") }
        let env = PPOEnvironment(promptCache: promptCache, rewardHead: rewardHead, ptxRows: ptxRows, norm: norm, hiddenDim: hiddenDim)
        let (stats, valueHead) = try runPPORounds(env: env, config: config, context: context)
        var gatePassed: Bool?
        if let gate = config.gate {
            gatePassed = try MLXInferenceEngine.gate(gate, context: context, live: [:], family: family).passed
        }
        try withTaskCancellationShield {
            try MLXInferenceEngine.saveConfiguredAdapter(configuration, model: context.model, to: directory)
            try valueHead.save(to: directory, prefix: "value_head")
            if rmReport != nil {
                try rewardHead.save(to: directory, prefix: "reward_head")
            }
        }
        return buildReport(directory: directory, stats: stats, rmReport: rmReport, gatePassed: gatePassed)
    }
}

extension PPOTrainer {
    private static func resolveRewardHead(
        config: PPOConfig,
        hiddenDim: Int,
        context: ModelContext
    ) throws -> (head: any RewardScoringHead, report: RewardHeadReport?) {
        if let path = config.rewardHeadPath {
            let head = try RewardHeadLoader.load(from: path, prefix: "reward_head")
            guard head.inputDim == hiddenDim else {
                throw BasaltError.invalidRequestStructure(
                    details: "ppo: reward head inputDim \(head.inputDim) does not match model hiddenDim \(hiddenDim)"
                )
            }
            return (head, nil)
        }
        guard let pairsPath = config.rewardPairsPath else {
            throw BasaltError.invalidRequestStructure(details: "ppo: missing rewardPairsPath and rewardHeadPath")
        }
        let pairs = try PreferencePairsLoader.load(from: pairsPath)
        var rmConfig = RewardHeadConfig(
            pairsPath: pairsPath,
            hiddenDim: config.rewardHiddenDim,
            iterations: config.rewardIterations,
            learningRate: config.rewardLearningRate,
            batchSize: 4,
            maxSeqLen: config.maxSeqLen
        )
        rmConfig.seed = config.seed
        return try RewardHeadTrainer.train(pairs: pairs, config: rmConfig, directory: nil, context: context)
    }

    private static func loadPromptCache(config: PPOConfig, context: ModelContext) throws -> [[Int]] {
        let prompts: [String]
        if let path = config.promptsPath, !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            prompts = try loadPromptsFile(path: path)
        } else if let pairsPath = config.rewardPairsPath {
            let pairs = try PreferencePairsLoader.load(from: pairsPath)
            var seen = Set<String>()
            prompts = pairs.map(\.prompt).filter { seen.insert($0).inserted }
        } else {
            prompts = try RLVRTask.load(config.tasks).map(\.prompt)
        }
        let vocab = MLXInferenceEngine.vocabularySize(context.model)
        let tokenized = try prompts.compactMap { prompt -> [Int]? in
            let ids = try MLXInferenceEngine.labPrompt(prompt, context)
            guard !ids.isEmpty, ids.count < config.maxSeqLen, ids.allSatisfy({ $0 >= 0 && $0 < vocab }) else {
                return nil
            }
            return ids
        }
        guard !tokenized.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "ppo: no valid prompts within maxSeqLen \(config.maxSeqLen)")
        }
        return tokenized
    }

    private static func loadPromptsFile(path: String) throws -> [String] {
        let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        let text: String
        do {
            text = try String(contentsOf: url, encoding: .utf8)
        } catch {
            throw BasaltError.invalidRequestStructure(details: "ppo: cannot read prompts file \(url.path)")
        }
        var prompts: [String] = []
        for (index, rawLine) in text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline).enumerated() {
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }
            guard let object = try? JSONSerialization.jsonObject(with: Data(trimmed.utf8)) as? [String: Any],
                  let prompt = PreferencePairsLoader.extractPrompt(from: object) else {
                throw BasaltError.invalidRequestStructure(
                    details: "ppo: line \(index + 1) of \(url.lastPathComponent) is missing prompt/messages"
                )
            }
            prompts.append(prompt)
        }
        return prompts
    }

    private static func loadPTXRows(config: PPOConfig, context: ModelContext) throws -> [DistillRow] {
        guard let path = config.ptxDatasetPath, !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return []
        }
        let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        let jsonl: String
        do {
            jsonl = try String(contentsOf: url, encoding: .utf8)
        } catch {
            throw BasaltError.invalidRequestStructure(details: "ppo: cannot read ptx dataset \(url.path)")
        }
        let objects = try NemotronRowMapper.parseJSONLines(jsonl)
        var rows: [DistillRow] = []
        rows.reserveCapacity(objects.count)
        for obj in objects {
            if let mapped = NemotronRowMapper.normalizeRow(obj) {
                let promptIds = try MLXInferenceEngine.labPrompt(messages: mapped.contextMessages, context.tokenizer, thinking: false)
                let eos = context.tokenizer.eosTokenId.map { [$0] } ?? []
                let completionIds = context.tokenizer.encode(text: mapped.answer, addSpecialTokens: false) + eos
                let tokens = Array((promptIds + completionIds).prefix(config.maxSeqLen))
                if tokens.count > promptIds.count && tokens.count > 1 {
                    rows.append(DistillRow(tokens: tokens, promptCount: promptIds.count))
                }
            } else if let text = obj["text"] as? String, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                let ids = Array(context.tokenizer.encode(text: text, addSpecialTokens: true).prefix(config.maxSeqLen))
                if ids.count > 1 { rows.append(DistillRow(tokens: ids, promptCount: 1)) }
            }
        }
        if config.ptxWeight > 0 && rows.isEmpty {
            throw BasaltError.invalidRequestStructure(details: "ppo: ptx dataset \(url.lastPathComponent) produced no usable sequences")
        }
        return rows
    }

    private static func buildReport(
        directory: URL,
        stats: PPORoundStats,
        rmReport: RewardHeadReport?,
        gatePassed: Bool?
    ) -> PPOReport {
        var report = PPOReport(outputPath: directory.path)
        report.losses = stats.losses
        report.policyLosses = stats.policyLosses
        report.valueLosses = stats.valueLosses
        report.ptxLosses = stats.ptxLosses
        report.meanRewards = stats.meanRewards
        report.meanKL = stats.klCount > 0 ? stats.klSum / Float(stats.klCount) : 0
        report.rewardAccuracyBefore = rmReport?.accuracyBefore
        report.rewardAccuracyAfter = rmReport?.accuracyAfter
        report.gatePassed = gatePassed
        return report
    }
}
