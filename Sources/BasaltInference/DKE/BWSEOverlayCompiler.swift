import BasaltCore
import BasaltDKECore
import CryptoKit
import Foundation
import MLX
import MLXLMCommon

public struct DKECompilationReport: Sendable, Codable, Equatable {
    public let overlayFP: String
    public let cacheHit: Bool
    public let ruleCount: Int
    public let activeRuleCount: Int
    public let recompiledRules: Int
    public let elapsedSeconds: Double
    public let cacheKey: BWSECacheKey
}

public struct DKERuleCompiler: Sendable {
    public let calibration: DKECalibArtifact
    public let calibSHA256: String
    public let modelFP: String
    public let tokSHA256: String
    public let thresholdConfig: DKEThresholdConfig

    public init(
        calibration: DKECalibArtifact,
        calibSHA256: String,
        modelFP: String,
        tokSHA256: String,
        thresholdConfig: DKEThresholdConfig = DKEThresholdConfig()
    ) {
        self.calibration = calibration
        self.calibSHA256 = calibSHA256
        self.modelFP = modelFP
        self.tokSHA256 = tokSHA256
        self.thresholdConfig = thresholdConfig
    }

    public static func sha256Hex(of fileURL: URL) throws -> String {
        let data = try Data(contentsOf: fileURL, options: .mappedIfSafe)
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    public static func sha256Hex(of calibration: DKECalibArtifact) throws -> String {
        let encoded = try DKECalibFormat.encode(calibration)
        return SHA256.hash(data: encoded).map { String(format: "%02x", $0) }.joined()
    }

    public func makeCacheKey(overlayFP: String) -> BWSECacheKey {
        BWSECacheKey(
            modelFP: modelFP,
            overlayFP: overlayFP,
            tokSHA256: tokSHA256,
            calibSHA256: calibSHA256,
            layer: calibration.layer,
            projectedDim: calibration.projectedDim)
    }

    public func compileRule(
        _ rule: FactEditRule,
        runner: any PartialForwardCapable,
        tokenizer: any MLXLMCommon.Tokenizer
    ) throws -> (keyBits: [UInt16], threshold: Float, targetTokens: [Int32]) {
        let anchors = try compileRuleAnchors(rule, runner: runner, tokenizer: tokenizer)
        let firstKey = Array(anchors.keyBits.prefix(calibration.projectedDim))
        return (firstKey, anchors.thresholds.first ?? 0, anchors.targetTokens)
    }

    public func compileRuleAnchors(
        _ rule: FactEditRule,
        runner: any PartialForwardCapable,
        tokenizer: any MLXLMCommon.Tokenizer
    ) throws -> CompiledRuleAnchors {
        if rule.tombstone {
            return CompiledRuleAnchors(
                keyBits: [UInt16](repeating: 0, count: calibration.projectedDim),
                thresholds: [0],
                targetTokens: [])
        }
        guard !rule.calibrationPrompts.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "DKE rule \(rule.id) requires at least one calibration prompt")
        }
        let formattedTarget = rule.boundaryPolicy.formatTarget(rule.targetText, calibrationPrompts: rule.calibrationPrompts)
        let targetTokens = tokenizer.encode(text: formattedTarget, addSpecialTokens: false).map(Int32.init)
        if rule.mode == .override || !rule.targetText.isEmpty {
            guard !targetTokens.isEmpty else {
                throw BasaltError.invalidRequestStructure(details: "DKE rule \(rule.id) target '\(formattedTarget)' tokenized to empty sequence")
            }
        }
        let transform = WhiteningCalibrator.transform(for: calibration)
        let explicitPrompts = rule.calibrationPrompts
        let syntheticPrompts = Self.expandedSyntheticTemplates(for: rule)
        let hardPrompts = rule.hardNegativePrompts.isEmpty
            ? DKEParaphraseExpander.syntheticContrastiveNegatives(for: rule)
            : rule.hardNegativePrompts
        let allProjected = try projectPromptsBatched(
            explicitPrompts + syntheticPrompts + hardPrompts,
            runner: runner,
            tokenizer: tokenizer,
            transform: transform)
        let explicitEnd = explicitPrompts.count
        let syntheticEnd = explicitEnd + syntheticPrompts.count
        let explicitVecs = Array(allProjected[0 ..< explicitEnd])
        let templateVecs = Array(allProjected[explicitEnd ..< syntheticEnd])
        let unitHards = Array(allProjected[syntheticEnd...])
        let compiled = try DKEAnchorCompiler.compileAnchors(
            explicit: explicitVecs,
            templates: templateVecs,
            hardNegatives: unitHards,
            calibration: calibration,
            config: thresholdConfig)
        return CompiledRuleAnchors(
            keyBits: compiled.keyBits,
            thresholds: compiled.thresholds,
            targetTokens: targetTokens)
    }

    public func makeSingleRuleArtifact(
        _ rule: FactEditRule,
        compiled: CompiledRuleAnchors,
        defaultPrecedence: OverlayPrecedence = .base
    ) throws -> BWSEArtifact {
        let fp = try BWSEArtifact.computeOverlayFingerprint(for: [rule])
        let key = makeCacheKey(overlayFP: fp)
        let payloads = try BWSECompiledPayloads(
            shape: BWSEShape(
                layer: calibration.layer,
                hiddenDim: calibration.hiddenDim,
                projectedDim: calibration.projectedDim),
            keysFP16Bits: compiled.keyBits,
            thresholds: compiled.thresholds,
            anchorCounts: [UInt32(compiled.anchorCount)],
            targetTokenCounts: [UInt32(compiled.targetTokens.count)],
            targetTokens: compiled.targetTokens)
        return try BWSEArtifact(
            rules: [rule],
            defaultPrecedence: defaultPrecedence,
            cacheKey: key,
            compiled: payloads)
    }
}

extension DKERuleCompiler {
    public func compileArtifact(
        _ artifact: BWSEArtifact,
        runner: any PartialForwardCapable,
        tokenizer: any MLXLMCommon.Tokenizer,
        forceRecompile: Bool = false
    ) throws -> (artifact: BWSEArtifact, report: DKECompilationReport) {
        let started = ContinuousClock.now
        if !forceRecompile,
           artifact.cacheHit(
               modelFP: modelFP,
               tokSHA256: tokSHA256,
               calibSHA256: calibSHA256,
               layer: calibration.layer,
               projectedDim: calibration.projectedDim),
           let existingKey = artifact.cacheKey {
            let active = FactFSM.resolveActiveOverlay(
                artifact.compiled?.compiledRules(for: artifact.rules, precedence: artifact.defaultPrecedence).map(\.compiled) ?? []
            ).count
            let report = DKECompilationReport(
                overlayFP: artifact.overlayFP,
                cacheHit: true,
                ruleCount: artifact.rules.count,
                activeRuleCount: active,
                recompiledRules: 0,
                elapsedSeconds: (ContinuousClock.now - started).inSeconds,
                cacheKey: existingKey)
            return (artifact, report)
        }

        let compiled = try compileAllRules(artifact.rules, runner: runner, tokenizer: tokenizer)
        let key = makeCacheKey(overlayFP: artifact.overlayFP)
        let next = try BWSEArtifact(
            rules: artifact.rules,
            defaultPrecedence: artifact.defaultPrecedence,
            cacheKey: key,
            compiled: compiled.payloads)
        let activeCount = FactFSM.resolveActiveOverlay(
            compiled.payloads.compiledRules(for: next.rules, precedence: next.defaultPrecedence).map(\.compiled)
        ).count
        let report = DKECompilationReport(
            overlayFP: next.overlayFP,
            cacheHit: false,
            ruleCount: next.rules.count,
            activeRuleCount: activeCount,
            recompiledRules: compiled.nonTombstoneCount,
            elapsedSeconds: (ContinuousClock.now - started).inSeconds,
            cacheKey: key)
        return (next, report)
    }

    public func appendRule(
        _ rule: FactEditRule,
        to existing: BWSEArtifact?,
        defaultPrecedence: OverlayPrecedence = .base,
        runner: any PartialForwardCapable,
        tokenizer: any MLXLMCommon.Tokenizer
    ) throws -> (artifact: BWSEArtifact, latencyMs: Double) {
        let started = ContinuousClock.now
        let compiledSingle = try compileRuleAnchors(rule, runner: runner, tokenizer: tokenizer)
        let updated: BWSEArtifact
        if let existing,
           existing.cacheHit(
               modelFP: modelFP,
               tokSHA256: tokSHA256,
               calibSHA256: calibSHA256,
               layer: calibration.layer,
               projectedDim: calibration.projectedDim) {
            let nextKey = makeCacheKey(overlayFP: existing.overlayFP)
            updated = try existing.withCompiledRule(
                rule,
                keyBits: compiledSingle.keyBits,
                thresholds: compiledSingle.thresholds,
                targetTokens: compiledSingle.targetTokens,
                cacheKey: nextKey)
        } else if existing == nil || existing?.rules.isEmpty == true {
            updated = try makeSingleRuleArtifact(
                rule,
                compiled: compiledSingle,
                defaultPrecedence: existing?.defaultPrecedence ?? defaultPrecedence)
        } else {
            let merged = try (existing?.withUncompiledRule(rule)) ?? BWSEArtifact(rules: [rule], defaultPrecedence: defaultPrecedence)
            updated = try compileArtifact(merged, runner: runner, tokenizer: tokenizer, forceRecompile: true).artifact
        }
        let elapsedMs = (ContinuousClock.now - started).inSeconds * 1000.0
        return (updated, elapsedMs)
    }
}

extension DKERuleCompiler {
    private func compileAllRules(
        _ rules: [FactEditRule],
        runner: any PartialForwardCapable,
        tokenizer: any MLXLMCommon.Tokenizer
    ) throws -> (payloads: BWSECompiledPayloads, nonTombstoneCount: Int) {
        var keys: [UInt16] = []
        var thresholds: [Float] = []
        var anchorCounts: [UInt32] = []
        var counts: [UInt32] = []
        var tokens: [Int32] = []
        keys.reserveCapacity(rules.count * calibration.projectedDim * 4)
        thresholds.reserveCapacity(rules.count * 4)
        anchorCounts.reserveCapacity(rules.count)
        counts.reserveCapacity(rules.count)
        var nonTombstones = 0

        for (index, rule) in rules.enumerated() {
            try Task.checkCancellation()
            let single = try compileRuleAnchors(rule, runner: runner, tokenizer: tokenizer)
            keys.append(contentsOf: single.keyBits)
            thresholds.append(contentsOf: single.thresholds)
            anchorCounts.append(UInt32(single.anchorCount))
            counts.append(UInt32(single.targetTokens.count))
            tokens.append(contentsOf: single.targetTokens)
            if !rule.tombstone { nonTombstones += 1 }
            if index > 0, index.isMultiple(of: 256) {
                Memory.clearCache()
            }
        }
        let payloads = try BWSECompiledPayloads(
            shape: BWSEShape(layer: calibration.layer, hiddenDim: calibration.hiddenDim, projectedDim: calibration.projectedDim),
            keysFP16Bits: keys,
            thresholds: thresholds,
            anchorCounts: anchorCounts,
            targetTokenCounts: counts,
            targetTokens: tokens)
        return (payloads, nonTombstones)
    }

    private func projectPromptsBatched(
        _ prompts: [String],
        runner: any PartialForwardCapable,
        tokenizer: any MLXLMCommon.Tokenizer,
        transform: WhiteningTransform
    ) throws -> [[Float]] {
        guard !prompts.isEmpty else { return [] }
        let encoded = try prompts.map { prompt -> [Int] in
            let ids = WhiteningCalibrator.encodeWithBOS(prompt, tokenizer: tokenizer)
            guard !ids.isEmpty else {
                throw BasaltError.invalidRequestStructure(details: "DKE prompt '\(prompt.prefix(40))' tokenized to empty sequence")
            }
            return ids
        }
        let rawRows = try captureBatchedLastTokenResiduals(
            tokenSequences: encoded,
            runner: runner,
            tokenizer: tokenizer)
        let flat = rawRows.flatMap { $0 }
        let projectedFlat = transform.projectAndNormalizeBatch(flat, count: rawRows.count)
        let dp = calibration.projectedDim
        return (0 ..< rawRows.count).map { idx in
            Array(projectedFlat[(idx * dp) ..< ((idx + 1) * dp)])
        }
    }

    private func captureBatchedLastTokenResiduals(
        tokenSequences: [[Int]],
        runner: any PartialForwardCapable,
        tokenizer: any MLXLMCommon.Tokenizer
    ) throws -> [[Float]] {
        guard tokenSequences.count > 1 else {
            let raw = try PartialForwardRunner.captureLastTokenResidual(
                runner: runner, tokens: tokenSequences[0], layer: calibration.layer)
            try validateHiddenDim(raw.count)
            return [raw]
        }
        let maxLen = tokenSequences.map(\.count).max() ?? 0
        let padID = Int32(tokenizer.bosToken.flatMap(tokenizer.convertTokenToId) ?? tokenizer.eosTokenId ?? 0)
        var flatTokens = [Int32](repeating: padID, count: tokenSequences.count * maxLen)
        for (row, seq) in tokenSequences.enumerated() {
            let base = row * maxLen
            for (col, tok) in seq.enumerated() {
                flatTokens[base + col] = Int32(tok)
            }
        }
        let batch = MLXArray(flatTokens, [tokenSequences.count, maxLen])
        if let hiddenByLayer = try? runner.partialForwardHiddenStates(tokens: batch, throughLayer: calibration.layer),
           let hidden = hiddenByLayer[calibration.layer],
           hidden.ndim == 3,
           hidden.dim(0) == tokenSequences.count {
            let picked = tokenSequences.enumerated().map { row, seq in
                hidden[row, seq.count - 1, 0...].asType(.float32)
            }
            let stackedRows = stacked(picked, axis: 0)
            eval(stackedRows)
            let d = stackedRows.dim(-1)
            try validateHiddenDim(d)
            let flat = stackedRows.asArray(Float.self)
            return (0 ..< tokenSequences.count).map { row in
                Array(flat[(row * d) ..< ((row + 1) * d)])
            }
        }
        return try tokenSequences.map { seq in
            let raw = try PartialForwardRunner.captureLastTokenResidual(runner: runner, tokens: seq, layer: calibration.layer)
            try validateHiddenDim(raw.count)
            return raw
        }
    }

    private func validateHiddenDim(_ count: Int) throws {
        guard count == calibration.hiddenDim else {
            throw BasaltError.invalidRequestStructure(
                details: "DKE residual hiddenDim \(count) mismatches calibration hiddenDim \(calibration.hiddenDim)")
        }
    }
}

extension DKERuleCompiler {
    static func expandedSyntheticTemplates(for rule: FactEditRule) -> [String] {
        DKEParaphraseExpander.expandedTemplates(for: rule)
    }

    static func buildDiscriminativeKey(
        explicit: [[Float]],
        templates: [[Float]],
        hardNegatives: [[Float]],
        dimension: Int
    ) throws -> [Float] {
        try DKEAnchorCompiler.buildDiscriminativeKey(
            explicit: explicit,
            templates: templates,
            hardNegatives: hardNegatives,
            dimension: dimension)
    }

    static func calibratedThreshold(
        estimate: DKEThresholdEstimate,
        empiricalBackgroundMax: Double,
        explicitVecs: [[Float]],
        unitKey: [Float],
        config: DKEThresholdConfig
    ) -> Float {
        DKEAnchorCompiler.calibratedLegacyThreshold(
            estimate: estimate,
            empiricalBackgroundMax: empiricalBackgroundMax,
            explicitVecs: explicitVecs,
            unitKey: unitKey,
            config: config)
    }
}

enum BWSEOverlayStackResolver {
    static func resolve(
        entries: [(compiled: CompiledFactRule, keyBits: ArraySlice<UInt16>)]
    ) -> (rules: [CompiledFactRule], keysFP16Bits: [UInt16]) {
        let ordered = entries.enumerated().sorted { lhs, rhs in
            if lhs.element.compiled.precedence != rhs.element.compiled.precedence {
                return lhs.element.compiled.precedence > rhs.element.compiled.precedence
            }
            return lhs.offset > rhs.offset
        }.map(\.element)

        var replacedIDs = Set<UUID>()
        var kept: [(compiled: CompiledFactRule, keyBits: ArraySlice<UInt16>)] = []
        for entry in ordered {
            if let old = entry.compiled.rule.replacesRuleID {
                replacedIDs.insert(old)
            }
            let ruleID = entry.compiled.rule.id
            guard !entry.compiled.rule.tombstone, !replacedIDs.contains(ruleID) else {
                replacedIDs.insert(ruleID)
                continue
            }
            replacedIDs.insert(ruleID)
            kept.append(entry)
        }

        let resolvedEntries = kept.reversed()
        var rules: [CompiledFactRule] = []
        var keys: [UInt16] = []
        rules.reserveCapacity(kept.count)
        for entry in resolvedEntries {
            rules.append(entry.compiled)
            keys.append(contentsOf: entry.keyBits)
        }
        return (rules, keys)
    }
}
