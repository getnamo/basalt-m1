import BasaltCore
import BasaltDKECore
import CryptoKit
import Foundation
import MLX
import MLXGuidedGeneration
import MLXLMCommon

public struct CompiledOverlaySnapshot: Sendable, Equatable {
    public let generation: UInt64
    public let overlayNames: [String]
    public let layer: Int
    public let hiddenDim: Int
    public let projectedDim: Int
    public let mu: [Float]
    public let wWhit: [Float]
    public let rules: [CompiledFactRule]
    public let keysFP16Bits: [UInt16]
    public let gate: AhoCorasickGate
    public let vocab: VocabRawBytesTable
    public let interventionConfig: DKEInterventionConfig
    public let cacheKeySummary: String

    public var totalAnchorCount: Int {
        rules.reduce(0) { $0 + $1.anchorThresholds.count }
    }

    public static func == (lhs: CompiledOverlaySnapshot, rhs: CompiledOverlaySnapshot) -> Bool {
        lhs.generation == rhs.generation
            && lhs.overlayNames == rhs.overlayNames
            && lhs.layer == rhs.layer
            && lhs.hiddenDim == rhs.hiddenDim
            && lhs.projectedDim == rhs.projectedDim
            && lhs.rules == rhs.rules
            && lhs.keysFP16Bits == rhs.keysFP16Bits
            && lhs.cacheKeySummary == rhs.cacheKeySummary
    }
}

public struct BWSEStoreOptions: Sendable {
    public var vocabOverride: VocabRawBytesTable?
    public var modelDirectory: URL?
    public var thresholdConfig: DKEThresholdConfig
    public var interventionConfig: DKEInterventionConfig

    public init(
        vocabOverride: VocabRawBytesTable? = nil,
        modelDirectory: URL? = nil,
        thresholdConfig: DKEThresholdConfig = DKEThresholdConfig(),
        interventionConfig: DKEInterventionConfig = DKEInterventionConfig()
    ) {
        self.vocabOverride = vocabOverride
        self.modelDirectory = modelDirectory
        self.thresholdConfig = thresholdConfig
        self.interventionConfig = interventionConfig
    }
}

public actor BWSEOverlayStore {
    private struct StoredOverlay {
        var artifact: BWSEArtifact
        var sourceURL: URL?
        var precedenceOverride: OverlayPrecedence?
    }

    public let calibration: DKECalibArtifact
    public let calibSHA256: String
    public let modelFP: String
    public let tokSHA256: String
    public let vocab: VocabRawBytesTable
    public let thresholdConfig: DKEThresholdConfig
    public let interventionConfig: DKEInterventionConfig

    private var overlays: [String: StoredOverlay] = [:]
    private var registrationOrder: [String] = []
    private var snapshotCache: [String: CompiledOverlaySnapshot] = [:]
    private var generation: UInt64 = 0

    public init(
        calibration: DKECalibArtifact,
        calibSHA256: String,
        modelFP: String,
        tokSHA256: String,
        vocab: VocabRawBytesTable,
        options: BWSEStoreOptions = BWSEStoreOptions()
    ) {
        self.calibration = calibration
        self.calibSHA256 = calibSHA256
        self.modelFP = modelFP
        self.tokSHA256 = tokSHA256
        self.vocab = vocab
        self.thresholdConfig = options.thresholdConfig
        self.interventionConfig = options.interventionConfig
    }

    public func registeredNames() -> [String] {
        registrationOrder
    }

    public func artifact(named name: String) -> BWSEArtifact? {
        overlays[name]?.artifact
    }

    public func register(
        _ artifact: BWSEArtifact,
        named name: String,
        sourceURL: URL? = nil,
        precedenceOverride: OverlayPrecedence? = nil
    ) throws(BasaltError) {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("/"), !trimmed.contains("\\"), !trimmed.contains(",") else {
            throw .invalidRequestStructure(details: "invalid DKE overlay name '\(name)'")
        }
        guard artifact.cacheHit(
            modelFP: modelFP,
            tokSHA256: tokSHA256,
            calibSHA256: calibSHA256,
            layer: calibration.layer,
            projectedDim: calibration.projectedDim) else {
            throw .invalidRequestStructure(
                details: "DKE overlay '\(trimmed)' is not compiled for the active model/calibration/tokenizer; run recompile first")
        }
        if overlays[trimmed] == nil {
            registrationOrder.append(trimmed)
        }
        overlays[trimmed] = StoredOverlay(artifact: artifact, sourceURL: sourceURL, precedenceOverride: precedenceOverride)
        generation &+= 1
        snapshotCache.removeAll(keepingCapacity: true)
    }

    public func unregister(named name: String) {
        guard overlays.removeValue(forKey: name) != nil else { return }
        registrationOrder.removeAll { $0 == name }
        generation &+= 1
        snapshotCache.removeAll(keepingCapacity: true)
    }

    public func saveOverlay(named name: String, to url: URL) throws {
        guard let stored = overlays[name] else {
            throw BasaltError.invalidRequestStructure(details: "unknown DKE overlay '\(name)'")
        }
        try withTaskCancellationShield {
            try BWSEFormat.write(stored.artifact, to: url, preservingCoWFrom: stored.sourceURL)
        }
        overlays[name]?.sourceURL = url
    }

    @discardableResult
    public func cloneOverlay(named name: String, to destination: URL) throws -> Bool {
        guard let stored = overlays[name] else {
            throw BasaltError.invalidRequestStructure(details: "unknown DKE overlay '\(name)'")
        }
        if let sourceURL = stored.sourceURL, FileManager.default.fileExists(atPath: sourceURL.path) {
            return try withTaskCancellationShield {
                try BWSEFormat.cloneCoW(from: sourceURL, to: destination)
            }
        }
        try saveOverlay(named: name, to: destination)
        return false
    }

    public func snapshot(forStack names: [String]? = nil) throws(BasaltError) -> CompiledOverlaySnapshot? {
        let requested = names ?? registrationOrder
        guard !requested.isEmpty else { return nil }
        for name in requested where overlays[name] == nil {
            let served = registrationOrder.isEmpty ? "none" : registrationOrder.joined(separator: ", ")
            throw .invalidRequestStructure(details: "unknown DKE overlay '\(name)'; registered overlays: \(served)")
        }
        let cacheKey = "\(generation)|\(requested.joined(separator: "\u{1F}"))"
        if let cached = snapshotCache[cacheKey] {
            return cached
        }
        var combined: [(compiled: CompiledFactRule, keyBits: ArraySlice<UInt16>)] = []
        var summaryParts: [String] = []
        for name in requested {
            guard let entry = overlays[name], let compiled = entry.artifact.compiled else { continue }
            let effPrec = entry.precedenceOverride ?? entry.artifact.defaultPrecedence
            combined.append(contentsOf: compiled.compiledRules(for: entry.artifact.rules, precedence: effPrec))
            summaryParts.append("\(name):\(entry.artifact.overlayFP.prefix(8))")
        }
        let resolved = BWSEOverlayStackResolver.resolve(entries: combined)
        let gate = AhoCorasickGate(ruleAliases: resolved.rules.map(\.rule.subjectAliases))
        let snapshot = CompiledOverlaySnapshot(
            generation: generation,
            overlayNames: requested,
            layer: calibration.layer,
            hiddenDim: calibration.hiddenDim,
            projectedDim: calibration.projectedDim,
            mu: calibration.mu,
            wWhit: calibration.wWhit,
            rules: resolved.rules,
            keysFP16Bits: resolved.keysFP16Bits,
            gate: gate,
            vocab: vocab,
            interventionConfig: interventionConfig,
            cacheKeySummary: summaryParts.joined(separator: ","))
        snapshotCache[cacheKey] = snapshot
        return snapshot
    }

    public func applyOnlineEdit(
        rule: FactEditRule,
        toOverlay name: String,
        defaultPrecedence: OverlayPrecedence = .base,
        container: ModelContainer,
        modelDirectory: URL? = nil,
        persistTo url: URL? = nil
    ) async throws -> (artifact: BWSEArtifact, latencyMs: Double) {
        let compiler = DKERuleCompiler(
            calibration: calibration,
            calibSHA256: calibSHA256,
            modelFP: modelFP,
            tokSHA256: tokSHA256,
            thresholdConfig: thresholdConfig)
        let started = ContinuousClock.now
        let compiledSingle = try await container.performEvaluating(nonSendable: ()) { context, _ in
            let runner = PartialForwardRunner(model: context.model, modelDirectory: modelDirectory)
            return try compiler.compileRuleAnchors(rule, runner: runner, tokenizer: context.tokenizer)
        }
        let existingEntry = overlays[name]
        let updated: BWSEArtifact
        if let latest = existingEntry?.artifact,
           latest.cacheHit(
               modelFP: modelFP,
               tokSHA256: tokSHA256,
               calibSHA256: calibSHA256,
               layer: calibration.layer,
               projectedDim: calibration.projectedDim) {
            updated = try latest.withCompiledRule(
                rule,
                keyBits: compiledSingle.keyBits,
                thresholds: compiledSingle.thresholds,
                targetTokens: compiledSingle.targetTokens,
                cacheKey: compiler.makeCacheKey(overlayFP: latest.overlayFP))
        } else if existingEntry == nil || existingEntry?.artifact.rules.isEmpty == true {
            updated = try compiler.makeSingleRuleArtifact(
                rule,
                compiled: compiledSingle,
                defaultPrecedence: existingEntry?.artifact.defaultPrecedence ?? defaultPrecedence)
        } else {
            let seedRules = (existingEntry?.artifact.rules ?? []) + [rule]
            let emptySeed = try BWSEArtifact(rules: seedRules, defaultPrecedence: existingEntry?.artifact.defaultPrecedence ?? defaultPrecedence)
            let recomp = try await container.performEvaluating(nonSendable: ()) { context, _ in
                let runner = PartialForwardRunner(model: context.model, modelDirectory: modelDirectory)
                return try compiler.compileArtifact(emptySeed, runner: runner, tokenizer: context.tokenizer, forceRecompile: true).artifact
            }
            updated = recomp
        }
        let resolvedURL = url ?? overlays[name]?.sourceURL
        try register(updated, named: name, sourceURL: resolvedURL, precedenceOverride: existingEntry?.precedenceOverride)
        if let targetURL = resolvedURL {
            try saveOverlay(named: name, to: targetURL)
        }
        let latencyMs = (ContinuousClock.now - started).inSeconds * 1000.0
        return (updated, latencyMs)
    }
}

extension BWSEOverlayStore {
    public static func makeStore(
        calibration: DKECalibArtifact,
        calibSHA256: String,
        container: ModelContainer,
        options: BWSEStoreOptions = BWSEStoreOptions()
    ) async -> (store: BWSEOverlayStore, compiler: DKERuleCompiler) {
        let modelDirectory = options.modelDirectory
        let vocabOverride = options.vocabOverride
        let identity = await container.performEvaluating(nonSendable: ()) { context, _ in
            let modelFP = WhiteningCalibrator.resolveModelFingerprint(model: context.model)
            let tokSHA = WhiteningCalibrator.resolveTokenizerSHA256(
                tokenizer: context.tokenizer,
                modelDirectory: modelDirectory)
            let vocabSize = TokenizerVocabExtractor.extractForGrammar(from: context.tokenizer).vocab.count
            let vocab = vocabOverride ?? VocabRawBytesTable.fromTokenizer(context.tokenizer, vocabularySize: vocabSize)
            return (modelFP, tokSHA, vocab)
        }
        let compiler = DKERuleCompiler(
            calibration: calibration,
            calibSHA256: calibSHA256,
            modelFP: identity.0,
            tokSHA256: identity.1,
            thresholdConfig: options.thresholdConfig)
        let store = BWSEOverlayStore(
            calibration: calibration,
            calibSHA256: calibSHA256,
            modelFP: identity.0,
            tokSHA256: identity.1,
            vocab: identity.2,
            options: options)
        return (store, compiler)
    }

    public static func loadFromDisk(
        calibrationURL: URL,
        overlays: [(name: String, url: URL)],
        container: ModelContainer,
        options: BWSEStoreOptions = BWSEStoreOptions(),
        persistRecompiled: Bool = false
    ) async throws -> (store: BWSEOverlayStore, reports: [String: DKECompilationReport]) {
        let calibration = try DKECalibFormat.read(from: calibrationURL)
        let calibSHA = try DKERuleCompiler.sha256Hex(of: calibrationURL)
        let (store, compiler) = await makeStore(
            calibration: calibration,
            calibSHA256: calibSHA,
            container: container,
            options: options)

        let rawArtifacts = try overlays.map { entry in
            (name: entry.name, url: entry.url, artifact: try BWSEFormat.read(from: entry.url))
        }
        let modelDirectory = options.modelDirectory
        let compiledResults = try await container.performEvaluating(nonSendable: ()) { context, _ in
            let runner = PartialForwardRunner(model: context.model, modelDirectory: modelDirectory)
            var results: [(name: String, url: URL, artifact: BWSEArtifact, report: DKECompilationReport)] = []
            for item in rawArtifacts {
                let compiled = try compiler.compileArtifact(item.artifact, runner: runner, tokenizer: context.tokenizer)
                results.append((item.name, item.url, compiled.artifact, compiled.report))
            }
            return results
        }
        var reports: [String: DKECompilationReport] = [:]
        for item in compiledResults {
            try await store.register(item.artifact, named: item.name, sourceURL: item.url)
            if persistRecompiled && !item.report.cacheHit {
                try await store.saveOverlay(named: item.name, to: item.url)
            }
            reports[item.name] = item.report
        }
        return (store, reports)
    }
}
