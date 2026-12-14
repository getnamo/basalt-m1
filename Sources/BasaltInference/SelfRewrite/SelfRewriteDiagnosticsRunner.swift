import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

private final class HiddenSequenceProbe: ForwardProbe {
    let layerFilter: Set<Int>?
    var captures: [Int: MLXArray] = [:]

    init(layerFilter: Set<Int>?) {
        self.layerFilter = layerFilter
    }

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        if let layerFilter, !layerFilter.contains(layer) { return hidden }
        let sequence: MLXArray
        if hidden.ndim >= 3 {
            sequence = hidden[0, 0..., 0...].asType(.float32)
        } else {
            sequence = hidden.reshaped(-1, hidden.dim(-1)).asType(.float32)
        }
        captures[layer] = sequence
        return hidden
    }

    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func expertMask(layer: Int) -> MLXArray? { nil }
    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {}
}

private enum HiddenStateAnalyzer {
    static func summarizeLayer(
        layer: Int,
        perText: [MLXArray],
        mode: HiddenReadMode
    ) -> HiddenReadLayerReport {
        var allVectors: [[Float]] = []
        var lagProfiles: [HiddenLagSummary] = []
        for seq in perText {
            let vectors = extractVectors(seq: seq, mode: mode)
            allVectors.append(contentsOf: vectors)
            if case .periodicityLag(_, let maxLag) = mode {
                lagProfiles.append(HiddenStatePeriodicity.lagProfile(vectors: vectors, maxLag: maxLag))
            }
        }
        let norms = allVectors.map(vectorL2Norm)
        let stepCosines = adjacentCosines(allVectors)
        return HiddenReadLayerReport(
            layer: layer,
            positionCount: allVectors.count,
            positionNorms: norms,
            stepCosines: stepCosines,
            meanVectorNorm: meanVectorL2Norm(allVectors),
            periodicity: mergeLagProfiles(lagProfiles)
        )
    }

    private static func extractVectors(seq: MLXArray, mode: HiddenReadMode) -> [[Float]] {
        let len = seq.dim(0)
        guard len > 0 else { return [] }
        switch mode {
        case .meanAnswer:
            return [seq.mean(axis: 0).asArray(Float.self)]
        case .lastK(let k), .periodicityLag(let k, _):
            let count = min(max(1, k), len)
            return ((len - count) ..< len).map { seq[$0].asArray(Float.self) }
        case .strideK(let k):
            return stride(from: 0, to: len, by: max(1, k)).map { seq[$0].asArray(Float.self) }
        }
    }

    private static func adjacentCosines(_ vectors: [[Float]]) -> [Double] {
        guard vectors.count >= 2 else { return [] }
        return (1 ..< vectors.count).map { idx in
            HiddenStatePeriodicity.cosineSimilarity(vectors[idx - 1], vectors[idx])
        }
    }

    private static func mergeLagProfiles(_ profiles: [HiddenLagSummary]) -> HiddenLagSummary? {
        guard !profiles.isEmpty else { return nil }
        if profiles.count == 1 { return profiles[0] }
        let maxLen = profiles.map(\.lagCosines.count).max() ?? 0
        guard maxLen > 0 else { return HiddenLagSummary(bestLag: nil, peakCosine: 0, lagCosines: []) }
        var averaged: [Double] = []
        averaged.reserveCapacity(maxLen)
        var bestLag: Int?
        var peak = -Double.greatestFiniteMagnitude
        for idx in 0 ..< maxLen {
            let vals = profiles.compactMap { idx < $0.lagCosines.count ? $0.lagCosines[idx] : nil }
            let mean = vals.reduce(0.0, +) / Double(max(1, vals.count))
            averaged.append(mean)
            if mean > peak {
                peak = mean
                bestLag = idx + 1
            }
        }
        return HiddenLagSummary(bestLag: bestLag, peakCosine: bestLag == nil ? 0 : peak, lagCosines: averaged)
    }

    private static func vectorL2Norm(_ v: [Float]) -> Float {
        let sq = v.reduce(0.0) { $0 + Double($1) * Double($1) }
        return Float(sqrt(sq))
    }

    private static func meanVectorL2Norm(_ vectors: [[Float]]) -> Float? {
        guard let width = vectors.first?.count, width > 0 else { return nil }
        var acc = [Double](repeating: 0.0, count: width)
        var count = 0
        for vec in vectors where vec.count == width {
            for idx in 0 ..< width { acc[idx] += Double(vec[idx]) }
            count += 1
        }
        guard count > 0 else { return nil }
        let denom = Double(count)
        let sq = acc.reduce(0.0) { $0 + ($1 / denom) * ($1 / denom) }
        return Float(sqrt(sq))
    }
}

extension Gemma4SessionInspector {
    public static func scanOutliers(
        in model: Module,
        filter: String? = nil,
        topK: Int? = nil,
        topology: Gemma4EditTopology? = nil,
        scope: EditTargetScope = .textBackboneOnly
    ) -> [TensorOutlierScanEntry] {
        let cap = max(1, min(topK ?? 20, 64))
        let trimmed = filter?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        var entries: [TensorOutlierScanEntry] = []
        for view in WeightView.all(in: model) {
            guard EditProgramValidator.forbiddenTargetKind(for: view.name, scope: scope) == nil else { continue }
            guard trimmed.isEmpty
                || view.name.contains(trimmed)
                || EditProgramValidator.matchesPattern(view.name, pattern: trimmed) else { continue }
            guard let entry = outlierEntry(for: view, topology: topology) else { continue }
            entries.append(entry)
        }
        entries.sort {
            if $0.outlierRatio != $1.outlierRatio { return $0.outlierRatio > $1.outlierRatio }
            if $0.maxAbs != $1.maxAbs { return $0.maxAbs > $1.maxAbs }
            return $0.name < $1.name
        }
        return Array(entries.prefix(cap))
    }

    private static func outlierEntry(
        for view: WeightView,
        topology: Gemma4EditTopology?
    ) -> TensorOutlierScanEntry? {
        guard !view.extent.isEmpty else { return nil }
        let count = view.extent[0]
        let rowElements = view.extent.dropFirst().reduce(1, *)
        guard count > 0, rowElements > 0 else { return nil }
        let measured = TensorStatistics.measure(rows: view.rows, count: count, rowElements: rowElements)
        let stats = measured.statistics
        let maxAbs = max(abs(stats.min), abs(stats.max))
        let absMedian: Float = measured.percentiles.count > 2 ? measured.percentiles[2] : 0
        let metrics = TensorOutlierScanEntry.Metrics(
            maxAbs: maxAbs,
            absMedian: absMedian,
            outlierRatio: maxAbs / max(absMedian, Float(1e-6)),
            std: stats.std,
            l2Norm: stats.l2
        )
        return TensorOutlierScanEntry(
            name: view.name,
            shape: view.shape,
            metrics: metrics,
            blastRadiusWarning: topology?.blastRadiusWarning(for: view.name)
        )
    }

    public static func captureHiddenSequences(
        model: any LanguageModel,
        tokens: [Int32],
        layers: Set<Int>? = nil
    ) -> [Int: MLXArray] {
        guard !tokens.isEmpty else { return [:] }
        if let partial = PartialHiddenCapture.capture(model: model, tokens: tokens, layers: layers) {
            return partial
        }
        let probe = HiddenSequenceProbe(layerFilter: layers)
        let input = MLXArray(tokens)[.newAxis]
        let out: MLXArray
        if let probable = model as? any BasaltProbableModel {
            out = probable.forwardWithProbe(input, cache: nil, probe: probe)
        } else {
            out = withBasaltForwardProbe(probe) { model(LMInput.Text(tokens: input), cache: nil, state: nil).logits }
        }
        eval(out)
        for array in probe.captures.values {
            eval(array)
        }
        return probe.captures
    }

    public static func readHidden(
        model: any LanguageModel,
        tokensPerText: [[Int32]],
        layers: Set<Int>? = nil,
        mode: HiddenReadMode = .meanAnswer
    ) -> [HiddenReadLayerReport] {
        let sequences = tokensPerText.compactMap { tokens -> [Int: MLXArray]? in
            guard !tokens.isEmpty else { return nil }
            return captureHiddenSequences(model: model, tokens: tokens, layers: layers)
        }
        var layerSet = Set<Int>()
        for seqMap in sequences {
            layerSet.formUnion(seqMap.keys)
        }
        return layerSet.sorted().map { layer in
            HiddenStateAnalyzer.summarizeLayer(
                layer: layer,
                perText: sequences.compactMap { $0[layer] },
                mode: mode
            )
        }
    }
}

enum SelfRewriteCensusOps {
    private struct StartingDiagnosisObservation: Encodable {
        let problemCount: Int
        let baseAccuracy: Double
        let finishedAccuracy: Double
        let cutRate: Double
        let loopRate: Double
        let meanTokens: Double
        let censusPath: String?

        enum CodingKeys: String, CodingKey {
            case problemCount = "problem_count"
            case baseAccuracy = "base_accuracy"
            case finishedAccuracy = "finished_accuracy"
            case cutRate = "cut_rate"
            case loopRate = "loop_rate"
            case meanTokens = "mean_tokens"
            case censusPath = "census_path"
        }
    }

    private struct PracticeSampleObservation: Encodable {
        let problemId: String
        let basePassed: Bool
        let baseExtracted: String?
        let baseDetail: String?
        let editedPassed: Bool
        let editedExtracted: String?
        let editedDetail: String?
    }

    private struct PracticeObservationPayload: Encodable {
        let problemCount: Int
        let baseAccuracy: Double
        let editedAccuracy: Double
        let delta: Double
        let standardError: Double
        let wrongToRight: Int
        let rightToWrong: Int
        let baseCutRate: Double?
        let editedCutRate: Double?
        let baseLoopRate: Double?
        let editedLoopRate: Double?
        let meanBaseTokens: Double?
        let meanEditedTokens: Double?
        let artifactPath: String?
        let samples: [PracticeSampleObservation]

        enum CodingKeys: String, CodingKey {
            case problemCount = "problem_count"
            case baseAccuracy = "base_accuracy"
            case editedAccuracy = "edited_accuracy"
            case delta
            case standardError = "standard_error"
            case wrongToRight = "wrong_to_right"
            case rightToWrong = "right_to_wrong"
            case baseCutRate = "base_cut_rate"
            case editedCutRate = "edited_cut_rate"
            case baseLoopRate = "base_loop_rate"
            case editedLoopRate = "edited_loop_rate"
            case meanBaseTokens = "mean_base_tokens"
            case meanEditedTokens = "mean_edited_tokens"
            case artifactPath = "artifact_path"
            case samples
        }
    }

    static func encodePracticeObservation(_ outcome: PairedPracticeOutcome) throws -> String {
        let s = outcome.summary
        let details = outcome.samples.map {
            PracticeSampleObservation(
                problemId: $0.problemId,
                basePassed: $0.baseGrade.passed,
                baseExtracted: truncatedField($0.baseGrade.extractedAnswer),
                baseDetail: truncatedField($0.baseGrade.detail),
                editedPassed: $0.editedGrade.passed,
                editedExtracted: truncatedField($0.editedGrade.extractedAnswer),
                editedDetail: truncatedField($0.editedGrade.detail)
            )
        }
        return try SelfRewriteSessionDriver.encodeJSON(PracticeObservationPayload(
            problemCount: s.problemCount,
            baseAccuracy: s.baseAccuracy,
            editedAccuracy: s.editedAccuracy,
            delta: s.delta,
            standardError: s.standardError,
            wrongToRight: s.wrongToRight,
            rightToWrong: s.rightToWrong,
            baseCutRate: s.baseCutRate,
            editedCutRate: s.editedCutRate,
            baseLoopRate: s.baseLoopRate,
            editedLoopRate: s.editedLoopRate,
            meanBaseTokens: s.meanBaseTokens,
            meanEditedTokens: s.meanEditedTokens,
            artifactPath: s.artifactPath,
            samples: details
        ))
    }

    static func runStartingDiagnosis(
        state: inout SelfRewriteSessionDriver.SessionRunState,
        copy: borrowing WeightCopy
    ) throws {
        let count = state.config.startingDiagnosisCount
        guard count > 0 else { return }
        let subset = Array(state.split.practice.prefix(count))
        guard !subset.isEmpty else { return }
        let model = try copy.model
        let seed = state.evalSpec.config.seeds.first ?? 42
        var samples: [PairedSamplePair] = []
        var records: [SelfRewriteCensusRecord] = []
        for problem in subset {
            let promptIds = state.evalSpec.encode(problem.prompt)
            let base = try PairedTestRunner.generateWithMetrics(
                promptIds: promptIds,
                model: model,
                seed: seed,
                spec: state.evalSpec
            )
            let grade = state.evalSpec.grader.grade(response: base.text, problem: problem)
            samples.append(censusSample(problemId: problem.id, seed: seed, grade: grade, completion: base))
            records.append(censusRecord(problemId: problem.id, seed: seed, grade: grade, completion: base))
        }
        let summary = PairedTestStatistics.summarize(samples)
        var censusPath: String?
        if let dir = state.config.artifactDirectory ?? state.config.outputDirectory {
            let fileURL = dir.appending(component: "census.jsonl")
            try SelfRewriteSessionDriver.writeCensusRecords(records, to: fileURL)
            censusPath = fileURL.path
        }
        let cutRate = summary.baseCutRate ?? 0
        let obs = StartingDiagnosisObservation(
            problemCount: summary.problemCount,
            baseAccuracy: summary.baseAccuracy,
            finishedAccuracy: max(0.0, 1.0 - cutRate),
            cutRate: cutRate,
            loopRate: summary.baseLoopRate ?? 0,
            meanTokens: summary.meanBaseTokens ?? 0,
            censusPath: censusPath
        )
        state.core.appendObservation(try SelfRewriteSessionDriver.encodeJSON(obs))
    }

    private static func truncatedField(_ value: String?, limit: Int = 160) -> String? {
        guard let value else { return nil }
        return value.count > limit ? String(value.prefix(limit)) + "..." : value
    }

    private static func censusSample(
        problemId: String,
        seed: UInt64,
        grade: PairedGradeResult,
        completion: PairedTestRunner.GeneratedCompletion
    ) -> PairedSamplePair {
        let metrics = PairedSampleMetrics(
            baseTokens: completion.tokenCount,
            editedTokens: completion.tokenCount,
            baseWasCut: completion.wasCut,
            editedWasCut: completion.wasCut,
            baseIsLooping: completion.isLooping,
            editedIsLooping: completion.isLooping
        )
        return PairedSamplePair(problemId: problemId, seed: seed, baseGrade: grade, editedGrade: grade, metrics: metrics)
    }

    private static func censusRecord(
        problemId: String,
        seed: UInt64,
        grade: PairedGradeResult,
        completion: PairedTestRunner.GeneratedCompletion
    ) -> SelfRewriteCensusRecord {
        SelfRewriteCensusRecord(
            problemId: problemId,
            seed: seed,
            base: SelfRewriteRunMetrics(
                passed: grade.passed,
                tokens: completion.tokenCount,
                wasCut: completion.wasCut,
                isLooping: completion.isLooping
            ),
            tailPreview: String(completion.text.suffix(240))
        )
    }
}

enum SelfRewriteDiagnosticOps {
    static func executeReadAction(
        _ action: EditSessionAction,
        state: inout SelfRewriteSessionDriver.SessionRunState,
        copy: borrowing WeightCopy
    ) throws {
        switch action {
        case .registerConstant(let key, let values, let shape):
            let array = try buildConstantArray(values: values, shape: shape, key: key)
            let summary = try state.registry.register(array, forKey: key)
            state.core.appendObservation(try SelfRewriteSessionDriver.encodeJSON(summary))
        case .registerContrast(let key, let positiveTexts, let negativeTexts, let layer, let aggregation):
            let request = ContrastRequest(
                key: key,
                positiveTexts: positiveTexts,
                negativeTexts: negativeTexts,
                layer: layer,
                aggregation: aggregation ?? .lastToken
            )
            let summary = try registerContrast(request, state: &state, copy: copy)
            state.core.appendObservation(try SelfRewriteSessionDriver.encodeJSON(summary))
        case .registerSlice(let key, let tensor, let slice):
            let array = try extractTensorSlice(name: tensor, slice: slice, in: try copy.model)
            let summary = try state.registry.register(array, forKey: key)
            state.core.appendObservation(try SelfRewriteSessionDriver.encodeJSON(summary))
        case .scanOutliers(let filter, let topK):
            let report = Gemma4SessionInspector.scanOutliers(
                in: try copy.model,
                filter: filter,
                topK: topK,
                topology: state.config.topology,
                scope: state.config.targetScope
            )
            state.core.appendObservation(try SelfRewriteSessionDriver.encodeJSON(report))
        case .readHidden(let texts, let layers, let mode):
            guard !texts.isEmpty else {
                throw WeightCopyError.invalidOperation("readHidden requires at least one text")
            }
            let encoded = texts.map { state.evalSpec.encode($0).map(Int32.init) }
            let report = Gemma4SessionInspector.readHidden(
                model: try copy.model,
                tokensPerText: encoded,
                layers: layers.map(Set.init),
                mode: mode ?? .meanAnswer
            )
            state.core.appendObservation(try SelfRewriteSessionDriver.encodeJSON(report))
        default:
            break
        }
    }

    private static func buildConstantArray(values: [Float], shape: [Int]?, key: String) throws -> MLXArray {
        guard !values.isEmpty, values.allSatisfy(\.isFinite) else {
            throw TensorRegistryError.nonFiniteTensor(key: key)
        }
        guard let shape else { return MLXArray(values).asType(.float32) }
        guard shape.allSatisfy({ $0 > 0 }) else {
            throw TensorRegistryError.invalidShape(key: key, detail: "shape dimensions must be positive")
        }
        let product = shape.reduce(1, *)
        guard product == values.count else {
            throw TensorRegistryError.invalidShape(key: key, detail: "shape \(shape) expects \(product) values, got \(values.count)")
        }
        return MLXArray(values).reshaped(shape).asType(.float32)
    }

    private struct ContrastRequest {
        let key: String
        let positiveTexts: [String]
        let negativeTexts: [String]
        let layer: Int
        let aggregation: ContrastAggregation
    }

    private static func registerContrast(
        _ request: ContrastRequest,
        state: inout SelfRewriteSessionDriver.SessionRunState,
        copy: borrowing WeightCopy
    ) throws -> TensorHandleSummary {
        guard !request.positiveTexts.isEmpty, !request.negativeTexts.isEmpty else {
            throw TensorRegistryError.invalidShape(key: request.key, detail: "positiveTexts and negativeTexts must be non-empty")
        }
        var nextBudget = state.core.budget
        try nextBudget.consumeForwardPasses(1)
        let model = try copy.model
        let posVectors = try request.positiveTexts.map {
            try hiddenSummaryVector(text: $0, layer: request.layer, aggregation: request.aggregation, model: model, encode: state.evalSpec.encode)
        }
        let negVectors = try request.negativeTexts.map {
            try hiddenSummaryVector(text: $0, layer: request.layer, aggregation: request.aggregation, model: model, encode: state.evalSpec.encode)
        }
        let summary = try state.registry.registerActivationContrast(key: request.key, positive: posVectors, negative: negVectors)
        state.core.budget = nextBudget
        return summary
    }

    static func hiddenSummaryVector(
        text: String,
        layer: Int,
        aggregation: ContrastAggregation,
        model: any LanguageModel,
        encode: @Sendable (String) -> [Int]
    ) throws -> MLXArray {
        let tokens = encode(text).map(Int32.init)
        guard !tokens.isEmpty else {
            throw WeightCopyError.invalidOperation("contrast text tokenized to empty sequence")
        }
        let captured = Gemma4SessionInspector.captureHiddenSequences(model: model, tokens: tokens, layers: [layer])
        guard let seq = captured[layer], seq.dim(0) > 0 else {
            throw WeightCopyError.invalidOperation("no hidden state captured at layer \(layer)")
        }
        let vec = aggregation == .lastToken ? seq[seq.dim(0) - 1] : seq.mean(axis: 0)
        eval(vec)
        return vec
    }

    private static func extractTensorSlice(
        name: String,
        slice: EditTensorSlice,
        in model: Module
    ) throws -> MLXArray {
        guard slice.start >= 0, slice.count > 0, slice.start <= Int.max - slice.count else {
            throw EditValidationError.invalidSlice(tensor: name, start: slice.start, count: slice.count, limit: nil)
        }
        let views = WeightView.all(in: model)
        guard let view = views.first(where: { $0.name == name }) else {
            throw EditValidationError.missingTensor(key: name)
        }
        let total = view.shape.reduce(1, *)
        guard slice.start + slice.count <= total else {
            throw EditValidationError.invalidSlice(tensor: name, start: slice.start, count: slice.count, limit: total)
        }
        let rowElements = max(1, view.shape.dropFirst().reduce(1, *))
        let startRow = slice.start / rowElements
        let endRow = min(view.shape[0], (slice.start + slice.count + rowElements - 1) / rowElements)
        let rowsFlat = view.rows(startRow ..< endRow).asType(.float32).flattened()
        let localOffset = slice.start - startRow * rowElements
        let sliced = rowsFlat[localOffset ..< (localOffset + slice.count)]
        eval(sliced)
        return sliced
    }
}

extension SelfRewriteSessionDriver {
    static func writeCensusRecords(_ records: [SelfRewriteCensusRecord], to url: URL) throws {
        try withTaskCancellationShield {
            let files = FileManager.default
            try files.createDirectory(
                at: url.deletingLastPathComponent(),
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            var lines: [String] = []
            lines.reserveCapacity(records.count)
            for record in records {
                let data = try encoder.encode(record)
                lines.append(String(decoding: data, as: UTF8.self))
            }
            let payload = lines.isEmpty ? "" : lines.joined(separator: "\n") + "\n"
            try Data(payload.utf8).write(to: url, options: .atomic)
            try files.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
        }
    }
}
