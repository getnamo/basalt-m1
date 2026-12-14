import BasaltCore
import Foundation
import MLX
import MLXLMCommon

extension MLXInferenceEngine {
    public func verifyCheckpoint(_ request: VerifyCheckpointRequest) async throws(BasaltError) -> VerifyCheckpointReport {
        try await verifyCheckpointImpl(request, allowedRoots: request.allowedRoots ?? VerifyPathPolicy.defaultAllowedRoots())
    }

    public func verifyCheckpointImpl(
        _ request: VerifyCheckpointRequest,
        allowedRoots: [URL] = VerifyPathPolicy.defaultAllowedRoots()
    ) async throws(BasaltError) -> VerifyCheckpointReport {
        try request.validate()
        let effectiveRoots = request.allowedRoots ?? allowedRoots
        let documents = try Self.resolveDocuments(request: request, allowedRoots: effectiveRoots)
        guard let container else { throw .modelNotLoaded }
        let epoch = modelEpoch
        let fallbackPath = modelDescription.isEmpty ? nil : modelDescription
        let (vocabSize, configDirectory) = try await Self.labRun(container, "checkpoint verification setup") { context in
            var dir: String? = nil
            if case .directory(let url) = context.configuration.id {
                dir = url.path
            }
            return (Self.vocabularySize(context.model), dir)
        }
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceError("verify: the model changed while verification prepared; retry")
        }
        let resolvedCandidate = request.modelPath ?? fallbackPath ?? configDirectory
        var verifiedDir: String?
        if let requestedModelPath = request.modelPath {
            verifiedDir = try VerifyPathPolicy.validateCheckpointDirectory(requestedModelPath, allowedRoots: effectiveRoots)
        }
        let workerInput = IsolatedWorkerInput(
            request: request, documents: documents, vocabSize: vocabSize,
            resolvedCandidate: resolvedCandidate, allowedRoots: effectiveRoots, container: container, epoch: epoch
        )
        let isolatedReport = try await runIsolatedTokenizerIfNeeded(workerInput, verifiedDir: &verifiedDir)
        let resolvedDirURL = verifiedDir.map { URL(fileURLWithPath: $0) }
        let report = try await Self.labRun(container, "checkpoint verification") { context in
            try Self.verifyCheckpoint(
                request, documents: documents, context: context,
                tokenizerOverride: isolatedReport, modelDirectory: resolvedDirURL
            )
        }
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceError("verify: the model changed while verification ran; retry")
        }
        return report
    }

    private struct IsolatedWorkerInput {
        let request: VerifyCheckpointRequest
        let documents: [String]
        let vocabSize: Int
        let resolvedCandidate: String?
        let allowedRoots: [URL]
        let container: ModelContainer
        let epoch: ModelEpoch
    }

    private func runIsolatedTokenizerIfNeeded(
        _ input: IsolatedWorkerInput, verifiedDir: inout String?
    ) async throws(BasaltError) -> VerifyTokenizerReport? {
        guard input.request.checkTokenizerRoundtrip, input.request.isolateTokenizer else { return nil }
        guard let modelPath = verifiedDir ?? input.resolvedCandidate, !modelPath.isEmpty else {
            throw .invalidRequestStructure(details: "verify: --isolate requires a checkpoint directory on disk")
        }
        let validatedDir: String
        if let verifiedDir {
            validatedDir = verifiedDir
        } else {
            validatedDir = try VerifyPathPolicy.validateCheckpointDirectory(modelPath, allowedRoots: input.allowedRoots)
        }
        verifiedDir = validatedDir
        let workerReq = VerifyTokenizerWorkerRequest(modelPath: validatedDir, documents: input.documents, vocabSize: input.vocabSize)
        let report = try await VerifyTokenizerWorker.verifyIsolated(
            request: workerReq, timeoutSeconds: input.request.timeoutSeconds, allowedRoots: input.allowedRoots
        )
        guard self.container === input.container, modelEpoch == input.epoch else {
            throw .inferenceError("verify: the model changed while tokenizer worker ran; retry")
        }
        return report
    }

    package static func verifyCheckpoint(
        _ request: VerifyCheckpointRequest,
        documents: [String],
        context: ModelContext,
        tokenizerOverride: VerifyTokenizerReport? = nil,
        runnerOverride: (any VerifySequenceRunner)? = nil,
        modelDirectory: URL? = nil
    ) throws(BasaltError) -> VerifyCheckpointReport {
        try request.validate()
        let configJSON = resolveConfigJSON(context: context, modelDirectory: modelDirectory)
        let hints = CoDesignModelHints(configJSON: configJSON)
        let runner = runnerOverride ?? LanguageModelVerifyRunner(model: context.model, hints: hints)
        let docs = documents.isEmpty ? VerifyTokenizerChecker.defaultProbes : documents
        let tokenizerReport = resolveTokenizerReport(
            request: request,
            docs: docs,
            context: context,
            vocabSize: runner.vocabSize,
            configJSON: configJSON,
            override: tokenizerOverride
        )
        let evalOut = try VerifyCausalityProbe.evaluate(
            request: request,
            documents: docs,
            runner: runner,
            tokenizer: context.tokenizer
        )
        return assembleReport(
            modelId: context.configuration.name,
            docCount: docs.count,
            evalOut: evalOut,
            tokenizerReport: tokenizerReport
        )
    }

    private static func resolveConfigJSON(context: ModelContext, modelDirectory: URL?) -> [String: Any]? {
        if let modelDirectory,
           FileManager.default.fileExists(atPath: modelDirectory.appending(path: "config.json").path) {
            return ModelCache.config(at: modelDirectory)
        }
        if case .directory(let dir) = context.configuration.id,
           FileManager.default.fileExists(atPath: dir.appending(path: "config.json").path) {
            return ModelCache.config(at: dir)
        }
        return nil
    }

    private static func resolveTokenizerReport(
        request: VerifyCheckpointRequest,
        docs: [String],
        context: ModelContext,
        vocabSize: Int,
        configJSON: [String: Any]?,
        override: VerifyTokenizerReport?
    ) -> VerifyTokenizerReport {
        guard request.checkTokenizerRoundtrip else {
            return VerifyTokenizerReport(
                passed: true, isolated: false, vocabSize: vocabSize, bosTokenId: nil, eosTokenId: nil
            )
        }
        if let override { return override }
        let bosId = configJSON?["bos_token_id"] as? Int
        let eosId = configJSON?["eos_token_id"] as? Int
        return VerifyTokenizerChecker.check(
            tokenizer: context.tokenizer,
            vocabSize: vocabSize,
            documents: docs,
            options: VerifyTokenizerChecker.CheckOptions(bosTokenId: bosId, eosTokenId: eosId, isolated: false)
        )
    }
}

extension MLXInferenceEngine {
    private static func assembleReport(
        modelId: String,
        docCount: Int,
        evalOut: VerifyCausalityProbe.EvaluationOutput,
        tokenizerReport: VerifyTokenizerReport
    ) -> VerifyCheckpointReport {
        var failures: [String] = []
        if !evalOut.causality.passed {
            failures.append(
                "causality gain \(String(format: "%.6f", evalOut.causality.bpbGain)) exceeds \(evalOut.causality.maxAllowedGain)"
            )
        }
        if !evalOut.packedIsolation.passed {
            failures.append(
                "packed doc isolation delta \(String(format: "%.6f", evalOut.packedIsolation.absDelta)) exceeds \(evalOut.packedIsolation.maxAllowedGain)"
            )
        }
        if !tokenizerReport.passed {
            failures.append(contentsOf: tokenizerReport.failures.map { "tokenizer: \($0)" })
        }
        if evalOut.nonFiniteLogits > 0 {
            failures.append("detected \(evalOut.nonFiniteLogits) non-finite logits")
        }
        var report = VerifyCheckpointReport(
            passed: failures.isEmpty,
            modelId: modelId,
            canonicalBPB: evalOut.canonicalBPB,
            unweightedBPB: evalOut.unweightedBPB,
            causality: evalOut.causality,
            packedIsolation: evalOut.packedIsolation
        )
        report.marginalizedBPB = evalOut.marginalizedBPB
        report.totalBytes = evalOut.totalBytes
        report.totalTokens = evalOut.totalTokens
        report.documentsEvaluated = docCount
        report.nonFiniteLogits = evalOut.nonFiniteLogits
        report.tokenizer = tokenizerReport
        report.failures = failures
        return report
    }

    package static func resolveDocuments(
        request: VerifyCheckpointRequest,
        allowedRoots: [URL]
    ) throws(BasaltError) -> [String] {
        var docs = request.documents.filter { !$0.isEmpty }
        if let corpusPath = request.corpusPath {
            let data = try VerifyPathPolicy.readRegularFile(corpusPath, allowedRoots: allowedRoots, maxBytes: VerifyLimits.maxCorpusBytes)
            let loaded = try parseCorpusDocuments(data)
            docs.append(contentsOf: loaded)
        }
        guard docs.count <= VerifyLimits.maxDocuments else {
            throw .invalidRequestStructure(details: "verify: combined documents exceed cap of \(VerifyLimits.maxDocuments)")
        }
        let totalBytes = docs.reduce(0) { $0 + $1.utf8.count }
        guard totalBytes <= VerifyLimits.maxCorpusBytes else {
            throw .invalidRequestStructure(details: "verify: combined corpus exceeds \(VerifyLimits.maxCorpusBytes) bytes")
        }
        if docs.isEmpty {
            return VerifyTokenizerChecker.defaultProbes
        }
        return docs
    }

    private static func parseCorpusDocuments(_ data: Data) throws(BasaltError) -> [String] {
        guard let text = String(data: data, encoding: .utf8) else {
            throw .invalidRequestStructure(details: "verify: corpus file is not valid UTF-8")
        }
        var docs: [String] = []
        for rawLine in text.split(whereSeparator: \.isNewline) {
            let line = String(rawLine).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !line.isEmpty else { continue }
            let doc: String
            if line.hasPrefix("{"),
               let obj = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
               let extracted = obj["text"] as? String {
                doc = extracted
            } else {
                doc = line
            }
            guard !doc.isEmpty else { continue }
            guard doc.utf8.count <= VerifyLimits.maxDocumentBytes else {
                throw .invalidRequestStructure(details: "verify: corpus document exceeds \(VerifyLimits.maxDocumentBytes) bytes")
            }
            docs.append(doc)
            guard docs.count <= VerifyLimits.maxDocuments else {
                throw .invalidRequestStructure(details: "verify: corpus exceeds \(VerifyLimits.maxDocuments) documents")
            }
        }
        guard !docs.isEmpty else {
            throw .invalidRequestStructure(details: "verify: corpus file contains no non-empty documents")
        }
        return docs
    }
}
