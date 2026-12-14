import Foundation
import MLXLMCommon
import MLXGuidedGeneration
import BasaltCore

struct GrammarPool: Sendable {
    private(set) var idle: [String: [GrammarConstraint]] = [:]
    private var recency: [String] = []

    mutating func take(_ key: String) -> GrammarConstraint? {
        idle[key]?.popLast()
    }

    mutating func put(_ grammar: GrammarConstraint, key: String) {
        recency.removeAll { $0 == key }
        recency.append(key)
        if recency.count > MLXInferenceEngine.grammarSchemaLimit { idle[recency.removeFirst()] = nil }
        guard idle[key, default: []].count < MLXInferenceEngine.idleGrammarsPerSchema else { return }
        idle[key, default: []].append(grammar)
    }
}

extension MLXInferenceEngine {
    struct OutputConstraint: Sendable {
        let session: GrammarSession
        let vocabulary: GrammarVocabulary
        let toolName: String?
        let fastForward: Bool
    }

    struct ConstraintUnavailable: Error {
        let reason: String
    }

    static let grammarSchemaLimit = 16
    static let idleGrammarsPerSchema = 4

    var idleGrammars: [String: [GrammarConstraint]] { grammarPool.idle }

    func outputConstraint(for request: GenerationRequest, allowsFastForward: Bool = true) async throws(BasaltError) -> OutputConstraint? {
        let epoch = modelEpoch
        let toolFormat = await resolvedToolCallFormat(for: request)
        guard epoch == modelEpoch else {
            throw .inferenceError("the model changed while preparing the output constraint")
        }
        let (format, forcedToolName, rawJSONToolName): (ResponseFormat, String?, String?)
        switch XMLToolGrammar.resolveConstraint(for: request, toolCallFormat: toolFormat) {
        case .none:
            return nil
        case .unconstrainedForced(let name, let reason):
            logger.info("tool_choice \(name): arguments left unconstrained, \(reason)")
            return nil
        case .constrained(let resolved, let forcedName, let rawJSONName):
            (format, forcedToolName, rawJSONToolName) = (resolved, forcedName, rawJSONName)
        }
        func unconstrained(_ reason: String) throws(BasaltError) -> OutputConstraint? {
            guard let forcedToolName else { throw .invalidRequestStructure(details: "response_format: \(reason)") }
            logger.info("tool_choice \(forcedToolName): arguments left unconstrained, \(reason)")
            return nil
        }
        let schema: String
        do { schema = try format.grammarSource() } catch { return try unconstrained(error.message) }
        let vocabulary: GrammarVocabulary
        switch await loadedGrammarVocabulary() {
        case .success(let loaded): vocabulary = loaded
        case .failure(let error): return try unconstrained(error.reason)
        }
        guard !vocabulary.stopTokens.isEmpty else { return try unconstrained("the model declares no stop token to end the document") }
        let fastForward = await resolvedFastForward(for: request, allowsFastForward: allowsFastForward, epoch: epoch)
        guard epoch == modelEpoch else {
            throw .inferenceError("the model changed while preparing the output constraint")
        }
        let poolKey = format.kind + ":" + schema + (fastForward ? ":ff" : "")
        let grammar: GrammarConstraint
        do {
            grammar = try acquireGrammar(format, source: schema, poolKey: poolKey, vocabulary: vocabulary, fastForward: fastForward)
        } catch {
            return try unconstrained(error.reason)
        }
        return OutputConstraint(
            session: GrammarSession(schema: schema, grammar: grammar, poolKey: poolKey), vocabulary: vocabulary,
            toolName: rawJSONToolName, fastForward: fastForward)
    }

    static func compile(
        _ format: ResponseFormat, source: String, vocabulary: GrammarVocabulary, fastForward: Bool
    ) throws -> GrammarConstraint {
        let (tokenizer, host) = (vocabulary.tokenizer, fastForward ? vocabulary.hostTokenizer : nil)
        switch format {
        case .jsonObject, .jsonSchema:
            return try GrammarConstraint(tokenizer: tokenizer, jsonSchema: source, fastForward: fastForward, hostTokenizer: host)
        case .regex:
            let tag = try JSONSerialization.data(withJSONObject: [
                "type": "structural_tag", "format": ["type": "regex", "pattern": source],
            ])
            return try GrammarConstraint(
                tokenizer: tokenizer, structuralTag: String(decoding: tag, as: UTF8.self),
                fastForward: fastForward, hostTokenizer: host)
        case .grammar:
            return try GrammarConstraint(tokenizer: tokenizer, grammar: source, fastForward: fastForward, hostTokenizer: host)
        case .structuralTag:
            return try GrammarConstraint(tokenizer: tokenizer, structuralTag: source, fastForward: fastForward, hostTokenizer: host)
        }
    }

    func recycle(_ session: GrammarSession, epoch: ModelEpoch) {
        guard epoch == modelEpoch, let grammar = session.rewound() else { return }
        grammarPool.put(grammar, key: session.poolKey)
    }

    func loadedGrammarVocabulary() async -> Result<GrammarVocabulary, ConstraintUnavailable> {
        if let grammarVocabulary { return grammarVocabulary }
        guard let container else { return .failure(ConstraintUnavailable(reason: "no model is loaded")) }
        let epoch = modelEpoch
        let loaded: Result<GrammarVocabulary, ConstraintUnavailable> = await container.perform { context in
            do { return .success(try GrammarVocabulary(context: context)) } catch {
                return .failure(ConstraintUnavailable(reason: "constrained decoding is unavailable for this model: \(error)"))
            }
        }
        if epoch == modelEpoch { grammarVocabulary = loaded }
        return loaded
    }

    static func constraining(
        _ components: GenerationComponents, with constraint: OutputConstraint?, phase: JSONConstraintProcessor.Phase
    ) -> GenerationComponents {
        guard let constraint else { return components }
        return components.appendingBasaltProcessor {
            JSONConstraintProcessor(session: constraint.session, vocabulary: constraint.vocabulary, phase: phase)
        }
    }

    static func batchStopTokens(_ context: ModelContext) -> Set<Int> {
        stopTokenIds(context).union(context.tokenizer.unknownTokenId.map { [$0] } ?? [])
    }

    static func stopTokenIds(_ context: ModelContext) -> Set<Int> {
        var ids = context.configuration.eosTokenIds
        if let eos = context.tokenizer.eosTokenId { ids.insert(eos) }
        var extra = context.configuration.extraEOSTokens
        if (context.configuration.toolCallFormat ?? context.model.toolCallFormat) == .atem {
            extra.formUnion(["<|eot|>", "<|end_of_text|>"])
        }
        for token in extra {
            if let id = context.tokenizer.convertTokenToId(token) { ids.insert(id) }
        }
        return ids
    }
}

extension MLXInferenceEngine {
    fileprivate func resolvedToolCallFormat(for request: GenerationRequest) async -> ToolCallFormat? {
        guard let name = request.toolChoice?.forcedTool,
              request.tools?.contains(where: { $0.name == name }) == true,
              let container else {
            return nil
        }
        return await container.perform { $0.configuration.toolCallFormat ?? $0.model.toolCallFormat }
    }

    fileprivate func resolvedFastForward(
        for request: GenerationRequest, allowsFastForward: Bool, epoch: ModelEpoch
    ) async -> Bool {
        guard allowsFastForward && (request.grammarJumpForward ?? configuration.grammarJumpForward),
              let container else {
            return false
        }
        return await supportsMultiTokenForward(container, epoch: epoch)
    }

    fileprivate func acquireGrammar(
        _ format: ResponseFormat, source: String, poolKey: String, vocabulary: GrammarVocabulary, fastForward: Bool
    ) throws(ConstraintUnavailable) -> GrammarConstraint {
        if let idle = grammarPool.take(poolKey) { return idle }
        do {
            return try Self.compile(format, source: source, vocabulary: vocabulary, fastForward: fastForward)
        } catch GrammarError.invalidJSONSchema(let message) {
            throw ConstraintUnavailable(reason: message)
        } catch GrammarError.constraintCompilationFailed(let message) {
            throw ConstraintUnavailable(reason: "the \(format.kind) does not compile: \(message)")
        } catch {
            throw ConstraintUnavailable(reason: "\(error)")
        }
    }
}
