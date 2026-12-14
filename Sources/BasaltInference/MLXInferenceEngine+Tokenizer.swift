import Foundation
import MLXLMCommon
import Tokenizers
import Hub
import BasaltCore

struct TokenizerBridge: MLXLMCommon.Tokenizer {
    private let upstream: any Tokenizers.Tokenizer
    init(_ upstream: any Tokenizers.Tokenizer) { self.upstream = upstream }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { upstream.encode(text: text, addSpecialTokens: addSpecialTokens) }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens) }
    func convertTokenToId(_ token: String) -> Int? { upstream.convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { upstream.convertIdToToken(id) }
    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        do {
            return try upstream.applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext)
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MLXLMCommon.TokenizerError.missingChatTemplate
        } catch {
            throw error
        }
    }
}

struct DefaultTokenizerLoader: TokenizerLoader {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        if let rwkv = try RWKVWorldTokenizer.load(from: directory) { return rwkv }
        let bridged = TokenizerBridge(try await MLXInferenceEngine.upstreamTokenizer(at: directory))
        return MetaspaceBoundaryTokenizer.wrapping(BOSInsertingTokenizer.wrapping(bridged, directory: directory), directory: directory)
    }
}

extension MLXInferenceEngine {
    package static func upstreamTokenizer(at directory: URL) async throws -> any Tokenizers.Tokenizer {
        let configuration = LanguageModelConfigurationFromHub(modelFolder: directory)
        let fallback: Config? = try await configuration.modelType == WhisperModel.modelType ? whisperTokenizerConfig : nil
        guard let tokenizerConfig = try await configuration.tokenizerConfig ?? fallback else { throw Tokenizers.TokenizerError.missingConfig }
        let (config, data) = (compatibleChatTemplate(in: tokenizerConfig), compatibleRegexes(in: try await configuration.tokenizerData))
        do {
            return try Tokenizers.PreTrainedTokenizer(tokenizerConfig: config, tokenizerData: data)
        } catch Tokenizers.TokenizerError.unsupportedTokenizer(let name) {
            guard let cls = ["BPE": "PreTrainedTokenizer", "Unigram": "T5Tokenizer"][data.model.type.string() ?? ""] else {
                throw Tokenizers.TokenizerError.unsupportedTokenizer(name)
            }
            return try Tokenizers.PreTrainedTokenizer(tokenizerConfig: standardBPEClass(in: config, className: cls), tokenizerData: data)
        }
    }

    static func standardBPEClass(in tokenizerConfig: Config, className: String = "PreTrainedTokenizer") -> Config {
        guard var entries = tokenizerConfig.dictionary() else { return tokenizerConfig }
        entries["tokenizer_class"] = Config(className)
        return Config(entries)
    }

    static func compatibleRegexes(in tokenizerData: Config) -> Config {
        guard var entries = tokenizerData.dictionary() else { return tokenizerData }
        for key in ["normalizer", "pre_tokenizer", "post_processor", "decoder"] {
            if let section = entries[BinaryDistinctString(key)] { entries[BinaryDistinctString(key)] = rewritingRegexes(section) }
        }
        return Config(entries)
    }

    private static func rewritingRegexes(_ config: Config) -> Config {
        if let entries = config.dictionary() {
            return Config(entries.reduce(into: [:]) { result, entry in
                let regex = entry.key.string == "Regex" ? entry.value.string() : nil
                result[entry.key] = regex.map { Config(TokenizerRegexCompatibility.compatible($0)) } ?? rewritingRegexes(entry.value)
            })
        }
        if let items = config.array() { return Config(items.map(rewritingRegexes)) }
        return config
    }

    static let whisperTokenizerConfig: Config = [
        "tokenizer_class": "WhisperTokenizer", "bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>", "unk_token": "<|endoftext|>",
    ]

    static func compatibleChatTemplate(in tokenizerConfig: Config) -> Config {
        guard let template = tokenizerConfig.chatTemplate.string(), var entries = tokenizerConfig.dictionary() else {
            return tokenizerConfig
        }
        let compatible = ChatTemplateCompatibility.compatible(template)
        guard compatible != template else { return tokenizerConfig }
        entries["chat_template"] = Config(compatible)
        return Config(entries)
    }
}
