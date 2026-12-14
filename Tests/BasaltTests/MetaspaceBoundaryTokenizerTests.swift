import Foundation
import MLXLMCommon
import Testing
import Tokenizers
@testable import BasaltCore
@testable import BasaltInference

@Suite("Metaspace prepend_scheme=always boundary decoding, atomic marker encoding, and raw prompt rstrip (#981 P3)")
struct MetaspaceBoundaryTokenizerTests {
    private static var fixtureAddedTokens: [[String: Any]] {
        [
            ["id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true],
            ["id": 1, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true],
            ["id": 2, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true],
            ["id": 3, "content": "\n", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false],
            ["id": 4, "content": "[COT_START]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false],
            ["id": 5, "content": "[TOOL_CALL_START]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false],
        ]
    }

    private static let fixtureVocab: [String: Int] = [
        "<pad>": 0, "</s>": 1, "<unk>": 2, "\n": 3, "[COT_START]": 4, "[TOOL_CALL_START]": 5,
        "\u{2581}": 6, "\u{2581}a": 7, "\u{2581}b": 8, "\u{2581}x": 9, "\u{2581}def": 10,
        "\u{2581}\u{2581}\u{2581}\u{2581}": 11, "a": 12, "b": 13, "x": 14, "def": 15, "foo": 16, "\u{2581}foo": 17,
        "d": 18, "e": 19, "f": 20, "o": 21, "de": 22, "fo": 23, "\u{2581}\u{2581}": 24,
    ]

    private static let fixtureMerges: [String] = [
        "\u{2581} a", "\u{2581} b", "\u{2581} x",
        "d e", "de f", "\u{2581} def",
        "f o", "fo o", "\u{2581} foo",
        "\u{2581} \u{2581}", "\u{2581}\u{2581} \u{2581}\u{2581}",
    ]

    private static func writeTokenizerFixture(prependScheme: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "basalt-metaspace-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let tokenizerJSON: [String: Any] = [
            "version": "1.0",
            "added_tokens": Self.fixtureAddedTokens,
            "normalizer": NSNull(),
            "pre_tokenizer": ["type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": prependScheme, "split": true],
            "post_processor": NSNull(),
            "decoder": ["type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": prependScheme],
            "model": [
                "type": "BPE", "dropout": NSNull(), "unk_token": "<unk>",
                "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false,
                "vocab": Self.fixtureVocab, "merges": Self.fixtureMerges,
            ],
        ]
        let tokConfig: [String: Any] = ["tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "<unk>", "eos_token": "</s>", "pad_token": "<pad>"]
        try JSONSerialization.data(withJSONObject: tokenizerJSON).write(to: dir.appending(component: "tokenizer.json"))
        try JSONSerialization.data(withJSONObject: tokConfig).write(to: dir.appending(component: "tokenizer_config.json"))
        return dir
    }

    private static func streamDecode(_ ids: [Int], with tokenizer: any MLXLMCommon.Tokenizer) -> String {
        var detokenizer = NaiveStreamingDetokenizer(tokenizer: tokenizer)
        var out = ""
        for id in ids {
            detokenizer.append(token: id)
            if let chunk = detokenizer.next() { out += chunk }
        }
        return out
    }

    @Test("prepend_scheme=always round-trips a\\nb, 4-space code indents, and [COT_START]x identically in batch and streaming decode")
    func alwaysPrependRoundTripsExact() async throws {
        let dir = try Self.writeTokenizerFixture(prependScheme: "always")
        defer { try? FileManager.default.removeItem(at: dir) }

        let wrapped = try await DefaultTokenizerLoader().load(from: dir)
        #expect(wrapped is MetaspaceBoundaryTokenizer)

        let cases = [
            "a\nb",
            "a\n    def",
            "    def",
            "[COT_START]x",
            "[COT_START]a\n    foo",
        ]
        for text in cases {
            let ids = wrapped.encode(text: text, addSpecialTokens: false)
            #expect(wrapped.decode(tokenIds: ids, skipSpecialTokens: false) == text)
            #expect(Self.streamDecode(ids, with: wrapped) == text)
        }

        let fourSingleSpaces = [7, 3, 6, 6, 6, 10]
        #expect(wrapped.decode(tokenIds: fourSingleSpaces, skipSpecialTokens: false) == "a\n    def")
        #expect(Self.streamDecode(fourSingleSpaces, with: wrapped) == "a\n    def")
    }

    @Test("Added markers encode atomically as single token IDs without splitting into subwords")
    func markersEncodeAtomically() async throws {
        let dir = try Self.writeTokenizerFixture(prependScheme: "always")
        defer { try? FileManager.default.removeItem(at: dir) }

        let tokenizer = try await DefaultTokenizerLoader().load(from: dir)
        let cotIds = tokenizer.encode(text: "[COT_START]x", addSpecialTokens: false)
        #expect(cotIds.first == 4)
        #expect(cotIds.count == 2)

        let toolIds = tokenizer.encode(text: "[TOOL_CALL_START]a", addSpecialTokens: false)
        #expect(toolIds.first == 5)
        #expect(toolIds.count == 2)
    }

    @Test("prepend_scheme=first does not activate MetaspaceBoundaryTokenizer")
    func firstPrependStaysUnwrapped() async throws {
        let dir = try Self.writeTokenizerFixture(prependScheme: "first")
        defer { try? FileManager.default.removeItem(at: dir) }

        let tokenizer = try await DefaultTokenizerLoader().load(from: dir)
        #expect(!(tokenizer is MetaspaceBoundaryTokenizer))
    }

    @Test("ModelProfile.stripsTrailingPromptWhitespace defaults to false and normalizedRawPrompt strips trailing spaces and newlines only when enabled")
    func rawPromptTrailingWhitespaceNormalization() {
        #expect(!GenericProfile().stripsTrailingPromptWhitespace)
        #expect(MLXInferenceEngine.normalizedRawPrompt("hello   \n\t ", stripTrailing: false) == "hello   \n\t ")
        #expect(MLXInferenceEngine.normalizedRawPrompt("hello   \n\t ", stripTrailing: true) == "hello")
        #expect(MLXInferenceEngine.normalizedRawPrompt("  indented  ", stripTrailing: true) == "  indented")
        #expect(MLXInferenceEngine.normalizedRawPrompt("   ", stripTrailing: true) == "")
    }
}
