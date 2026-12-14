import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

private struct ChannelTagTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        text.utf8.map(Int.init)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        var out = ""
        for id in tokenIds {
            switch id {
            case 300:
                if !skipSpecialTokens { out += "<|channel>" }
            case 301:
                if !skipSpecialTokens { out += "<channel|>" }
            case 302:
                if !skipSpecialTokens { out += "<|im_end|>" }
            default:
                if (0 ... 255).contains(id) {
                    out += String(bytes: [UInt8(id)], encoding: .utf8) ?? ""
                }
            }
        }
        return out
    }

    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        let thinking = (additionalContext?["enable_thinking"] as? Bool) ?? false
        return thinking ? [1, 2, 3] : [4, 5]
    }
}

@Suite("SelfRewrite Gate C Regression Tests (#1070)")
struct SelfRewriteGateCRegressionTests {
    @Test("parseLocalEditorTurn strips Gemma 4 channel thought, Qwen think, residual special tokens, and stripped-channel fallback")
    func parseLocalEditorTurnHandlesAllReasoningFormats() throws {
        let gemmaRaw = "<|channel>thought\nLet's inspect layers {broken\n<channel|>{\"rationale\":\"inspect\",\"action\":{\"describeModel\":{}},\"costUSD\":0}<turn|>"
        let parsedGemma = try EditEditorTurn.parseLocalEditorTurn(from: gemmaRaw)
        #expect(parsedGemma.action == .describeModel && parsedGemma.rationale == "inspect")

        let gemmaStripped = "thought\nWe should inspect {partial\n{\"rationale\":\"ok\",\"action\":{\"describeModel\":{}},\"costUSD\":0}"
        let parsedStripped = try EditEditorTurn.parseLocalEditorTurn(from: gemmaStripped)
        #expect(parsedStripped.action == .describeModel)

        let qwenRaw = "<think>analyze weights</think>\n{\"rationale\":\"scan\",\"action\":{\"scanOutliers\":{\"filter\":\"norm\",\"topK\":5}},\"costUSD\":0}<|im_end|>"
        let parsedQwen = try EditEditorTurn.parseLocalEditorTurn(from: qwenRaw)
        #expect(parsedQwen.action == .scanOutliers(filter: "norm", topK: 5))

        let preOpenedQwen = "We need to examine norms first </think>\n{\"rationale\":\"after\",\"action\":{\"describeModel\":{}}}"
        let parsedPreOpened = try EditEditorTurn.parseLocalEditorTurn(from: preOpenedQwen)
        #expect(parsedPreOpened.action == .describeModel)

        let unclosedThink = "<think>still reasoning {\"rationale\":\"no\",\"action\":{\"describeModel\":{}}}"
        #expect(throws: SelfRewriteSessionError.self) {
            _ = try EditEditorTurn.parseLocalEditorTurn(from: unclosedThink)
        }

        let unclosedChannel = "<|channel>thought\ntruncated before close {\"rationale\":\"no\",\"action\":{\"describeModel\":{}}}"
        #expect(throws: SelfRewriteSessionError.self) {
            _ = try EditEditorTurn.parseLocalEditorTurn(from: unclosedChannel)
        }

        do {
            _ = try EditEditorTurn.parseLocalEditorTurn(from: "thought\ntruncated with no json payload")
            Issue.record("Expected invalidEditorTurn for truncated thought")
        } catch {
            #expect(!error.description.contains("expected boolean value"))
        }
    }

    @Test("Local editor decode preserves Gemma 4 channel tokens while eval decode skips special tokens")
    func editorDecodePreservesSpecialTokens() throws {
        let tokenizer = ChannelTagTokenizer()
        let gemmaTokens = [300]
            + Array("thought\nplan".utf8).map(Int.init)
            + [301]
            + Array("{\"rationale\":\"ok\",\"action\":{\"describeModel\":{}}}".utf8).map(Int.init)
            + [302]

        let skipped = tokenizer.decode(tokenIds: gemmaTokens, skipSpecialTokens: true)
        let preserved = tokenizer.decode(tokenIds: gemmaTokens, skipSpecialTokens: false)
        #expect(!skipped.contains("<|channel>"))
        #expect(preserved.contains("<|channel>thought") && preserved.contains("<channel|>"))
        #expect(try EditEditorTurn.parseLocalEditorTurn(from: preserved).action == .describeModel)

        let baseSpec = PairedEvaluationSpec(
            encode: { _ in [1] },
            decode: { ids in tokenizer.decode(tokenIds: ids, skipSpecialTokens: true) },
            grader: MathAnswerGrader()
        )
        .withEditorEncode { _ in [2] }
        .withEditorDecode { ids in tokenizer.decode(tokenIds: ids, skipSpecialTokens: false) }

        let overridden = SelfRewriteSessionDriver.overriddenSpec(baseSpec, seeds: [99])
        #expect(overridden.editorDecode != nil)
        #expect(overridden.editorDecode?(gemmaTokens).contains("<|channel>thought") == true)
    }

    @Test("EditModelSummary.compacted compresses 64-layer census from >50 KB to compact template summary")
    func compactModelSummaryReducesCensusSize() throws {
        let projections = [
            ("self_attn.q_proj", [5120, 5120]),
            ("self_attn.k_proj", [1024, 5120]),
            ("self_attn.v_proj", [1024, 5120]),
            ("self_attn.o_proj", [5120, 5120]),
            ("mlp.gate_proj", [17408, 5120]),
            ("mlp.up_proj", [17408, 5120]),
            ("mlp.down_proj", [5120, 17408]),
        ]
        var layers: [EditEditableLayerSummary] = []
        for idx in 0 ..< 64 {
            for (suffix, shape) in projections {
                layers.append(EditEditableLayerSummary(
                    path: "language_model.model.layers.\(idx).\(suffix)",
                    shape: shape,
                    format: "affine:4:64",
                    blastRadiusWarning: idx == 60 ? "shared_kv_donor" : nil
                ))
            }
        }
        let full = EditModelSummary(
            modelType: "Qwen35Model",
            topology: nil,
            editableLayers: layers,
            totalParameterCount: 27_000_000_000
        )
        let fullBytes = try JSONEncoder().encode(full).count
        let compact = full.compacted()
        let compactData = try JSONEncoder().encode(compact)
        #expect(fullBytes > 40_000)
        #expect(compactData.count < SelfRewritePromptFormatter.maxObservationChars)
        #expect(compact.totalEditableLayers == 448)
        #expect(compact.blastRadiusNote != nil)
        #expect(compact.layerGroups.contains { $0.templatePath == "language_model.model.layers.{layer}.mlp.down_proj" && $0.count == 63 && $0.layerIndices == "0..59,61..63" })
    }

    @Test("SelfEditCommand disables local editor thinking by default and supports --editor-thinking opt-in")
    func selfEditCommandEditorThinkingFlag() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "selfedit-flag-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let practiceURL = dir.appending(component: "practice.jsonl")
        let jsonl = """
        {"id":"p1","prompt":"What is 2+2?","answer":"4"}
        {"id":"p2","prompt":"What is 3+3?","answer":"6"}
        {"id":"p3","prompt":"What is 4+4?","answer":"8"}
        """
        try Data(jsonl.utf8).write(to: practiceURL)

        let defaultCmd = try SelfEditCommand.parse([
            "--experimental-self-rewrite", "--model", dir.path, "--practice", practiceURL.path,
            "--max-editor-tokens", "512",
        ])
        let preparedDefault = try defaultCmd.prepareHarness(sessionId: "s1")
        let builtDefault = try defaultCmd.buildLiveRequest(sessionId: "s1", prepared: preparedDefault, modelPath: dir.path)
        #expect(!builtDefault.config.session.editorSampling.enableThinking)
        #expect(builtDefault.config.session.maxEditorTokens == 512)

        let thinkCmd = try SelfEditCommand.parse([
            "--experimental-self-rewrite", "--model", dir.path, "--practice", practiceURL.path,
            "--editor-thinking",
        ])
        let preparedThink = try thinkCmd.prepareHarness(sessionId: "s2")
        let builtThink = try thinkCmd.buildLiveRequest(sessionId: "s2", prepared: preparedThink, modelPath: dir.path)
        #expect(builtThink.config.session.editorSampling.enableThinking)
    }
}
