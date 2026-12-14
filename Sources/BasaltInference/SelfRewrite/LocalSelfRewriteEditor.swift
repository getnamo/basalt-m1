import BasaltCore
import Foundation

public struct LocalSelfRewriteEditor: EditSessionEditor {
    public let editorLabel: String
    private let maxContextTokens: Int
    private let generate: @Sendable (String) async throws -> String

    public init(
        editorLabel: String = "local",
        maxContextTokens: Int = SelfRewritePromptFormatter.defaultLocalMaxContextTokens,
        generate: @escaping @Sendable (String) async throws -> String
    ) {
        self.editorLabel = editorLabel
        self.maxContextTokens = max(256, maxContextTokens)
        self.generate = generate
    }

    public func nextTurn(
        transcript: [EditSessionTranscriptEntry],
        remainingBudget: SelfRewriteBudget
    ) async throws -> EditEditorTurn {
        let snapshot = SelfRewriteContextSnapshot(budget: remainingBudget, entries: transcript)
        return try await nextTurn(snapshot: snapshot)
    }

    public func nextTurn(snapshot: SelfRewriteContextSnapshot) async throws -> EditEditorTurn {
        let prompt = SelfRewritePromptFormatter.formatCompactedPrompt(
            snapshot: snapshot,
            maxContextTokens: maxContextTokens
        ).prompt
        let reply = try await generate(prompt)
        return try EditEditorTurn.parseLocalEditorTurn(from: reply)
    }
}
