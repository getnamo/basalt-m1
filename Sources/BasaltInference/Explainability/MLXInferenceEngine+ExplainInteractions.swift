import BasaltCore
import Foundation
import MLXLMCommon

extension MLXInferenceEngine {
    public func explainInteractions(_ request: InteractionExplainRequest) async throws(BasaltError) -> InteractionExplainReport {
        try request.validate()
        let epoch = modelEpoch
        if request.game != nil {
            let report = try InteractionExplainer.explainInlineGame(request)
            guard modelEpoch == epoch else {
                throw .inferenceError("the model changed while explain_interactions ran; retry")
            }
            return report
        }
        guard let container else {
            throw .modelNotLoaded
        }
        let report = try await Self.labRun(container, "interaction explanation") { context in
            try InteractionExplainer.explain(model: context.model, tokenizer: context.tokenizer, request: request)
        }
        guard modelEpoch == epoch else {
            throw .inferenceError("the model changed while explain_interactions ran; retry")
        }
        return report
    }
}
