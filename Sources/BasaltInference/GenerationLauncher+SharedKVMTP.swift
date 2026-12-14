import MLX
import MLXLMCommon
import BasaltCore

extension GenerationLauncher {
    func sharedKVMTP(
        _ drafter: any MTPDrafterModel, request: MTPRequest, prompt: CachedPrompt, keepsCache: Bool
    ) throws -> MLXInferenceEngine.GenerationLaunch {
        let reusable = usableReuse(prompt.reuse)
        let reused = reusable?.reusedTokens ?? 0
        var routed = prompt
        routed.reuse = reusable
        let cache: PromptCache? = try keepsCache ? reusable?.cache ?? PromptCache(freshSteeredLayers()) : nil
        let mainCache = try cache?.layers ?? freshSteeredLayers()
        if reused == 0 { applyEffortSteering(to: mainCache) }
        let launchParams = drafter.requiresPromptPrefill ? params : params.lastRowPrefill
        let head = try cache.map {
            try HybridPrefixSnapshot.prefillHead(input.text.tokens, into: $0, plan: routed, model: context.model, prefill: launchParams.prefill)
        }
        try Task.checkCancellation()
        let iterator = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: input.text.tokens[.ellipsis, (head?.start ?? reused)...]), mainModel: context.model,
            drafter: drafter, mainCache: mainCache, parameters: launchParams, blockSize: request.blockSize, components: components)
        let (stream, task, prefill, onyx) = handing(iterator, promptTokens: input.text.tokens.dim(-1) - reused)
        return MLXInferenceEngine.GenerationLaunch(
            stream: stream, task: task, cache: head?.kept, anchors: head?.anchors ?? [], reusedTokens: TokenCount(reused),
            prefillSeconds: prefill, onyxReasoning: onyx)
    }
}
