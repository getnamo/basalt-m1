import MLXLMCommon

extension GenerationLauncher {
    func sharded(_ prompt: CachedPrompt, shards: Int, keepsCache: Bool) throws -> MLXInferenceEngine.GenerationLaunch {
        if let session = context.ringSession {
            let failure = RingFailureAlarm()
            let iterator = try withBasaltForwardProbe(context.probe) {
                try RingDistributedTokenIterator(
                    input: input, model: context.model, session: session,
                    parameters: params.lastRowPrefill, components: components, failure: failure)
            }
            var launch = uncached(iterator, layers: iterator.cache)
            launch.ringFailure = failure
            return launch
        }
        guard keepsCache else {
            let fresh = ShardedKVCache.replacingFullAttention(try context.model.newCache(parameters: params), shards: shards)
            applyEffortSteering(to: fresh)
            return try probed(input, cache: fresh, parameters: params.lastRowPrefill, layers: fresh)
        }
        let reusable = usableReuse(prompt.reuse)
        let layers = try reusable?.cache.layers ?? context.model.newCache(parameters: params)
        let cache = PromptCache(ShardedKVCache.replacingFullAttention(layers, shards: shards))
        cache.state = reusable?.cache.state
        var routed = prompt
        routed.reuse = (cache: cache, reusedTokens: reusable?.reusedTokens ?? 0)
        routed.blend = nil
        return try cached(routed, batch: nil, lookup: LookupOptions())
    }
}
