import Foundation
import MLX
import MLXLMCommon
import BasaltCore

struct AnchorSearch: Sendable {
    let prompt: [Int]
    let reused: Int
    let boundary: Int
    let limit: Int
    private(set) var found: [Int] = []

    var hasRoom: Bool { boundary - reused >= 2 * HybridPrefixSnapshot.minAnchorSpacing }
    var wantsMore: Bool { found.count < limit }

    mutating func admit(_ rendered: [Int]) -> Bool {
        let spacing = HybridPrefixSnapshot.minAnchorSpacing
        let offset = zip(prompt, rendered).prefix { $0 == $1 }.count
        guard offset - reused >= spacing else { return false }
        if boundary - offset >= spacing, found.allSatisfy({ abs($0 - offset) >= spacing }) {
            found.append(offset)
        }
        return true
    }
}

extension MLXInferenceEngine {
    func restoreIfNeeded(_ namespace: String?, drafts: Bool, tokens: [Int], container: ModelContainer, epoch: ModelEpoch) async throws {
        await noteRetokenizedPrefix(namespace, tokens: tokens, container: container, epoch: epoch)
        guard let namespace, !drafts || !modelFacts.mtpDrafterKeepsState else { return }
        try faults.check(.restoreFromDisk)
        await restoreFromDisk(namespace, prompt: tokens, container: container, epoch: epoch)
    }

    static let modelSwitchPersistDeadline = Duration.seconds(10)

    func readPromptCaches<R: Sendable>(_ read: @Sendable (PromptCacheTree) throws -> R) rethrows -> R {
        try read(promptCaches)
    }

    func cacheIsHybrid(_ container: ModelContainer, epoch: ModelEpoch) async -> Bool {
        if epoch == modelEpoch, let known = modelIsHybrid { return known }
        let kinds = (try? await container.perform { context -> (hybrid: Bool, recurrent: Bool) in
            let cache = try context.model.newCache(parameters: nil)
            let recurrent = cache.contains { $0 is MambaCache || $0 is Qwen4GDNCache || $0 is RWKV7LayerCache || $0 is XLSTMLayerCache || $0 is FastWeightLayerCache }
                || context.model is BailingHybridModel
                || context.model is Mamba3Model
                || context.model is GatedDeltaNet2Model
                || context.model is Raon1NanoModel
                || context.model is Raon1MiniModel
            return (PromptCache(cache).isHybrid, recurrent)
        }) ?? (hybrid: false, recurrent: false)
        record(.learned(epoch) { ($0.isHybrid, $0.hasRecurrentState) = (kinds.hybrid, kinds.recurrent) })
        return kinds.hybrid
    }

    func snapshotBoundary(
        _ count: Int, container: ModelContainer, epoch: ModelEpoch, template: String?,
        policy: ReasoningPolicy = .modelDefault,
        _ makeInput: @Sendable (String) -> UserInput
    ) async -> Int {
        guard await cacheIsHybrid(container, epoch: epoch) else { return count - 1 }
        let suffixKey = template.map { "\($0)|\(policy)" }
        if let suffixKey, let suffix = templateSuffixes[suffixKey] {
            return count - suffix
        }
        let suffix = await HybridPrefixSnapshot.templateSuffixLength(container, makeInput)
        if let suffixKey, epoch == modelEpoch {
            if templateSuffixes.count >= 64 {
                templateSuffixes.removeAll()
            }
            templateSuffixes[suffixKey] = suffix
        }
        return count - suffix
    }

    func anchorOffsets(
        _ prompt: RenderedPrompt, _ search: AnchorSearch, container: ModelContainer, tools: [ToolSpec]?
    ) async -> [Int] {
        var search = search
        guard search.hasRoom else { return [] }
        for prefix in HybridPrefixSnapshot.anchorPrefixes(prompt.anchorTurns) where search.wantsMore {
            guard let rendered = try? await container.prepare(
                input: UserInput(
                    chat: Self.chat(prefix, lastText: prefix.last?.text ?? "", images: prompt.images), tools: tools,
                    additionalContext: prompt.context))
            else { continue }
            guard search.admit(rendered.text.tokens.asArray(Int.self)) else { break }
        }
        return search.found
    }

    func restoreFromDisk(_ namespace: String, prompt: [Int], container: ModelContainer, epoch: ModelEpoch) async {
        guard promptCacheDisk != nil, modelFingerprint != nil, !kvSharedRowApplies,
              promptCaches.storedPrefix(of: prompt, in: namespace) < prompt.count - 1,
              let layout = await cacheLayout(container, epoch: epoch),
              epoch == modelEpoch, let fingerprint = modelFingerprint,
              let hit = promptCacheDisk?.longestPrefix(
                fingerprint: fingerprint, namespace: namespace, of: Array(prompt.dropLast()),
                longerThan: promptCaches.storedPrefix(of: prompt, in: namespace), maxBytes: promptCaches.byteBudget)
        else { return }
        let started = ContinuousClock.now
        guard let disk = promptCacheDisk else { return }
        do {
            let cache = try await container.performEvaluating(nonSendable: ()) { _, _ in
                try disk.load(hit.entry, layout: layout)
            }
            guard epoch == modelEpoch else { return }
            promptCaches.store(namespace, tokens: Array(hit.entry.tokens.prefix(hit.usable)), cache: cache)
            let seconds = (ContinuousClock.now - started).inSeconds
            logger.info(String(
                format: "Restored %d of %d stored prompt tokens from disk: %.1f MB in %.3f s (%.2f GB/s)",
                hit.usable, hit.entry.tokens.count, Double(hit.entry.bytes) / 1e6, seconds,
                Double(hit.entry.bytes) / 1e9 / max(seconds, 1e-9)))
        } catch {
            let removed = promptCacheDisk?.discardIfBroken(hit.entry, after: error) == true
            logger.warn("Prompt-cache file \(hit.entry.name) could not be restored (\(removed ? "removed" : "kept, the error may be transient")): \(error)")
        }
    }

    public func persistPromptCache(within deadline: Duration) async {
        guard let writeRate = promptCacheDisk?.assumedWriteBytesPerSecond, let fingerprint = modelFingerprint else { return }
        let epoch = modelEpoch
        let currentContainer = container
        let description = modelDescription
        let started = ContinuousClock.now
        var written: Set<String> = []
        var skipped = 0
        for path in promptCaches.storedPathsByRecency() {
            guard epoch == modelEpoch, let disk = promptCacheDisk,
                  let lease = promptCaches.lease(path.namespace, for: path.tokens + [0], countsAccess: false) else { continue }
            let tokens = Array(path.tokens.prefix(lease.reusedTokens))
            guard !tokens.isEmpty else { continue }
            let alreadyOnDisk = disk.has(fingerprint: fingerprint, namespace: path.namespace, tokens: tokens)
            let expectedWrite = alreadyOnDisk ? 0 : Double(PromptCacheDiskStore.estimatedBytes(of: lease.cache, tokens: tokens.count))
                / writeRate
            guard ContinuousClock.now - started + .seconds(expectedWrite) <= deadline else {
                skipped += 1
                continue
            }
            let kept = written
            let stored: (PromptCacheDiskStore, String?)
            if let currentContainer {
                stored = await currentContainer.performEvaluating(nonSendable: (disk, lease.cache)) { _, pair in
                    var copy = pair.0
                    let name = copy.store(
                        fingerprint: fingerprint, model: description, namespace: path.namespace,
                        tokens: tokens, cache: pair.1, keeping: kept)
                    return (copy, name)
                }
            } else {
                var copy = disk
                let name = copy.store(
                    fingerprint: fingerprint, model: description, namespace: path.namespace,
                    tokens: tokens, cache: lease.cache, keeping: kept)
                stored = (copy, name)
            }
            if epoch == modelEpoch { promptCacheDisk = stored.0 }
            if let name = stored.1 { written.insert(name) }
        }
        logger.info("Persisted \(written.count) prompt-cache paths in \(String(format: "%.2f", (ContinuousClock.now - started).inSeconds)) s"
            + (skipped > 0 ? "; \(skipped) paths skipped that could not be written within the \(deadline) deadline" : ""))
    }
}

extension MLXInferenceEngine {
    func noteRetokenizedPrefix(_ namespace: String?, tokens: [Int], container: ModelContainer, epoch: ModelEpoch) async {
        guard let namespace, let found = promptCaches.storedContinuations(of: tokens, in: namespace) else { return }
        let candidates = found.branches
        let prompt = Array(tokens[found.matched...].prefix(PromptCacheTree.continuationWindow))
        let matched = await container.perform { context -> [Int]? in
            let promptText = context.tokenizer.decode(tokenIds: prompt, skipSpecialTokens: false)
            return candidates.first { stored in
                PromptCacheTree.sameText(
                    context.tokenizer.decode(tokenIds: stored, skipSpecialTokens: false),
                    promptText)
            }
        }
        guard let matched, epoch == modelEpoch else { return }
        promptCaches.recordRetokenizedMismatch(
            in: namespace, prefix: Array(tokens.prefix(found.matched)), orphanedTail: matched)
    }
}
