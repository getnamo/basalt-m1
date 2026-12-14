import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

extension PagedKVCacheTests {
    @Test("A block that straddles two tree nodes is copied, blocks inside one node stay shared, and the lease decodes what a stock lease decodes")
    func blockAcrossTwoNodes() throws {
        let model = try TinyModel.make(.qwen3)
        var tree = try PagedFixture.tree(holding: PagedFixture.prompt, of: model)
        try PagedFixture.store(Array(PagedFixture.prompt.prefix(6)) + [77, 78, 79, 80, 81], of: model, in: &tree)
        let next = PagedFixture.prompt.map(Int.init) + [64]
        let root = try #require(tree.roots[PagedFixture.namespace])
        let used = PromptCacheTree.walk(from: root, along: PagedFixture.prompt.map(Int.init)).map { $0.used }
        #expect(used == [6, 5])
        guard let stock = tree.lease(PagedFixture.namespace, for: next) else {
            Issue.record("the tree did not lease the stored prefix")
            return
        }
        guard let paged = tree.lease(PagedFixture.namespace, for: next, pagedBlockTokens: PagedFixture.blockTokens) else {
            Issue.record("the tree did not lease the stored prefix as blocks")
            return
        }
        let (stockLayers, pagedLayers) = (stock.cache.layers, paged.cache.layers)
        let pages = PagedFixture.pages(pagedLayers)
        #expect(pages.count == 4)
        #expect(pages.allSatisfy { $0.offset == 11 && $0.pool.copiedTokens == 4 && $0.pool.table.usage.sharedBlocks == 2 })
        let (stockTokens, stockLogits) = KEqVRowKVCacheTests.greedy(model, cache: stockLayers, prompt: [64], steps: 24)
        let (pagedTokens, pagedLogits) = KEqVRowKVCacheTests.greedy(model, cache: pagedLayers, prompt: [64], steps: 24)
        #expect(pagedTokens == stockTokens)
        #expect(PagedFixture.relativeGap(pagedLogits, stockLogits) <= PagedFixture.tolerance)
        #expect(pages.allSatisfy { $0.pool.copiedTokens == 7 && $0.pool.table.usage.sharedBlocks == 1 && $0.pool.table.checkInvariants() == [] })
    }

    @Test("Trimming a paged lease back into the shared prefix and decoding the trimmed tokens again gives the logits of an untrimmed stock lease")
    func trimIntoTheSharedPrefix() throws {
        let model = try TinyModel.make(.qwen3)
        var tree = try PagedFixture.tree(holding: PagedFixture.prompt, of: model)
        let stored = PagedFixture.storedValues(tree)
        let next = PagedFixture.prompt.map(Int.init) + [64]
        guard let stock = tree.lease(PagedFixture.namespace, for: next) else {
            Issue.record("the tree did not lease the stored prefix")
            return
        }
        guard let paged = tree.lease(PagedFixture.namespace, for: next, pagedBlockTokens: PagedFixture.blockTokens) else {
            Issue.record("the tree did not lease the stored prefix as blocks")
            return
        }
        let (stockLayers, pagedLayers) = (stock.cache.layers, paged.cache.layers)
        _ = model(LMInput.Text(tokens: MLXArray([Int32(250), 251, 252, 253, 254])[.newAxis]), cache: pagedLayers, state: nil)
        for layer in pagedLayers {
            let trimmed = layer.trim(7)
            #expect(trimmed == 7)
            #expect(layer.offset == 9)
        }
        let replay = Array(PagedFixture.prompt.suffix(2)) + [64]
        let (pagedTokens, pagedLogits) = KEqVRowKVCacheTests.greedy(model, cache: pagedLayers, prompt: replay, steps: 12)
        let (stockTokens, stockLogits) = KEqVRowKVCacheTests.greedy(model, cache: stockLayers, prompt: [64], steps: 12)
        #expect(pagedTokens == stockTokens)
        #expect(PagedFixture.relativeGap(pagedLogits, stockLogits) <= PagedFixture.tolerance)
        #expect(PagedFixture.pages(pagedLayers).allSatisfy { $0.pool.table.checkInvariants() == [] })
        #expect(PagedFixture.storedValues(tree) == stored)
    }

    @Test("A paged cache stored back into the tree after decoding serves the longer prefix to a stock lease with the same next-token logits")
    func pagedCacheIsStoredBack() throws {
        let model = try TinyModel.make(.qwen3)
        var tree = try PagedFixture.tree(holding: PagedFixture.prompt, of: model)
        let next = PagedFixture.prompt.map(Int.init) + [64]
        guard let paged = tree.lease(PagedFixture.namespace, for: next, pagedBlockTokens: PagedFixture.blockTokens) else {
            Issue.record("the tree did not lease the stored prefix as blocks")
            return
        }
        let pagedLayers = paged.cache.layers
        let (tokens, _) = KEqVRowKVCacheTests.greedy(model, cache: pagedLayers, prompt: [64], steps: 9)
        let longer = next + tokens.map(Int.init)
        #expect(PromptCache(pagedLayers).isSharable)
        tree.store(PagedFixture.namespace, tokens: longer, cache: PromptCache(pagedLayers))
        guard let stock = tree.lease(PagedFixture.namespace, for: longer + [7]) else {
            Issue.record("the tree did not lease the prefix stored from a paged cache")
            return
        }
        let stockLayers = stock.cache.layers
        #expect(stock.reusedTokens == longer.count)
        #expect(PagedFixture.pages(stockLayers).isEmpty)
        let fromStock = model(LMInput.Text(tokens: MLXArray([Int32(7)])[.newAxis]), cache: stockLayers, state: nil)
        let fromPaged = model(LMInput.Text(tokens: MLXArray([Int32(7)])[.newAxis]), cache: pagedLayers, state: nil)
        #expect(PagedFixture.relativeGap([fromPaged.logits[0, -1]], [fromStock.logits[0, -1]]) <= PagedFixture.tolerance)
        #expect(tree.checkInvariants() == [])
    }

    @Test("Caches that cannot be paged keep their own class: Gemma 4 K=V rows lease as rows, and a paged lease is refused by speculative lookup while admitted by batched decode")
    func fallbacks() throws {
        let model = try TinyModel.make(.gemma4KEqV)
        let prompt: [Int32] = [5, 19, 42, 7, 88, 13]
        let rows = try KEqVRowKVCacheTests.rowCaches(model)
        _ = model(LMInput.Text(tokens: MLXArray(prompt)[.newAxis]), cache: rows, state: nil)
        var rowTree = PromptCacheTree(byteBudget: ByteCount(1 << 26), anchorLimit: 4)
        rowTree.store("row", tokens: prompt.map(Int.init), cache: PromptCache(rows))
        guard let lease = rowTree.lease("row", for: prompt.map(Int.init) + [64], pagedBlockTokens: PagedFixture.blockTokens) else {
            Issue.record("the tree did not lease the stored row prefix")
            return
        }
        let leased = lease.cache.layers
        #expect(PagedFixture.pages(leased).isEmpty)
        #expect(leased.compactMap { $0 as? KEqVRowKVCache }.count == 2)
        let dense = try TinyModel.make(.qwen3)
        let stock = try dense.newCache(parameters: nil)
        let paged = PagedKVCache.replacingFullAttention(stock)
        #expect(PromptLookupTokenIterator.supports(stock, routesExperts: false))
        #expect(!PromptLookupTokenIterator.supports(paged, routesExperts: false))
        #expect(BatchedTokenIterator.batchableLayers(stock) != nil)
        #expect(BatchedTokenIterator.batchableLayers(paged) != nil)
    }
}
