import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

enum PagedFixture {
    static let tolerance: Float = 1e-4
    static let blockTokens = 4
    static let prompt: [Int32] = [5, 19, 42, 7, 88, 13, 200, 3, 150, 9, 61]
    static let namespace = "paged"

    static func relativeGap(_ got: [MLXArray], _ reference: [MLXArray]) -> Float {
        guard got.count == reference.count, !got.isEmpty else { return .infinity }
        return zip(got, reference).map { pair -> Float in
            let scale = max(abs(pair.1.asType(.float32)).max().item(Float.self), 1e-12)
            return abs(pair.0.asType(.float32) - pair.1.asType(.float32)).max().item(Float.self) / scale
        }.max() ?? .infinity
    }

    static func stateGap(_ paged: [any KVCache], _ stock: [any KVCache]) -> Float {
        var worst: Float = 0
        for (page, reference) in zip(paged, stock) where page is PagedKVCache {
            worst = max(worst, relativeGap(page.state, reference.state))
        }
        return worst
    }

    static func tree(holding tokens: [Int32], of model: any LanguageModel) throws -> PromptCacheTree {
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 26), anchorLimit: 4)
        try store(tokens, of: model, in: &tree)
        return tree
    }

    static func store(_ tokens: [Int32], of model: any LanguageModel, in tree: inout PromptCacheTree) throws {
        let fresh = PromptCache(try model.newCache(parameters: nil))
        guard !fresh.isHybrid else {
            return tree.store(namespace, tokens: tokens.map(Int.init), cache: try TinyHybrid.snapshotted(model, tokens.map(Int.init) + [0]))
        }
        let out = model(LMInput.Text(tokens: MLXArray(tokens)[.newAxis]), cache: fresh.layers, state: nil)
        eval([out.logits] + fresh.layers.flatMap { $0.innerState() })
        tree.store(namespace, tokens: tokens.map(Int.init), cache: fresh)
    }

    static func storedValues(_ tree: PromptCacheTree) -> [[Float]] {
        var values: [[Float]] = []
        var pending = Array(tree.roots.values)
        while let node = pending.popLast() {
            values += node.layers.joined().map { $0.asType(.float32).asArray(Float.self) }
            pending.append(contentsOf: node.children.values)
        }
        return values.sorted { $0.count == $1.count ? $0.lexicographicallyPrecedes($1) : $0.count < $1.count }
    }

    static func pages(_ layers: [any KVCache]) -> [PagedKVCache] {
        layers.compactMap { $0 as? PagedKVCache }
    }

    static func fullAttentionLayers(_ layers: [any KVCache]) -> Int {
        layers.filter { type(of: $0) == KVCacheSimple.self }.count
    }
}

@Suite("Block-paged KV cache on TinyModel fixtures: greedy tokens equal the stock KVCacheSimple run and logits stay within 1e-4 of the largest stock logit (#999, #228)", .serialized)
struct PagedKVCacheTests {
    static let families: [TinyModel.Family] = [.qwen3, .gemma4, .qwen35]

    @Test("A single sequence prefilled and decoded for 40 steps through 4-token blocks equals the stock run; sliding-window and recurrent layers keep their own cache", arguments: families)
    func singleSequence(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let stock = try model.newCache(parameters: nil)
        let paged = PagedKVCache.replacingFullAttention(try model.newCache(parameters: nil), blockTokens: PagedFixture.blockTokens)
        let pages = PagedFixture.pages(paged)
        #expect(!pages.isEmpty)
        #expect(pages.count == PagedFixture.fullAttentionLayers(stock))
        #expect(zip(paged, stock).allSatisfy { $0 is PagedKVCache || type(of: $0) == type(of: $1) })
        let (stockTokens, stockLogits) = KEqVRowKVCacheTests.greedy(model, cache: stock, prompt: PagedFixture.prompt, steps: 40)
        let (pagedTokens, pagedLogits) = KEqVRowKVCacheTests.greedy(model, cache: paged, prompt: PagedFixture.prompt, steps: 40)
        #expect(pagedTokens == stockTokens)
        #expect(PagedFixture.relativeGap(pagedLogits, stockLogits) <= PagedFixture.tolerance)
        #expect(PagedFixture.stateGap(paged, stock) <= PagedFixture.tolerance)
        for page in pages {
            #expect(page.offset == PagedFixture.prompt.count + 40)
            #expect(page.pool.table.checkInvariants() == [])
            #expect(page.pool.table.usage.sharedBlocks == 0)
            #expect(page.pool.copiedTokens == 0)
        }
    }

    @Test("A request that extends a prefix stored in the prompt-cache tree leases it as shared blocks, copies only the partial tail block, and decodes what a stock lease decodes", arguments: families)
    func leasedPrefixIsShared(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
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
        let pages = PagedFixture.pages(pagedLayers)
        #expect(paged.reusedTokens == PagedFixture.prompt.count)
        #expect(!pages.isEmpty)
        #expect(pages.count == PagedFixture.fullAttentionLayers(stockLayers))
        #expect(pages.allSatisfy { $0.pool.copiedTokens == 0 && $0.pool.table.usage.sharedTokens == PagedFixture.prompt.count })
        let (stockTokens, stockLogits) = KEqVRowKVCacheTests.greedy(model, cache: stockLayers, prompt: [64], steps: 24)
        let (pagedTokens, pagedLogits) = KEqVRowKVCacheTests.greedy(model, cache: pagedLayers, prompt: [64], steps: 24)
        #expect(pagedTokens == stockTokens)
        #expect(PagedFixture.relativeGap(pagedLogits, stockLogits) <= PagedFixture.tolerance)
        #expect(PagedFixture.stateGap(pagedLayers, stockLayers) <= PagedFixture.tolerance)
        for page in pages {
            #expect(page.pool.table.usage.sharedBlocks == PagedFixture.prompt.count / PagedFixture.blockTokens)
            #expect(page.pool.copiedTokens == PagedFixture.prompt.count % PagedFixture.blockTokens)
            #expect(page.pool.usage.copiedBytes < page.pool.usage.sharedBytes)
            #expect(page.pool.table.checkInvariants() == [])
        }
        #expect(PagedFixture.storedValues(tree) == stored)
    }

    @Test("Two forks of one leased prefix diverge: each decodes what its own stock lease decodes, the full prefix blocks stay shared by both, and each fork copies only the tail block", arguments: families)
    func forksDivergeAfterASharedPrefix(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        var tree = try PagedFixture.tree(holding: PagedFixture.prompt, of: model)
        let stored = PagedFixture.storedValues(tree)
        let next = PagedFixture.prompt.map(Int.init) + [64]
        guard let paged = tree.lease(PagedFixture.namespace, for: next, pagedBlockTokens: PagedFixture.blockTokens) else {
            Issue.record("the tree did not lease the stored prefix as blocks")
            return
        }
        let leased = paged.cache.layers
        let forks = [leased, leased.map { $0.copy() }]
        var decoded: [(tokens: [Int32], logits: [MLXArray])] = []
        for (fork, token) in zip(forks, [Int32(64), 201]) {
            let run = KEqVRowKVCacheTests.greedy(model, cache: fork, prompt: [token], steps: 24)
            decoded.append((run.0, run.1))
        }
        for (index, token) in [Int32(64), 201].enumerated() {
            guard let stock = tree.lease(PagedFixture.namespace, for: next) else {
                Issue.record("the tree did not lease the stored prefix")
                return
            }
            let stockLayers = stock.cache.layers
            let (tokens, logits) = KEqVRowKVCacheTests.greedy(model, cache: stockLayers, prompt: [token], steps: 24)
            #expect(decoded[index].tokens == tokens)
            #expect(PagedFixture.relativeGap(decoded[index].logits, logits) <= PagedFixture.tolerance)
            #expect(PagedFixture.stateGap(forks[index], stockLayers) <= PagedFixture.tolerance)
        }
        #expect(PagedFixture.stateGap(forks[0], forks[1]) > 0)
        for (first, second) in zip(PagedFixture.pages(forks[0]), PagedFixture.pages(forks[1])) {
            #expect(first.pool === second.pool)
            #expect(first.pool.table.usage.sharedBlocks == PagedFixture.prompt.count / PagedFixture.blockTokens)
            #expect(first.pool.copiedTokens == 2 * (PagedFixture.prompt.count % PagedFixture.blockTokens))
            #expect(first.pool.table.checkInvariants() == [])
            first.release()
            second.release()
            #expect(first.pool.table.usage == KVBlockTable.Usage())
            #expect(first.pool.table.checkInvariants() == [])
        }
        #expect(PagedFixture.storedValues(tree) == stored)
    }

    @Test("Two paged leases of one stored prefix held at once decode their own continuations as two stock leases do, and the stored prefix keeps its values")
    func twoLeasesOfOnePrefix() throws {
        let model = try TinyModel.make(.qwen3)
        var tree = try PagedFixture.tree(holding: PagedFixture.prompt, of: model)
        let stored = PagedFixture.storedValues(tree)
        let next = PagedFixture.prompt.map(Int.init) + [64]
        guard let first = tree.lease(PagedFixture.namespace, for: next, pagedBlockTokens: PagedFixture.blockTokens) else {
            Issue.record("the tree did not lease the stored prefix as blocks")
            return
        }
        guard let second = tree.lease(PagedFixture.namespace, for: next, pagedBlockTokens: PagedFixture.blockTokens) else {
            Issue.record("the tree did not lease the stored prefix as blocks a second time")
            return
        }
        guard let stock = tree.lease(PagedFixture.namespace, for: next) else {
            Issue.record("the tree did not lease the stored prefix")
            return
        }
        let (firstLayers, secondLayers, stockLayers) = (first.cache.layers, second.cache.layers, stock.cache.layers)
        _ = KEqVRowKVCacheTests.greedy(model, cache: firstLayers, prompt: [201], steps: 24)
        let (secondTokens, secondLogits) = KEqVRowKVCacheTests.greedy(model, cache: secondLayers, prompt: [64], steps: 24)
        let (stockTokens, stockLogits) = KEqVRowKVCacheTests.greedy(model, cache: stockLayers, prompt: [64], steps: 24)
        #expect(secondTokens == stockTokens)
        #expect(PagedFixture.relativeGap(secondLogits, stockLogits) <= PagedFixture.tolerance)
        #expect(PagedFixture.stateGap(secondLayers, stockLayers) <= PagedFixture.tolerance)
        #expect(PagedFixture.stateGap(firstLayers, secondLayers) > 0)
        #expect(PagedFixture.storedValues(tree) == stored)
        #expect(tree.checkInvariants() == [])
    }
}
