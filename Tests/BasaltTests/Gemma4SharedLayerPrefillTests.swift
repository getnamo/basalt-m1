import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltInference

@Suite("Last-row prefill runs Gemma 4's KV-shared layers on the last prompt row only, with the same tokens and cache (#939, #228)", .serialized)
struct Gemma4SharedLayerPrefillTests {
    static func prompt(_ count: Int) -> MLXArray {
        MLXArray((0 ..< count).map { Int32(($0 * 31 + 7) % 256) })
    }

    static func identical(_ a: [any KVCache], _ b: [any KVCache]) -> Bool {
        a.count == b.count && zip(a, b).allSatisfy { left, right in
            left.offset == right.offset && left.state.count == right.state.count
                && zip(left.state, right.state).allSatisfy { $0.shape == $1.shape && allClose($0, $1, rtol: 0, atol: 0).item(Bool.self) }
        }
    }

    @Test("On tiny Gemma 4 the last-row prefill hands back one logits row within 1e-4 of the full forward's last row and leaves the default prefill's cache")
    func lastRowPrefillTakesThePrunedPath() throws {
        let model = try TinyModel.make(.gemma4)
        let input = LMInput(tokens: Self.prompt(12))
        let parameters = GenerateParameters(temperature: 0)
        #expect(parameters.lastRowPrefill.prefill.lastRowLogitsOnly && !parameters.prefill.lastRowLogitsOnly)

        let fullCache = try model.newCache(parameters: nil)
        guard case .tokens(let tail) = try model.prepare(input, cache: fullCache, state: nil, prefill: parameters.prefill) else {
            Issue.record("The default prefill leaves the prompt to the iterator")
            return
        }
        let full = model(tail.tokens[.newAxis], cache: fullCache)

        let prunedCache = try model.newCache(parameters: nil)
        guard case .logits(let pruned) = try model.prepare(input, cache: prunedCache, state: nil, prefill: parameters.lastRowPrefill.prefill) else {
            Issue.record("The last-row prefill runs the tail forward inside prepare")
            return
        }
        eval(full, pruned.logits)

        #expect(full.dim(1) == 12)
        #expect(pruned.logits.dim(1) == 1)
        #expect(abs(pruned.logits[0..., -1, 0...].asType(.float32) - full[0..., -1, 0...].asType(.float32)).max().item(Float.self) < 1e-4)
        #expect(Self.identical(fullCache, prunedCache))
    }

    @Test("Greedy tokens with the last-row prefill equal the full prefill's on the MLXLLM text model and the MLXVLM unified backbone, for a prompt in one forward and one prefilled in chunks",
          arguments: [(TinyModel.Family.gemma4, 12, 512), (.gemma4, 40, 16), (.gemma4Unified, 12, 512), (.gemma4Unified, 40, 16)])
    func greedyTokensMatch(family: TinyModel.Family, promptTokens: Int, stepSize: Int) throws {
        let model = try TinyModel.make(family)
        var parameters = GenerateParameters(maxTokens: 12, temperature: 0)
        parameters.prefill = PrefillParameters(stepSize: stepSize, chunking: .remainder)
        func greedy(_ parameters: GenerateParameters) throws -> [Int] {
            Array(try TokenIterator(
                input: LMInput(tokens: Self.prompt(promptTokens)), model: model, cache: try model.newCache(parameters: nil), parameters: parameters))
        }
        let full = try greedy(parameters)
        #expect(full.count == 12)
        #expect(try greedy(parameters.lastRowPrefill) == full)
    }

    @Test("PromptLookupTokenIterator with lastRowPrefill matches stock TokenIterator greedy tokens on tiny Gemma 4 and Gemma 4 Unified",
          arguments: [TinyModel.Family.gemma4, TinyModel.Family.gemma4Unified])
    func promptLookupLastRowPrefillMatchesStock(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let ids = (0 ..< 48).map { ($0 * 31 + 7) % 256 }
        let input = LMInput(tokens: MLXArray(ids.map(Int32.init)))
        var params = GenerateParameters(maxTokens: 10, temperature: 0)
        params.prefill = PrefillParameters(stepSize: 16, chunking: .remainder)
        let stock = Array(try TokenIterator(input: input, model: model, cache: try model.newCache(parameters: nil), parameters: params))
        var iterator = try PromptLookupTokenIterator(
            prompt: PromptLookupTokenIterator.Prompt(input: input, history: ids),
            model: model,
            cache: try model.newCache(parameters: nil),
            decoding: DecodingSettings(processor: nil, parameters: params.lastRowPrefill, forwardProbe: nil),
            lookup: LookupOptions(speculative: true))
        var lookup: [Int] = []
        while let token = iterator.next() { lookup.append(token) }
        #expect(lookup == stock)
    }
}
