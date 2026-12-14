@testable import BasaltCore
@testable import BasaltInference
import CryptoKit
import Foundation
import MLX
import MLXLMCommon
import Testing

@Suite("Qwen4 streamed checkpoint logit parity", .serialized)
struct Qwen4DecodeLogitTests {
    private static let env = ProcessInfo.processInfo.environment
    private static let path = env["BASALT_E2E"] == "1" ? env["BASALT_E2E_QWEN4_METAL_MODEL_PATH"] : nil

    @Test("Compare every vocabulary entry across cached decode steps",
          .enabled(if: path != nil, "Set BASALT_E2E=1 and BASALT_E2E_QWEN4_METAL_MODEL_PATH"))
    func checkpoint() async throws {
        let directory = URL(fileURLWithPath: try #require(Self.path))
        let priorLimit = Memory.cacheLimit
        Memory.cacheLimit = min(priorLimit, 512 << 20)
        defer { Memory.cacheLimit = priorLimit }
        let compact = Self.env["BASALT_E2E_QWEN4_SMALL_ARENA"] == "1"
        let streaming = compact ? ExpertStreaming(cacheBytes: ByteCount(2 << 30), wireArena: false) : ExpertStreaming()
        let container = try #require(await ExpertStreamingLoader.loadContainer(
            from: directory, streaming: streaming, kvBytes: .zero, tokenizerLoader: DefaultTokenizerLoader()))
        let digest = try await container.perform { context -> String in
            let model = try #require(context.model as? Qwen4ExpModel)
            model.train(false)
            let store = try #require(ExpertStreamingLoader.store(in: model))
            let prompt = context.tokenizer.encode(text: "Write a short Swift program to merge two sorted lists.", addSpecialTokens: false)
            let extended = Self.env["BASALT_E2E_QWEN4_SSD"] == "1"
            let steps = extended ? 128 : 32
            let tokens = extended ? Array(Array(repeating: prompt, count: 24).joined().prefix(162)) : prompt
            var input = MLXArray(tokens.map(Int32.init))[.newAxis]
            let cache = try model.newCache(parameters: nil)
            var hash = SHA256()
            for _ in 0 ... steps {
                let logits = model(input, cache: cache)[0, -1].asType(.float32)
                let values = logits.asArray(Float.self)
                try #require(values.count == 248320)
                try #require(values.allSatisfy { $0.isFinite })
                values.withUnsafeBytes { hash.update(bufferPointer: $0) }
                input = logits.argMax().asType(.int32).reshaped(1, 1)
            }
            try #require(store.groups.count == 40)
            try #require(store.groups.allSatisfy { $0.decodeRoute?.completedSteps == steps })
            if Self.env["BASALT_QWEN4_RESIDENT"] == "1" {
                let active = store.groups.reduce(0) { $0 + ($1.decodeRoute?.residentSteps ?? 0) }
                let mixed = store.groups.reduce(0) { $0 + ($1.decodeRoute?.mixedSteps ?? 0) }
                try #require(active >= (steps - 1) * 40)
                try #require(mixed > 0 && mixed < active)
                print("Qwen4 resident layers \(active), mixed layers \(mixed)")
            }
            try Self.checkReadbacks(store, steps: steps)
            if Qwen4Demand.enabled {
                let splits = store.groups.reduce(0) { $0 + ($1.decodeRoute?.demand?.splitSteps ?? 0) }
                try #require(splits > 0)
                let restores = store.groups.reduce(0) { $0 + ($1.decodeRoute?.demand?.restores ?? 0) }
                if extended, let plan = Self.env["BASALT_QWEN4_VICTIMS"], Qwen4Victims.parse(plan) != nil {
                    try #require(restores > 0)
                }
                print("Qwen4 split submissions \(splits), restored projections \(restores)")
            }
            return hash.finalize().map { String(format: "%02x", $0) }.joined()
        }
        if let reference = Self.env["BASALT_E2E_QWEN4_LOGIT_SHA256"] {
            #expect(digest == reference)
        } else {
            print("Qwen4 logit SHA256 \(digest)")
        }
    }

    private static func checkReadbacks(_ store: ExpertStore, steps: Int) throws {
        guard Qwen4Resident.enabled, env["BASALT_QWEN4_VICTIMS"] == nil else { return }
        let allocation = Qwen4Arena.allocation(store)
        if let sizes = allocation {
            let expected = Int64(sizes.reduce(0, +) * 1376256)
            try #require(store.slotBytes.rawValue == expected)
        }
        var combined = 0
        for state in store.groups {
            let active = allocation.map { $0[state.layer] == 256 } ?? Qwen4RouteBank.layers.contains(state.layer)
            let count = state.decodeRoute?.combinedSteps ?? 0
            try #require(count == (active ? steps : 0))
            try #require(state.modules.allSatisfy { store.modules[$0].indexedByExpert == active })
            combined += count
        }
        let total = steps * store.groups.count
        let reads = store.groups.reduce(0) { $0 + ($1.decodeRoute?.hostReads ?? 0) }
        try #require(reads == total - combined)
        print("Qwen4 combined \(combined) of \(total) routes, \(reads) host reads, \(store.slotBytes.rawValue) bytes")
    }
}
