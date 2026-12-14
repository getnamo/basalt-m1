import BasaltDKECore
import Foundation
import Testing
@testable import BasaltCore

@Suite("AhoCorasickGate streaming byte automaton and normalization (#1032)")
struct AhoCorasickGateTests {
    @Test("Pre-decoded VocabRawBytesTable and 4-byte UTF-8 assembly handle split Cyrillic and 4-byte scalars")
    func splitUTF8CyrillicAndEmoji() {
        let cyrillicBytes = Array("Москва".utf8)
        let splitTokens: [[UInt8]] = [
            Array("В городе ".utf8) + Array(cyrillicBytes[0 ..< 3]),
            Array(cyrillicBytes[3 ..< 7]),
            Array(cyrillicBytes[7 ..< cyrillicBytes.count]),
            Array(" сейчас".utf8),
        ]
        let rocket = Array("🚀".utf8)
        let vocab = VocabRawBytesTable(tokenBytes: splitTokens + [
            Array(rocket[0 ..< 2]),
            Array(rocket[2 ..< 4]),
            Array(" Acme".utf8),
        ])
        let gate = AhoCorasickGate(ruleAliases: [["Москва"], ["🚀 Acme"]])
        var state = AhoCorasickStreamState()

        var hits: [UInt32] = []
        for id in UInt32(0) ..< UInt32(4) {
            hits.append(contentsOf: gate.advanceCollectingHits(tokenID: id, vocab: vocab, state: &state))
        }
        #expect(Set(hits) == [0])

        state.reset()
        var emojiHits: [UInt32] = []
        for id in [UInt32(4), UInt32(5), UInt32(6)] {
            emojiHits.append(contentsOf: gate.advanceCollectingHits(tokenID: id, vocab: vocab, state: &state))
        }
        #expect(emojiHits == [1])
    }

    @Test("NFKC casefold, left word boundaries, and Russian/Spanish stem-prefix expansion match inflections without substrings")
    func nfkcBoundariesAndInflections() {
        let vocab = VocabRawBytesTable(tokenStrings: [
            "ＡＣＭＥ",
            " ﬁnance",
            "spacemen",
            "subacme",
            "В ",
            "Москве",
            " о ",
            "Пушкиным",
            " о ",
            "главу ",
            "Acme",
            " los ",
            "directores",
            " de ",
            "Jose Garcia",
            "СуперМосква",
        ])
        let gate = AhoCorasickGate(ruleAliases: [
            ["Acme", "finance"],
            ["Москва"],
            ["Пушкин"],
            ["глава Acme"],
            ["director"],
            ["José García"],
        ])
        var state = AhoCorasickStreamState()

        #expect(gate.advanceCollectingHits(tokenID: 0, vocab: vocab, state: &state) == [0])
        #expect(gate.advanceCollectingHits(tokenID: 1, vocab: vocab, state: &state) == [0])
        state.reset()
        #expect(gate.advanceCollectingHits(tokenID: 2, vocab: vocab, state: &state).isEmpty)
        state.reset()
        #expect(gate.advanceCollectingHits(tokenID: 3, vocab: vocab, state: &state).isEmpty)

        state.reset()
        #expect(gate.advanceCollectingHits(tokenID: 4, vocab: vocab, state: &state).isEmpty)
        #expect(gate.advanceCollectingHits(tokenID: 5, vocab: vocab, state: &state) == [1])

        state.reset()
        #expect(gate.advanceCollectingHits(tokenID: 6, vocab: vocab, state: &state).isEmpty)
        #expect(gate.advanceCollectingHits(tokenID: 7, vocab: vocab, state: &state) == [2])

        state.reset()
        var ruMultiHits: [UInt32] = []
        for id in [UInt32(8), 9, 10] {
            ruMultiHits.append(contentsOf: gate.advanceCollectingHits(tokenID: id, vocab: vocab, state: &state))
        }
        #expect(ruMultiHits.contains(3) && ruMultiHits.contains(0))

        state.reset()
        #expect(gate.advanceCollectingHits(tokenID: 11, vocab: vocab, state: &state).isEmpty)
        #expect(gate.advanceCollectingHits(tokenID: 12, vocab: vocab, state: &state) == [4])
        #expect(gate.advanceCollectingHits(tokenID: 13, vocab: vocab, state: &state).isEmpty)
        #expect(gate.advanceCollectingHits(tokenID: 14, vocab: vocab, state: &state) == [5])

        state.reset()
        #expect(gate.advanceCollectingHits(tokenID: 15, vocab: vocab, state: &state).isEmpty)
    }

    @Test("Russian dual-word alias matches inflected adjective and noun cases across token boundaries")
    func russianDualWordInflection() {
        let vocab = VocabRawBytesTable(tokenStrings: [
            "В ",
            "Республике ",
            "Атлантии",
            " столицей является",
        ])
        let gate = AhoCorasickGate(ruleAliases: [["Atlantia", "Республика Атлантия"]])
        var state = AhoCorasickStreamState()
        var hits: [UInt32] = []
        for id in UInt32(0) ..< UInt32(4) {
            hits.append(contentsOf: gate.advanceCollectingHits(tokenID: id, vocab: vocab, state: &state))
        }
        #expect(Set(hits) == [0])
    }
}

extension AhoCorasickGateTests {
    @Test("Overlapping aliases emit all rules via dictLink and sliding window tracks activity across 64..1024 tokens")
    func overlappingAliasesAndSlidingWindow() {
        let vocab = VocabRawBytesTable(tokenStrings: ["CEO", " of", " Acme", " Corp", " pad"])
        let gate = AhoCorasickGate(ruleAliases: [
            ["Acme"],
            ["Acme Corp"],
            ["CEO of Acme"],
            ["CEO of Acme Corp"],
        ])
        var window = AhoCorasickWindowState(ruleCount: 4, windowTokens: 64)
        let prompt: [UInt32] = [0, 1, 2, 3]
        window.ingestPrompt(tokens: prompt.span, vocab: vocab, gate: gate)
        #expect(Set(window.activeRuleIndices()) == Set([0, 1, 2, 3]))

        for _ in 0 ..< 60 {
            window.advance(tokenID: 4, vocab: vocab, gate: gate)
        }
        #expect(window.isRuleActive(3) && window.isRuleActive(0))

        for _ in 0 ..< 5 {
            window.advance(tokenID: 4, vocab: vocab, gate: gate)
        }
        #expect(!window.isRuleActive(0) && window.activeRuleIndices().isEmpty)

        window.reset()
        #expect(window.activeRuleIndices().isEmpty)
    }

    @Test("Corrupted UTF-8 bytes recover safely and 10k-rule automaton builds and steps deterministically")
    func tenThousandRuleScaleAndCorruptUTF8() {
        var decoder = UTF8AssemblyBuffer()
        #expect(decoder.push(byte: 0xE0) == nil)
        #expect(decoder.push(byte: 0x41) == 0x41)
        #expect(decoder.push(byte: 0xFF) == 0xFFFD)

        let ruleAliases = (0 ..< 10_000).map { idx in ["entity_\(idx)_subject"] }
        let gate = AhoCorasickGate(ruleAliases: ruleAliases)
        let vocab = VocabRawBytesTable(tokenStrings: [
            "The ", "report ", "discusses ", "entity_9876_subject", " in ", "detail.",
        ])
        var window = AhoCorasickWindowState(ruleCount: 10_000, windowTokens: 128)
        let tokens: [UInt32] = [0, 1, 2, 3, 4, 5]
        window.ingestPrompt(tokens: tokens.span, vocab: vocab, gate: gate)
        #expect(window.activeRuleIndices() == [9876])

        var benchState = AhoCorasickStreamState()
        let benchTokenCount = 50_000
        var sinkCount = 0
        let start = ContinuousClock.now
        for step in 0 ..< benchTokenCount {
            let tok = UInt32(step % 6)
            gate.advance(tokenID: tok, vocab: vocab, state: &benchState) { _ in sinkCount &+= 1 }
        }
        let elapsed = ContinuousClock.now - start
        let nsPerStep = (Double(elapsed.components.seconds) * 1e9 + Double(elapsed.components.attoseconds) * 1e-9) / Double(benchTokenCount)
        print("AhoCorasickGate 10k-rule latency: \(String(format: "%.3f", nsPerStep / 1000.0)) us/step (hits=\(sinkCount))")
        #expect(sinkCount > 0)
        #if !DEBUG
        #expect(nsPerStep < 5_000.0)
        #endif
    }
}

extension AhoCorasickGateTests {
    @Test("Decomposed NFD combining marks preserve prevWasWord and avoid false mid-word boundaries")
    func combiningMarksPreserveWordContinuity() {
        let vocab = VocabRawBytesTable(tokenStrings: [
            "re\u{0301}sume",
            "re\u{0300}acme",
            "ka\u{0903}acme",
            "a\u{20DD}acme",
            " \u{0301}acme",
            "re",
            "\u{0301}",
            "acme",
        ])
        let gate = AhoCorasickGate(ruleAliases: [["sume"], ["acme"]])
        var state = AhoCorasickStreamState()

        #expect(gate.advanceCollectingHits(tokenID: 0, vocab: vocab, state: &state).isEmpty)
        state.reset()
        #expect(gate.advanceCollectingHits(tokenID: 1, vocab: vocab, state: &state).isEmpty)
        state.reset()
        #expect(gate.advanceCollectingHits(tokenID: 2, vocab: vocab, state: &state).isEmpty)
        state.reset()
        #expect(gate.advanceCollectingHits(tokenID: 3, vocab: vocab, state: &state).isEmpty)
        state.reset()
        #expect(gate.advanceCollectingHits(tokenID: 4, vocab: vocab, state: &state) == [1])

        state.reset()
        var splitHits: [UInt32] = []
        for id in [UInt32(5), 6, 7] {
            splitHits.append(contentsOf: gate.advanceCollectingHits(tokenID: id, vocab: vocab, state: &state))
        }
        #expect(splitHits.isEmpty)
    }

    @Test("NFD and NFC accented aliases outside esFoldTable match consistently across token boundaries")
    func nfdAndNfcConsistencyOutsideEsFoldTable() {
        let vocab = VocabRawBytesTable(tokenStrings: [
            "La ",
            "Cre",
            "\u{0300}me",
            " Crème",
            " Dvor\u{030C}ák",
            " И\u{0306}ошкар",
            " subcre\u{0300}me",
            " r\u{030C}ák",
        ])
        let gate = AhoCorasickGate(ruleAliases: [
            ["Crème"],
            ["Cre\u{0300}me"],
            ["Dvořák"],
            ["Йошкар"],
            ["r\u{030C}ák"],
        ])
        var state = AhoCorasickStreamState()

        var splitNfdHits: [UInt32] = []
        for id in [UInt32(0), 1, 2] {
            splitNfdHits.append(contentsOf: gate.advanceCollectingHits(tokenID: id, vocab: vocab, state: &state))
        }
        #expect(Set(splitNfdHits) == [0, 1])

        state.reset()
        #expect(Set(gate.advanceCollectingHits(tokenID: 3, vocab: vocab, state: &state)) == [0, 1])

        state.reset()
        #expect(gate.advanceCollectingHits(tokenID: 4, vocab: vocab, state: &state) == [2])

        state.reset()
        #expect(gate.advanceCollectingHits(tokenID: 5, vocab: vocab, state: &state) == [3])

        state.reset()
        #expect(gate.advanceCollectingHits(tokenID: 6, vocab: vocab, state: &state).isEmpty)

        state.reset()
        #expect(gate.advanceCollectingHits(tokenID: 7, vocab: vocab, state: &state) == [4])
    }
}
