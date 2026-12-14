import BasaltBench
import BasaltCore
import BasaltEnvs
import Foundation

public struct ChessRLVRVerifier: SyncRLVRVerifier {
    public let formatWeight: Float

    public init(formatWeight: Float = 0.0) {
        self.formatWeight = max(0, formatWeight)
    }

    public func scoreSync(task: RLVRTask, response: String) -> RLVRScore {
        let candidate = FormatTagVerifier.extractAnswer(from: response) ?? response
        let moveUCI = Self.extractUCIMove(from: candidate)
        let expectedUCI = task.answer.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let isChess960 = task.metadata["is_chess960"].map { $0.lowercased() == "true" || $0 == "1" }
        var legal: Float = 0
        var solved: Float = 0
        if let fen = task.metadata["fen"], !fen.isEmpty,
           var position = try? Chess(fen: fen, isChess960: isChess960),
           let moveUCI,
           let action = try? position.action(uci: Substring(moveUCI)) {
            legal = 1.0
            if (try? position.step(action)) != nil {
                if !expectedUCI.isEmpty && moveUCI == expectedUCI {
                    solved = 1.0
                } else if let mateIn = task.metadata["mate_in"].flatMap(Int.init), mateIn >= 1,
                          Self.verifiesForcedMate(afterAttackerMove: position, remainingMoves: mateIn - 1) {
                    solved = 1.0
                }
            }
        }
        var channels = [
            RLVRRewardChannel(name: "legal", value: legal, weight: 0.3),
            RLVRRewardChannel(name: "solved", value: solved, weight: 1.0),
        ]
        let fmtBonus = FormatTagVerifier.appendFormatChannel(to: &channels, response: response, weight: formatWeight)
        return RLVRScore(scalar: 0.3 * legal + solved + fmtBonus, channels: channels, passed: solved >= 1.0)
    }

    private static func extractUCIMove(from text: String) -> String? {
        let lowered = text.lowercased()
        let matches = lowered.matches(of: /\b[a-h][1-8][a-h][1-8][qrbn]?\b/)
        return matches.last.map { String($0.output) }
    }

    private static func verifiesForcedMate(afterAttackerMove position: Chess, remainingMoves: Int) -> Bool {
        if position.outcome == .sideToMoveLost { return true }
        guard remainingMoves >= 1, position.outcome == .ongoing else { return false }
        var defenderMoves = 0
        var allRepliesMated = true
        position.legalMask.forEach { reply in
            guard allRepliesMated else { return }
            defenderMoves += 1
            var afterReply = position
            guard (try? afterReply.step(reply)) != nil else {
                allRepliesMated = false
                return
            }
            if afterReply.outcome == .sideToMoveLost { return }
            let plies = ChessMateSolver.forcedMateDistance(from: afterReply, maxMoves: remainingMoves)
            if plies == nil || (plies ?? Int.max) > 2 * remainingMoves - 1 {
                allRepliesMated = false
            }
        }
        return defenderMoves > 0 && allRepliesMated
    }
}

public struct Draughts100RLVRVerifier: SyncRLVRVerifier {
    public let formatWeight: Float

    public init(formatWeight: Float = 0.0) {
        self.formatWeight = max(0, formatWeight)
    }

    public func scoreSync(task: RLVRTask, response: String) -> RLVRScore {
        let candidate = FormatTagVerifier.extractAnswer(from: response)
            ?? (response.split(whereSeparator: \.isNewline).last.map(String.init) ?? response)
        let hops = Self.extractPDNHops(from: candidate)
        let expected = Self.extractPDNHops(from: task.metadata["solution_pdn"] ?? task.answer)
        var legal: Float = 0
        var solved: Float = 0
        if let pdn = task.metadata["pdn"], !pdn.isEmpty,
           var position = try? Draughts100(pdn: pdn), !hops.isEmpty {
            var allLegal = true
            for hop in hops {
                guard let action = try? position.action(pdnHop: Substring(hop)),
                      (try? position.step(action)) != nil else {
                    allLegal = false
                    break
                }
            }
            if allLegal {
                legal = 1.0
                if VerifiedDraughts100Puzzle.verify(pdn: pdn, solutionPDN: hops) || (!expected.isEmpty && hops == expected) {
                    solved = 1.0
                }
            }
        }
        var channels = [
            RLVRRewardChannel(name: "legal", value: legal, weight: 0.3),
            RLVRRewardChannel(name: "solved", value: solved, weight: 1.0),
        ]
        let fmtBonus = FormatTagVerifier.appendFormatChannel(to: &channels, response: response, weight: formatWeight)
        return RLVRScore(scalar: 0.3 * legal + solved + fmtBonus, channels: channels, passed: solved >= 1.0)
    }

    private static func extractPDNHops(from text: String) -> [String] {
        text.matches(of: /\b\d{1,2}[-x]\d{1,2}\b/).map { String($0.output) }
    }
}

public struct RubikRLVRVerifier: SyncRLVRVerifier {
    public let formatWeight: Float

    public init(formatWeight: Float = 0.0) {
        self.formatWeight = max(0, formatWeight)
    }

    public func scoreSync(task: RLVRTask, response: String) -> RLVRScore {
        let candidate = FormatTagVerifier.extractAnswer(from: response)
            ?? (response.split(whereSeparator: \.isNewline).last.map(String.init) ?? response)
        var parseValid: Float = 0
        var solved: Float = 0
        var efficiency: Float = 0
        if let scramble = task.metadata["scramble"],
           let scrambleMoves = Self.parse3x3OBTM(scramble),
           let candidateMoves = Self.parse3x3OBTM(candidate) {
            parseValid = 1.0
            var cube = RubikCube()
            for move in scrambleMoves { cube.apply(move) }
            for move in candidateMoves { cube.apply(move) }
            if cube.isSolved {
                solved = 1.0
                efficiency = min(1.0, Float(max(1, scrambleMoves.count)) / Float(max(1, candidateMoves.count)))
            }
        }
        var channels = [
            RLVRRewardChannel(name: "parse_valid", value: parseValid, weight: 0.3),
            RLVRRewardChannel(name: "solved", value: solved, weight: 1.0),
            RLVRRewardChannel(name: "efficiency", value: efficiency, weight: 0.2),
        ]
        let fmtBonus = FormatTagVerifier.appendFormatChannel(to: &channels, response: response, weight: formatWeight)
        return RLVRScore(scalar: 0.3 * parseValid + solved + 0.2 * efficiency + fmtBonus, channels: channels, passed: solved >= 1.0)
    }

    static func parse3x3OBTM(_ text: String) -> [Int]? {
        let tokens = text.split(whereSeparator: { $0.isWhitespace || $0 == "," }).map(String.init)
        guard !tokens.isEmpty else { return nil }
        var actions: [Int] = []
        actions.reserveCapacity(tokens.count)
        for token in tokens {
            guard let obtm = CubeGeometry.obtmAction(token), obtm % 6 < 3 else { return nil }
            actions.append((obtm / 6) * 3 + (obtm % 3))
        }
        return actions
    }
}

