import BasaltEnvs
import Testing

@Suite("International 10x10 draughts with flying kings, majority capture, delayed promotion and PDN")
struct Draughts100Tests {
    static func bits(_ squares: [Int]) -> UInt64 {
        squares.reduce(0) { $0 | (UInt64(1) << UInt64($1)) }
    }

    @Test("Geometry packs 570 unique diagonal (from, to) pairs into 9 mask words with symmetric rays")
    func geometryTablesAreConsistent() {
        #expect(Draughts100Geometry.actionCount == 570)
        #expect(Draughts100Geometry.maskWords == 9)
        #expect(Draughts100.spec.maskWords == 9)
        var seenPairs: Set<Int> = []
        for action in 0 ..< Draughts100Geometry.actionCount {
            let from = Int(Draughts100Geometry.fromSquare[action])
            let to = Int(Draughts100Geometry.toSquare[action])
            let dir = Int(Draughts100Geometry.directionOfAction[action])
            let dist = Int(Draughts100Geometry.distanceOfAction[action])
            #expect((0 ..< 50).contains(from))
            #expect((0 ..< 50).contains(to))
            #expect(from != to)
            #expect((0 ..< 4).contains(dir))
            #expect((1 ... 9).contains(dist))
            #expect(Draughts100Geometry.action(from: from, to: to) == action)
            #expect(Int(Draughts100Geometry.raySquare(from: from, direction: dir, step: dist - 1)) == to)
            #expect(seenPairs.insert(from * 50 + to).inserted)
        }
        #expect(seenPairs.count == 570)
        for sq in 0 ..< 50 {
            #expect(Draughts100Geometry.reversed(UInt64(1) << UInt64(sq)) == UInt64(1) << UInt64(49 - sq))
        }
    }

    @Test("Perft from the opening counts 9, 81, 658, 4265 and 27117 turns")
    func perftMatchesReference() {
        let start = Draughts100()
        #expect((1 ... 5).map(start.perft) == [9, 81, 658, 4265, 27_117])
    }

    @Test("Mandatory majority capture restricts start-of-turn and mid-turn branches to longest chains")
    func majorityCaptureIsMandatory() throws {
        var pos = try Draughts100(pdn: "W:W31,35:B26,30,19")
        #expect(pos.legalMovesPDN.map(\.notation) == ["35x24"])
        let first = try pos.action(pdnHop: "35x24")
        let r1 = try pos.step(first)
        #expect(r1 == StepResult(outcome: .ongoing, sideToMoveChanged: false))
        #expect(pos.legalMovesPDN.map(\.notation) == ["24x13"])
        let r2 = try pos.step(try pos.action(pdnHop: "24x13"))
        #expect(r2.sideToMoveChanged)

        var branchPos = try Draughts100(pdn: "W:W33:B29,19,18,9")
        #expect(branchPos.legalMovesPDN.map(\.notation) == ["33x24"])
        let b1 = try branchPos.step(try branchPos.action(pdnHop: "33x24"))
        #expect(!b1.sideToMoveChanged)
        #expect(branchPos.legalMovesPDN.map(\.notation) == ["24x13"])
        let b2 = try branchPos.step(try branchPos.action(pdnHop: "24x13"))
        #expect(!b2.sideToMoveChanged)
        #expect(Set(branchPos.legalMovesPDN.map(\.notation)) == ["13x4", "13x22"])
    }

    @Test("Delayed promotion keeps a man as a man when passing through the back rank mid-capture")
    func delayedPromotionFollowsFMJD() throws {
        var passThrough = try Draughts100(pdn: "W:W12:B8,9")
        let hop1 = try passThrough.step(try passThrough.action(pdnHop: "12x3"))
        #expect(!hop1.sideToMoveChanged)
        #expect(passThrough.ownMen == Self.bits([47]))
        #expect(passThrough.ownKings == 0)
        #expect(passThrough.legalMovesPDN.map(\.notation) == ["3x14"])
        let hop2 = try passThrough.step(try passThrough.action(pdnHop: "3x14"))
        #expect(hop2.sideToMoveChanged)
        #expect(passThrough.opponentMen == Self.bits([49 - 38]))
        #expect(passThrough.opponentKings == 0)

        var landAndStop = try Draughts100(pdn: "W:W12:B8")
        let single = try landAndStop.step(try landAndStop.action(pdnHop: "12x3"))
        #expect(single.sideToMoveChanged)
        #expect(single.outcome == .sideToMoveLost)
        #expect(landAndStop.opponentKings == Self.bits([49 - 47]))
        #expect(landAndStop.opponentMen == 0)
    }

    @Test("Captured pieces stay on the board mid-turn, blocking rays and appearing in observations")
    func capturedMaskRetainedMidTurn() throws {
        var pos = try Draughts100(pdn: "W:WK47:B38,23,22,43")
        #expect(pos.legalMovesPDN.map(\.notation) == ["47x29"])
        let r1 = try pos.step(try pos.action(pdnHop: "47x29"))
        #expect(!r1.sideToMoveChanged)
        #expect(pos.capturedMask == (UInt64(1) << UInt64(12)))
        #expect(pos.observation[12] == 5)
        #expect(pos.displayPiece(atPDNSquare: 38)?.isCapturedMidTurn == true)
        #expect(pos.observation[50] == UInt8(7 + Int(pos.activeCaptureSquare)))

        _ = try pos.step(try pos.action(pdnHop: "29x18"))
        let thirdTargets = Set(pos.legalMovesPDN.map(\.notation))
        #expect(thirdTargets == ["18x27", "18x31", "18x36"])
        let r3 = try pos.step(try pos.action(pdnHop: "18x27"))
        #expect(r3.sideToMoveChanged)
        #expect(pos.capturedMask == 0)
        #expect(pos.activeCaptureSquare == -1)
        #expect(pos.observation[50] == 57)
    }

    @Test("Men capture backward and flying kings land on any open diagonal square past the victim")
    func backwardManCaptureAndFlyingKingLandings() throws {
        var man = try Draughts100(pdn: "W:W18:B22,31")
        #expect(man.legalMovesPDN.map(\.notation) == ["18x27"])
        let r1 = try man.step(try man.action(pdnHop: "18x27"))
        #expect(!r1.sideToMoveChanged)
        let r2 = try man.step(try man.action(pdnHop: "27x36"))
        #expect(r2.sideToMoveChanged)
        #expect(r2.outcome == .sideToMoveLost)

        let king = try Draughts100(pdn: "W:WK46:B28")
        #expect(Set(king.legalMovesPDN.map(\.notation)) == ["46x23", "46x19", "46x14", "46x10", "46x5"])
    }

    @Test("Complex flying-king capture tree exercises DFS memoization above 64 nodes accurately")
    func highBranchingCaptureUsesMemoization() throws {
        var pos = try Draughts100(pdn: "W:WK1:B13,14,23,24,30,33,41,42,43,44,46")
        #expect(pos.legalMovesPDN.map(\.notation) == ["1x40"])
        var hops = 0
        var last = StepResult(outcome: .ongoing, sideToMoveChanged: false)
        while !last.sideToMoveChanged {
            let action = try #require(pos.legalMask.action(atRank: 0))
            last = try pos.step(action)
            hops += 1
        }
        #expect(hops == 9)
        #expect((pos.ownMen | pos.ownKings).nonzeroBitCount == 2)
    }

    @Test("Fifty-ply quiet draw, threefold repetition, and sideToMoveLost priority over draw")
    func drawAndLossPrecedence() throws {
        var rep = try Draughts100(pdn: "W:WK46:BK4")
        let cycle = ["46-41", "4-9", "41-46", "9-4"]
        var outcomes: [EnvOutcome] = []
        for ply in 0 ..< 8 {
            let hop = cycle[ply % 4]
            let action = try rep.action(pdnHop: Substring(hop))
            outcomes.append(try rep.step(action).outcome)
        }
        #expect(outcomes == Array(repeating: .ongoing, count: 7) + [.draw])

        var quiet = try Draughts100(pdn: "W:WK46,K47,K48:BK3,K4,K5")
        var seen: Set<Draughts100Key> = [quiet.key]
        for _ in 0 ..< 50 {
            var chosen: Int?
            quiet.legalMask.forEach { action in
                guard chosen == nil else { return }
                var next = quiet
                guard (try? next.step(action)) != nil, next.quietPlies > quiet.quietPlies,
                      next.outcome != .sideToMoveLost, !seen.contains(next.key) else { return }
                if next.outcome == .draw { chosen = action; return }
                var reply = next
                guard let r = next.legalMask.action(atRank: 0),
                      (try? reply.step(r)) != nil, reply.quietPlies > next.quietPlies else { return }
                chosen = action
            }
            _ = try quiet.step(try #require(chosen))
            seen.insert(quiet.key)
        }
        #expect(quiet.outcome == .draw)

        let emptyPieces = Draughts100(ownMen: Self.bits([45]), ownKings: 0, opponentMen: 0, opponentKings: 0)
        #expect(emptyPieces.outcome == .sideToMoveLost)
        var trapper = try Draughts100(pdn: "W:W17,K16:B6")
        let trapMove = try trapper.step(try trapper.action(pdnHop: "16-11"))
        #expect(trapMove.outcome == .sideToMoveLost)
        #expect(trapper.legalMask.isEmpty)
        #expect(throws: EnvError.episodeOver) { try trapper.step(0) }
    }

    @Test("PDN parsing, compactFEN, validation errors, forced-win solver, endgames, and mirror-twin split invariance")
    func notationValidationSolverAndMirrorSplit() throws {
        let start = Draughts100()
        #expect(start.compactFEN == "W:W31-50:B1-20")
        let reparsedCompact = try Draughts100(pdn: start.compactFEN)
        let reparsedFull = try Draughts100(pdn: start.pdn)
        #expect(reparsedCompact.key == start.key)
        #expect(reparsedFull.key == start.key)

        for badPDN in [
            "", "X:W31:B1", "W:W31:W32", "W:W31,:B1", "W:W0:B1", "W:W51:B1",
            "W:W20-10:B1", "W:W31,31:B1", "W:W31:B31", "W:W:B",
        ] {
            #expect {
                _ = try Draughts100(pdn: badPDN)
            } throws: { error in
                if case EnvError.malformed = error { return true }
                return false
            }
        }

        let puzzle = try Draughts100(pdn: "W:W32:B18,28")
        let actions = try #require(Draughts100ForcedWinSolver.forcedWinActions(from: puzzle, maxTurns: 5))
        var cursor = puzzle
        var hops: [String] = []
        for a in actions {
            hops.append(try #require(cursor.pdnMove(forAction: a)))
            _ = try cursor.step(a)
        }
        #expect(cursor.outcome == .sideToMoveLost)
        let verified = VerifiedDraughts100Puzzle(
            id: "test_1", sideToMove: "white", winInPlies: hops.count, pdn: puzzle.pdn, solutionPDN: hops)
        #expect(verified.game == "draughts100")
        #expect(VerifiedDraughts100Puzzle.verify(pdn: puzzle.pdn, solutionPDN: hops))

        let distances = Draughts100Endgames.distances(maxPieces: 2)
        #expect(distances.values.contains { $0 > 0 })
        #expect(distances.values.contains { $0 < 0 })

        let key = puzzle.key
        let twin = Draughts100Key(
            ownMen: Draughts100Geometry.reversed(key.opponentMen),
            ownKings: Draughts100Geometry.reversed(key.opponentKings),
            opponentMen: Draughts100Geometry.reversed(key.ownMen),
            opponentKings: Draughts100Geometry.reversed(key.ownKings)
        )
        #expect(DatasetSplit.assign(draughtsKey: key) == DatasetSplit.assign(draughtsKey: twin))
    }
}
