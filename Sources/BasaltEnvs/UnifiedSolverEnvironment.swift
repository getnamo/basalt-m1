import Foundation

public enum UnifiedSolverToken {
    public static let observationLength = 160
    public static let goalLength = 154
    public static let actionCount = 4672
    public static let vocabSize = 128
    public static let goalVocabSize = 128

    public static let envRubik: UInt8 = 112
    public static let envDraughts100: UInt8 = 113
    public static let envChess: UInt8 = 114
    public static let envExternalPgx: UInt8 = 115
    public static let envExternalLudax: UInt8 = 116

    public static let varRubikBase: UInt8 = 120
    public static let varDraughts100: UInt8 = 124
    public static let varChessStandard: UInt8 = 125
    public static let varChess960: UInt8 = 126

    public static let baseSpec = EnvSpec(
        actionCount: actionCount,
        observationLength: observationLength,
        vocabSize: vocabSize,
        goalLength: goalLength,
        goalVocabSize: goalVocabSize,
        isTwoPlayer: false
    )

    public static let boardSpec = EnvSpec(
        actionCount: actionCount,
        observationLength: observationLength,
        vocabSize: vocabSize,
        goalLength: goalLength,
        goalVocabSize: goalVocabSize,
        isTwoPlayer: true
    )
}

public struct UnifiedRubikTable: Sendable {
    public let size: Int
    public let moves: [[Int]]
    public let solvedStickers: [UInt8]
    public let validActions: [Int]

    private static let cached: [Int: UnifiedRubikTable] = [
        2: build(size: 2),
        3: build(size: 3),
        4: build(size: 4),
        5: build(size: 5),
    ]

    public static func table(for size: Int) -> UnifiedRubikTable? {
        cached[size]
    }

    private static func rotated(_ vec: SIMD3<Int>, axis: Int) -> SIMD3<Int> {
        var res = vec
        let first = (axis + 1) % 3
        let second = (axis + 2) % 3
        res[first] = -vec[second]
        res[second] = vec[first]
        return res
    }

    private struct StickerKey: Hashable {
        let pos: SIMD3<Int>
        let norm: SIMD3<Int>
    }

    private static func build(size: Int) -> UnifiedRubikTable {
        let coords = (0 ..< size).map { -(size - 1) + 2 * $0 }
        var stickers: [StickerKey] = []
        var solved: [UInt8] = []
        var indexByKey: [StickerKey: Int] = [:]
        for face in 0 ..< 6 {
            let axis = face / 2
            let sign = face % 2 == 0 ? 1 : -1
            for a in coords {
                for b in coords {
                    var pos = SIMD3<Int>.zero
                    pos[axis] = sign * (size - 1)
                    pos[(axis + 1) % 3] = a
                    pos[(axis + 2) % 3] = b
                    var norm = SIMD3<Int>.zero
                    norm[axis] = sign
                    let key = StickerKey(pos: pos, norm: norm)
                    indexByKey[key] = stickers.count
                    stickers.append(key)
                    solved.append(UInt8(face + 1))
                }
            }
        }
        var sliceDepths = [0]
        if size >= 4 { sliceDepths.append(1) }
        if size == 5 { sliceDepths.append(2) }
        var moves: [[Int]] = []
        var validActions: [Int] = []
        for depth in sliceDepths {
            for face in 0 ..< 6 where !(depth == 2 && face % 2 == 1) {
                let axis = face / 2
                let sign = face % 2 == 0 ? 1 : -1
                let target = depth == 2 ? 0 : sign * (size - 1 - 2 * depth)
                var q = Array(0 ..< stickers.count)
                for (idx, st) in stickers.enumerated() where st.pos[axis] == target {
                    let moved = StickerKey(pos: rotated(st.pos, axis: axis), norm: rotated(st.norm, axis: axis))
                    if let dest = indexByKey[moved] { q[dest] = idx }
                }
                let h = (0 ..< stickers.count).map { q[q[$0]] }
                let t3 = (0 ..< stickers.count).map { q[h[$0]] }
                let baseAction = depth * 18 + face * 3
                while moves.count < baseAction + 3 { moves.append([]) }
                moves[baseAction] = q
                moves[baseAction + 1] = h
                moves[baseAction + 2] = t3
                validActions.append(contentsOf: [baseAction, baseAction + 1, baseAction + 2])
            }
        }
        return UnifiedRubikTable(size: size, moves: moves, solvedStickers: solved, validActions: validActions)
    }
}

public struct UnifiedRubikEnv: TaskEnvironment {
    public static let spec = UnifiedSolverToken.baseSpec

    public let size: Int
    public private(set) var stickers: [UInt8]
    public private(set) var outcome: EnvOutcome
    private let table: UnifiedRubikTable

    public init(size: Int = 3, stickers: [UInt8]? = nil) throws(EnvError) {
        guard let tbl = UnifiedRubikTable.table(for: size) else {
            throw .malformed("Unsupported Rubik size: \(size)")
        }
        self.size = size
        self.table = tbl
        let initial = stickers ?? tbl.solvedStickers
        guard initial.count == tbl.solvedStickers.count else {
            throw .malformed("Sticker count mismatch for \(size)x\(size)")
        }
        self.stickers = initial
        self.outcome = initial == tbl.solvedStickers ? .solved : .ongoing
    }

    public var legalMask: ActionMask {
        var mask = ActionMask()
        guard outcome == .ongoing else { return mask }
        for a in table.validActions { mask.insert(a) }
        return mask
    }

    public func writeObservation(into tokens: inout [UInt8], at offset: Int) {
        for i in 0 ..< UnifiedSolverToken.observationLength { tokens[offset + i] = 0 }
        tokens[offset] = UnifiedSolverToken.envRubik
        tokens[offset + 1] = UnifiedSolverToken.varRubikBase + UInt8(size - 2)
        for i in stickers.indices { tokens[offset + 2 + i] = stickers[i] }
    }

    public func goalTokens(solverToMove: Bool = true) -> [UInt8] {
        var goal = [UInt8](repeating: 0, count: UnifiedSolverToken.goalLength)
        goal[0] = UnifiedSolverToken.envRubik
        goal[1] = UnifiedSolverToken.varRubikBase + UInt8(size - 2)
        for i in table.solvedStickers.indices { goal[2 + i] = table.solvedStickers[i] }
        return goal
    }

    public mutating func step(_ action: Int) throws(EnvError) -> StepResult {
        guard outcome == .ongoing else { throw .episodeOver }
        guard action >= 0, action < table.moves.count, !table.moves[action].isEmpty else {
            throw .illegalAction(action)
        }
        let perm = table.moves[action]
        stickers = perm.map { stickers[$0] }
        outcome = stickers == table.solvedStickers ? .solved : .ongoing
        return StepResult(outcome: outcome, sideToMoveChanged: false)
    }

    public mutating func scramble(depth: Int, seed: UInt64) -> [Int] {
        var rng = EnvRNG(seed: seed)
        var last: Int?
        var applied: [Int] = []
        let candidates = table.validActions
        for _ in 0 ..< max(0, depth) {
            let filtered = candidates.filter { act in
                guard let prev = last else { return true }
                return (act / 18) != (prev / 18) || ((act % 18) / 3) != ((prev % 18) / 3)
            }
            let pick = filtered[Int.random(in: 0 ..< filtered.count, using: &rng)]
            let perm = table.moves[pick]
            stickers = perm.map { stickers[$0] }
            applied.append(pick)
            last = pick
        }
        outcome = stickers == table.solvedStickers ? .solved : .ongoing
        return applied
    }
}

public struct UnifiedBoardEnv: TaskEnvironment {
    public static let spec = UnifiedSolverToken.boardSpec

    public enum State: Sendable {
        case draughts100(Draughts100)
        case chess(Chess)
    }

    public private(set) var state: State

    public init(draughts100: Draughts100 = Draughts100()) {
        self.state = .draughts100(draughts100)
    }

    public init(chess: Chess = Chess()) {
        self.state = .chess(chess)
    }

    public var outcome: EnvOutcome {
        switch state {
        case .draughts100(let d): d.outcome
        case .chess(let c): c.outcome
        }
    }

    public var isZugzwangProne: Bool {
        switch state {
        case .draughts100: false
        case .chess(let c): c.isZugzwangProne
        }
    }

    public var stateCycleHash: UInt64 {
        switch state {
        case .chess(let c): c.zobristHash
        case .draughts100: Self.fnv1aHash(observation)
        }
    }

    public var legalMask: ActionMask {
        switch state {
        case .draughts100(let d): d.legalMask
        case .chess(let c): Self.canonicalChessMask(c)
        }
    }

    public func writeObservation(into tokens: inout [UInt8], at offset: Int) {
        for i in 0 ..< UnifiedSolverToken.observationLength { tokens[offset + i] = 0 }
        switch state {
        case .draughts100(let d):
            tokens[offset] = UnifiedSolverToken.envDraughts100
            tokens[offset + 1] = UnifiedSolverToken.varDraughts100
            for sq in 0 ..< 50 {
                let bit = UInt64(1) << UInt64(sq)
                let tok: UInt8 =
                    if d.ownMen & bit != 0 { 1 }
                    else if d.ownKings & bit != 0 { 2 }
                    else if d.opponentMen & bit != 0 { 3 }
                    else if d.opponentKings & bit != 0 { 4 }
                    else { 0 }
                tokens[offset + 2 + sq] = 8 + tok
            }
            tokens[offset + 52] = d.activeCaptureSquare < 0 ? 13 : UInt8(14 + Int(d.activeCaptureSquare))
            tokens[offset + 53] = UInt8(64 + min(Int(d.quietPlies) / 10, 8))
            tokens[offset + 54] = d.firstPlayerToMove ? 73 : 74
        case .chess(let c):
            tokens[offset] = UnifiedSolverToken.envChess
            tokens[offset + 1] = c.isChess960 ? UnifiedSolverToken.varChess960 : UnifiedSolverToken.varChessStandard
            var buf = [UInt8](repeating: 0, count: 71)
            c.writeObservation(into: &buf, at: 0)
            for i in 0 ..< 71 { tokens[offset + 2 + i] = 75 + buf[i] }
        }
    }

    public func goalTokens(solverToMove: Bool = true) -> [UInt8] {
        var goal = [UInt8](repeating: 0, count: UnifiedSolverToken.goalLength)
        switch state {
        case .draughts100:
            goal[0] = UnifiedSolverToken.envDraughts100
            goal[1] = UnifiedSolverToken.varDraughts100
            goal[2] = solverToMove ? 73 : 74
            goal[3] = 10
        case .chess(let c):
            goal[0] = UnifiedSolverToken.envChess
            goal[1] = c.isChess960 ? UnifiedSolverToken.varChess960 : UnifiedSolverToken.varChessStandard
            goal[2] = solverToMove ? 76 : 82
            goal[3] = 81
        }
        return goal
    }

    public mutating func step(_ action: Int) throws(EnvError) -> StepResult {
        switch state {
        case .draughts100(var d):
            let res = try d.step(action)
            state = .draughts100(d)
            return res
        case .chess(var c):
            guard c.outcome == .ongoing else { throw .episodeOver }
            let moves = c.legalMoves()
            for idx in 0 ..< moves.count where Self.canonicalChessAction(moves[idx]) == action {
                c.play(moves[idx])
                c.outcome = c.evaluateOutcome()
                state = .chess(c)
                return StepResult(outcome: c.outcome, sideToMoveChanged: true)
            }
            throw .illegalAction(action)
        }
    }

    public func isTactical(_ action: Int) -> Bool {
        switch state {
        case .draughts100(let d): return d.isTactical(action)
        case .chess(let c):
            let moves = c.legalMoves()
            for idx in 0 ..< moves.count where Self.canonicalChessAction(moves[idx]) == action {
                let m = moves[idx]
                return c.board[Int(m.to)] != 0 || m.kind == .enPassant || m.promotion > 0
            }
            return false
        }
    }

    public static func canonicalChessAction(_ move: ChessMove) -> Int {
        let target: UInt8
        switch move.kind {
        case .castleKingSide: target = move.from == 6 ? move.to : 6
        case .castleQueenSide: target = move.from == 2 ? move.to : 2
        default: target = move.to
        }
        return ChessMove(from: move.from, to: target, promotion: move.promotion, kind: move.kind).action
    }

    private static func canonicalChessMask(_ c: Chess) -> ActionMask {
        var mask = ActionMask()
        guard c.outcome == .ongoing else { return mask }
        let moves = c.legalMoves()
        for idx in 0 ..< moves.count { mask.insert(canonicalChessAction(moves[idx])) }
        return mask
    }
}
