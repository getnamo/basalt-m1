import Foundation

public struct SolverAuxiliaryTargets: Sendable, Codable, Equatable {
    public let materialBalance: Float
    public let legalMobility: Float
    public let reductionProgress: Float

    public init(materialBalance: Float, legalMobility: Float, reductionProgress: Float) {
        self.materialBalance = materialBalance
        self.legalMobility = legalMobility
        self.reductionProgress = reductionProgress
    }

    public var vector: [Float] {
        [materialBalance, legalMobility, reductionProgress]
    }
}

extension Chess {
    public func auxiliaryTargets() -> SolverAuxiliaryTargets {
        let weights = [0, 1, 3, 3, 5, 9, 0]
        var ownMat = 0
        var oppMat = 0
        var pieceCount = 0
        for sq in 0 ..< 64 {
            let p = Int(board[sq])
            guard p > 0 else { continue }
            pieceCount += 1
            if p <= Int(ChessPiece.king) {
                ownMat += weights[p]
            } else {
                oppMat += weights[p - Int(ChessPiece.opponent)]
            }
        }
        let matNorm = max(-1.0, min(1.0, Float(ownMat - oppMat) / 39.0))
        let mobNorm = outcome == .ongoing ? min(1.0, Float(legalMoves().count) / 64.0) : 0.0
        let progNorm = max(0.0, min(1.0, Float(32 - pieceCount) / 30.0))
        return SolverAuxiliaryTargets(materialBalance: matNorm, legalMobility: mobNorm, reductionProgress: progNorm)
    }
}

extension Draughts100 {
    public func auxiliaryTargets() -> SolverAuxiliaryTargets {
        let ownScore = ownMen.nonzeroBitCount + 3 * ownKings.nonzeroBitCount
        let oppScore = opponentMen.nonzeroBitCount + 3 * opponentKings.nonzeroBitCount
        let total = ownMen.nonzeroBitCount + ownKings.nonzeroBitCount + opponentMen.nonzeroBitCount + opponentKings.nonzeroBitCount
        let matNorm = max(-1.0, min(1.0, Float(ownScore - oppScore) / 40.0))
        let mobNorm = outcome == .ongoing ? min(1.0, Float(legalMask.count) / 32.0) : 0.0
        let progNorm = max(0.0, min(1.0, Float(40 - total) / 38.0))
        return SolverAuxiliaryTargets(materialBalance: matNorm, legalMobility: mobNorm, reductionProgress: progNorm)
    }
}

extension UnifiedRubikEnv {
    public func auxiliaryTargets() -> SolverAuxiliaryTargets {
        guard let tbl = UnifiedRubikTable.table(for: size), !stickers.isEmpty else {
            return SolverAuxiliaryTargets(materialBalance: 0, legalMobility: 0, reductionProgress: 0)
        }
        var matched = 0
        for idx in stickers.indices where stickers[idx] == tbl.solvedStickers[idx] { matched += 1 }
        let prog = Float(matched) / Float(stickers.count)
        let mob = outcome == .ongoing ? min(1.0, Float(legalMask.count) / 54.0) : 0.0
        return SolverAuxiliaryTargets(materialBalance: 0, legalMobility: mob, reductionProgress: prog)
    }
}

extension RubikCube {
    public func auxiliaryTargets() -> SolverAuxiliaryTargets {
        var matched = 0
        for index in 0 ..< 48 where stickers[index] == UInt8(index / 8) { matched += 1 }
        let mob: Float = outcome == .ongoing ? 18.0 / 54.0 : 0.0
        return SolverAuxiliaryTargets(materialBalance: 0, legalMobility: mob, reductionProgress: Float(matched) / 48.0)
    }
}

public enum PolygamesCoordinateGrid {
    public static func boardCoordinates2D(
        rows: Int,
        cols: Int,
        tokenLength: Int,
        headerOffset: Int = 2
    ) -> [Float] {
        var out = [Float](repeating: 0, count: max(0, tokenLength) * 4)
        guard rows > 0, cols > 0, tokenLength > headerOffset else { return out }
        let rDenom = Float(max(1, rows - 1))
        let cDenom = Float(max(1, cols - 1))
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                let slot = headerOffset + r * cols + c
                guard slot < tokenLength else { continue }
                let u = rows == 1 ? 0.0 : (Float(r) / rDenom) * 2.0 - 1.0
                let v = cols == 1 ? 0.0 : (Float(c) / cDenom) * 2.0 - 1.0
                let edgeDist = min(1.0 - abs(u), 1.0 - abs(v))
                let parity: Float = ((r + c) & 1) == 0 ? 1.0 : -1.0
                let base = slot * 4
                out[base] = u
                out[base + 1] = v
                out[base + 2] = edgeDist
                out[base + 3] = parity
            }
        }
        return out
    }

    public static func draughts100Coordinates(tokenLength: Int, headerOffset: Int = 2) -> [Float] {
        var out = [Float](repeating: 0, count: max(0, tokenLength) * 4)
        for pdn in 1 ... 50 {
            let slot = headerOffset + (pdn - 1)
            guard slot < tokenLength, let coord = Draughts100.coordinates(pdnSquare: pdn) else { continue }
            let u = (Float(coord.row) / 9.0) * 2.0 - 1.0
            let v = (Float(coord.col) / 9.0) * 2.0 - 1.0
            let edgeDist = min(1.0 - abs(u), 1.0 - abs(v))
            let base = slot * 4
            out[base] = u
            out[base + 1] = v
            out[base + 2] = edgeDist
            out[base + 3] = 1.0
        }
        return out
    }

    public static func cubeCoordinates3D(
        size: Int,
        tokenLength: Int,
        headerOffset: Int = 2
    ) -> [Float] {
        var out = [Float](repeating: 0, count: max(0, tokenLength) * 4)
        guard size >= 2, tokenLength > headerOffset else { return out }
        let coords = (0 ..< size).map { Float(-(size - 1) + 2 * $0) / Float(size - 1) }
        var idx = 0
        for face in 0 ..< 6 {
            let axis = face / 2
            let sign: Float = face % 2 == 0 ? 1.0 : -1.0
            for a in coords {
                for b in coords {
                    let slot = headerOffset + idx
                    idx += 1
                    guard slot < tokenLength else { continue }
                    var vec = SIMD3<Float>.zero
                    vec[axis] = sign
                    vec[(axis + 1) % 3] = a
                    vec[(axis + 2) % 3] = b
                    let edgeDist = 1.0 - max(abs(a), abs(b))
                    let base = slot * 4
                    out[base] = vec.x
                    out[base + 1] = vec.y
                    out[base + 2] = vec.z
                    out[base + 3] = edgeDist
                }
            }
        }
        return out
    }
}
