private struct DraughtsCaptureList {
    var items = InlineArray<32, UInt16>(repeating: 0)
    var count = 0

    mutating func append(to: Int, over: Int) {
        guard count < 32 else { return }
        items[count] = UInt16((to << 6) | over)
        count += 1
    }
}

private struct DraughtsCaptureSearch {
    let opponent: UInt64
    let obstacles: UInt64
    let isKing: Bool
    var nodes = 0
    var memo: [UInt64: UInt8]?

    mutating func maxRemaining(from square: Int, captured: UInt64) -> Int {
        nodes += 1
        let key = captured | (UInt64(square) << 50)
        if nodes > 64 {
            if memo == nil { memo = [:] }
            if let cached = memo?[key] { return Int(cached) }
        }
        let hops = Self.collectCaptures(
            from: square, captured: captured, opponent: opponent, obstacles: obstacles, isKing: isKing)
        var best = 0
        for idx in 0 ..< hops.count {
            let packed = Int(hops.items[idx])
            let to = packed >> 6
            let over = packed & 63
            let count = 1 + maxRemaining(from: to, captured: captured | (UInt64(1) << UInt64(over)))
            if count > best { best = count }
        }
        if nodes > 64 { memo?[key] = UInt8(best) }
        return best
    }

    static func collectCaptures(
        from square: Int, captured: UInt64, opponent: UInt64, obstacles: UInt64, isKing: Bool
    ) -> DraughtsCaptureList {
        var list = DraughtsCaptureList()
        for direction in 0 ..< 4 {
            if isKing {
                appendKingCaptures(
                    from: square, direction: direction, captured: captured,
                    opponent: opponent, obstacles: obstacles, into: &list)
            } else {
                appendManCapture(
                    from: square, direction: direction, captured: captured,
                    opponent: opponent, obstacles: obstacles, into: &list)
            }
        }
        return list
    }

    private static func appendManCapture(
        from square: Int, direction: Int, captured: UInt64, opponent: UInt64, obstacles: UInt64,
        into list: inout DraughtsCaptureList
    ) {
        let over = Int(Draughts100Geometry.raySquare(from: square, direction: direction, step: 0))
        let land = Int(Draughts100Geometry.raySquare(from: square, direction: direction, step: 1))
        guard over >= 0, land >= 0 else { return }
        let overBit = UInt64(1) << UInt64(over)
        let landBit = UInt64(1) << UInt64(land)
        guard (opponent & overBit) != 0, (captured & overBit) == 0, (obstacles & landBit) == 0 else { return }
        list.append(to: land, over: over)
    }

    private static func appendKingCaptures(
        from square: Int, direction: Int, captured: UInt64, opponent: UInt64, obstacles: UInt64,
        into list: inout DraughtsCaptureList
    ) {
        for step in 0 ..< 9 {
            let over = Int(Draughts100Geometry.raySquare(from: square, direction: direction, step: step))
            guard over >= 0 else { return }
            let overBit = UInt64(1) << UInt64(over)
            if (obstacles & overBit) == 0 { continue }
            guard (opponent & overBit) != 0, (captured & overBit) == 0 else { return }
            for landStep in (step + 1) ..< 9 {
                let land = Int(Draughts100Geometry.raySquare(from: square, direction: direction, step: landStep))
                guard land >= 0, (obstacles & (UInt64(1) << UInt64(land))) == 0 else { return }
                list.append(to: land, over: over)
            }
            return
        }
    }
}

extension Draughts100 {
    var occupied: UInt64 { ownMen | ownKings | opponentMen | opponentKings }

    func movesMask() -> ActionMask {
        let oppAll = opponentMen | opponentKings
        if activeCaptureSquare >= 0 {
            let sq = Int(activeCaptureSquare)
            let isKing = (ownKings & (UInt64(1) << UInt64(sq))) != 0
            var best = 0
            var mask = ActionMask()
            collectCaptureActions(
                square: sq, isKing: isKing, baseCaptured: capturedMask, opponent: oppAll,
                bestCount: &best, mask: &mask)
            return mask
        }
        var best = 0
        var mask = ActionMask()
        var pieces = ownMen | ownKings
        while pieces != 0 {
            let sq = pieces.trailingZeroBitCount
            pieces &= pieces - 1
            let isKing = (ownKings & (UInt64(1) << UInt64(sq))) != 0
            collectCaptureActions(
                square: sq, isKing: isKing, baseCaptured: 0, opponent: oppAll,
                bestCount: &best, mask: &mask)
        }
        guard mask.isEmpty else { return mask }
        addQuietMoves(into: &mask)
        return mask
    }

    private func collectCaptureActions(
        square: Int, isKing: Bool, baseCaptured: UInt64, opponent: UInt64,
        bestCount: inout Int, mask: inout ActionMask
    ) {
        let obstacles = occupied & ~(UInt64(1) << UInt64(square))
        let hops = DraughtsCaptureSearch.collectCaptures(
            from: square, captured: baseCaptured, opponent: opponent, obstacles: obstacles, isKing: isKing)
        guard hops.count > 0 else { return }
        var search = DraughtsCaptureSearch(opponent: opponent, obstacles: obstacles, isKing: isKing)
        for idx in 0 ..< hops.count {
            let packed = Int(hops.items[idx])
            let to = packed >> 6
            let over = packed & 63
            let count = 1 + search.maxRemaining(from: to, captured: baseCaptured | (UInt64(1) << UInt64(over)))
            let action = Draughts100Geometry.action(from: square, to: to)
            if count > bestCount {
                bestCount = count
                mask = ActionMask()
                mask.insert(action)
            } else if count == bestCount {
                mask.insert(action)
            }
        }
    }

    private func addQuietMoves(into mask: inout ActionMask) {
        let occ = occupied
        var men = ownMen
        while men != 0 {
            let sq = men.trailingZeroBitCount
            men &= men - 1
            for direction in 0 ..< 2 {
                let to = Int(Draughts100Geometry.raySquare(from: sq, direction: direction, step: 0))
                if to >= 0, (occ & (UInt64(1) << UInt64(to))) == 0 {
                    mask.insert(Draughts100Geometry.action(from: sq, to: to))
                }
            }
        }
        var kings = ownKings
        while kings != 0 {
            let sq = kings.trailingZeroBitCount
            kings &= kings - 1
            for direction in 0 ..< 4 {
                for step in 0 ..< 9 {
                    let to = Int(Draughts100Geometry.raySquare(from: sq, direction: direction, step: step))
                    guard to >= 0, (occ & (UInt64(1) << UInt64(to))) == 0 else { break }
                    mask.insert(Draughts100Geometry.action(from: sq, to: to))
                }
            }
        }
    }

    mutating func applyCapture(action: Int, capturedPiece: UInt64) -> Bool {
        let from = Int(Draughts100Geometry.fromSquare[action])
        let to = Int(Draughts100Geometry.toSquare[action])
        let fromBit = UInt64(1) << UInt64(from)
        let toBit = UInt64(1) << UInt64(to)
        let isKing = (ownKings & fromBit) != 0
        if isKing { ownKings = (ownKings & ~fromBit) | toBit } else { ownMen = (ownMen & ~fromBit) | toBit }
        capturedMask |= capturedPiece
        quietPlies = 0
        let nextHops = DraughtsCaptureSearch.collectCaptures(
            from: to, captured: capturedMask, opponent: opponentMen | opponentKings,
            obstacles: occupied & ~toBit, isKing: isKing)
        if nextHops.count > 0 {
            activeCaptureSquare = Int8(to)
            return false
        }
        if !isKing && to >= 45 {
            ownMen &= ~toBit
            ownKings |= toBit
        }
        activeCaptureSquare = -1
        return true
    }

    mutating func applySlide(action: Int) -> Bool {
        let from = Int(Draughts100Geometry.fromSquare[action])
        let to = Int(Draughts100Geometry.toSquare[action])
        let fromBit = UInt64(1) << UInt64(from)
        let toBit = UInt64(1) << UInt64(to)
        let wasKing = (ownKings & fromBit) != 0
        if wasKing {
            ownKings = (ownKings & ~fromBit) | toBit
        } else {
            ownMen &= ~fromBit
            if to >= 45 { ownKings |= toBit } else { ownMen |= toBit }
        }
        capturedMask = 0
        activeCaptureSquare = -1
        quietPlies = wasKing ? quietPlies + 1 : 0
        return true
    }

    mutating func passTurn() {
        let remOppMen = opponentMen & ~capturedMask
        let remOppKings = opponentKings & ~capturedMask
        let flippedOwnMen = Draughts100Geometry.reversed(ownMen)
        let flippedOwnKings = Draughts100Geometry.reversed(ownKings)
        ownMen = Draughts100Geometry.reversed(remOppMen)
        ownKings = Draughts100Geometry.reversed(remOppKings)
        opponentMen = flippedOwnMen
        opponentKings = flippedOwnKings
        capturedMask = 0
        activeCaptureSquare = -1
        firstPlayerToMove.toggle()
        if quietPlies == 0 { historyCount = 0 }
        recordPosition()
        if movesMask().isEmpty {
            outcome = .sideToMoveLost
        } else if Int(quietPlies) >= Self.drawAfterQuietPlies || repetitions >= Self.drawAfterRepetitions {
            outcome = .draw
        }
    }
}
