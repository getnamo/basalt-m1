extension DatasetSplit {
    public static func assign(draughtsKey: Draughts100Key) -> DatasetSplit {
        let mirrored = Draughts100Key(
            ownMen: Draughts100Geometry.reversed(draughtsKey.opponentMen),
            ownKings: Draughts100Geometry.reversed(draughtsKey.opponentKings),
            opponentMen: Draughts100Geometry.reversed(draughtsKey.ownMen),
            opponentKings: Draughts100Geometry.reversed(draughtsKey.ownKings)
        )
        let left = (draughtsKey.ownMen, draughtsKey.ownKings, draughtsKey.opponentMen, draughtsKey.opponentKings)
        let right = (mirrored.ownMen, mirrored.ownKings, mirrored.opponentMen, mirrored.opponentKings)
        let canonical = left < right ? draughtsKey : mirrored
        let combined = canonical.ownMen
            ^ (canonical.ownKings &* 0x9E37_79B9_7F4A_7C15)
            ^ (canonical.opponentMen &* 0xBF58_476D_1CE4_E5B9)
            ^ (canonical.opponentKings &* 0x94D0_49BB_1331_11EB)
        return assign(seed: combined)
    }
}
