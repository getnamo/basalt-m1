import BasaltCore
import Foundation
import MLX

struct DecodedStep {
    let token: MLXArray
    let successor: MLXArray?
}

struct TokenRecyclingTable {
    static let confirmationsToDraft: UInt8 = 2

    private var successors: [Int32]
    private var confirmations: [UInt8]

    init(vocabularySize: Int) {
        successors = Array(repeating: 0, count: vocabularySize)
        confirmations = Array(repeating: 0, count: vocabularySize)
    }

    var byteCount: Int { successors.count * MemoryLayout<Int32>.size + confirmations.count }

    mutating func record(_ token: Int, successor: Int) {
        guard successors.indices.contains(token) else { return }
        if successors[token] == Int32(successor) {
            confirmations[token] = Swift.min(confirmations[token] &+ 1, Self.confirmationsToDraft)
        } else {
            successors[token] = Int32(successor)
            confirmations[token] = 1
        }
    }

    func predicts(after token: Int) -> Bool {
        successors.indices.contains(token) && confirmations[token] >= Self.confirmationsToDraft
            && !chain(from: Int(successors[token]), limit: 1).isEmpty
    }

    func chain(from token: Int, limit: Int) -> [Int] {
        var chain: [Int] = []
        var current = token
        while chain.count < limit, successors.indices.contains(current), confirmations[current] >= Self.confirmationsToDraft {
            current = Int(successors[current])
            chain.append(current)
        }
        return chain
    }
}

struct DrafterBackoffs {
    var lookup = DraftBackoff()
    var wsc = DraftBackoff()
    var recycling = DraftBackoff()

    mutating func tick() {
        lookup.tick()
        wsc.tick()
        recycling.tick()
    }

    mutating func recordMismatch(tier: WSCDraftTier) {
        switch tier {
        case .promptLookup: lookup.record(acceptedDrafts: 0)
        case .bwstTier1: wsc.record(acceptedDrafts: 0)
        case .recycling: recycling.record(acceptedDrafts: 0)
        }
    }

    mutating func recordRound(recycled: Bool, acceptedDrafts: Int, draftCount: Int = 0, replayed: Bool) {
        recordRound(
            tier: recycled ? .recycling : .promptLookup,
            acceptedDrafts: acceptedDrafts,
            draftCount: draftCount,
            replayed: replayed)
    }

    mutating func recordRound(tier: WSCDraftTier, acceptedDrafts: Int, draftCount: Int = 0, replayed: Bool) {
        for _ in 0 ... acceptedDrafts {
            if tier != .promptLookup { lookup.tick() }
            if tier != .bwstTier1 { wsc.tick() }
            if tier != .recycling { recycling.tick() }
        }
        let paidDrafts = replayed ? acceptedDrafts - 1 : acceptedDrafts
        let pauseScale = replayed ? DraftBackoff.replayPauseScale : 1
        switch tier {
        case .promptLookup:
            lookup.record(acceptedDrafts: paidDrafts, drafted: draftCount, pauseScale: pauseScale)
        case .bwstTier1:
            wsc.record(acceptedDrafts: paidDrafts, drafted: draftCount, pauseScale: pauseScale)
        case .recycling:
            recycling.record(acceptedDrafts: paidDrafts, drafted: draftCount, pauseScale: pauseScale)
        }
    }
}

struct DraftBackoff {
    static let longestPause = 64
    static let replayPauseScale = 4
    static let maxDraftLimit = 16
    static let minDraftLimit = 2

    private(set) var pause = 0
    private(set) var probing = true
    private(set) var draftLimit = maxDraftLimit
    private(set) var acceptanceEMA = SpeculativeAcceptanceEMA()
    private var nextPause = 1

    var allowsDraft: Bool { pause == 0 }

    func effectiveLimit(
        thermalLevel: ThermalLevel = ThermalLevel(ProcessInfo.processInfo.thermalState),
        isLowPowerModeEnabled: Bool = ProcessInfo.processInfo.isLowPowerModeEnabled,
        activeBatchSize: Int = 1
    ) -> Int {
        let budget = DynamicTreeBudget.compute(
            thermalLevel: thermalLevel,
            isLowPowerModeEnabled: isLowPowerModeEnabled,
            acceptanceEMA: acceptanceEMA.value,
            activeBatchSize: activeBatchSize)
        if thermalLevel == .nominal, !isLowPowerModeEnabled, activeBatchSize <= 1, acceptanceEMA.value >= 0.65 {
            return draftLimit
        }
        return Swift.min(draftLimit, Swift.max(Self.minDraftLimit, budget.verifyBudget))
    }

    func effectiveLimit(_ conditions: DraftConditions) -> Int {
        effectiveLimit(thermalLevel: conditions.thermalLevel, isLowPowerModeEnabled: conditions.isLowPowerModeEnabled)
    }

    mutating func tick() {
        pause = Swift.max(0, pause - 1)
    }

    mutating func record(acceptedDrafts: Int, drafted: Int = 0, pauseScale: Int = 1) {
        let isProfitable: Bool
        if drafted > 0 {
            let matched = Swift.max(0, pauseScale > 1 ? acceptedDrafts + 1 : acceptedDrafts)
            acceptanceEMA.observe(accepted: matched, drafted: drafted)
            isProfitable = acceptedDrafts >= 3
                || (drafted <= 2 && acceptedDrafts >= 1)
                || (Double(acceptedDrafts) / Double(drafted) >= 0.25)
            if !isProfitable || matched <= 1 {
                draftLimit = Self.minDraftLimit
            } else {
                draftLimit = Swift.min(Self.maxDraftLimit, Swift.max(Self.minDraftLimit, matched + 2))
            }
        } else {
            isProfitable = acceptedDrafts > 0
        }
        probing = !isProfitable
        if isProfitable {
            nextPause = 1
        } else {
            pause = nextPause * pauseScale
            nextPause = Swift.min(nextPause * 2, Self.longestPause)
        }
    }
}
