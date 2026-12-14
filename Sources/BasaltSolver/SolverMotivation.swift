import Foundation

public struct PlayerTraceState: Sendable, Equatable {
    public var hasPrev: Bool = false
    public var prevDRem: Float = 0
    public var prevValue: Float = 0
    public var prevHighCap2P: Bool = false
    public var bestSoFarDRem: Float = .infinity
    public var bestSoFarValue: Float = -.infinity
    public var stagnantSteps: Int = 0
    public var rhoEMA: Float = 0
    public var subgoalAge: Int = 0
    public var usingSubgoal: Bool = false

    public init() {}

    public mutating func resetSubgoalProgress() {
        bestSoFarDRem = .infinity
        bestSoFarValue = -.infinity
        stagnantSteps = 0
        subgoalAge = 0
    }
}

public struct MotivationConfig: Sendable, Equatable {
    public var dCap: Float = 32.0
    public var alphaV: Float = 10.0
    public var kappaF: Float = 1.5
    public var kappaB: Float = 2.0
    public var kappaE: Float = 1.0
    public var kappaN: Float = 1.5
    public var bCur: Float = -2.0
    public var epsProg: Float = 0.25
    public var epsV: Float = 0.02
    public var tauStag: Int = 3
    public var horizonMax: Int = 6
    public var epsReach: Float = 1.0
    public var tauReachCos: Float = 0.92
    public var rhoMomentum: Float = 0.7

    public init() {}
}

public struct MotivationErrorStats: Sendable, Equatable {
    public var predictionError: Float = 0
    public var muError: Float = 0
    public var sigmaErrorSq: Float = 1
    public var novelty: Float = 0

    public init(predictionError: Float = 0, muError: Float = 0, sigmaErrorSq: Float = 1, novelty: Float = 0) {
        self.predictionError = predictionError
        self.muError = muError
        self.sigmaErrorSq = sigmaErrorSq
        self.novelty = novelty
    }
}

public struct MotivationStepContext: Sendable, Equatable {
    public var playerIndex: Int
    public var isTwoPlayer: Bool
    public var prunedLeaves: Int
    public var chosenDepth: Int
    public var cosToSubgoal: Float

    public init(
        playerIndex: Int = 0,
        isTwoPlayer: Bool = false,
        prunedLeaves: Int = 0,
        chosenDepth: Int = 1,
        cosToSubgoal: Float = 0
    ) {
        self.playerIndex = playerIndex
        self.isTwoPlayer = isTwoPlayer
        self.prunedLeaves = prunedLeaves
        self.chosenDepth = chosenDepth
        self.cosToSubgoal = cosToSubgoal
    }
}

public struct MotivationStepInput: Sendable, Equatable {
    public let playerIndex: Int
    public let isTwoPlayer: Bool
    public let dRemOnPrevSub: Float
    public let dRemOnCurrentSub: Float
    public let valueNow: Float
    public let errorStats: MotivationErrorStats
    public let prunedLeaves: Int
    public let chosenDepth: Int
    public let cosToSubgoal: Float

    public init(
        dRemOnPrevSub: Float,
        dRemOnCurrentSub: Float,
        valueNow: Float,
        errorStats: MotivationErrorStats = MotivationErrorStats(),
        context: MotivationStepContext = MotivationStepContext()
    ) {
        self.playerIndex = context.playerIndex
        self.isTwoPlayer = context.isTwoPlayer
        self.dRemOnPrevSub = dRemOnPrevSub
        self.dRemOnCurrentSub = dRemOnCurrentSub
        self.valueNow = valueNow
        self.errorStats = errorStats
        self.prunedLeaves = context.prunedLeaves
        self.chosenDepth = context.chosenDepth
        self.cosToSubgoal = context.cosToSubgoal
    }
}

public struct MotivationOutput: Sendable, Equatable {
    public static let neutral = MotivationOutput(
        focus: 0.5, curiosity: 0, shift: 0, resetToGlobalGoal: false, rho: 0, branchPruneRate: 0)

    public let focus: Float
    public let curiosity: Float
    public let shift: Float
    public let resetToGlobalGoal: Bool
    public let rho: Float
    public let branchPruneRate: Float

    public init(focus: Float, curiosity: Float, shift: Float, resetToGlobalGoal: Bool, rho: Float, branchPruneRate: Float) {
        self.focus = focus
        self.curiosity = curiosity
        self.shift = shift
        self.resetToGlobalGoal = resetToGlobalGoal
        self.rho = rho
        self.branchPruneRate = branchPruneRate
    }
}

public struct EpisodeMotivationTrace: Sendable, Equatable {
    public var players: [PlayerTraceState]
    public let config: MotivationConfig

    public init(twoPlayer: Bool, config: MotivationConfig = MotivationConfig()) {
        self.players = twoPlayer ? [PlayerTraceState(), PlayerTraceState()] : [PlayerTraceState()]
        self.config = config
    }

    public mutating func step(_ input: MotivationStepInput) -> MotivationOutput {
        let pIdx = max(0, min(players.count - 1, input.playerIndex))
        var st = players[pIdx]
        let highCap2P = input.isTwoPlayer && (st.hasPrev ? st.prevHighCap2P : (input.dRemOnCurrentSub >= 0.9 * config.dCap))
        let rho = !st.hasPrev ? 0 : (highCap2P ? config.alphaV * (input.valueNow - st.prevValue) : (st.prevDRem - input.dRemOnPrevSub))
        st.rhoEMA = st.hasPrev ? config.rhoMomentum * st.rhoEMA + (1.0 - config.rhoMomentum) * rho : 0

        let bPrev = min(1.0, max(0.0, Float(input.prunedLeaves) / Float(max(1, input.chosenDepth))))
        let focus = Self.sigmoid(config.kappaF * st.rhoEMA - config.kappaB * bPrev)
        let zE = st.hasPrev ? (input.errorStats.predictionError - input.errorStats.muError) / sqrt(max(1e-6, input.errorStats.sigmaErrorSq)) : 0
        let curiosity = Self.sigmoid(config.kappaE * zE + config.kappaN * input.errorStats.novelty + config.bCur)

        let subOut = updateSubgoalAndStagnation(state: &st, input: input, highCap2P: highCap2P)
        st.hasPrev = true
        st.prevDRem = input.dRemOnCurrentSub
        st.prevValue = input.valueNow
        st.prevHighCap2P = input.isTwoPlayer && input.dRemOnCurrentSub >= 0.9 * config.dCap
        players[pIdx] = st
        return MotivationOutput(focus: focus, curiosity: curiosity, shift: subOut.shift, resetToGlobalGoal: subOut.reset, rho: rho, branchPruneRate: bPrev)
    }

    private func updateSubgoalAndStagnation(
        state st: inout PlayerTraceState, input: MotivationStepInput, highCap2P: Bool
    ) -> (shift: Float, reset: Bool) {
        let reached = st.usingSubgoal && (input.dRemOnCurrentSub <= config.epsReach || input.cosToSubgoal >= config.tauReachCos)
        if reached || (st.usingSubgoal && st.subgoalAge >= config.horizonMax) {
            st.usingSubgoal = false
            st.resetSubgoalProgress()
            return (0, true)
        }
        let madeProgress: Bool
        if !st.hasPrev {
            madeProgress = true
            st.bestSoFarDRem = input.dRemOnCurrentSub
            st.bestSoFarValue = input.valueNow
        } else if highCap2P {
            madeProgress = input.valueNow >= st.bestSoFarValue + config.epsV
            if madeProgress { st.bestSoFarValue = input.valueNow }
        } else {
            madeProgress = input.dRemOnCurrentSub <= st.bestSoFarDRem - config.epsProg
            if madeProgress { st.bestSoFarDRem = input.dRemOnCurrentSub }
        }
        if madeProgress {
            st.stagnantSteps = 0
            if st.usingSubgoal { st.subgoalAge += 1 }
            return (0, false)
        }
        st.stagnantSteps += 1
        guard st.stagnantSteps >= config.tauStag else {
            if st.usingSubgoal { st.subgoalAge += 1 }
            return (0, false)
        }
        st.stagnantSteps = 0
        st.usingSubgoal = true
        st.subgoalAge = 0
        st.bestSoFarDRem = input.dRemOnCurrentSub
        st.bestSoFarValue = input.valueNow
        return (1.0, false)
    }

    public mutating func notifySubgoalReplaced() {
        for i in players.indices { players[i].resetSubgoalProgress() }
    }

    private static func sigmoid(_ x: Float) -> Float {
        1.0 / (1.0 + exp(-max(-30, min(30, x))))
    }
}
