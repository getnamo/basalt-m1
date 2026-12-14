import BasaltEnvs

public struct PhaseOneBatch: Sendable, Equatable {
    public static let macroHorizons = 2 ... 4

    public let batchSize: Int
    public let horizon: Int
    public let observationLength: Int
    public private(set) var tokens: [UInt8]
    public private(set) var actions: [Int32]
    public private(set) var turnChanged: [UInt8]
    public private(set) var validTransition: [UInt8]
    public private(set) var validMacro: [UInt8]
    public private(set) var validTerminal: [UInt8]
    public private(set) var terminalIndex: [Int32]
    public private(set) var winnerToMove: [UInt8]
    public private(set) var loserToMove: [UInt8]

    init(batchSize: Int, horizon: Int, observationLength: Int) {
        self.batchSize = batchSize
        self.horizon = horizon
        self.observationLength = observationLength
        tokens = [UInt8](repeating: 0, count: batchSize * (horizon + 1) * observationLength)
        actions = [Int32](repeating: 0, count: batchSize * horizon)
        turnChanged = [UInt8](repeating: 0, count: batchSize * horizon)
        validTransition = [UInt8](repeating: 0, count: batchSize * horizon)
        validMacro = [UInt8](repeating: 0, count: batchSize * Self.macroHorizons.count)
        validTerminal = [UInt8](repeating: 0, count: batchSize)
        terminalIndex = [Int32](repeating: -1, count: batchSize)
        winnerToMove = [UInt8](repeating: 0, count: batchSize * (horizon + 1))
        loserToMove = [UInt8](repeating: 0, count: batchSize * (horizon + 1))
    }

    public static func sample(
        from trajectories: [Trajectory], batchSize: Int, horizon: Int,
        terminalFraction: Double = 0,
        using rng: inout some RandomNumberGenerator
    ) -> PhaseOneBatch? {
        TrajectoryPool(trajectories)?.sample(
            batchSize: batchSize, horizon: horizon, terminalFraction: terminalFraction, using: &rng)
    }

    mutating func fill(row: Int, from trajectory: Trajectory, start: Int) {
        let last = trajectory.stepCount
        for offset in 0 ... horizon {
            let index = min(start + offset, last)
            let base = (row * (horizon + 1) + offset) * observationLength
            tokens.replaceSubrange(base ..< base + observationLength, with: trajectory.observation(at: index))
            guard start + offset <= last, let winner = trajectory.winnerToMove(at: index) else { continue }
            winnerToMove[row * (horizon + 1) + offset] = winner ? 1 : 0
            loserToMove[row * (horizon + 1) + offset] = winner ? 0 : 1
        }
        for offset in 0 ..< horizon where start + offset < last {
            actions[row * horizon + offset] = trajectory.actions[start + offset]
            turnChanged[row * horizon + offset] = trajectory.turnChanged[start + offset] ? 1 : 0
            validTransition[row * horizon + offset] = 1
        }
        for (slot, length) in Self.macroHorizons.enumerated() where length <= horizon && start + length <= last {
            validMacro[row * Self.macroHorizons.count + slot] = 1
        }
        if trajectory.isDecisive, last - start <= horizon {
            validTerminal[row] = 1
            terminalIndex[row] = Int32(last - start)
        }
    }
}

public struct TrajectoryPool: Sendable {
    public let trajectories: [Trajectory]
    public let observationLength: Int
    public let totalSteps: Int
    private let cumulativeSteps: [Int]
    private let decisiveIndices: [Int]

    public init?(_ trajectories: [Trajectory]) {
        let usable = trajectories.filter { $0.stepCount > 0 }
        guard let first = usable.first,
            usable.allSatisfy({ $0.observationLength == first.observationLength })
        else { return nil }
        var cumulative: [Int] = []
        cumulative.reserveCapacity(usable.count)
        var decisive: [Int] = []
        var running = 0
        for (index, trajectory) in usable.enumerated() {
            running += trajectory.stepCount
            cumulative.append(running)
            if trajectory.isDecisive { decisive.append(index) }
        }
        self.trajectories = usable
        self.observationLength = first.observationLength
        self.totalSteps = running
        self.cumulativeSteps = cumulative
        self.decisiveIndices = decisive
    }

    public func sample(
        batchSize: Int, horizon: Int, terminalFraction: Double = 0,
        using rng: inout some RandomNumberGenerator
    ) -> PhaseOneBatch? {
        guard batchSize > 0, horizon > 0, totalSteps > 0 else { return nil }
        var batch = PhaseOneBatch(batchSize: batchSize, horizon: horizon, observationLength: observationLength)
        for row in 0 ..< batchSize {
            let pickTerminal = !decisiveIndices.isEmpty && terminalFraction > 0
                && Double.random(in: 0 ..< 1, using: &rng) < terminalFraction
            if pickTerminal {
                let trajectory = trajectories[decisiveIndices[Int.random(in: 0 ..< decisiveIndices.count, using: &rng)]]
                let earliest = max(0, trajectory.stepCount - horizon)
                batch.fill(row: row, from: trajectory, start: Int.random(in: earliest ..< trajectory.stepCount, using: &rng))
            } else {
                let step = Int.random(in: 0 ..< totalSteps, using: &rng)
                let index = trajectoryIndex(forStep: step)
                let offset = step - (index > 0 ? cumulativeSteps[index - 1] : 0)
                batch.fill(row: row, from: trajectories[index], start: offset)
            }
        }
        return batch
    }

    private func trajectoryIndex(forStep step: Int) -> Int {
        var low = 0
        var high = cumulativeSteps.count - 1
        while low < high {
            let mid = (low + high) / 2
            if cumulativeSteps[mid] <= step {
                low = mid + 1
            } else {
                high = mid
            }
        }
        return low
    }
}
