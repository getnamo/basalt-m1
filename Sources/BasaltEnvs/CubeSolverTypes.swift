public enum CubeSearchError: Error, Sendable, Equatable {
    case invalidState(String)
    case unsolvableState
    case depthLimitExceeded(limit: Int)
    case nodeBudgetExceeded(limit: Int)
    case verificationFailed(String)
}

public enum CubeDistanceHeuristic: Sendable, Equatable {
    case patternDatabase
    case manhattan
    case zero
}

public struct CubeSolveResult: Sendable, Equatable {
    public let moves: [Int]
    public let isExactOptimal: Bool
    public let lowerBound: Int
    public let optimalityGap: Int
    public let nodesExpanded: Int
    public let elapsedSeconds: Double
    public let nodesPerSecond: Double

    public init(
        moves: [Int],
        isExactOptimal: Bool,
        lowerBound: Int,
        nodesExpanded: Int,
        elapsedSeconds: Double
    ) {
        self.moves = moves
        self.isExactOptimal = isExactOptimal
        self.lowerBound = max(0, lowerBound)
        self.optimalityGap = max(0, moves.count - max(0, lowerBound))
        self.nodesExpanded = max(0, nodesExpanded)
        self.elapsedSeconds = max(0, elapsedSeconds)
        self.nodesPerSecond = elapsedSeconds > 1e-9
            ? Double(max(0, nodesExpanded)) / elapsedSeconds
            : Double(max(0, nodesExpanded))
    }
}
