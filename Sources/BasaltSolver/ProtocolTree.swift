import BasaltEnvs

public enum ProtocolNodeStatus: UInt8, Sendable, Equatable {
    case unexpanded
    case expanded
    case terminal
    case dead
}

public struct ProtocolNodeMeta: Sendable {
    public let action: Int
    public let parentIndex: Int
    public let prior: Float
    public let depth: Int
    public let sideToMoveChanged: Bool
    public let latentSlot: Int

    public init(action: Int, parentIndex: Int, prior: Float, depth: Int, sideToMoveChanged: Bool, latentSlot: Int) {
        self.action = action
        self.parentIndex = parentIndex
        self.prior = prior
        self.depth = depth
        self.sideToMoveChanged = sideToMoveChanged
        self.latentSlot = latentSlot
    }
}

public struct ProtocolNode<Environment: TaskEnvironment>: Sendable {
    public let action: Int
    public let parentIndex: Int
    public var childIndices: [Int]
    public var visits: Int
    public let prior: Float
    public var qEdge: Float
    public var value: Float
    public var dWin: Float
    public var dLoss: Float
    public var curiosity: Float
    public let depth: Int
    public var status: ProtocolNodeStatus
    public let sideToMoveChanged: Bool
    public let latentSlot: Int
    public let state: Environment
    public let stateHash: UInt64

    public init(meta: ProtocolNodeMeta, state: Environment, status: ProtocolNodeStatus = .unexpanded, value: Float = 0) {
        self.action = meta.action
        self.parentIndex = meta.parentIndex
        self.childIndices = []
        self.visits = 0
        self.prior = meta.prior
        self.qEdge = 0
        self.value = value
        self.dWin = 0
        self.dLoss = 0
        self.curiosity = 0
        self.depth = meta.depth
        self.status = status
        self.sideToMoveChanged = meta.sideToMoveChanged
        self.latentSlot = meta.latentSlot
        self.state = state
        self.stateHash = state.stateCycleHash
    }

    public static func hashObservation(_ tokens: [UInt8]) -> UInt64 {
        Environment.fnv1aHash(tokens)
    }

    public static func terminalValue(for outcome: EnvOutcome) -> Float? {
        switch outcome {
        case .ongoing: return nil
        case .solved: return 1.0
        case .sideToMoveLost: return -1.0
        case .draw: return 0.0
        }
    }
}

public struct ProtocolTreeConfig: Sendable, Equatable {
    public var cBase: Float = 1.25
    public var cFPU: Float = 0.25
    public var betaCur: Float = 0.15
    public var vPrune: Float = -0.9
    public var maxNodes: Int = 256
    public var zugzwangSafePruning: Bool = true

    public init(
        cBase: Float = 1.25, cFPU: Float = 0.25, betaCur: Float = 0.15,
        vPrune: Float = -0.9, maxNodes: Int = 256, zugzwangSafePruning: Bool = true
    ) {
        self.cBase = cBase
        self.cFPU = cFPU
        self.betaCur = betaCur
        self.vPrune = vPrune
        self.maxNodes = maxNodes
        self.zugzwangSafePruning = zugzwangSafePruning
    }

    public func cPuct(focus: Float) -> Float {
        cBase * (1.5 - max(0, min(1, focus)))
    }
}

public struct ProtocolTree<Environment: TaskEnvironment>: Sendable {
    public internal(set) var nodes: [ProtocolNode<Environment>]
    public let config: ProtocolTreeConfig
    public let lastRootAction: Int?
    public let visitedRootHashes: Set<UInt64>
    public internal(set) var prunedLeavesCount: Int = 0
    public internal(set) var envStepCount: Int = 0
    public internal(set) var envCopyCount: Int = 0
    var nextLatentSlot: Int = 1

    public init(
        rootState: Environment,
        config: ProtocolTreeConfig = ProtocolTreeConfig(),
        lastRootAction: Int? = nil,
        visitedRootHashes: Set<UInt64> = []
    ) {
        self.config = config
        self.lastRootAction = lastRootAction
        self.visitedRootHashes = visitedRootHashes
        let rootTerm = ProtocolNode<Environment>.terminalValue(for: rootState.outcome)
        let rootStatus: ProtocolNodeStatus = rootTerm != nil ? .terminal : .unexpanded
        var root = ProtocolNode(
            meta: ProtocolNodeMeta(action: -1, parentIndex: -1, prior: 1.0, depth: 0, sideToMoveChanged: true, latentSlot: 0),
            state: rootState, status: rootStatus, value: rootTerm ?? 0)
        root.visits = 1
        self.nodes = [root]
        self.envCopyCount = 1
    }

    public var allRootChildrenDead: Bool {
        let children = nodes[0].childIndices
        return !children.isEmpty && children.allSatisfy { nodes[$0].status == .dead }
    }

    mutating func allocateLatentSlot() -> Int {
        let slot = nextLatentSlot
        if nextLatentSlot + 1 < config.maxNodes { nextLatentSlot += 1 }
        return slot
    }

    mutating func appendNode(_ node: ProtocolNode<Environment>) -> Int {
        let index = nodes.count
        nodes.append(node)
        envCopyCount += 1
        return index
    }

    func ancestorHashes(from nodeIndex: Int) -> Set<UInt64> {
        var set: Set<UInt64> = []
        var cur = nodeIndex
        while cur >= 0 {
            set.insert(nodes[cur].stateHash)
            cur = nodes[cur].parentIndex
        }
        return set
    }
}
