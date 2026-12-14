public struct EnvBatch<Environment: TaskEnvironment>: Sendable {
    public private(set) var environments: [Environment]

    public init(_ environments: [Environment]) {
        self.environments = environments
    }

    public var count: Int { environments.count }

    public func writeObservations(into tokens: inout [UInt8]) {
        let length = Environment.spec.observationLength
        if tokens.count != count * length { tokens = [UInt8](repeating: 0, count: count * length) }
        for index in environments.indices {
            environments[index].writeObservation(into: &tokens, at: index * length)
        }
    }

    public func writeMasks(into words: inout [UInt64]) {
        let width = Environment.spec.maskWords
        if words.count != count * width { words = [UInt64](repeating: 0, count: count * width) }
        let copyWords = min(width, ActionMask.wordCount)
        for index in environments.indices {
            let base = index * width
            guard environments[index].outcome == .ongoing else {
                for word in 0 ..< width { words[base + word] = 0 }
                continue
            }
            let mask = environments[index].legalMask
            for word in 0 ..< copyWords { words[base + word] = mask.words[word] }
            for word in copyWords ..< width { words[base + word] = 0 }
        }
    }

    public mutating func step(_ actions: [Int], results: inout [StepResult]) throws(EnvError) {
        guard actions.count == count else { throw .malformed("expected \(count) actions, got \(actions.count)") }
        results.removeAll(keepingCapacity: true)
        for index in environments.indices {
            let outcome = environments[index].outcome
            guard outcome == .ongoing else {
                results.append(StepResult(outcome: outcome, sideToMoveChanged: false))
                continue
            }
            results.append(try environments[index].step(actions[index]))
        }
    }

    public mutating func replace(at index: Int, with environment: Environment) {
        environments[index] = environment
    }

    public static func measureTransitionsPerSecond(
        initial: Environment,
        batchSize: Int = 1024,
        rounds: Int = 200
    ) -> (transitions: Int, elapsedSeconds: Double, transitionsPerSecond: Double) {
        var batch = EnvBatch([Environment](repeating: initial, count: batchSize))
        var obs: [UInt8] = []
        var masks: [UInt64] = []
        var actions = [Int](repeating: 0, count: batchSize)
        var results: [StepResult] = []
        var rng = EnvRNG(seed: 12345)
        let start = ContinuousClock.now
        for _ in 0 ..< rounds {
            for index in 0 ..< batchSize where batch.environments[index].outcome != .ongoing {
                batch.replace(at: index, with: initial)
            }
            batch.writeObservations(into: &obs)
            batch.writeMasks(into: &masks)
            for index in 0 ..< batchSize {
                actions[index] = batch.environments[index].legalMask.randomAction(using: &rng) ?? 0
            }
            _ = try? batch.step(actions, results: &results)
        }
        let elapsed = start.duration(to: .now)
        let seconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
        let total = batchSize * rounds
        return (total, seconds, Double(total) / max(seconds, 1e-9))
    }
}
