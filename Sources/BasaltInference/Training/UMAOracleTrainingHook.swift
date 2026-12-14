import Foundation
import BasaltCore
import MLX
import MLXNN
import Synchronization

public struct UMAOracleTrainingHook: Sendable {
    public let modelBytes: UInt64
    public let activeParameterCount: UInt64
    public let pilotSteps: Int
    public private(set) var reducer: UMAOracleReducer
    public private(set) var effectiveMicroBatchSize: Int = 1
    public private(set) var effectiveGradAccumSteps: Int = 1
    public private(set) var stepsRecorded: Int = 0

    private let sampler: @Sendable () -> MachVMSnapshot?
    private let clock: @Sendable () -> Double
    private var baselineRecorded = false

    public init(
        modelBytes: UInt64 = 0,
        activeParameterCount: UInt64 = 0,
        pilotSteps: Int = 3,
        chipModel: String = "Apple Silicon",
        sampler: @escaping @Sendable () -> MachVMSnapshot? = { MachVMSampler().sample() },
        clock: (@Sendable () -> Double)? = nil
    ) {
        self.modelBytes = modelBytes
        self.activeParameterCount = activeParameterCount
        self.pilotSteps = max(1, pilotSteps)
        self.reducer = UMAOracleReducer(chipModel: chipModel)
        self.sampler = sampler
        let origin = ContinuousClock.now
        self.clock = clock ?? {
            let elapsed = origin.duration(to: ContinuousClock.now)
            return Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
        }
    }

    public func withBatchConfig(microBatchSize: Int, gradAccumSteps: Int) -> UMAOracleTrainingHook {
        var copy = self
        copy.effectiveMicroBatchSize = max(1, microBatchSize)
        copy.effectiveGradAccumSteps = max(1, gradAccumSteps)
        return copy
    }

    public var isPilotComplete: Bool { stepsRecorded >= pilotSteps }
    public var shouldAbort: Bool { reducer.lastRemediation == .abortUnfairTiming }
    public func currentTime() -> Double { clock() }
    public func report() -> UMAOracleReport { reducer.report() }

    public mutating func beginStep() -> Double {
        let now = clock()
        if !baselineRecorded {
            baselineRecorded = true
            if let snapshot = sampler() {
                reducer.warmUpWatchdog(snapshot, atTimestampSeconds: now)
            }
        }
        return now
    }

    @discardableResult
    public mutating func endStep(
        startedAt: Double,
        tokens: Int,
        bytesMoved: UInt64? = nil,
        flops: Double? = nil,
        stallSeconds: Double = 0
    ) -> ZeroSwapAlert? {
        let now = clock()
        let dt = now - startedAt
        let resolvedBytes = bytesMoved ?? modelBytes
        let resolvedFlops = flops ?? (6.0 * Double(activeParameterCount) * Double(max(0, tokens)))
        var sample = UMAOracleSample(
            bytesMoved: resolvedBytes,
            flops: resolvedFlops,
            durationSeconds: dt,
            stallSeconds: stallSeconds,
            tokens: tokens
        )
        let snapshot = sampler()
        if snapshot != nil {
            baselineRecorded = true
        }
        sample = sample.withVM(snapshot, at: now)
        let alert = reducer.record(sample)
        stepsRecorded += 1
        applyRemediationIfNeeded(alert)
        return alert
    }

    @discardableResult
    public mutating func recordZeRO2Round(
        stepDurationSeconds: Double,
        maxPeerComputeMs: Double,
        worldSize: Int,
        totalParamsBytes: UInt64,
        tokens: Int = 0
    ) -> ZeroSwapAlert? {
        let now = clock()
        let computeSeconds = (maxPeerComputeMs.isFinite && maxPeerComputeMs > 0) ? maxPeerComputeMs / 1000.0 : 0
        let stallSeconds: Double = if !stepDurationSeconds.isFinite || stepDurationSeconds <= 0 {
            .nan
        } else if worldSize > 1, computeSeconds > 0 {
            max(0, stepDurationSeconds - computeSeconds)
        } else {
            0
        }
        let flops = 6.0 * Double(totalParamsBytes / 4) * Double(max(0, tokens))
        var sample = UMAOracleSample(
            bytesMoved: totalParamsBytes,
            flops: flops,
            durationSeconds: stepDurationSeconds,
            stallSeconds: stallSeconds,
            tokens: tokens
        )
        let snapshot = sampler()
        if snapshot != nil {
            baselineRecorded = true
        }
        sample = sample.withVM(snapshot, at: now)
        let alert = reducer.record(sample)
        stepsRecorded += 1
        applyRemediationIfNeeded(alert)
        return alert
    }

    private mutating func applyRemediationIfNeeded(_ alert: ZeroSwapAlert?) {
        guard let remediation = alert?.remediation else { return }
        switch remediation {
        case .halveMicroBatch:
            effectiveMicroBatchSize = max(1, effectiveMicroBatchSize / 2)
        case .doubleGradAccum:
            effectiveGradAccumSteps = min(64, effectiveGradAccumSteps * 2)
        case .abortUnfairTiming:
            break
        }
    }
}

extension UMAOracleTrainingHook {
    public static func parameterStats(for model: Module) -> (bytes: UInt64, params: UInt64) {
        var totalBytes: UInt64 = 0
        var totalParams: UInt64 = 0
        for (_, array) in model.parameters().flattened() {
            let b = UInt64(max(0, array.nbytes))
            let p = UInt64(max(0, array.size))
            let (nextB, ovB) = totalBytes.addingReportingOverflow(b)
            let (nextP, ovP) = totalParams.addingReportingOverflow(p)
            totalBytes = ovB ? UInt64.max : nextB
            totalParams = ovP ? UInt64.max : nextP
        }
        return (totalBytes, totalParams)
    }

    public static func forModel(
        _ model: Module,
        pilotSteps: Int = 3,
        chipModel: String = "Apple Silicon"
    ) -> UMAOracleTrainingHook {
        let stats = parameterStats(for: model)
        return UMAOracleTrainingHook(
            modelBytes: stats.bytes,
            activeParameterCount: stats.params,
            pilotSteps: pilotSteps,
            chipModel: chipModel
        )
    }

    public static func forParameterShapes(
        _ shapes: [String: [Int]],
        pilotSteps: Int = 3,
        chipModel: String = "Apple Silicon"
    ) -> UMAOracleTrainingHook {
        var totalParams: UInt64 = 0
        for shape in shapes.values {
            let elements = shape.reduce(UInt64(1)) { acc, dim in
                let d = UInt64(max(0, dim))
                let (prod, ov) = acc.multipliedReportingOverflow(by: d)
                return ov ? UInt64.max : prod
            }
            let (sum, ov) = totalParams.addingReportingOverflow(elements)
            totalParams = ov ? UInt64.max : sum
        }
        let (bytes, ov) = totalParams.multipliedReportingOverflow(by: 4)
        return UMAOracleTrainingHook(
            modelBytes: ov ? UInt64.max : bytes,
            activeParameterCount: totalParams,
            pilotSteps: pilotSteps,
            chipModel: chipModel
        )
    }

    static func batchTokens(
        rows: [DistillRow],
        stepIndex: Int,
        batchSize: Int,
        gradAccumSteps: Int = 1
    ) -> Int {
        guard !rows.isEmpty else { return 0 }
        let microSize = min(max(1, batchSize), rows.count)
        let safeAccum = max(1, gradAccumSteps)
        let safeStep = max(0, stepIndex)
        var total = 0
        for micro in 0 ..< safeAccum {
            for offset in 0 ..< microSize {
                let idx = ((safeStep * safeAccum + micro) * microSize + offset) % rows.count
                total += rows[idx].tokens.count
            }
        }
        return total
    }

    @discardableResult
    mutating func finishCorpusStep(
        startedAt: Double,
        rows: [DistillRow],
        stepIndex: Int,
        batchSize: Int,
        gradAccumSteps: Int = 1
    ) -> ZeroSwapAlert? {
        let tokens = Self.batchTokens(
            rows: rows,
            stepIndex: stepIndex,
            batchSize: batchSize,
            gradAccumSteps: gradAccumSteps
        )
        return endStep(startedAt: startedAt, tokens: tokens)
    }

    @discardableResult
    package mutating func finishZeRO2Step(
        startedAt: Double,
        peerLatenciesMs: [Double],
        worldSize: Int,
        tokens: Int = 0
    ) -> ZeroSwapAlert? {
        let dt = clock() - startedAt
        let maxPeerMs = peerLatenciesMs.filter(\.isFinite).max() ?? 0
        return recordZeRO2Round(
            stepDurationSeconds: dt,
            maxPeerComputeMs: maxPeerMs,
            worldSize: worldSize,
            totalParamsBytes: modelBytes,
            tokens: tokens
        )
    }

    static func wrapFullRankStepHook(
        model: Module,
        rows: [DistillRow],
        batchSize: Int,
        gradAccumSteps: Int = 1,
        inner: (@Sendable (Int) throws -> Void)?
    ) -> @Sendable (Int) throws -> Void {
        var initialHook = forModel(model).withBatchConfig(microBatchSize: batchSize, gradAccumSteps: gradAccumSteps)
        let initialStart = initialHook.beginStep()
        let box = Mutex((hook: initialHook, startedAt: initialStart))
        return { completedStep in
            let alert = box.withLock { state -> ZeroSwapAlert? in
                let stepIdx = max(0, completedStep - 1)
                let observed = state.hook.finishCorpusStep(
                    startedAt: state.startedAt,
                    rows: rows,
                    stepIndex: stepIdx,
                    batchSize: batchSize,
                    gradAccumSteps: gradAccumSteps
                )
                state.startedAt = state.hook.currentTime()
                return observed
            }
            if alert?.remediation == .abortUnfairTiming {
                throw BasaltError.inferenceError("train: zero-swap watchdog aborted unfair timing at step \(completedStep)")
            }
            try inner?(completedStep)
        }
    }
}
