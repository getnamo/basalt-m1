import BasaltEnvs
import BasaltSolver
import Foundation
import MLX
import MLXNN

public struct BatchedStepEvaluation {
    public let values: [Float]
    public let dWin: [Float]
    public let dLoss: [Float]
    public let chosenActions: [Int]
    public let policyLogits: MLXArray
    public let policyProbs: MLXArray
    public let zCond: MLXArray
}

public struct BatchedDAggerSample: Sendable, Equatable {
    public let observation: [UInt8]
    public let legalMaskWords: [UInt64]
    public let chosenAction: Int
    public let valueEstimate: Float
}

public struct BatchedDAggerRolloutReport: Sendable, Equatable {
    public let samples: [BatchedDAggerSample]
    public let transitions: Int
    public let elapsedSeconds: Double
    public let transitionsPerSecond: Double
}

public enum SolverBatchedEvaluator {
    public static func evaluateFrame(
        model: SolverSystemTwoModel,
        bankS: OnlineSphericalEMeansBank,
        bankO: OnlineSphericalEMeansBank,
        zGoalRaw: MLXArray,
        frame: GPUBatchFrame
    ) throws -> BatchedStepEvaluation {
        try frame.validate()
        let b = frame.batchSize
        guard b > 0 else { throw SolverDecodeError.batchSizeMismatch }
        let obsArr = MLXArray(frame.observations.map(Int32.init)).reshaped(b, frame.observationLength)
        let zCond = stopGradient(model.phase1.emaCondEncoder(obsArr))
        let zSub = stopGradient(model.projectGoalToConditionSpace(zGoalRaw))
        let zSubBatch = zSub.dim(0) == b ? zSub : MLX.broadcast(zSub, to: [b, model.phase1.config.latentDimensions])
        let zGoalBatch = zGoalRaw.dim(0) == b ? zGoalRaw : MLX.broadcast(zGoalRaw, to: [b, model.phase1.config.latentDimensions])
        let mot = broadcast(MLXArray([Float(0.7), Float(0.2), Float(0.0)]).reshaped(1, 3), to: [b, 3])
        let out = model.forwardStep(
            input: SystemTwoInput(zCond: zCond, zSub: zSubBatch, z0Goal: zGoalBatch, motivation: mot),
            bankS: bankS, bankO: bankO, subgoalActive: false)
        let actionCount = model.phase1.config.actionCount
        let boolTensor = maskTensor(frame: frame, actionCount: actionCount)
        let rawLogits = model.phase1.actionClassifier(out.operatorVector).asType(.float32)
        let maskedLogits = MLX.where(boolTensor, rawLogits, MLXArray(-Float.infinity, dtype: .float32))
        let probs = softmax(maskedLogits, axis: -1)
        let chosen = argMax(maskedLogits, axis: -1)
        eval(out.value, out.dWin, out.dLoss, maskedLogits, probs, chosen, zCond)
        let chosenInts = chosen.asArray(Int32.self).map(Int.init)
        return BatchedStepEvaluation(
            values: out.value.asArray(Float.self),
            dWin: out.dWin.asArray(Float.self),
            dLoss: out.dLoss.asArray(Float.self),
            chosenActions: chosenInts,
            policyLogits: maskedLogits,
            policyProbs: probs,
            zCond: zCond)
    }

    public static func runDAggerRollouts<Environment: TaskEnvironment>(
        model: SolverSystemTwoModel,
        bankS: OnlineSphericalEMeansBank,
        bankO: OnlineSphericalEMeansBank,
        zGoalRaw: MLXArray,
        initialBatch: EnvBatch<Environment>,
        rounds: Int = 8
    ) throws -> BatchedDAggerRolloutReport {
        var batch = initialBatch
        var samples: [BatchedDAggerSample] = []
        samples.reserveCapacity(batch.count * max(1, rounds))
        var results: [StepResult] = []
        let clock = ContinuousClock()
        let start = clock.now
        var transitions = 0
        for _ in 0 ..< max(1, rounds) {
            let activeIndices = batch.environments.indices.filter { batch.environments[$0].outcome == .ongoing }
            if activeIndices.isEmpty { break }
            let frame = batch.toGPUBatchFrame(backend: .nativeBatch, solverToMove: true)
            let evalOut = try evaluateFrame(model: model, bankS: bankS, bankO: bankO, zGoalRaw: zGoalRaw, frame: frame)
            var actions = [Int](repeating: 0, count: batch.count)
            for idx in activeIndices {
                let legal = frame.legalActions(at: idx)
                let chosen = legal.contains(evalOut.chosenActions[idx]) ? evalOut.chosenActions[idx] : (legal.first ?? 0)
                actions[idx] = chosen
                let obsSlice = Array(frame.observations[idx * frame.observationLength ..< (idx + 1) * frame.observationLength])
                let maskSlice = Array(frame.legalMaskWords[idx * frame.maskWords ..< (idx + 1) * frame.maskWords])
                samples.append(BatchedDAggerSample(
                    observation: obsSlice, legalMaskWords: maskSlice,
                    chosenAction: chosen, valueEstimate: evalOut.values[idx]))
            }
            try batch.step(actions, results: &results)
            transitions += activeIndices.count
        }
        let elapsed = start.duration(to: .now)
        let seconds = max(1e-9, Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18)
        return BatchedDAggerRolloutReport(
            samples: samples, transitions: transitions,
            elapsedSeconds: seconds, transitionsPerSecond: Double(transitions) / seconds)
    }

    private static func maskTensor(frame: GPUBatchFrame, actionCount: Int) -> MLXArray {
        let b = frame.batchSize
        var bools = [Bool](repeating: false, count: b * actionCount)
        for row in 0 ..< b {
            let legal = frame.legalActions(at: row)
            if legal.isEmpty {
                bools[row * actionCount] = true
            } else {
                for act in legal where act >= 0 && act < actionCount {
                    bools[row * actionCount + act] = true
                }
            }
        }
        return MLXArray(bools).reshaped(b, actionCount)
    }
}
