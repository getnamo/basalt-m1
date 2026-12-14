import BasaltSolver
import Foundation
import MLXOptimizers

extension SolverLatentActor {
    public func runPhaseTwoWarmup(batch: PhaseTwoBatch, mode: SolverTeacherMode, steps: Int) {
        guard let model, let bankS, let bankO, steps > 0 else { return }
        let opt = AdamW(learningRate: 3e-4)
        let cfg = PhaseTwoTrainConfig(teacherMode: mode)
        for _ in 0 ..< steps {
            _ = SolverPhaseTwoTrainer.trainStep(
                model: model, optimizer: opt, bankS: bankS, bankO: bankO, batch: batch, config: cfg)
        }
    }
}
