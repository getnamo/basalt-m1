import BasaltEnvs
import BasaltSolver
import Foundation
import MLX

extension SolverLatentActor {
    func executeGumbelTreeSearch<Environment: TaskEnvironment>(
        state: Environment,
        rootEval: RootNodeEval,
        gumbelConfig: GumbelMuZeroConfig,
        input: TreeSearchInput,
        rng: inout EnvRNG
    ) -> (action: Int, pruned: Int, envSteps: Int, envCopies: Int, visits: [Int: Int], predictionError: Float, timedOut: Bool) {
        var tree = ProtocolTree(rootState: state, config: ProtocolTreeConfig(vPrune: input.options.vPrune))
        let curSub = self.subgoalVector ?? input.zSub
        var slotMap: [Int: MLXArray] = [0: rootEval.zRoot]
        let motVec = MLXArray([input.motivation.focus, input.motivation.curiosity, input.motivation.shift]).reshaped(1, 3)
        let ctx = EvalContext(model: input.model, bankS: input.bankS, bankO: input.bankO, zSub: curSub, globalRaw: input.globalRaw)
        let rootLeaf = ProtocolTree<Environment>.LeafEvaluation(
            value: rootEval.value, dWin: rootEval.dWin, dLoss: rootEval.dLoss,
            curiosity: input.motivation.curiosity, priors: rootEval.priors)
        var timedOut = false
        var predErrSum: Float = 0
        var predErrCount = 0
        let result = tree.runGumbelRootSearchWithParent(
            config: gumbelConfig,
            rootLogits: rootEval.logits,
            rootEvaluation: rootLeaf,
            focus: input.motivation.focus,
            using: &rng
        ) { query in
            if let deadline = input.options.moveDeadline, ContinuousClock.now >= deadline {
                timedOut = true
                return .init(value: query.leaf.value, dWin: 0, dLoss: 0, curiosity: 0, priors: [:])
            }
            let evalOut = evaluateGumbelLeaf(
                leaf: query.leaf, parentSlot: query.parent?.latentSlot ?? 0,
                slotMap: &slotMap, ctx: ctx, motVec: motVec, options: input.options)
            if let err = evalOut.predError {
                predErrSum += err
                predErrCount += 1
            }
            return evalOut.evaluation
        }
        let fallback = state.legalMask.action(atRank: 0) ?? 0
        let bestAction = result?.selectedAction ?? tree.bestRootAction(temperature: input.options.temperature, using: &rng) ?? fallback
        let visits = result?.visits ?? [:]
        let meanPredErr = predErrCount > 0 ? predErrSum / Float(predErrCount) : 0
        return (bestAction, tree.prunedLeavesCount, tree.envStepCount, tree.envCopyCount, visits, meanPredErr, timedOut)
    }

    private func evaluateGumbelLeaf<Environment: TaskEnvironment>(
        leaf: ProtocolNode<Environment>,
        parentSlot: Int,
        slotMap: inout [Int: MLXArray],
        ctx: EvalContext,
        motVec: MLXArray,
        options: SearchStepOptions
    ) -> (evaluation: ProtocolTree<Environment>.LeafEvaluation, predError: Float?) {
        let zParent = slotMap[parentSlot] ?? (slotMap[0] ?? ctx.zSub)
        let actArr = MLXArray([Int32(leaf.action)])
        let zLeaf: MLXArray
        var predError: Float?
        if options.useEncoderInsteadOfPredictor {
            let obsArr = MLXArray(leaf.state.observation.map(Int32.init)).reshaped(1, Environment.spec.observationLength)
            zLeaf = stopGradient(ctx.model.phase1.emaCondEncoder(obsArr))
        } else {
            let uHat = stopGradient(ctx.model.phase1.actionEncoder.encodeSingle(z: zParent, actions: actArr))
            zLeaf = stopGradient(ctx.model.phase1.predictor.step(z: zParent, operatorVector: uHat))
            if options.evalDiagnostics {
                let obsArr = MLXArray(leaf.state.observation.map(Int32.init)).reshaped(1, Environment.spec.observationLength)
                let zTrue = stopGradient(ctx.model.phase1.emaCondEncoder(obsArr))
                let diff = zLeaf.asType(.float32) - zTrue.asType(.float32)
                predError = MLX.sqrt(MLX.mean(diff * diff)).item(Float.self)
            }
        }
        if leaf.latentSlot >= 0 { slotMap[leaf.latentSlot] = zLeaf }
        let leafOut = ctx.model.forwardStep(
            input: SystemTwoInput(zCond: zLeaf, zSub: ctx.zSub, z0Goal: ctx.globalRaw, motivation: motVec),
            bankS: ctx.bankS, bankO: ctx.bankO, subgoalActive: false)
        let leafMask = leaf.state.legalMask
        var priors: [Int: Float] = [:]
        if !leafMask.isEmpty, let lp = try? ctx.model.decodePolicy(operatorVector: leafOut.operatorVector, legalMasks: [leafMask]).probs[0].asArray(Float.self) {
            leafMask.forEach { a in priors[a] = lp[a] }
        }
        let leafNov = ctx.bankS.assign(stopGradient(leafOut.delta)).novelty[0].item(Float.self)
        let leafEval = ProtocolTree<Environment>.LeafEvaluation(
            value: leafOut.value[0].item(Float.self),
            dWin: leafOut.dWin[0].item(Float.self),
            dLoss: leafOut.dLoss[0].item(Float.self),
            curiosity: leafNov,
            priors: priors)
        return (leafEval, predError)
    }
}
