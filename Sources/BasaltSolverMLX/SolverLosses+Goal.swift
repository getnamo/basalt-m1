import BasaltSolver
import Foundation
import MLX

extension SolverLosses {
    public static func goalLoss1P(
        deltaSeq: [MLXArray],
        batch: DualLatentBatchTensors,
        margin: Float
    ) -> MLXArray {
        let len = deltaSeq.count
        let stacked = concatenated(deltaSeq.map { $0.expandedDimensions(axis: 1) }, axis: 1)
        let normsMat = SolverMath.smoothDeltaNorm(stacked)
        let diffs = normsMat[0..., 0 ..< (len - 1)] - normsMat[0..., 1 ..< len]
        let gap = MLX.maximum(MLXArray(Float(0)), MLXArray(margin) - diffs)
        let rankTerm = maskedMean(gap, mask: batch.validTransition[0..., 0 ..< (len - 1)])

        let bIndices = MLXArray(Array(0 ..< batch.terminalIndex.dim(0)).map(Int32.init))
        let safeIdx = MLX.maximum(MLXArray(Int32(0)), batch.terminalIndex)
        let termDelta = stacked[bIndices, safeIdx]
        let termSq = MLX.mean(termDelta * termDelta, axis: -1)
        let termTerm = maskedMean(termSq, mask: batch.validTerminal)
        return termTerm + rankTerm
    }

    public static func goalLoss2P(
        deltaSeq: [MLXArray],
        batch: DualLatentBatchTensors,
        weights: SolverLossWeights
    ) -> MLXArray {
        let len = deltaSeq.count
        let stacked = concatenated(deltaSeq.map { $0.expandedDimensions(axis: 1) }, axis: 1)
        let normsMat = SolverMath.smoothDeltaNorm(stacked)
        let rankDiff = normsMat[0..., 0 ..< (len - 1)] - normsMat[0..., 1 ..< len]
        let bothWinner = batch.winnerToMove[0..., 0 ..< (len - 1)]
            * batch.winnerToMove[0..., 1 ..< len]
            * batch.validTransition[0..., 0 ..< (len - 1)]
        let wGap = MLX.maximum(MLXArray(Float(0)), MLXArray(weights.goalMargin) - rankDiff)
        let rankTerm = maskedMean(wGap, mask: bothWinner)

        let w = batch.winnerToMove.asType(.float32)
        let prefix = MLX.cumsum(w, axis: 1)
        let prefixBefore = prefix - w
        let beforeCount = prefixBefore.expandedDimensions(axis: 1) - prefix.expandedDimensions(axis: 2)
        var tri = [Float](repeating: 0, count: len * len)
        for t in 0 ..< len {
            for j in (t + 1) ..< len { tri[t * len + j] = 1.0 }
        }
        let upper = MLXArray(tri).reshaped(1, len, len)
        let firstWin = stopGradient(upper * w.expandedDimensions(axis: 1) * (MLX.abs(beforeCount) .< MLXArray(Float(0.5))).asType(.float32))
        let nextWinNorm = matmul(firstWin, normsMat.expandedDimensions(axis: -1)).squeezed(axis: -1)
        let pairMask = batch.loserToMove * stopGradient(MLX.sum(firstWin, axis: -1))
        let sGap = MLX.maximum(MLXArray(Float(0)), MLXArray(weights.sideMargin) - (normsMat - nextWinNorm))
        let pairTerm = maskedMean(sGap, mask: pairMask)

        let bIndices = MLXArray(Array(0 ..< batch.terminalIndex.dim(0)).map(Int32.init))
        let safeIdx = MLX.maximum(MLXArray(Int32(0)), batch.terminalIndex)
        let termDelta = stacked[bIndices, safeIdx]
        let termWinner = batch.winnerToMove[bIndices, safeIdx]
        let termLoser = batch.loserToMove[bIndices, safeIdx]
        let winTerm = maskedMean(MLX.mean(termDelta * termDelta, axis: -1), mask: batch.validTerminal * termWinner)
        let lostNorm = SolverMath.smoothDeltaNorm(termDelta)
        let lostTerm = maskedMean(MLX.maximum(MLXArray(Float(0)), MLXArray(weights.lostMargin) - lostNorm), mask: batch.validTerminal * termLoser)
        return rankTerm + winTerm + lostTerm + pairTerm
    }
}
