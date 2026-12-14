import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct GroupLatentLayer {
    package let inputBases: MLXArray
    package let outputBases: MLXArray
    package let gateCompressed: MLXArray
    package let upCompressed: MLXArray
    package let downCompressed: MLXArray
    package let quantizedCores: GroupLatentQuantizedCores?
    package let gateBias: MLXArray?
    package let upBias: MLXArray?
    package let downBias: MLXArray?
    package let expertGroups: [Int]
    package let compressOutput: Bool
    package let metrics: GroupLatentMetrics
    let expertGroupIndices: MLXArray

    package var inputEnergyRetained: Float { metrics.inputEnergyRetained }
    package var outputEnergyRetained: Float { metrics.outputEnergyRetained }
    package var relativeFrobeniusError: Float { metrics.relativeFrobeniusError }
    package var parameterCompressionRatio: Float { metrics.parameterCompressionRatio }
    package var byteCompressionRatio: Double { metrics.byteCompressionRatio }

    package var actualBytes: Int64 {
        let bases = Int64(inputBases.nbytes) + (compressOutput ? Int64(outputBases.nbytes) : 0)
        let cores = quantizedCores?.nbytes
            ?? Int64(gateCompressed.nbytes + upCompressed.nbytes + downCompressed.nbytes)
        let biases = Int64((gateBias?.nbytes ?? 0) + (upBias?.nbytes ?? 0) + (downBias?.nbytes ?? 0))
        return bases + cores + biases + Int64(expertGroupIndices.nbytes)
    }

    package func reconstruct() -> GroupLatentReconstructed {
        var (gateRows, upRows, downRows) = ([MLXArray](), [MLXArray](), [MLXArray]())
        gateRows.reserveCapacity(metrics.numExperts)
        upRows.reserveCapacity(metrics.numExperts)
        downRows.reserveCapacity(metrics.numExperts)
        for expert in 0 ..< metrics.numExperts {
            let group = expertGroups[expert]
            let dBasis = inputBases[group].asType(.float32)
            let gCore = quantizedCores?.gate.dequantizeExpert(expert) ?? gateCompressed[expert].asType(.float32)
            let uCore = quantizedCores?.up.dequantizeExpert(expert) ?? upCompressed[expert].asType(.float32)
            let dCore = quantizedCores?.down.dequantizeExpert(expert) ?? downCompressed[expert].asType(.float32)
            gateRows.append(matmul(gCore, dBasis))
            upRows.append(matmul(uCore, dBasis))
            if compressOutput {
                downRows.append(matmul(outputBases[group].asType(.float32), dCore))
            } else {
                downRows.append(dCore)
            }
        }
        let (gateHat, upHat, downHat) = (stacked(gateRows, axis: 0), stacked(upRows, axis: 0), stacked(downRows, axis: 0))
        eval(gateHat, upHat, downHat)
        return GroupLatentReconstructed(gate: gateHat, up: upHat, down: downHat)
    }

    package func forwardFactorized(
        x: MLXArray, indices: MLXArray, activation: (MLXArray) -> MLXArray = MLXNN.silu
    ) -> MLXArray {
        let (origType, d) = (x.dtype, metrics.hiddenSize)
        let (topK, tokens) = (indices.dim(-1), x.size / d)
        let assignments = tokens * topK
        guard assignments > 0 else { return MLXArray.zeros(indices.shape + [d], dtype: origType) }
        let computeType: DType = inputBases.dtype.isFloatingPoint ? inputBases.dtype : .float32
        let flatIdx = indices.reshaped(assignments).asType(.uint32)
        let flatGroup = expertGroupIndices.take(flatIdx, axis: 0)
        let zRouted = projectInputLatents(
            x: x.reshaped(tokens, d).asType(computeType),
            flatGroup: flatGroup,
            tokens: tokens,
            topK: topK)
        let doSort = assignments >= 64
        var (activeZ, activeIdx, activeGroup) = (zRouted, flatIdx, flatGroup)
        var invOrder: MLXArray?
        if doSort {
            let order = argSort(flatIdx)
            invOrder = argSort(order)
            activeZ = zRouted[order]
            activeIdx = flatIdx[order]
            activeGroup = flatGroup[order]
        }
        var xGate = projectGate(activeZ, indices: activeIdx, sorted: doSort)
        var xUp = projectUp(activeZ, indices: activeIdx, sorted: doSort)
        if let gateBias { xGate = xGate + expandedDimensions(gateBias.take(activeIdx, axis: 0).asType(xGate.dtype), axis: -2) }
        if let upBias { xUp = xUp + expandedDimensions(upBias.take(activeIdx, axis: 0).asType(xUp.dtype), axis: -2) }
        let latentOut = projectDown(activation(xGate) * xUp, indices: activeIdx, sorted: doSort)
        var out = compressOutput
            ? MLX.gatherMM(latentOut.asType(computeType), outputBases.swappedAxes(-1, -2), rhsIndices: activeGroup.asType(.uint32))
            : latentOut.asType(computeType)
        if let downBias { out = out + expandedDimensions(downBias.take(activeIdx, axis: 0).asType(out.dtype), axis: -2) }
        if let invOrder { out = out[invOrder] }
        return out.reshaped(indices.shape + [d]).asType(origType)
    }

    private func projectInputLatents(x: MLXArray, flatGroup: MLXArray, tokens: Int, topK: Int) -> MLXArray {
        let (d, l, gCount) = (metrics.hiddenSize, metrics.latentRank, metrics.groups)
        if gCount == 1 {
            let z = matmul(x, inputBases[0].T).reshaped(tokens, 1, l)
            return broadcast(z, to: [tokens, topK, l]).reshaped(tokens * topK, 1, l)
        }
        let allLatents = matmul(x, inputBases.reshaped(gCount * l, d).T).reshaped(tokens * gCount, l)
        let tokenOffsets = (MLXArray.arange(tokens, dtype: .int32) * Int32(gCount)).reshaped(tokens, 1)
        let flatSlot = (tokenOffsets + flatGroup.reshaped(tokens, topK)).reshaped(tokens * topK)
        return allLatents.take(flatSlot, axis: 0).reshaped(tokens * topK, 1, l)
    }

    private func projectGate(_ z: MLXArray, indices: MLXArray, sorted: Bool) -> MLXArray {
        if let quantizedCores { return quantizedCores.gate.gatherProject(z, indices: indices, sorted: sorted) }
        return MLX.gatherMM(z, gateCompressed.swappedAxes(-1, -2), rhsIndices: indices, sortedIndices: sorted)
    }

    private func projectUp(_ z: MLXArray, indices: MLXArray, sorted: Bool) -> MLXArray {
        if let quantizedCores { return quantizedCores.up.gatherProject(z, indices: indices, sorted: sorted) }
        return MLX.gatherMM(z, upCompressed.swappedAxes(-1, -2), rhsIndices: indices, sortedIndices: sorted)
    }

    private func projectDown(_ hidden: MLXArray, indices: MLXArray, sorted: Bool) -> MLXArray {
        if let quantizedCores { return quantizedCores.down.gatherProject(hidden, indices: indices, sorted: sorted) }
        return MLX.gatherMM(hidden, downCompressed.swappedAxes(-1, -2), rhsIndices: indices, sortedIndices: sorted)
    }
}

package final class GroupLatentSwitchGLU: SwitchGLU {
    package let factorized: GroupLatentLayer
    private let activationFn: (MLXArray) -> MLXArray

    package init(factorized: GroupLatentLayer, activation: @escaping (MLXArray) -> MLXArray = MLXNN.silu) {
        self.factorized = factorized
        self.activationFn = activation
        super.init(inputDims: 1, hiddenDims: 1, numExperts: 1, bias: false)
        freeze()
    }

    public override func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        factorized.forwardFactorized(x: x, indices: indices, activation: activationFn)
    }
}
