import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension GroupLatentFactorizer {
    struct SwitchGLUReaders {
        let gate: SwitchLinearReader
        let up: SwitchLinearReader
        let down: SwitchLinearReader
    }

    private struct ActiveExpertProbe {
        let index: Int
        let gate: MLXArray
        let up: MLXArray
        let down: MLXArray
    }

    static func extractReaders(from switchGLU: SwitchGLU) -> SwitchGLUReaders? {
        let children = Dictionary(switchGLU.namedModules(), uniquingKeysWith: { first, _ in first })
        guard let gateMod = children["gate_proj"], let upMod = children["up_proj"], let downMod = children["down_proj"],
              let gate = SwitchLinearReader(module: gateMod),
              let up = SwitchLinearReader(module: upMod),
              let down = SwitchLinearReader(module: downMod) else { return nil }
        guard gate.numExperts > 0, gate.outputDims > 0, gate.inputDims > 0,
              up.numExperts == gate.numExperts, down.numExperts == gate.numExperts,
              up.outputDims == gate.outputDims, down.inputDims == gate.outputDims,
              up.inputDims == gate.inputDims, down.outputDims == gate.inputDims else { return nil }
        return SwitchGLUReaders(gate: gate, up: up, down: down)
    }

    package static func extractActivation(from switchGLU: SwitchGLU) -> (MLXArray) -> MLXArray {
        guard let readers = extractReaders(from: switchGLU) else { return MLXNN.silu }
        guard readers.gate.streamed == nil, readers.up.streamed == nil, readers.down.streamed == nil else {
            return MLXNN.silu
        }
        guard let active = firstActiveExpert(readers: readers) else { return MLXNN.silu }
        let candidates: [(MLXArray) -> MLXArray] = [
            MLXNN.silu,
            MLXNN.geluApproximate,
            MLXNN.gelu,
            MLXNN.geluFastApproximate,
            MLXNN.relu,
        ]
        let scores = scoreActivationCandidates(
            switchGLU: switchGLU, readers: readers, active: active, candidates: candidates)
        var bestIndex = 0
        var bestGap = Double.infinity
        for (i, gap) in scores.enumerated() where gap.isFinite && gap < bestGap {
            bestGap = gap
            bestIndex = i
        }
        return candidates[bestIndex]
    }

    private static func firstActiveExpert(readers: SwitchGLUReaders) -> ActiveExpertProbe? {
        for e in 0 ..< readers.gate.numExperts {
            let g = readers.gate.expert(e)
            let u = readers.up.expert(e)
            let d = readers.down.expert(e)
            let (gMax, uMax, dMax) = (abs(g).max(), abs(u).max(), abs(d).max())
            eval(gMax, uMax, dMax)
            if gMax.item(Float.self) > 0, uMax.item(Float.self) > 0, dMax.item(Float.self) > 0 {
                return ActiveExpertProbe(index: e, gate: g, up: u, down: d)
            }
        }
        return nil
    }

    private static func scoreActivationCandidates(
        switchGLU: SwitchGLU,
        readers: SwitchGLUReaders,
        active: ActiveExpertProbe,
        candidates: [(MLXArray) -> MLXArray]
    ) -> [Double] {
        let d = readers.gate.inputDims
        let scale = Float(0.25) / Float(max(1, d)).squareRoot()
        let baseProbe = MLXArray((0 ..< d).map { Float((($0 * 37) % 19) - 9) * scale }, [1, d])
        let idx = MLXArray([Int32(active.index)], [1, 1])
        let gateBias = readers.gate.bias?[active.index].asType(.float32)
        let upBias = readers.up.bias?[active.index].asType(.float32)
        let downBias = readers.down.bias?[active.index].asType(.float32)
        var totals = [Double](repeating: 0.0, count: candidates.count)
        for amp: Float in [0.5, 1.5, 3.0] {
            let probe = baseProbe * amp
            let actual = switchGLU(probe, idx).reshaped([d]).asType(.float32)
            var gateVal = matmul(probe, active.gate.T)
            var upVal = matmul(probe, active.up.T)
            if let gateBias { gateVal = gateVal + gateBias }
            if let upBias { upVal = upVal + upBias }
            for (i, fn) in candidates.enumerated() where totals[i].isFinite {
                var pred = matmul(fn(gateVal) * upVal, active.down.T).reshaped([d])
                if let downBias { pred = pred + downBias }
                let gap = abs(pred - actual).max()
                eval(gap)
                let val = Double(gap.item(Float.self))
                totals[i] = val.isFinite ? (totals[i] + val) : Double.infinity
            }
        }
        return totals
    }
}
