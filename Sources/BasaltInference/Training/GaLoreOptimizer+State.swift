import Foundation
import MLX
import MLXNN
import MLXOptimizers
import BasaltCore

extension GaLoreOptimizer {
    public func state() -> ModuleParameters {
        guard !states.isEmpty else { return ModuleParameters() }
        var flat: [(String, MLXArray)] = []
        for (key, entry) in states.sorted(by: { $0.key < $1.key }) {
            appendStateTensors(key: key, entry: entry, to: &flat)
        }
        return ModuleParameters.unflattened(flat)
    }

    public func update(parameters: ModuleParameters) {
        var grouped: [String: [String: MLXArray]] = [:]
        for (fullKey, value) in parameters.flattened() {
            guard let dot = fullKey.lastIndex(of: ".") else { continue }
            let paramKey = String(fullKey[..<dot])
            let suffix = String(fullKey[fullKey.index(after: dot)...])
            grouped[paramKey, default: [:]][suffix] = value
        }
        for (paramKey, dict) in grouped {
            if let entry = restoreState(from: dict) {
                states[paramKey] = entry
            }
        }
    }

    private func appendStateTensors(key: String, entry: State, to flat: inout [(String, MLXArray)]) {
        flat.append(("\(key).step", entry.step))
        flat.append(("\(key).dims", entry.dims))
        if let projector = entry.projector {
            flat.append(("\(key).p_wq", projector.wq))
            if let scales = projector.scales { flat.append(("\(key).p_scales", scales)) }
            if let biases = projector.biases { flat.append(("\(key).p_biases", biases)) }
        }
        flat.append(("\(key).m_data", entry.m.data))
        if let scales = entry.m.scales { flat.append(("\(key).m_scales", scales)) }
        if let global = entry.m.globalScale { flat.append(("\(key).m_global", global)) }
        flat.append(("\(key).v_data", entry.v.data))
        if let scales = entry.v.scales { flat.append(("\(key).v_scales", scales)) }
        if let global = entry.v.globalScale { flat.append(("\(key).v_global", global)) }
    }

    private func restoreState(from dict: [String: MLXArray]) -> State? {
        guard let step = dict["step"],
              let dims = dict["dims"],
              let mData = dict["m_data"],
              let vData = dict["v_data"] else {
            return nil
        }
        let dimsHost = dims.asType(.int32).asArray(Int32.self)
        guard dimsHost.count == 3 else { return nil }
        let mEff = Int(dimsHost[0])
        let nEff = Int(dimsHost[1])
        let rEff = Int(dimsHost[2])
        let projector: GaLoreQuantizedProjector? = dict["p_wq"].map { wq in
            let quantized = dict["p_scales"] != nil && dict["p_biases"] != nil
            return GaLoreQuantizedProjector(
                wq: wq,
                scales: dict["p_scales"],
                biases: dict["p_biases"],
                rows: mEff,
                cols: rEff,
                bits: quantized ? 4 : (wq.dtype == .float32 ? 32 : 16)
            )
        }
        let mMoment = GaLoreQuantizedMoment(
            data: mData,
            scales: dict["m_scales"],
            globalScale: dict["m_global"],
            bits: mData.dtype == .float32 ? 32 : 8,
            rows: rEff,
            cols: nEff
        )
        let vMoment = GaLoreQuantizedMoment(
            data: vData,
            scales: dict["v_scales"],
            globalScale: dict["v_global"],
            bits: vData.dtype == .float32 ? 32 : 8,
            rows: rEff,
            cols: nEff
        )
        return State(step: step, dims: dims, projector: projector, m: mMoment, v: vMoment)
    }
}
