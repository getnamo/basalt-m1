import Foundation
import MLX
import MLXLMCommon

struct Qwen4Resident {
    static let enabled = ProcessInfo.processInfo.environment["BASALT_QWEN4_RESIDENT"] == "1" && !ThreeBitQMV.enabled

    let projections: [Int]
    let parameters: [MLXArray]
    let snapshot: [UInt32]

    init?(store: ExpertStore, state: LayerState) {
        if let arena = state.arena {
            projections = arena.projections
            parameters = arena.parameters
            var map = [UInt32](repeating: 0, count: 256)
            for (slot, expert) in arena.table.expertIn.enumerated() {
                if let expert { map[expert] = UInt32(slot + 1) * 0x010101 }
            }
            snapshot = map
            return
        }
        guard !store.hasPrefill, store.packSource == nil, state.router == nil,
              let gate = state.modules.first(where: { store.layouts[$0].path.hasSuffix(".gate_proj") }),
              store.layouts[state.exit].path.hasSuffix(".down_proj") else { return nil }
        projections = [state.entry, gate, state.exit]
        var inputs = [MLXArray]()
        inputs.reserveCapacity(12)
        var map = [UInt32](repeating: 0, count: 256)
        for (i, module) in projections.enumerated() {
            guard let values = Self.weights(store, module: module, width: i == 2 ? 512 : 2048) else { return nil }
            inputs += values
            for (slot, expert) in store.modules[module].table.expertIn.enumerated() {
                if let expert { map[expert] |= UInt32(slot + 1) << (i * 8) }
            }
        }
        parameters = inputs
        snapshot = map
    }

    private static func weights(_ store: ExpertStore, module: Int, width: Int) -> [MLXArray]? {
        let layout = store.layouts[module]
        let count = store.modules[module].table.capacity
        let rows = width == 2048 ? 512 : 2048
        guard (8 ... 255).contains(count), layout.numExperts == 256, layout.macaq?.hadamardBlock == 64,
              let q = layout.quantization, q.groupSize == 64, q.bits == 3, q.mode == .affine,
              let weights = store.slotArrays(module: module), weights.bias == nil, weights.preScale == nil,
              weights.levels == nil, weights.codebook == nil, let scales = weights.scales, let biases = weights.biases,
              let shared = store.macaqShared[module], shared.codebook == nil, shared.levels == nil, let pre = shared.preScale,
              weights.weight.dtype == .uint32, weights.weight.shape == [count, rows, width * 3 / 32],
              scales.dtype == .bfloat16, scales.shape == [count, rows, width / 64],
              biases.dtype == .bfloat16, biases.shape == scales.shape,
              pre.dtype == .bfloat16, pre.shape == [256, width] else { return nil }
        return [pre, weights.weight, scales, biases]
    }

    func missing(_ ids: [Int]) -> [Int] {
        ids.filter {
            let entry = snapshot[$0]
            return entry & 255 == 0 || entry & 65280 == 0 || entry & 16711680 == 0
        }
    }

    func repairMap(_ store: ExpertStore, missing: [Int]) -> MLXArray {
        var map = [UInt32](repeating: 0, count: 256)
        if let arena = store.groups[store.groupIndex(module: projections[0])].arena {
            for id in missing { map[id] = UInt32(arena.table.slot(of: id)! + 1) * 0x010101 }
            return MLXArray(map)
        }
        for id in missing {
            for (i, module) in projections.enumerated() {
                map[id] |= UInt32(store.modules[module].table.slot(of: id)! + 1) << (8 * i)
            }
        }
        return MLXArray(map)
    }

    private static func batch(_ a: [MLXArray], prior: MLXArray?) -> [MLXArray] {
        let x = a[0].reshaped(1, 1, 1, 1, 2048)
        let ids = a[1].asType(.uint32)
        func multiply(_ input: MLXArray, _ index: Int) -> MLXArray {
            let pre = 3 + 4 * index
            let rotated = Qwen4DecodeMetal.rotate(input, ids: ids, pre: a[pre])!
            return Qwen4ResidentMetal.project(
                rotated, weights: a[(pre + 1) ... (pre + 3)], ids: ids, slots: a[2],
                shift: index * 8, prior: index == 2 ? prior : nil)
        }
        let up = multiply(x, 0)
        let gate = multiply(x, 1)
        let result = multiply(compiledSiluProduct(gate, up), 2)
        return [result.reshaped(1, 1, 8, 2048), up]
    }

    static let first: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile { [batch($0, prior: nil)[0]] }
    static let second: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile { batch($0, prior: $0[15]) }
}
