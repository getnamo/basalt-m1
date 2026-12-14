@testable import BasaltInference
import MLX
import MLXLMCommon
import Testing

@Suite("Qwen4 resident expert parity", .serialized)
struct Qwen4ResidentTests {
    private let experts = [248, 0, 42, 252, 38, 91, 5, 173]

    private func random(_ shape: [Int], _ seed: UInt64) -> MLXArray {
        MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(.bfloat16)
    }

    private func weights(_ width: Int, rows: Int, seed: UInt64) throws -> [MLXArray] {
        let raw = random([8, rows, width], seed)
        let (packed, scales, biases) = MLX.quantized(raw, groupSize: 64, bits: 3, mode: .affine)
        let parameters = [random([256, width], seed + 1), packed, scales, try #require(biases)]
        eval(parameters)
        return parameters
    }

    private func slot(_ rank: Int, _ projection: Int) -> Int {
        (7 - rank + 3 * projection) % 8
    }

    private func reference(_ x: MLXArray, ids: MLXArray, parameters: [MLXArray]) throws -> MLXArray {
        func project(_ input: MLXArray, _ projection: Int) throws -> MLXArray {
            let i = 4 * projection
            let slots = experts.indices.map { UInt32(slot($0, projection)) }
            let rotated = try #require(Qwen4DecodeMetal.rotate(input, ids: ids.asType(.uint32), pre: parameters[i]))
            return MLX.gatherQuantizedMM(
                rotated, parameters[i + 1], scales: parameters[i + 2], biases: parameters[i + 3],
                rhsIndices: MLXArray(slots, [1, 8]), transpose: true, groupSize: 64, bits: 3, mode: .affine, sortedIndices: false)
        }
        let input = x.reshaped(1, 1, 1, 1, 2048)
        let up = try project(input, 0)
        let gate = try project(input, 1)
        return try project(compiledSiluProduct(gate, up), 2).reshaped(1, 1, 8, 2048)
    }

    @Test("Missing projections never contribute before arrival and recombine in rank order")
    func twoPass() throws {
        let parameters = try weights(2048, rows: 512, seed: 761) + weights(2048, rows: 512, seed: 763)
            + weights(512, rows: 2048, seed: 765)
        let ids = MLXArray(experts.map(Int32.init), [1, 1, 8])
        for mask in [0, 1, 128, 42, 85, 254, 255] {
            let x = random([1, 1, 2048], 770 + UInt64(mask))
            let expected = try reference(x, ids: ids, parameters: parameters)
            var early = [UInt32](repeating: 0, count: 256)
            var late = early
            for (rank, id) in experts.enumerated() {
                for projection in 0 ..< 3 {
                    early[id] |= UInt32(slot(rank, projection) + 1) << (8 * projection)
                }
                if mask & (1 << rank) != 0 {
                    late[id] = early[id]
                    early[id] &= ~(255 << (8 * (rank % 3)))
                }
            }
            let batch = Qwen4Resident.first([x, ids, MLXArray(early)] + parameters)
            let first = batch[0]
            asyncEval(first)
            let second = Qwen4Resident.second([x, ids, MLXArray(late)] + parameters + [first])[0]
            let shouldClear = MLXArray(experts.indices.map { mask & (1 << $0) != 0 }).reshaped(1, 1, 8, 1)
            let partial = MLX.where(shouldClear, MLXArray.zeros(like: expected), expected)
            try check(first, partial)
            try check(second, expected)
        }
    }

    private func check(_ actual: MLXArray, _ expected: MLXArray) throws {
        try #require(actual.shape == expected.shape && actual.dtype == .bfloat16 && expected.dtype == .bfloat16)
        let diff = actual.view(dtype: .uint16) .!= expected.view(dtype: .uint16)
        #expect(diff.asType(.int32).sum().item(Int.self) == 0)
    }
}
