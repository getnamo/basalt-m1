import Foundation
import MLX

struct GaugeRoPEQuantizedRows {
    let wq: MLXArray
    let scales: MLXArray
    let biases: MLXArray?
    let bits: Int
    let groupSize: Int
}

struct GaugeRoPECodeBuffer {
    static let step = 256

    enum Track {
        case dense(MLXArray)
        case quantized(wq: MLXArray, scales: MLXArray, biases: MLXArray?, bits: Int, groupSize: Int)

        var storageDType: DType {
            switch self {
            case .dense(let array): array.dtype
            case .quantized(_, let scales, _, _, _): scales.dtype
            }
        }

        var capacity: Int {
            switch self {
            case .dense(let array): array.dim(0)
            case .quantized(let wq, _, _, _, _): wq.dim(0)
            }
        }

        func activeArrays(count: Int) -> [MLXArray] {
            switch self {
            case .dense(let array):
                return [array[0 ..< count]]
            case .quantized(let wq, let scales, let biases, _, _):
                return [wq[0 ..< count], scales[0 ..< count]] + (biases.map { [$0[0 ..< count]] } ?? [])
            }
        }

        func activeBytes(count: Int) -> Int {
            activeArrays(count: count).reduce(0) { $0 + $1.nbytes }
        }

        func decoded(count: Int) -> MLXArray {
            switch self {
            case .dense(let array):
                return array[0 ..< count].asType(.float32)
            case .quantized(let wq, let scales, let biases, let bits, let groupSize):
                return MLX.dequantized(
                    wq[0 ..< count], scales: scales[0 ..< count], biases: biases.map { $0[0 ..< count] },
                    groupSize: groupSize, bits: bits, mode: .affine
                ).asType(.float32)
            }
        }

        func scoreQueries(_ queries: MLXArray, count: Int) -> MLXArray {
            switch self {
            case .dense(let array):
                return matmul(queries, array[0 ..< count].T)
            case .quantized(let wq, let scales, let biases, let bits, let groupSize):
                return MLX.quantizedMM(
                    queries, wq[0 ..< count], scales: scales[0 ..< count], biases: biases.map { $0[0 ..< count] },
                    transpose: true, groupSize: groupSize, bits: bits, mode: .affine)
            }
        }

        func aggregate(_ weights: MLXArray, count: Int) -> MLXArray {
            switch self {
            case .dense(let array):
                return matmul(weights, array[0 ..< count])
            case .quantized(let wq, let scales, let biases, let bits, let groupSize):
                return MLX.quantizedMM(
                    weights, wq[0 ..< count], scales: scales[0 ..< count], biases: biases.map { $0[0 ..< count] },
                    transpose: false, groupSize: groupSize, bits: bits, mode: .affine)
            }
        }

        func trimmedCopy(count: Int) -> Track {
            switch self {
            case .dense(let array):
                return .dense(contiguous(array[0 ..< count]))
            case .quantized(let wq, let scales, let biases, let bits, let groupSize):
                return .quantized(
                    wq: contiguous(wq[0 ..< count]), scales: contiguous(scales[0 ..< count]),
                    biases: biases.map { contiguous($0[0 ..< count]) }, bits: bits, groupSize: groupSize)
            }
        }
    }

    private(set) var carrier: Track?
    private(set) var joint: Track?
    private(set) var count = 0

    var storageDType: DType? { joint?.storageDType ?? carrier?.storageDType }

    var activeBytes: Int {
        guard count > 0 else { return 0 }
        return (carrier?.activeBytes(count: count) ?? 0) + (joint?.activeBytes(count: count) ?? 0)
    }

    mutating func append(
        carrierDense: MLXArray?, carrierQuantized: GaugeRoPEQuantizedRows?,
        jointDense: MLXArray?, jointQuantized: GaugeRoPEQuantizedRows?
    ) {
        let length = jointDense?.dim(0) ?? jointQuantized?.wq.dim(0) ?? 0
        if let q = carrierQuantized {
            carrier = Self.writeQuantized(existing: carrier, incoming: q, count: count)
        } else if let d = carrierDense {
            carrier = Self.writeDense(existing: carrier, incoming: d, count: count)
        }
        if let q = jointQuantized {
            joint = Self.writeQuantized(existing: joint, incoming: q, count: count)
        } else if let d = jointDense {
            joint = Self.writeDense(existing: joint, incoming: d, count: count)
        }
        count += length
    }

    func scoreCarrier(_ qCar: MLXArray) -> MLXArray {
        guard let carrier, count > 0 else { return MLXArray.zeros([qCar.dim(0), 0], dtype: qCar.dtype) }
        return carrier.scoreQueries(qCar, count: count)
    }

    func scoreJoint(_ qRKV: MLXArray) -> MLXArray {
        guard let joint, count > 0 else { return MLXArray.zeros([qRKV.dim(0), 0], dtype: qRKV.dtype) }
        return joint.scoreQueries(qRKV, count: count)
    }

    func aggregateJoint(_ weights: MLXArray) -> MLXArray {
        guard let joint, count > 0 else { return MLXArray.zeros([weights.dim(0), 0], dtype: weights.dtype) }
        return joint.aggregate(weights, count: count)
    }

    func decodedCodes(carrierHeads: Int, rotaryDims: Int) -> GaugeRoPECodes {
        guard let carrier, let joint, count > 0 else {
            return GaugeRoPECodes(
                carrier: MLXArray.zeros([0, carrierHeads, rotaryDims], dtype: .float32),
                joint: MLXArray.zeros([0, 0], dtype: .float32))
        }
        let c = carrier.decoded(count: count).reshaped([count, carrierHeads, rotaryDims])
        let j = joint.decoded(count: count)
        return GaugeRoPECodes(carrier: c, joint: j)
    }

    func stateArrays() -> [MLXArray] {
        guard count > 0 else { return [] }
        return (carrier?.activeArrays(count: count) ?? []) + (joint?.activeArrays(count: count) ?? [])
    }

    func copy() -> GaugeRoPECodeBuffer {
        var copied = GaugeRoPECodeBuffer()
        guard count > 0 else { return copied }
        copied.carrier = carrier?.trimmedCopy(count: count)
        copied.joint = joint?.trimmedCopy(count: count)
        copied.count = count
        return copied
    }
}

extension GaugeRoPECodeBuffer {
    private static func alignedCapacity(for length: Int) -> Int {
        ((max(1, length) + step - 1) / step) * step
    }

    private static func writeDense(existing: Track?, incoming: MLXArray, count: Int) -> Track {
        let length = incoming.dim(0)
        let buffer: MLXArray
        if case .dense(let prev) = existing {
            if count + length > prev.dim(0) {
                let tail = MLXArray.zeros([alignedCapacity(for: length), incoming.dim(1)], dtype: incoming.dtype)
                buffer = concatenated([prev[0 ..< count], tail], axis: 0)
            } else {
                buffer = prev
            }
        } else {
            buffer = MLXArray.zeros([alignedCapacity(for: length), incoming.dim(1)], dtype: incoming.dtype)
        }
        buffer[count ..< (count + length)] = incoming
        return .dense(buffer)
    }

    private static func writeQuantized(existing: Track?, incoming: GaugeRoPEQuantizedRows, count: Int) -> Track {
        let length = incoming.wq.dim(0)
        let cap = alignedCapacity(for: length)
        let wqBuf: MLXArray
        let scBuf: MLXArray
        let biBuf: MLXArray?
        if case .quantized(let pwq, let psc, let pbi, _, _) = existing {
            if count + length > pwq.dim(0) {
                wqBuf = concatenated([pwq[0 ..< count], MLXArray.zeros([cap, incoming.wq.dim(1)], dtype: incoming.wq.dtype)], axis: 0)
                scBuf = concatenated([psc[0 ..< count], MLXArray.zeros([cap, incoming.scales.dim(1)], dtype: incoming.scales.dtype)], axis: 0)
                biBuf = incoming.biases.map { bi in
                    let base = pbi.map { $0[0 ..< count] } ?? MLXArray.zeros([count, bi.dim(1)], dtype: bi.dtype)
                    return concatenated([base, MLXArray.zeros([cap, bi.dim(1)], dtype: bi.dtype)], axis: 0)
                }
            } else {
                (wqBuf, scBuf, biBuf) = (pwq, psc, pbi)
            }
        } else {
            wqBuf = MLXArray.zeros([cap, incoming.wq.dim(1)], dtype: incoming.wq.dtype)
            scBuf = MLXArray.zeros([cap, incoming.scales.dim(1)], dtype: incoming.scales.dtype)
            biBuf = incoming.biases.map { MLXArray.zeros([cap, $0.dim(1)], dtype: $0.dtype) }
        }
        wqBuf[count ..< (count + length)] = incoming.wq
        scBuf[count ..< (count + length)] = incoming.scales
        if let incomingBiases = incoming.biases, let b = biBuf {
            b[count ..< (count + length)] = incomingBiases
        }
        return .quantized(wq: wqBuf, scales: scBuf, biases: biBuf, bits: incoming.bits, groupSize: incoming.groupSize)
    }
}
