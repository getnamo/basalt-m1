import Foundation

public struct GGUFQ4RepackedTensor: Sendable, Equatable {
    public let rows: Int
    public let columns: Int
    public let weights: [UInt32]
    public let scales: [Float16]
    public let biases: [Float16]

    public init(rows: Int, columns: Int, weights: [UInt32], scales: [Float16], biases: [Float16]) {
        self.rows = rows
        self.columns = columns
        self.weights = weights
        self.scales = scales
        self.biases = biases
    }
}

public enum GGUFQ4Repacker {
    public static let bits = 4
    public static let groupSize = 32
    public static let blockBytes = 18

    public static func repack(_ data: Data, rows: Int, columns: Int) throws(BasaltError) -> GGUFQ4RepackedTensor {
        try repack(data.bytes, rows: rows, columns: columns)
    }

    public static func repack(_ raw: RawSpan, rows: Int, columns: Int) throws(BasaltError) -> GGUFQ4RepackedTensor {
        let totalBlocks = try validatedBlockCount(rows: rows, columns: columns, byteCount: raw.byteCount)
        var weights: [UInt32] = []
        weights.reserveCapacity(totalBlocks * 4)
        var scales: [Float16] = []
        scales.reserveCapacity(totalBlocks)
        var biases: [Float16] = []
        biases.reserveCapacity(totalBlocks)
        for blockIndex in 0 ..< totalBlocks {
            let base = blockIndex * blockBytes
            let d = Float16(bitPattern: UInt16(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: base, as: UInt16.self)))
            let bias = d == 0 ? Float16(0) : Float16(-8.0) * d
            var w0: UInt32 = 0
            var w1: UInt32 = 0
            var w2: UInt32 = 0
            var w3: UInt32 = 0
            for i in 0 ..< 8 {
                let bLo = UInt32(raw[base + 2 + i])
                let bHi = UInt32(raw[base + 10 + i])
                let shift = UInt32(4 * i)
                w0 |= (bLo & 0x0f) << shift
                w1 |= (bHi & 0x0f) << shift
                w2 |= (bLo >> 4) << shift
                w3 |= (bHi >> 4) << shift
            }
            weights.append(w0)
            weights.append(w1)
            weights.append(w2)
            weights.append(w3)
            scales.append(d)
            biases.append(bias)
        }
        return GGUFQ4RepackedTensor(rows: rows, columns: columns, weights: weights, scales: scales, biases: biases)
    }

    private static func validatedBlockCount(rows: Int, columns: Int, byteCount: Int) throws(BasaltError) -> Int {
        guard rows > 0, columns > 0, columns.isMultiple(of: groupSize) else {
            throw .invalidRequestStructure(details: "Q4_0 repack requires positive rows and columns multiple of 32, got [\(rows), \(columns)]")
        }
        let blocksPerRow = columns / groupSize
        let (totalBlocks, blocksOverflow) = rows.multipliedReportingOverflow(by: blocksPerRow)
        guard !blocksOverflow else {
            throw .invalidRequestStructure(details: "Q4_0 repack dimensions overflow")
        }
        let (expectedBytes, bytesOverflow) = totalBlocks.multipliedReportingOverflow(by: blockBytes)
        guard !bytesOverflow, byteCount == expectedBytes else {
            throw .invalidRequestStructure(details: "Q4_0 repack byte count mismatch: got \(byteCount), expected \(expectedBytes)")
        }
        return totalBlocks
    }
}
