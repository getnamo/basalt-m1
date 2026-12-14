import BasaltCore
import Foundation
import MLX

public struct NGramRowLocation: Sendable, Equatable {
    public let logicalShard: Int
    public let localRow: Int
    public let weightFileIndex: Int
    public let weightOffset: Int64
    public let scalesFileIndex: Int?
    public let scalesOffset: Int64?
    public let biasesFileIndex: Int?
    public let biasesOffset: Int64?
}

public struct NGramShardSpan: Sendable, Equatable {
    public let logicalShard: Int
    public let rowStart: Int
    public let rowCount: Int
    public let weightFileIndex: Int
    public let weightOffset: Int64
    public let scalesFileIndex: Int?
    public let scalesOffset: Int64?
    public let biasesFileIndex: Int?
    public let biasesOffset: Int64?
}

public struct NGramTableIndex: Sendable, Equatable {
    public let tablePrefix: String
    public let totalRows: Int
    public let embedDim: Int
    public let weightCols: Int
    public let groupCount: Int
    public let weightDType: DType
    public let scalesDType: DType?
    public let biasesDType: DType?
    public let quantization: NGramQuantization?
    public let rowWeightBytes: Int
    public let rowScalesBytes: Int
    public let rowBiasesBytes: Int
    public let shards: [NGramShardSpan]
    public var fp8Scale: Float?
    public var ggmlType: GGMLType?

    public var rowTotalBytes: Int { rowWeightBytes + rowScalesBytes + rowBiasesBytes }
    public var outputDType: DType { (fp8Scale != nil || ggmlType != nil) ? .bfloat16 : (scalesDType ?? weightDType) }

    public func locate(row idx: Int) throws(BasaltError) -> NGramRowLocation {
        guard idx >= 0, idx < totalRows else {
            throw .inferenceError("ngram row store: index \(idx) out of bounds 0..<\(totalRows)")
        }
        var low = 0
        var high = shards.count - 1
        while low <= high {
            let mid = low + (high - low) / 2
            let shard = shards[mid]
            if idx < shard.rowStart {
                high = mid - 1
            } else if idx >= shard.rowStart + shard.rowCount {
                low = mid + 1
            } else {
                return try makeLocation(shard: shard, row: idx)
            }
        }
        throw .inferenceError("ngram row store: index \(idx) did not map to any shard")
    }

    private func makeLocation(shard: NGramShardSpan, row idx: Int) throws(BasaltError) -> NGramRowLocation {
        let localRow = idx - shard.rowStart
        let weightOffset = try Self.checkedOffset(base: shard.weightOffset, row: localRow, stride: rowWeightBytes)
        let scalesOffset: Int64? = if let base = shard.scalesOffset {
            try Self.checkedOffset(base: base, row: localRow, stride: rowScalesBytes)
        } else {
            nil
        }
        let biasesOffset: Int64? = if let base = shard.biasesOffset {
            try Self.checkedOffset(base: base, row: localRow, stride: rowBiasesBytes)
        } else {
            nil
        }
        return NGramRowLocation(
            logicalShard: shard.logicalShard,
            localRow: localRow,
            weightFileIndex: shard.weightFileIndex,
            weightOffset: weightOffset,
            scalesFileIndex: shard.scalesFileIndex,
            scalesOffset: scalesOffset,
            biasesFileIndex: shard.biasesFileIndex,
            biasesOffset: biasesOffset
        )
    }

    static func checkedOffset(base: Int64, row: Int, stride: Int) throws(BasaltError) -> Int64 {
        let (delta, mulOverflow) = Int64(row).multipliedReportingOverflow(by: Int64(stride))
        let (offset, addOverflow) = base.addingReportingOverflow(delta)
        guard !mulOverflow, !addOverflow, offset >= 0 else {
            throw .inferenceError("ngram row store: byte offset overflow for row \(row)")
        }
        return offset
    }
}

struct NGramRowLRUCache: Sendable {
    private struct Node: Sendable {
        var rowID: Int
        var prev: Int
        var next: Int
    }

    let capacity: Int
    let rowBytes: Int
    private var slotOf: [Int: Int] = [:]
    private var nodes: [Node] = []
    private var storage: [UInt8] = []
    private var head = -1
    private var tail = -1

    init(capacity: Int, rowBytes: Int) {
        self.capacity = max(0, capacity)
        self.rowBytes = max(1, rowBytes)
    }

    var count: Int { nodes.count }

    mutating func touch(_ rowID: Int) -> Int? {
        guard let slot = slotOf[rowID] else { return nil }
        moveToFront(slot)
        return slot
    }

    func copyBytes(fromSlot slot: Int, into destination: UnsafeMutableRawPointer) {
        let start = slot * rowBytes
        storage.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            destination.copyMemory(from: base + start, byteCount: rowBytes)
        }
    }

    mutating func store(rowID: Int, from source: UnsafeRawPointer) -> Bool {
        guard capacity > 0 else { return false }
        if let existing = slotOf[rowID] {
            writeBytes(from: source, intoSlot: existing)
            moveToFront(existing)
            return false
        }
        if nodes.count < capacity {
            let slot = nodes.count
            nodes.append(Node(rowID: rowID, prev: -1, next: -1))
            storage.append(contentsOf: repeatElement(UInt8(0), count: rowBytes))
            writeBytes(from: source, intoSlot: slot)
            slotOf[rowID] = slot
            attachFront(slot)
            return false
        }
        let slot = tail
        let evicted = nodes[slot].rowID
        slotOf.removeValue(forKey: evicted)
        detach(slot)
        nodes[slot].rowID = rowID
        writeBytes(from: source, intoSlot: slot)
        slotOf[rowID] = slot
        attachFront(slot)
        return true
    }

    private mutating func writeBytes(from source: UnsafeRawPointer, intoSlot slot: Int) {
        let start = slot * rowBytes
        storage.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            (base + start).copyMemory(from: source, byteCount: rowBytes)
        }
    }

    private mutating func moveToFront(_ slot: Int) {
        guard slot != head else { return }
        detach(slot)
        attachFront(slot)
    }

    private mutating func detach(_ slot: Int) {
        let prev = nodes[slot].prev
        let next = nodes[slot].next
        if prev != -1 { nodes[prev].next = next } else { head = next }
        if next != -1 { nodes[next].prev = prev } else { tail = prev }
        nodes[slot].prev = -1
        nodes[slot].next = -1
    }

    private mutating func attachFront(_ slot: Int) {
        nodes[slot].prev = -1
        nodes[slot].next = head
        if head != -1 { nodes[head].prev = slot } else { tail = slot }
        head = slot
    }
}

extension NGramRowStore {
    fileprivate struct RawShardRecord {
        let logicalShard: Int
        let rowCount: Int
        let weightCols: Int
        let weightDType: DType
        let weightFileIndex: Int
        let weightOffset: Int64
        let groupCount: Int
        let scalesDType: DType?
        let scalesFileIndex: Int?
        let scalesOffset: Int64?
        let biasesDType: DType?
        let biasesFileIndex: Int?
        let biasesOffset: Int64?
    }

    static func buildIndex(
        from shards: [SafetensorsShard],
        config: NGramRowStoreConfig
    ) throws(BasaltError) -> NGramTableIndex {
        let prefix = try resolvePrefix(in: shards, explicit: config.tablePrefix)
        let rawRecords = try collectShardRecords(in: shards, prefix: prefix)
        guard !rawRecords.isEmpty else {
            throw .inferenceError("ngram row store: no shards found for prefix '\(prefix)'")
        }
        let sorted = rawRecords.sorted { $0.logicalShard < $1.logicalShard }
        let first = sorted[0]
        let (quant, embedDim) = try resolveQuantization(first: first, override: config.quantization, shards: shards, prefix: prefix)
        var spans: [NGramShardSpan] = []
        spans.reserveCapacity(sorted.count)
        var runningRows = 0

        for (expectedIdx, rec) in sorted.enumerated() {
            guard rec.logicalShard == expectedIdx else {
                throw .inferenceError("ngram row store: missing logical shard \(expectedIdx) (found \(rec.logicalShard))")
            }
            guard rec.weightCols == first.weightCols,
                  rec.weightDType == first.weightDType,
                  rec.groupCount == first.groupCount,
                  rec.scalesDType == first.scalesDType,
                  rec.biasesDType == first.biasesDType else {
                throw .inferenceError("ngram row store: shard \(rec.logicalShard) schema disagrees with shard 0")
            }
            let (nextRows, rowOverflow) = runningRows.addingReportingOverflow(rec.rowCount)
            guard !rowOverflow else {
                throw .inferenceError("ngram row store: total row count overflow")
            }
            spans.append(NGramShardSpan(
                logicalShard: rec.logicalShard, rowStart: runningRows, rowCount: rec.rowCount,
                weightFileIndex: rec.weightFileIndex, weightOffset: rec.weightOffset,
                scalesFileIndex: rec.scalesFileIndex, scalesOffset: rec.scalesOffset,
                biasesFileIndex: rec.biasesFileIndex, biasesOffset: rec.biasesOffset
            ))
            runningRows = nextRows
        }
        return try assembleTableIndex(prefix: prefix, totalRows: runningRows, embedDim: embedDim, first: first, quant: quant, spans: spans)
    }

    private static func assembleTableIndex(
        prefix: String,
        totalRows: Int,
        embedDim: Int,
        first: RawShardRecord,
        quant: NGramQuantization?,
        spans: [NGramShardSpan]
    ) throws(BasaltError) -> NGramTableIndex {
        let (rowWeight, ovW) = first.weightCols.multipliedReportingOverflow(by: first.weightDType.size)
        let scalesPair = first.scalesDType.map { first.groupCount.multipliedReportingOverflow(by: $0.size) } ?? (partialValue: 0, overflow: false)
        let biasesPair = first.biasesDType.map { first.groupCount.multipliedReportingOverflow(by: $0.size) } ?? (partialValue: 0, overflow: false)
        guard !ovW, !scalesPair.overflow, !biasesPair.overflow else {
            throw .inferenceError("ngram row store: row byte stride overflow")
        }
        return NGramTableIndex(
            tablePrefix: prefix, totalRows: totalRows, embedDim: embedDim,
            weightCols: first.weightCols, groupCount: first.groupCount,
            weightDType: first.weightDType, scalesDType: first.scalesDType, biasesDType: first.biasesDType,
            quantization: quant, rowWeightBytes: rowWeight, rowScalesBytes: scalesPair.partialValue,
            rowBiasesBytes: biasesPair.partialValue, shards: spans
        )
    }

    private static func resolvePrefix(in shards: [SafetensorsShard], explicit: String?) throws(BasaltError) -> String {
        if let explicit, !explicit.isEmpty {
            return explicit.hasSuffix(".") ? String(explicit.dropLast()) : explicit
        }
        let legacyMarker = ModelFitAnalyzer.ssdResidentPLEKeyMarker
        let baseMarker = ModelFitAnalyzer.ssdResidentPLEBaseMarker
        for shard in shards {
            for key in shard.entries.keys.sorted() where key.hasSuffix(".weight") && ModelFitAnalyzer.isSSDResidentPLEKey(key) {
                if let range = key.range(of: legacyMarker) {
                    return String(key[..<range.upperBound].dropLast())
                }
                if let range = key.range(of: baseMarker) {
                    return String(key[..<range.upperBound].dropLast())
                }
            }
        }
        throw .inferenceError("ngram row store: no '\(baseMarker)*' weight tensors found in shards")
    }

    private static func collectShardRecords(
        in shards: [SafetensorsShard],
        prefix: String
    ) throws(BasaltError) -> [RawShardRecord] {
        let keyPrefix = prefix + "."
        var tensorFile: [String: Int] = [:]
        for (fileIndex, shard) in shards.enumerated() {
            for key in shard.entries.keys where key.hasPrefix(keyPrefix) || key == "\(prefix).weight" || key == "\(prefix).scales" || key == "\(prefix).biases" || key == "\(prefix).global_scale" {
                guard tensorFile[key] == nil else {
                    throw .inferenceError("ngram row store: duplicate tensor key '\(key)'")
                }
                tensorFile[key] = fileIndex
            }
        }
        var records: [RawShardRecord] = []
        for key in tensorFile.keys.sorted() where key.hasSuffix(".weight") {
            let baseKey = String(key.dropLast(".weight".count))
            guard let logicalShard = parseLogicalShardIndex(baseKey: baseKey, prefix: prefix, keyPrefix: keyPrefix),
                  logicalShard >= 0 else { continue }
            records.append(try parseShardRecord(
                shards: shards, tensorFile: tensorFile, logicalShard: logicalShard, baseKey: baseKey
            ))
        }
        return records
    }

    private static func parseLogicalShardIndex(baseKey: String, prefix: String, keyPrefix: String) -> Int? {
        if baseKey == prefix { return 0 }
        guard baseKey.hasPrefix(keyPrefix) else { return nil }
        let tail = baseKey.dropFirst(keyPrefix.count)
        if tail.hasPrefix("shard_") {
            return Int(tail.dropFirst("shard_".count))
        }
        if tail.hasPrefix("shards.") {
            return Int(tail.dropFirst("shards.".count))
        }
        return Int(tail)
    }
}

extension NGramRowStore {
    private static func parseShardRecord(
        shards: [SafetensorsShard],
        tensorFile: [String: Int],
        logicalShard: Int,
        baseKey: String
    ) throws(BasaltError) -> RawShardRecord {
        if tensorFile["\(baseKey).global_scale"] != nil {
            throw .inferenceError("ngram row store: nvfp4 global_scale on '\(baseKey)' is not supported for SSD-resident PLE tables")
        }
        let weightKey = "\(baseKey).weight"
        let weightFile = tensorFile[weightKey]!
        let weight = try parseTensor2D(shard: shards[weightFile], key: weightKey)
        let scalesKey = "\(baseKey).scales"
        let scalesFile = tensorFile[scalesKey]
        let scales = if let scalesFile { try parseTensor2D(shard: shards[scalesFile], key: scalesKey) } else { nil as (rows: Int, cols: Int, dtype: DType, offset: Int64)? }
        let biasesKey = "\(baseKey).biases"
        let biasesFile = tensorFile[biasesKey]
        let biases = if let biasesFile { try parseTensor2D(shard: shards[biasesFile], key: biasesKey) } else { nil as (rows: Int, cols: Int, dtype: DType, offset: Int64)? }
        if let scales, scales.rows != weight.rows {
            throw .inferenceError("ngram row store: shard \(logicalShard) scales row count \(scales.rows) != weight rows \(weight.rows)")
        }
        if let biases {
            guard let scales, biases.rows == scales.rows, biases.cols == scales.cols, biases.dtype == scales.dtype else {
                throw .inferenceError("ngram row store: shard \(logicalShard) biases shape/dtype disagree with scales")
            }
        }
        return RawShardRecord(
            logicalShard: logicalShard, rowCount: weight.rows,
            weightCols: weight.cols, weightDType: weight.dtype, weightFileIndex: weightFile, weightOffset: weight.offset,
            groupCount: scales?.cols ?? 0, scalesDType: scales?.dtype, scalesFileIndex: scalesFile, scalesOffset: scales?.offset,
            biasesDType: biases?.dtype, biasesFileIndex: biasesFile, biasesOffset: biases?.offset
        )
    }

    private static func parseTensor2D(
        shard: SafetensorsShard,
        key: String
    ) throws(BasaltError) -> (rows: Int, cols: Int, dtype: DType, offset: Int64) {
        guard let entry = shard.entries[key] as? [String: Any],
              let dtypeName = entry["dtype"] as? String,
              let dtype = parseDType(dtypeName),
              let shape = entry["shape"] as? [Int], shape.count == 2,
              shape[0] > 0, shape[1] > 0,
              let span = shard.span(of: key) else {
            throw .inferenceError("ngram row store: invalid 2D tensor metadata for \(key)")
        }
        let (elements, ov1) = Int64(shape[0]).multipliedReportingOverflow(by: Int64(shape[1]))
        let (expectedBytes, ov2) = elements.multipliedReportingOverflow(by: Int64(dtype.size))
        guard !ov1, !ov2, span.length == expectedBytes else {
            throw .inferenceError("ngram row store: byte length mismatch for \(key)")
        }
        return (shape[0], shape[1], dtype, span.offset)
    }

    private static func parseDType(_ name: String) -> DType? {
        switch name {
        case "U32": .uint32
        case "U8": .uint8
        case "BF16": .bfloat16
        case "F16": .float16
        case "F32": .float32
        default: nil
        }
    }
}

extension NGramRowStore {
    private static func resolveQuantization(
        first: RawShardRecord,
        override: NGramQuantization?,
        shards: [SafetensorsShard],
        prefix: String
    ) throws(BasaltError) -> (NGramQuantization?, Int) {
        guard first.scalesDType != nil else {
            guard first.weightDType == .bfloat16 || first.weightDType == .float16 || first.weightDType == .float32 else {
                throw .inferenceError("ngram row store: unquantized weight dtype \(first.weightDType) is unsupported")
            }
            return (nil, first.weightCols)
        }
        guard first.weightDType == .uint32 else {
            throw .inferenceError("ngram row store: quantized table weight dtype must be U32")
        }
        let quant: NGramQuantization
        if let override {
            quant = override
        } else if let fromConfig = try inferQuantizationFromConfig(shards: shards, prefix: prefix, first: first) {
            quant = fromConfig
        } else if let fromGeometry = try inferQuantizationFromGeometry(first: first) {
            quant = fromGeometry
        } else {
            quant = .affine4g32
        }
        return try validateQuantization(quant, first: first)
    }

    private static func validateQuantization(
        _ quant: NGramQuantization,
        first: RawShardRecord
    ) throws(BasaltError) -> (NGramQuantization, Int) {
        guard quant.mode != .nvfp4 else {
            throw .inferenceError("ngram row store: nvfp4 quantization is not supported for SSD-resident PLE tables")
        }
        guard quant.groupSize > 0, quant.bits > 0, quant.bits <= 8 else {
            throw .inferenceError("ngram row store: invalid quantization bits=\(quant.bits) groupSize=\(quant.groupSize)")
        }
        let (embedDim, ovDim) = first.groupCount.multipliedReportingOverflow(by: quant.groupSize)
        let (totalBits, ovBits) = embedDim.multipliedReportingOverflow(by: quant.bits)
        guard !ovDim, !ovBits, embedDim > 0, totalBits % 32 == 0, totalBits / 32 == first.weightCols else {
            throw .inferenceError("ngram row store: packed cols \(first.weightCols) disagree with quantization \(quant.bits)-bit g\(quant.groupSize)")
        }
        return (quant, embedDim)
    }

    private static func inferQuantizationFromConfig(
        shards: [SafetensorsShard],
        prefix: String,
        first: RawShardRecord
    ) throws(BasaltError) -> NGramQuantization? {
        guard let dir = shards.first?.url.deletingLastPathComponent(),
              let data = try? Data(contentsOf: dir.appending(component: "config.json")),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let quant = (json["quantization"] as? [String: Any]) ?? (json["quantization_config"] as? [String: Any]) else {
            return nil
        }
        let entry = candidateQuantizationKeys(for: prefix)
            .lazy.compactMap { quant[$0] as? [String: Any] }
            .first ?? quant
        guard let bits = entry["bits"] as? Int ?? quant["bits"] as? Int,
              let groupSize = entry["group_size"] as? Int ?? quant["group_size"] as? Int else {
            return nil
        }
        let rawMode = (entry["mode"] as? String ?? quant["mode"] as? String ?? "affine").lowercased()
        let mode: QuantizationMode
        switch rawMode {
        case "affine": mode = .affine
        case "mxfp4": mode = .mxfp4
        case "mxfp8": mode = .mxfp8
        case "nvfp4":
            throw .inferenceError("ngram row store: nvfp4 quantization is not supported for SSD-resident PLE tables")
        default:
            throw .inferenceError("ngram row store: unsupported quantization mode '\(rawMode)' for SSD-resident PLE tables")
        }
        let candidate = NGramQuantization(groupSize: groupSize, bits: bits, mode: mode)
        return (try? validateQuantization(candidate, first: first))?.0
    }

    private static func candidateQuantizationKeys(for prefix: String) -> [String] {
        var bare = prefix
        for stripped in ["model.language_model.", "language_model.model.", "language_model.", "model."] {
            if bare.hasPrefix(stripped) {
                bare = String(bare.dropFirst(stripped.count))
                break
            }
        }
        var bases = [prefix, bare, "model.\(bare)", "model.language_model.\(bare)", "language_model.\(bare)"]
        if prefix.hasSuffix(".shards") {
            let trimmed = String(prefix.dropLast(".shards".count))
            bases.append(trimmed)
        }
        var keys: [String] = []
        for base in bases {
            keys.append("\(base).0")
            keys.append("\(base).shards.0")
            keys.append("\(base).shard_0")
            keys.append(base)
        }
        return keys
    }

    private static func inferQuantizationFromGeometry(first: RawShardRecord) throws(BasaltError) -> NGramQuantization? {
        let totalBits = first.weightCols * 32
        guard first.groupCount > 0, totalBits % first.groupCount == 0 else { return nil }
        let product = totalBits / first.groupCount
        if first.biasesDType == nil && first.scalesDType == .uint8 {
            if product == 64 {
                throw .inferenceError("ngram row store: nvfp4 quantization is not supported for SSD-resident PLE tables")
            }
            if product == 128 { return NGramQuantization(groupSize: 32, bits: 4, mode: .mxfp4) }
            if product == 256 { return NGramQuantization(groupSize: 32, bits: 8, mode: .mxfp8) }
        }
        let candidates: [(product: Int, groupSize: Int, bits: Int)] = [
            (192, 64, 3), (256, 64, 4), (128, 32, 4),
            (512, 64, 8), (384, 64, 6), (320, 64, 5),
            (96, 32, 3), (64, 32, 2), (256, 32, 8),
            (192, 32, 6), (160, 32, 5), (128, 64, 2),
            (1024, 128, 8), (768, 128, 6), (640, 128, 5),
            (512, 128, 4), (384, 128, 3), (256, 128, 2),
        ]
        if let match = candidates.first(where: { $0.product == product }) {
            return NGramQuantization(groupSize: match.groupSize, bits: match.bits, mode: .affine)
        }
        return nil
    }
}
