import Foundation

struct VocabQuantizedTableLocation: Sendable {
    let name: String
    let weightShardURL: URL
    let weightOffset: Int
    let packedCols: Int
    let scales: VocabTensorLocation
    let biases: VocabTensorLocation
    let rows: Int
    let cols: Int
    let bits: Int
    let groupSize: Int

    var weightRowStride: Int { packedCols * 4 }
}

enum VocabHealTableLocation: Sendable {
    case dense(VocabTensorLocation)
    case quantizedAffine(VocabQuantizedTableLocation)

    var name: String {
        switch self {
        case .dense(let loc): loc.name
        case .quantizedAffine(let loc): loc.name
        }
    }

    var rows: Int {
        switch self {
        case .dense(let loc): loc.rows
        case .quantizedAffine(let loc): loc.rows
        }
    }

    var cols: Int {
        switch self {
        case .dense(let loc): loc.cols
        case .quantizedAffine(let loc): loc.cols
        }
    }

    var dtypeLabel: String {
        switch self {
        case .dense(let loc): loc.dtype.rawValue
        case .quantizedAffine(let loc): "Q\(loc.bits)"
        }
    }
}

struct VocabShardPatch: Sendable {
    let shardURL: URL
    let offset: Int
    let bytes: Data
}

enum VocabHealSafetensorsIO {
    static func locate(in directory: URL) throws(BasaltError) -> (embed: VocabHealTableLocation, head: VocabHealTableLocation?) {
        let keyToShard = try VocabSafetensorsLocator.discoverTensorShards(in: directory)
        let names = Array(keyToShard.keys)
        let config = ModelCache.config(at: directory)
        guard let embedKey = VocabSafetensorsLocator.pickKey(from: names, suffixes: VocabSafetensorsLocator.embedSuffixes, exactFallback: []),
              let embedShard = keyToShard[embedKey] else {
            throw .modelConfigurationInvalid(
                path: directory.path,
                reason: "no embedding weight tensor (embed_tokens.weight / tok_embeddings.weight / shared.weight) found in safetensors shards"
            )
        }
        let embed = try parseTable(name: embedKey, shard: embedShard, keyToShard: keyToShard, config: config)
        let headKey = VocabSafetensorsLocator.pickKey(
            from: names, suffixes: VocabSafetensorsLocator.headSuffixes, exactFallback: VocabSafetensorsLocator.headExactNames
        )
        var head: VocabHealTableLocation?
        if let headKey, headKey != embedKey, let headShard = keyToShard[headKey] {
            head = try parseTable(name: headKey, shard: headShard, keyToShard: keyToShard, config: config)
        }
        return (embed, head)
    }

    static func rowReader(
        location: VocabHealTableLocation,
        shardCache: inout [URL: Data]
    ) throws(BasaltError) -> VocabRowReader {
        switch location {
        case .dense(let loc):
            let data = try cachedShard(loc.shardURL, cache: &shardCache)
            return .dense(location: loc, data: data)
        case .quantizedAffine(let loc):
            let wData = try cachedShard(loc.weightShardURL, cache: &shardCache)
            let sData = try cachedShard(loc.scales.shardURL, cache: &shardCache)
            let bData = try cachedShard(loc.biases.shardURL, cache: &shardCache)
            return .quantizedAffine(location: loc, weightData: wData, scalesData: sData, biasesData: bData)
        }
    }

    static func scanNorms(
        location: VocabHealTableLocation,
        shardCache: inout [URL: Data]
    ) throws(BasaltError) -> VocabNormScan {
        switch location {
        case .dense(let loc):
            let data = try cachedShard(loc.shardURL, cache: &shardCache)
            return VocabRowMath.scanAllNorms(raw: data.bytes, location: loc)
        case .quantizedAffine(let loc):
            let wData = try cachedShard(loc.weightShardURL, cache: &shardCache)
            let sData = try cachedShard(loc.scales.shardURL, cache: &shardCache)
            let bData = try cachedShard(loc.biases.shardURL, cache: &shardCache)
            return VocabQuantizedIO.scanNorms(loc: loc, wRaw: wData.bytes, sRaw: sData.bytes, bRaw: bData.bytes)
        }
    }

    static func decodeRow(
        location: VocabHealTableLocation,
        row: Int,
        shardCache: inout [URL: Data]
    ) throws(BasaltError) -> [Float] {
        switch location {
        case .dense(let loc):
            let data = try cachedShard(loc.shardURL, cache: &shardCache)
            return decodeDenseRow(raw: data.bytes, row: row, location: loc)
        case .quantizedAffine(let loc):
            let wData = try cachedShard(loc.weightShardURL, cache: &shardCache)
            let sData = try cachedShard(loc.scales.shardURL, cache: &shardCache)
            let bData = try cachedShard(loc.biases.shardURL, cache: &shardCache)
            return VocabQuantizedIO.decodeRow(loc: loc, row: row, wRaw: wData.bytes, sRaw: sData.bytes, bRaw: bData.bytes)
        }
    }

    static func encodeRowPatches(
        location: VocabHealTableLocation,
        row: Int,
        values: [Float]
    ) -> (decodedBack: [Float], patches: [VocabShardPatch]) {
        switch location {
        case .dense(let loc):
            let bytes = VocabRowCodec.encodeDenseRow(values, dtype: loc.dtype)
            let decoded = VocabRowCodec.decodeDenseBytes(bytes.bytes, cols: loc.cols, dtype: loc.dtype)
            let patch = VocabShardPatch(shardURL: loc.shardURL, offset: loc.byteOffset + row * loc.rowStride, bytes: bytes)
            return (decoded, [patch])
        case .quantizedAffine(let loc):
            return VocabRowCodec.encodeQuantizedRow(values, row: row, location: loc)
        }
    }

    static func writeOutputPack(
        source: URL,
        output: URL,
        patches: [VocabShardPatch],
        renames: [VocabResolvedRename]
    ) throws(BasaltError) {
        try VocabPackWriter.write(source: source, output: output, patches: patches, renames: renames)
    }

    private static func cachedShard(_ url: URL, cache: inout [URL: Data]) throws(BasaltError) -> Data {
        if let existing = cache[url] { return existing }
        let mapped = try VocabAuditCore.mapShard(url)
        cache[url] = mapped
        return mapped
    }

    private static func parseTable(
        name: String,
        shard: URL,
        keyToShard: [String: URL],
        config: [String: Any]?
    ) throws(BasaltError) -> VocabHealTableLocation {
        let header = try VocabSafetensorsLocator.readHeader(at: shard)
        guard let entry = header.entries[name] as? [String: Any],
              let dtypeName = entry["dtype"] as? String else {
            throw .weightsCorrupted(path: shard.path, reason: "tensor '\(name)' missing or malformed in shard header")
        }
        if dtypeName == "U32" {
            return .quantizedAffine(try VocabQuantizedIO.parse(name: name, shard: shard, keyToShard: keyToShard, config: config))
        }
        return .dense(try VocabSafetensorsLocator.parseTensorLocation(name: name, in: shard))
    }

    private static func decodeDenseRow(raw: RawSpan, row: Int, location: VocabTensorLocation) -> [Float] {
        let start = location.byteOffset + row * location.rowStride
        let rowSpan = raw.extracting(start ..< start + location.rowStride)
        var out = [Float](repeating: 0, count: location.cols)
        for col in 0 ..< location.cols {
            out[col] = VocabRowMath.element(rowSpan, index: col, dtype: location.dtype)
        }
        return out
    }
}

enum VocabQuantizedIO {
    static func parse(
        name: String,
        shard: URL,
        keyToShard: [String: URL],
        config: [String: Any]?
    ) throws(BasaltError) -> VocabQuantizedTableLocation {
        let header = try VocabSafetensorsLocator.readHeader(at: shard)
        guard name.hasSuffix(".weight"),
              let entry = header.entries[name] as? [String: Any],
              let shape = entry["shape"] as? [Int], shape.count == 2, shape[0] > 0, shape[1] > 0,
              let offsets = entry["data_offsets"] as? [Int], offsets.count == 2 else {
            throw .weightsCorrupted(path: shard.path, reason: "malformed quantized tensor '\(name)'")
        }
        let prefix = String(name.dropLast(".weight".count))
        guard let scalesShard = keyToShard[prefix + ".scales"],
              let biasesShard = keyToShard[prefix + ".biases"] else {
            throw .modelConfigurationInvalid(
                path: shard.path,
                reason: "tensor '\(name)' has U32 dtype without matching affine .scales and .biases tensors"
            )
        }
        let scales = try VocabSafetensorsLocator.parseTensorLocation(name: prefix + ".scales", in: scalesShard)
        let biases = try VocabSafetensorsLocator.parseTensorLocation(name: prefix + ".biases", in: biasesShard)
        guard scales.rows == shape[0], biases.rows == shape[0], biases.cols == scales.cols else {
            throw .weightsCorrupted(path: shard.path, reason: "quantized '\(name)' scales/biases shapes disagree")
        }
        let groupSize = resolveGroupSize(layerPrefix: prefix, config: config)
        let (hidden, hiddenOverflow) = scales.cols.multipliedReportingOverflow(by: groupSize)
        let packedCols = shape[1]
        let (packedBits, bitsOverflow) = packedCols.multipliedReportingOverflow(by: 32)
        guard !hiddenOverflow, !bitsOverflow, hidden > 0, packedBits % hidden == 0 else {
            throw .weightsCorrupted(path: shard.path, reason: "quantized '\(name)' packed width \(packedCols) incompatible with group_size \(groupSize)")
        }
        let bits = packedBits / hidden
        guard [2, 3, 4, 6, 8].contains(bits) else {
            throw .modelConfigurationInvalid(path: shard.path, reason: "unsupported affine bit width \(bits) for '\(name)'")
        }
        let check = VocabSafetensorsLocator.SpanCheckInput(
            name: name, rows: shape[0], cols: packedCols, elemBytes: 4,
            begin: offsets[0], end: offsets[1], payloadStart: header.payloadStart,
            fileSize: header.fileSize, path: shard.path
        )
        let span = try VocabSafetensorsLocator.validatedSpan(check)
        return VocabQuantizedTableLocation(
            name: name, weightShardURL: shard, weightOffset: span.offset, packedCols: packedCols,
            scales: scales, biases: biases, rows: shape[0], cols: hidden, bits: bits, groupSize: groupSize
        )
    }

    private static func resolveGroupSize(layerPrefix: String, config: [String: Any]?) -> Int {
        guard let config else { return 64 }
        let sources: [[String: Any]] = [config] + ((config["text_config"] as? [String: Any]).map { [$0] } ?? [])
        let candidates = bidirectionalLayerKeys(layerPrefix)
        for source in sources {
            for key in ["quantization", "quantization_config"] {
                guard let quant = source[key] as? [String: Any] else { continue }
                for candidate in candidates {
                    if let layer = quant[candidate] as? [String: Any],
                       let g = VocabAuditMetadata.strictInt(layer["group_size"]), g > 0 {
                        return g
                    }
                }
            }
        }
        for source in sources {
            for key in ["quantization", "quantization_config"] {
                guard let quant = source[key] as? [String: Any] else { continue }
                if let g = VocabAuditMetadata.strictInt(quant["group_size"]), g > 0 {
                    return g
                }
            }
        }
        return 64
    }

    private static func bidirectionalLayerKeys(_ prefix: String) -> [String] {
        let lmPrefix = "language_model."
        if prefix.hasPrefix(lmPrefix) {
            return [prefix, String(prefix.dropFirst(lmPrefix.count))]
        }
        return [prefix, lmPrefix + prefix]
    }

    static func scanNorms(
        loc: VocabQuantizedTableLocation,
        wRaw: RawSpan,
        sRaw: RawSpan,
        bRaw: RawSpan
    ) -> VocabNormScan {
        var norms = [Double](repeating: 0, count: loc.rows)
        var finite = [Bool](repeating: true, count: loc.rows)
        for row in 0 ..< loc.rows {
            let decoded = decodeRow(loc: loc, row: row, wRaw: wRaw, sRaw: sRaw, bRaw: bRaw)
            var sumSq = 0.0
            var ok = true
            for value in decoded {
                if !value.isFinite {
                    ok = false
                    break
                }
                let d = Double(value)
                sumSq += d * d
            }
            if ok && sumSq.isFinite {
                norms[row] = sumSq.squareRoot()
            } else {
                norms[row] = 0
                finite[row] = false
            }
        }
        return VocabNormScan(norms: norms, finite: finite)
    }

    static func decodeRow(
        loc: VocabQuantizedTableLocation,
        row: Int,
        wRaw: RawSpan,
        sRaw: RawSpan,
        bRaw: RawSpan
    ) -> [Float] {
        let wStart = loc.weightOffset + row * loc.weightRowStride
        let wSpan = wRaw.extracting(wStart ..< wStart + loc.weightRowStride)
        let sStart = loc.scales.byteOffset + row * loc.scales.rowStride
        let sSpan = sRaw.extracting(sStart ..< sStart + loc.scales.rowStride)
        let bStart = loc.biases.byteOffset + row * loc.biases.rowStride
        let bSpan = bRaw.extracting(bStart ..< bStart + loc.biases.rowStride)

        var words = [UInt32](repeating: 0, count: loc.packedCols)
        for idx in 0 ..< loc.packedCols { words[idx] = VocabRowMath.loadLE(wSpan, at: idx * 4) }

        let groupCount = loc.scales.cols
        var scales = [Float](repeating: 0, count: groupCount)
        var biases = [Float](repeating: 0, count: groupCount)
        for g in 0 ..< groupCount {
            scales[g] = VocabRowMath.element(sSpan, index: g, dtype: loc.scales.dtype)
            biases[g] = VocabRowMath.element(bSpan, index: g, dtype: loc.biases.dtype)
        }

        let mask = UInt32((1 << loc.bits) - 1)
        var out = [Float](repeating: 0, count: loc.cols)
        for col in 0 ..< loc.cols {
            let bitPos = col * loc.bits
            let wordIdx = bitPos >> 5
            let shift = bitPos & 31
            var qBits = (words[wordIdx] >> shift) & mask
            if shift + loc.bits > 32 {
                qBits |= (words[wordIdx + 1] << (32 - shift)) & mask
            }
            let g = col / loc.groupSize
            out[col] = scales[g] * Float(qBits) + biases[g]
        }
        return out
    }
}

enum VocabRowCodec {
    static func bf16Bits(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        if (bits & 0x7F80_0000) == 0x7F80_0000 {
            let quietNaN: UInt32 = (bits & 0x007F_FFFF) != 0 ? 0x0040 : 0
            return UInt16(truncatingIfNeeded: (bits >> 16) | quietNaN)
        }
        let lsb = (bits >> 16) & 1
        let rounded = bits &+ (0x7FFF &+ lsb)
        return UInt16(truncatingIfNeeded: rounded >> 16)
    }

    static func roundToDType(_ value: Float, dtype: VocabWeightDType) -> Float {
        switch dtype {
        case .bf16: Float(bitPattern: UInt32(bf16Bits(value)) << 16)
        case .f16: Float(Float16(value))
        case .f32: value
        }
    }

    static func encodeDenseRow(_ values: [Float], dtype: VocabWeightDType) -> Data {
        var data = Data()
        data.reserveCapacity(values.count * dtype.elementBytes)
        for value in values {
            switch dtype {
            case .bf16:
                var le = bf16Bits(value).littleEndian
                withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
            case .f16:
                var le = Float16(value).bitPattern.littleEndian
                withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
            case .f32:
                var le = value.bitPattern.littleEndian
                withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
            }
        }
        return data
    }

    static func decodeDenseBytes(_ raw: RawSpan, cols: Int, dtype: VocabWeightDType) -> [Float] {
        var out = [Float](repeating: 0, count: cols)
        for col in 0 ..< cols { out[col] = VocabRowMath.element(raw, index: col, dtype: dtype) }
        return out
    }

    static func encodeQuantizedRow(
        _ values: [Float],
        row: Int,
        location: VocabQuantizedTableLocation
    ) -> (decodedBack: [Float], patches: [VocabShardPatch]) {
        let maxQ = Float((1 << location.bits) - 1)
        let groupCount = location.scales.cols
        var words = [UInt32](repeating: 0, count: location.packedCols)
        var scales = [Float](repeating: 0, count: groupCount)
        var biases = [Float](repeating: 0, count: groupCount)
        var decoded = [Float](repeating: 0, count: location.cols)

        for g in 0 ..< groupCount {
            let start = g * location.groupSize
            let end = start + location.groupSize
            var lo = values[start]
            var hi = values[start]
            for col in (start + 1) ..< end {
                if values[col] < lo { lo = values[col] }
                if values[col] > hi { hi = values[col] }
            }
            let bias = roundToDType(lo, dtype: location.biases.dtype)
            let rawScale = hi > lo ? (hi - lo) / maxQ : 0
            let scale = roundToDType(rawScale, dtype: location.scales.dtype)
            scales[g] = scale
            biases[g] = bias
            for col in start ..< end {
                let qFloat = scale > 0 ? min(maxQ, max(0, ((values[col] - bias) / scale).rounded())) : 0
                let q = UInt32(qFloat)
                let bitPos = col * location.bits
                let wordIdx = bitPos >> 5
                let shift = bitPos & 31
                words[wordIdx] |= q << shift
                if shift + location.bits > 32 { words[wordIdx + 1] |= q >> (32 - shift) }
                decoded[col] = scale * Float(q) + bias
            }
        }

        var weightBytes = Data()
        weightBytes.reserveCapacity(words.count * 4)
        for word in words {
            var le = word.littleEndian
            withUnsafeBytes(of: &le) { weightBytes.append(contentsOf: $0) }
        }
        let scalesBytes = encodeDenseRow(scales, dtype: location.scales.dtype)
        let biasesBytes = encodeDenseRow(biases, dtype: location.biases.dtype)
        let patches = [
            VocabShardPatch(shardURL: location.weightShardURL, offset: location.weightOffset + row * location.weightRowStride, bytes: weightBytes),
            VocabShardPatch(shardURL: location.scales.shardURL, offset: location.scales.byteOffset + row * location.scales.rowStride, bytes: scalesBytes),
            VocabShardPatch(shardURL: location.biases.shardURL, offset: location.biases.byteOffset + row * location.biases.rowStride, bytes: biasesBytes),
        ]
        return (decoded, patches)
    }
}
