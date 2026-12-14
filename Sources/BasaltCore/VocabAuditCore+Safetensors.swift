import Foundation

enum VocabWeightDType: String, Sendable {
    case bf16 = "BF16"
    case f16 = "F16"
    case f32 = "F32"

    var elementBytes: Int {
        switch self {
        case .bf16, .f16: 2
        case .f32: 4
        }
    }
}

struct VocabTensorLocation: Sendable {
    let name: String
    let shardURL: URL
    let dtype: VocabWeightDType
    let rows: Int
    let cols: Int
    let byteOffset: Int
    let byteCount: Int

    var rowStride: Int { cols * dtype.elementBytes }
}

struct VocabNormScan: Sendable {
    let norms: [Double]
    let finite: [Bool]
}

struct VocabMatchContext: Sendable {
    let pool: [Int]
    let norms: [Double]
    let cols: Int
    let deadCos: Double
}

struct VocabCosineResult: Sendable {
    let pool: [Int]
    var maxCos: [Double]
    var nearestID: [Int?]
}

enum VocabSafetensorsLocator {
    static let embedSuffixes = [
        "embed_tokens.weight",
        "tok_embeddings.weight",
        "shared.weight",
        "word_embeddings.weight",
        "wte.weight",
    ]
    static let headSuffixes = [
        "lm_head.weight",
        "lm_head.out_proj.weight",
    ]
    static let headExactNames: Set<String> = [
        "output.weight",
        "model.output.weight",
        "language_model.output.weight",
    ]
    static let ignoredComponents: Set<String> = [
        "vision", "vision_tower", "vision_model", "visual",
        "audio", "audio_tower", "audio_model", "speech",
        "projector", "mtp", "draft",
    ]

    static func locate(in directory: URL) throws(BasaltError) -> (embed: VocabTensorLocation, head: VocabTensorLocation?) {
        let keyToShard = try discoverTensorShards(in: directory)
        let names = Array(keyToShard.keys)
        guard let embedKey = pickKey(from: names, suffixes: embedSuffixes, exactFallback: []),
              let embedShard = keyToShard[embedKey] else {
            throw .modelConfigurationInvalid(
                path: directory.path,
                reason: "no embedding weight tensor (embed_tokens.weight / tok_embeddings.weight / shared.weight) found in safetensors shards"
            )
        }
        let embed = try parseTensorLocation(name: embedKey, in: embedShard)
        let headKey = pickKey(from: names, suffixes: headSuffixes, exactFallback: headExactNames)
        var head: VocabTensorLocation?
        if let headKey, headKey != embedKey, let headShard = keyToShard[headKey] {
            head = try parseTensorLocation(name: headKey, in: headShard)
        }
        return (embed, head)
    }

    static func discoverTensorShards(in directory: URL) throws(BasaltError) -> [String: URL] {
        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
        if FileManager.default.fileExists(atPath: indexURL.path) {
            return try shardsFromIndex(at: indexURL, directory: directory)
        }
        let shards = ModelFitAnalyzer.safetensorsShards(in: directory)
        guard !shards.isEmpty else {
            throw .modelConfigurationInvalid(path: directory.path, reason: "no .safetensors shards found")
        }
        var map: [String: URL] = [:]
        for shard in shards {
            let header = try readHeader(at: shard)
            for key in header.entries.keys where key != "__metadata__" && map[key] == nil {
                map[key] = shard
            }
        }
        return map
    }

    private static func shardsFromIndex(at indexURL: URL, directory: URL) throws(BasaltError) -> [String: URL] {
        let data: Data
        do {
            data = try Data(contentsOf: indexURL)
        } catch {
            throw .modelConfigurationInvalid(path: indexURL.path, reason: "cannot read model.safetensors.index.json")
        }
        guard let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let weightMap = obj["weight_map"] as? [String: String], !weightMap.isEmpty else {
            throw .modelConfigurationInvalid(path: indexURL.path, reason: "malformed model.safetensors.index.json")
        }
        var map: [String: URL] = [:]
        for (tensor, file) in weightMap {
            guard !file.isEmpty, !file.contains("/"), file != ".." else {
                throw .modelConfigurationInvalid(path: indexURL.path, reason: "invalid shard filename '\(file)' in index")
            }
            map[tensor] = directory.appendingPathComponent(file)
        }
        return map
    }

    static func pickKey(from names: [String], suffixes: [String], exactFallback: Set<String>) -> String? {
        let eligible = names.filter { key in
            key.split(separator: ".").allSatisfy { !ignoredComponents.contains(String($0)) }
        }
        for suffix in suffixes {
            let matches = eligible.filter { $0 == suffix || $0.hasSuffix("." + suffix) }
            if let best = shortestKey(matches) { return best }
        }
        return shortestKey(eligible.filter { exactFallback.contains($0) })
    }

    private static func shortestKey(_ keys: [String]) -> String? {
        keys.min { lhs, rhs in lhs.count == rhs.count ? lhs < rhs : lhs.count < rhs.count }
    }

    static func readHeader(at shardURL: URL) throws(BasaltError) -> (entries: [String: Any], payloadStart: Int, fileSize: Int64) {
        let resolved = shardURL.resolvingSymlinksInPath()
        guard FileManager.default.fileExists(atPath: resolved.path) else {
            throw .weightsCorrupted(path: shardURL.path, reason: "referenced safetensors shard is missing")
        }
        let fileSize = try shardFileSize(at: resolved)
        let handle: FileHandle
        do {
            handle = try FileHandle(forReadingFrom: resolved)
        } catch {
            throw .weightsCorrupted(path: resolved.path, reason: "cannot open safetensors shard")
        }
        defer { try? handle.close() }
        guard let prefix = try? handle.read(upToCount: 8),
              let headerLen = ModelInspector.safetensorsHeaderLength(prefix, fileSize: fileSize),
              let headerData = try? handle.read(upToCount: headerLen),
              headerData.count == headerLen,
              let entries = (try? JSONSerialization.jsonObject(with: headerData)) as? [String: Any] else {
            throw .weightsCorrupted(path: resolved.path, reason: "malformed safetensors header")
        }
        return (entries, 8 + headerLen, fileSize)
    }

    private static func shardFileSize(at shardURL: URL) throws(BasaltError) -> Int64 {
        let resolved = shardURL.resolvingSymlinksInPath()
        do {
            let attrs = try FileManager.default.attributesOfItem(atPath: resolved.path)
            return (attrs[.size] as? Int64) ?? (attrs[.size] as? NSNumber)?.int64Value ?? 0
        } catch {
            throw .weightsCorrupted(path: resolved.path, reason: "cannot stat safetensors shard")
        }
    }

    struct SpanCheckInput {
        let name: String
        let rows: Int
        let cols: Int
        let elemBytes: Int
        let begin: Int
        let end: Int
        let payloadStart: Int
        let fileSize: Int64
        let path: String
    }

    static func parseTensorLocation(name: String, in shardURL: URL) throws(BasaltError) -> VocabTensorLocation {
        let header = try readHeader(at: shardURL)
        guard let entry = header.entries[name] as? [String: Any],
              let dtypeName = entry["dtype"] as? String,
              let shape = entry["shape"] as? [Int],
              let offsets = entry["data_offsets"] as? [Int],
              offsets.count == 2 else {
            throw .weightsCorrupted(path: shardURL.path, reason: "tensor '\(name)' missing or malformed in shard header")
        }
        guard let dtype = VocabWeightDType(rawValue: dtypeName) else {
            throw .modelConfigurationInvalid(
                path: shardURL.path,
                reason: "tensor '\(name)' has unsupported dtype '\(dtypeName)'; vocab audit supports dense BF16, F16, and F32 weights"
            )
        }
        guard shape.count == 2, shape[0] > 0, shape[1] > 0 else {
            throw .weightsCorrupted(path: shardURL.path, reason: "tensor '\(name)' expected 2D shape [vocab, hidden], got \(shape)")
        }
        let check = SpanCheckInput(
            name: name, rows: shape[0], cols: shape[1], elemBytes: dtype.elementBytes,
            begin: offsets[0], end: offsets[1], payloadStart: header.payloadStart,
            fileSize: header.fileSize, path: shardURL.path
        )
        let span = try validatedSpan(check)
        return VocabTensorLocation(
            name: name, shardURL: shardURL, dtype: dtype,
            rows: shape[0], cols: shape[1], byteOffset: span.offset, byteCount: span.bytes
        )
    }

    static func validatedSpan(_ check: SpanCheckInput) throws(BasaltError) -> (offset: Int, bytes: Int) {
        let (elems, elemOverflow) = check.rows.multipliedReportingOverflow(by: check.cols)
        let (expectedBytes, byteOverflow) = elems.multipliedReportingOverflow(by: check.elemBytes)
        let (absBegin, beginOverflow) = check.payloadStart.addingReportingOverflow(check.begin)
        let (absEnd, endOverflow) = check.payloadStart.addingReportingOverflow(check.end)
        guard !elemOverflow, !byteOverflow, !beginOverflow, !endOverflow,
              check.begin >= 0, check.end > check.begin,
              check.end - check.begin == expectedBytes,
              Int64(absEnd) <= check.fileSize else {
            throw .weightsCorrupted(path: check.path, reason: "tensor '\(check.name)' byte range does not match shape or file size")
        }
        return (absBegin, expectedBytes)
    }
}

enum VocabRowMath {
    static let sketchDim = 16

    static func loadLE<T: FixedWidthInteger & BitwiseCopyable>(_ raw: RawSpan, at offset: Int) -> T {
        T(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: offset, as: T.self))
    }

    static func element(_ rowSpan: RawSpan, index: Int, dtype: VocabWeightDType) -> Float {
        switch dtype {
        case .bf16:
            let bits: UInt16 = loadLE(rowSpan, at: index * 2)
            return Float(bitPattern: UInt32(bits) << 16)
        case .f16:
            let bits: UInt16 = loadLE(rowSpan, at: index * 2)
            return Float(Float16(bitPattern: bits))
        case .f32:
            let bits: UInt32 = loadLE(rowSpan, at: index * 4)
            return Float(bitPattern: bits)
        }
    }

    static func scanAllNorms(raw: RawSpan, location: VocabTensorLocation) -> VocabNormScan {
        var norms = [Double](repeating: 0, count: location.rows)
        var finite = [Bool](repeating: true, count: location.rows)
        let stride = location.rowStride
        for row in 0 ..< location.rows {
            let start = location.byteOffset + row * stride
            let rowSpan = raw.extracting(start ..< start + stride)
            var sumSq = 0.0
            var isFinite = true
            for col in 0 ..< location.cols {
                let value = element(rowSpan, index: col, dtype: location.dtype)
                if !value.isFinite {
                    isFinite = false
                    break
                }
                let d = Double(value)
                sumSq += d * d
            }
            if isFinite && sumSq.isFinite {
                norms[row] = sumSq.squareRoot()
            } else {
                norms[row] = 0
                finite[row] = false
            }
        }
        return VocabNormScan(norms: norms, finite: finite)
    }

    static func decodeUnitRow(raw: RawSpan, row: Int, norm: Double, location: VocabTensorLocation) -> [Float] {
        let start = location.byteOffset + row * location.rowStride
        let rowSpan = raw.extracting(start ..< start + location.rowStride)
        let inv = Float(1.0 / norm)
        var out = [Float](repeating: 0, count: location.cols)
        for col in 0 ..< location.cols {
            out[col] = element(rowSpan, index: col, dtype: location.dtype) * inv
        }
        return out
    }

    static func unitSketchFromValues(_ values: [Float]) -> InlineArray<16, Float> {
        var sketch = InlineArray<16, Float>(repeating: 0)
        for col in 0 ..< values.count {
            let sign: Float = (((col &* 0x9E37_79B9) >> 16) & 1) == 0 ? 1 : -1
            sketch[col & 15] += sign * values[col]
        }
        return normalizeSketch(sketch)
    }

    static func unitSketch(raw: RawSpan, row: Int, location: VocabTensorLocation) -> InlineArray<16, Float> {
        let start = location.byteOffset + row * location.rowStride
        let rowSpan = raw.extracting(start ..< start + location.rowStride)
        var sketch = InlineArray<16, Float>(repeating: 0)
        for col in 0 ..< location.cols {
            let value = element(rowSpan, index: col, dtype: location.dtype)
            let sign: Float = (((col &* 0x9E37_79B9) >> 16) & 1) == 0 ? 1 : -1
            sketch[col & 15] += sign * value
        }
        return normalizeSketch(sketch)
    }

    private static func normalizeSketch(_ input: InlineArray<16, Float>) -> InlineArray<16, Float> {
        var sketch = input
        var sumSq = 0.0
        for bin in 0 ..< sketchDim {
            let d = Double(sketch[bin])
            sumSq += d * d
        }
        let inv = sumSq > 0 ? Float(1.0 / sumSq.squareRoot()) : 0
        for bin in 0 ..< sketchDim { sketch[bin] *= inv }
        return sketch
    }

    static func dot(_ lhs: [Float], _ rhs: [Float]) -> Double {
        var acc = 0.0
        for idx in 0 ..< lhs.count { acc += Double(lhs[idx]) * Double(rhs[idx]) }
        return min(1.0, max(-1.0, acc))
    }

    static func dotFlat(_ flat: [Float], offsetA: Int, offsetB: Int, cols: Int) -> Double {
        var acc = 0.0
        for idx in 0 ..< cols { acc += Double(flat[offsetA + idx]) * Double(flat[offsetB + idx]) }
        return min(1.0, max(-1.0, acc))
    }

    static func median(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let mid = sorted.count / 2
        return sorted.count.isMultiple(of: 2) ? 0.5 * (sorted[mid - 1] + sorted[mid]) : sorted[mid]
    }
}

enum VocabCosineMatcher {
    static let exactLimit = 512
    static let lshTables = 8
    static let sketchPrefilter = 0.75
    static let maxBucketReps = 64

    static func compute(reader: VocabRowReader, context: VocabMatchContext) -> VocabCosineResult {
        var result = VocabCosineResult(
            pool: context.pool,
            maxCos: [Double](repeating: 0, count: context.pool.count),
            nearestID: [Int?](repeating: nil, count: context.pool.count)
        )
        guard context.pool.count > 1 else { return result }
        if context.pool.count <= exactLimit {
            exactPairwise(reader: reader, context: context, result: &result)
        } else {
            lshPairwise(reader: reader, context: context, result: &result)
        }
        return result
    }

    private static func exactPairwise(reader: VocabRowReader, context: VocabMatchContext, result: inout VocabCosineResult) {
        let count = context.pool.count
        let cols = context.cols
        var flat = [Float](repeating: 0, count: count * cols)
        for idx in 0 ..< count {
            let row = context.pool[idx]
            let unit = reader.decodeUnitRow(row: row, norm: context.norms[row])
            let dst = idx * cols
            for col in 0 ..< cols { flat[dst + col] = unit[col] }
        }
        for i in 0 ..< count {
            let offsetI = i * cols
            for j in (i + 1) ..< count {
                let cos = VocabRowMath.dotFlat(flat, offsetA: offsetI, offsetB: j * cols, cols: cols)
                recordPair(i: i, j: j, cos: cos, result: &result)
            }
        }
    }

    private static func lshPairwise(reader: VocabRowReader, context: VocabMatchContext, result: inout VocabCosineResult) {
        let count = context.pool.count
        let dim = VocabRowMath.sketchDim
        var sketches = [Float](repeating: 0, count: count * dim)
        for idx in 0 ..< count {
            let s = reader.unitSketch(row: context.pool[idx])
            let dst = idx * dim
            for bin in 0 ..< dim { sketches[dst + bin] = s[bin] }
        }
        let bits = bucketBitWidth(count: count)
        let planes = makeHyperplanes(tables: lshTables, bits: bits, dim: dim)
        let bucketCount = 1 << bits
        let tableStride = bits * dim

        for table in 0 ..< lshTables {
            var buckets = [[Int]](repeating: [], count: bucketCount)
            let tableBase = table * tableStride
            for idx in 0 ..< count {
                let hash = hashSketch(sketches: sketches, sketchOffset: idx * dim, planes: planes, tableBase: tableBase, bits: bits)
                buckets[hash].append(idx)
            }
            for bucket in buckets where bucket.count >= 2 {
                evaluateBucket(bucket, sketches: sketches, reader: reader, context: context, result: &result)
            }
        }
    }

    private static func evaluateBucket(
        _ bucket: [Int],
        sketches: [Float],
        reader: VocabRowReader,
        context: VocabMatchContext,
        result: inout VocabCosineResult
    ) {
        let dim = VocabRowMath.sketchDim
        var reps: [(poolIdx: Int, unit: [Float])] = []
        for idx in bucket {
            let row = context.pool[idx]
            var unitCache: [Float]?
            var matchedClone = false
            for rep in reps {
                let sketchCos = VocabRowMath.dotFlat(sketches, offsetA: idx * dim, offsetB: rep.poolIdx * dim, cols: dim)
                guard sketchCos > sketchPrefilter else { continue }
                let unit = unitCache ?? reader.decodeUnitRow(row: row, norm: context.norms[row])
                unitCache = unit
                let cos = VocabRowMath.dot(unit, rep.unit)
                recordPair(i: idx, j: rep.poolIdx, cos: cos, result: &result)
                if cos > context.deadCos {
                    matchedClone = true
                    break
                }
            }
            if !matchedClone && reps.count < maxBucketReps {
                let unit = unitCache ?? reader.decodeUnitRow(row: row, norm: context.norms[row])
                reps.append((idx, unit))
            }
        }
    }

    private static func bucketBitWidth(count: Int) -> Int {
        var bits = 0
        var n = count
        while n > 1 {
            n >>= 1
            bits += 1
        }
        return min(14, max(8, bits - 2))
    }

    private static func makeHyperplanes(tables: Int, bits: Int, dim: Int) -> [Float] {
        var rng = SplitMix64(seed: 0x0981_A0D1)
        let total = tables * bits * dim
        var planes = [Float](repeating: 0, count: total)
        for idx in 0 ..< total {
            let sample = Double(rng.next() & 0xFFFF) / 32767.5 - 1.0
            planes[idx] = Float(sample)
        }
        return planes
    }

    private static func hashSketch(
        sketches: [Float],
        sketchOffset: Int,
        planes: [Float],
        tableBase: Int,
        bits: Int
    ) -> Int {
        let dim = VocabRowMath.sketchDim
        var hash = 0
        for bit in 0 ..< bits {
            let planeBase = tableBase + bit * dim
            var acc: Float = 0
            for bin in 0 ..< dim {
                acc += sketches[sketchOffset + bin] * planes[planeBase + bin]
            }
            if acc >= 0 { hash |= (1 << bit) }
        }
        return hash
    }

    private static func recordPair(i: Int, j: Int, cos: Double, result: inout VocabCosineResult) {
        if cos > result.maxCos[i] {
            result.maxCos[i] = cos
            result.nearestID[i] = result.pool[j]
        }
        if cos > result.maxCos[j] {
            result.maxCos[j] = cos
            result.nearestID[j] = result.pool[i]
        }
    }
}
