import BasaltCore
import CryptoKit
import Foundation

public enum BWSEFormat {
    public static let magicBytes: [UInt8] = [0x42, 0x57, 0x53, 0x45, 0x00, 0x00, 0x00, 0x01]
    public static let currentVersion: UInt32 = 1
    public static let pageAlignment = 16_384
    public static let fixedHeaderBytes = 192
    static let flagCompiled: UInt32 = 1 << 0
    static let flagMultiAnchor: UInt32 = 1 << 1
    static let payloadCRCFieldOffset = 128
    static let headerCRCFieldOffset = 132
    static let sha256FieldOffset = 136
    static let anchorCountsRangeFieldOffset = 168
    static let totalAnchorCountFieldOffset = 184

    public static func encode(_ artifact: BWSEArtifact) throws(BWSEError) -> Data {
        let rulesData = try encodeJSON(artifact.rules)
        let metadata = BWSEHeaderMetadata(
            cacheKey: artifact.cacheKey,
            overlayFP: artifact.overlayFP,
            defaultPrecedence: artifact.defaultPrecedence,
            hasCompiledPayloads: artifact.compiled != nil)
        let metaData = try encodeMetadata(metadata)
        let layout = try BWSECodec.computeLayout(
            rulesBytes: rulesData.count,
            metaBytes: metaData.count,
            compiled: artifact.compiled)

        var output = Data(count: layout.totalBytes)
        output.replaceSubrange(layout.ranges.rules, with: rulesData)
        if let compiled = artifact.compiled {
            DKECalibIntegrity.writeArray(compiled.keysFP16Bits, into: &output, at: layout.ranges.keys.lowerBound)
            DKECalibIntegrity.writeArray(compiled.thresholds, into: &output, at: layout.ranges.thresholds.lowerBound)
            DKECalibIntegrity.writeArray(compiled.targetTokenCounts, into: &output, at: layout.ranges.targetCounts.lowerBound)
            DKECalibIntegrity.writeArray(compiled.targetTokens, into: &output, at: layout.ranges.targetTokens.lowerBound)
            if compiled.hasMultiAnchors {
                DKECalibIntegrity.writeArray(compiled.anchorCounts, into: &output, at: layout.ranges.anchorCounts.lowerBound)
            }
        }

        let payloadSlice = output[pageAlignment ..< layout.totalBytes]
        let payloadCRC = DKECalibIntegrity.crc32c(payloadSlice.bytes)
        let payloadSHA = Data(SHA256.hash(data: payloadSlice))
        BWSECodec.writeHeader(
            layout: layout,
            ruleCount: artifact.rules.count,
            compiled: artifact.compiled,
            payloadCRC: payloadCRC,
            payloadSHA: payloadSHA,
            into: &output)
        output.replaceSubrange(layout.ranges.meta, with: metaData)
        BWSECodec.writeLE(BWSECodec.headerChecksum(of: output), into: &output, at: headerCRCFieldOffset)
        return output
    }

    public static func write(_ artifact: BWSEArtifact, to url: URL, preservingCoWFrom existing: URL? = nil) throws {
        let data = try encode(artifact)
        try BWSEDiskIO.writeAtomicCoW(data, to: url, preservingCoWFrom: existing, pageSize: pageAlignment)
    }

    @discardableResult
    public static func cloneCoW(from source: URL, to destination: URL) throws -> Bool {
        try BWSEDiskIO.cloneCoW(from: source, to: destination)
    }

    public static func read(from url: URL) throws -> BWSEArtifact {
        let mapped = try Data(contentsOf: url, options: .mappedIfSafe)
        return try decode(from: mapped)
    }

    public static func readHeader(from url: URL) throws -> BWSEHeader {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        guard let fileSize = Int(exactly: try handle.seekToEnd()) else {
            throw BWSEError.integerOverflow
        }
        try handle.seek(toOffset: 0)
        guard fileSize >= pageAlignment, let pageZero = try handle.read(upToCount: pageAlignment) else {
            throw BWSEError.truncatedFile(expected: pageAlignment, actual: fileSize)
        }
        return try BWSECodec.decodeHeader(from: pageZero, totalBytes: fileSize)
    }

    public static func decode(from data: Data) throws(BWSEError) -> BWSEArtifact {
        let header = try BWSECodec.decodeHeader(from: data, totalBytes: data.count)
        let payloadSlice = DKECalibIntegrity.slice(data, pageAlignment ..< data.count)
        let actualCRC = DKECalibIntegrity.crc32c(payloadSlice.bytes)
        guard actualCRC == header.payloadCRC32C else {
            throw .payloadCRCMismatch(expected: header.payloadCRC32C, actual: actualCRC)
        }
        guard Data(SHA256.hash(data: payloadSlice)) == header.payloadSHA256 else {
            throw .payloadSHA256Mismatch
        }
        let rules: [FactEditRule]
        do {
            rules = try JSONDecoder().decode([FactEditRule].self, from: DKECalibIntegrity.slice(data, header.rulesRange))
        } catch {
            throw .invalidMetadata(error.localizedDescription)
        }
        guard rules.count == header.ruleCount else {
            throw .invalidBounds(section: "rules")
        }
        let compiled = try decodeCompiled(header: header, data: data, ruleCount: rules.count)
        let artifact = try BWSEArtifact(
            rules: rules,
            defaultPrecedence: header.metadata.defaultPrecedence,
            cacheKey: header.metadata.cacheKey,
            compiled: compiled)
        guard artifact.overlayFP == header.metadata.overlayFP else {
            throw .invalidMetadata("overlayFP mismatch in header metadata")
        }
        return artifact
    }

    private static func decodeCompiled(
        header: BWSEHeader,
        data: Data,
        ruleCount: Int
    ) throws(BWSEError) -> BWSECompiledPayloads? {
        guard (header.flags & flagCompiled) != 0, header.metadata.hasCompiledPayloads else { return nil }
        let raw = data.bytes
        let hasMultiAnchor = (header.flags & flagMultiAnchor) != 0
        let totalAnchors = hasMultiAnchor ? header.totalAnchorCount : ruleCount
        let keyElems = try BWSECodec.checkedProduct(totalAnchors, header.projectedDim)
        let keys = DKECalibIntegrity.readArray(raw.extracting(header.keysRange), count: keyElems, as: UInt16.self)
        let thresholds = DKECalibIntegrity.readArray(raw.extracting(header.thresholdsRange), count: totalAnchors, as: Float.self)
        let counts = DKECalibIntegrity.readArray(raw.extracting(header.targetCountsRange), count: ruleCount, as: UInt32.self)
        let tokenCount = header.targetTokensRange.count / 4
        let tokens = DKECalibIntegrity.readArray(raw.extracting(header.targetTokensRange), count: tokenCount, as: Int32.self)
        let anchorCounts: [UInt32]? = hasMultiAnchor
            ? DKECalibIntegrity.readArray(raw.extracting(header.anchorCountsRange), count: ruleCount, as: UInt32.self)
            : nil
        return try BWSECompiledPayloads(
            shape: BWSEShape(layer: header.layer, hiddenDim: header.hiddenDim, projectedDim: header.projectedDim),
            keysFP16Bits: keys,
            thresholds: thresholds,
            anchorCounts: anchorCounts,
            targetTokenCounts: counts,
            targetTokens: tokens)
    }

    private static func encodeJSON<T: Encodable>(_ value: T) throws(BWSEError) -> Data {
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            return try encoder.encode(value)
        } catch {
            throw .invalidMetadata(error.localizedDescription)
        }
    }

    private static func encodeMetadata(_ metadata: BWSEHeaderMetadata) throws(BWSEError) -> Data {
        let encoded = try encodeJSON(metadata)
        guard fixedHeaderBytes + encoded.count <= pageAlignment else {
            throw .invalidMetadata("header metadata exceeds \(pageAlignment - fixedHeaderBytes) bytes")
        }
        return encoded
    }
}

private struct BWSESectionRanges {
    let rules: Range<Int>
    let keys: Range<Int>
    let thresholds: Range<Int>
    let targetCounts: Range<Int>
    let targetTokens: Range<Int>
    let anchorCounts: Range<Int>
    let meta: Range<Int>
}

private struct BWSELayout {
    let ranges: BWSESectionRanges
    let totalBytes: Int
}

private struct BWSEHeaderShape {
    let hasCompiled: Bool
    let hasMultiAnchor: Bool
    let projectedDim: Int
    let ruleCount: Int
    let totalAnchorCount: Int
}

private enum BWSECodec {
    static func computeLayout(
        rulesBytes: Int,
        metaBytes: Int,
        compiled: BWSECompiledPayloads?
    ) throws(BWSEError) -> BWSELayout {
        let rulesOffset = BWSEFormat.pageAlignment
        let keysOffset = try alignUp(try checkedAdd(rulesOffset, rulesBytes))
        let keysBytes: Int
        let thresholdsBytes: Int
        let countsBytes: Int
        let tokensBytes: Int
        let anchorCountsBytes: Int
        if let compiled {
            keysBytes = try checkedProduct(compiled.keysFP16Bits.count, 2)
            thresholdsBytes = try checkedProduct(compiled.thresholds.count, 4)
            countsBytes = try checkedProduct(compiled.targetTokenCounts.count, 4)
            tokensBytes = try checkedProduct(compiled.targetTokens.count, 4)
            anchorCountsBytes = compiled.hasMultiAnchors ? try checkedProduct(compiled.anchorCounts.count, 4) : 0
        } else {
            keysBytes = 0
            thresholdsBytes = 0
            countsBytes = 0
            tokensBytes = 0
            anchorCountsBytes = 0
        }
        let thresholdsOffset = try alignUp(try checkedAdd(keysOffset, keysBytes))
        let countsOffset = try alignUp(try checkedAdd(thresholdsOffset, thresholdsBytes))
        let tokensOffset = try alignUp(try checkedAdd(countsOffset, countsBytes))
        let afterTokens = try alignUp(try checkedAdd(tokensOffset, tokensBytes))
        let anchorCountsRange: Range<Int>
        let totalBytes: Int
        if anchorCountsBytes > 0 {
            anchorCountsRange = afterTokens ..< (afterTokens + anchorCountsBytes)
            totalBytes = try alignUp(try checkedAdd(afterTokens, anchorCountsBytes))
        } else {
            anchorCountsRange = 0 ..< 0
            totalBytes = afterTokens
        }
        let metaEnd = try checkedAdd(BWSEFormat.fixedHeaderBytes, metaBytes)
        let ranges = BWSESectionRanges(
            rules: rulesOffset ..< (rulesOffset + rulesBytes),
            keys: keysOffset ..< (keysOffset + keysBytes),
            thresholds: thresholdsOffset ..< (thresholdsOffset + thresholdsBytes),
            targetCounts: countsOffset ..< (countsOffset + countsBytes),
            targetTokens: tokensOffset ..< (tokensOffset + tokensBytes),
            anchorCounts: anchorCountsRange,
            meta: BWSEFormat.fixedHeaderBytes ..< metaEnd)
        return BWSELayout(ranges: ranges, totalBytes: totalBytes)
    }

    static func writeHeader(
        layout: BWSELayout,
        ruleCount: Int,
        compiled: BWSECompiledPayloads?,
        payloadCRC: UInt32,
        payloadSHA: Data,
        into data: inout Data
    ) {
        data.replaceSubrange(0 ..< BWSEFormat.magicBytes.count, with: BWSEFormat.magicBytes)
        writeLE(BWSEFormat.currentVersion, into: &data, at: 8)
        let hasMulti = compiled?.hasMultiAnchors == true
        let flags: UInt32 = (compiled != nil ? BWSEFormat.flagCompiled : 0) | (hasMulti ? BWSEFormat.flagMultiAnchor : 0)
        writeLE(flags, into: &data, at: 12)
        writeLE(Int32(compiled?.layer ?? -1), into: &data, at: 16)
        writeLE(Int32(compiled?.hiddenDim ?? 0), into: &data, at: 20)
        writeLE(Int32(compiled?.projectedDim ?? 0), into: &data, at: 24)
        writeLE(UInt32(ruleCount), into: &data, at: 28)
        writeRange(layout.ranges.rules, into: &data, offsetField: 32)
        writeRange(layout.ranges.keys, into: &data, offsetField: 48)
        writeRange(layout.ranges.thresholds, into: &data, offsetField: 64)
        writeRange(layout.ranges.targetCounts, into: &data, offsetField: 80)
        writeRange(layout.ranges.targetTokens, into: &data, offsetField: 96)
        writeRange(layout.ranges.meta, into: &data, offsetField: 112)
        writeLE(payloadCRC, into: &data, at: BWSEFormat.payloadCRCFieldOffset)
        data.replaceSubrange(BWSEFormat.sha256FieldOffset ..< BWSEFormat.sha256FieldOffset + 32, with: payloadSHA)
        if hasMulti, let compiled {
            writeRange(layout.ranges.anchorCounts, into: &data, offsetField: BWSEFormat.anchorCountsRangeFieldOffset)
            writeLE(UInt32(compiled.totalAnchorCount), into: &data, at: BWSEFormat.totalAnchorCountFieldOffset)
        }
    }

    static func headerChecksum(of data: Data) -> UInt32 {
        let raw = data.bytes
        let part1 = DKECalibIntegrity.crc32c(raw.extracting(0 ..< BWSEFormat.headerCRCFieldOffset))
        return DKECalibIntegrity.crc32c(raw.extracting(BWSEFormat.sha256FieldOffset ..< BWSEFormat.pageAlignment), seed: part1)
    }

    static func alignUp(_ value: Int) throws(BWSEError) -> Int {
        let rem = value % BWSEFormat.pageAlignment
        guard rem != 0 else { return value }
        return try checkedAdd(value, BWSEFormat.pageAlignment - rem)
    }

    static func checkedAdd(_ a: Int, _ b: Int) throws(BWSEError) -> Int {
        let (sum, ov) = a.addingReportingOverflow(b)
        guard !ov else { throw .integerOverflow }
        return sum
    }

    static func checkedProduct(_ a: Int, _ b: Int) throws(BWSEError) -> Int {
        let (prod, ov) = a.multipliedReportingOverflow(by: b)
        guard !ov else { throw .integerOverflow }
        return prod
    }

    static func writeLE<T: FixedWidthInteger>(_ value: T, into data: inout Data, at offset: Int) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { bytes in
            data.replaceSubrange(offset ..< offset + bytes.count, with: bytes)
        }
    }

    private static func writeRange(_ range: Range<Int>, into data: inout Data, offsetField: Int) {
        writeLE(UInt64(range.lowerBound), into: &data, at: offsetField)
        writeLE(UInt64(range.count), into: &data, at: offsetField + 8)
    }
}

extension BWSECodec {
    static func decodeHeader(from data: Data, totalBytes: Int) throws(BWSEError) -> BWSEHeader {
        guard data.count >= BWSEFormat.pageAlignment, totalBytes >= BWSEFormat.pageAlignment else {
            throw .truncatedFile(expected: BWSEFormat.pageAlignment, actual: min(data.count, totalBytes))
        }
        let raw = data.bytes
        for index in 0 ..< BWSEFormat.magicBytes.count {
            guard raw[index] == BWSEFormat.magicBytes[index] else { throw .badMagic }
        }
        let version = DKECalibIntegrity.loadLE(raw, at: 8) as UInt32
        guard version == BWSEFormat.currentVersion else { throw .unsupportedVersion(version) }
        let expectedCRC = DKECalibIntegrity.loadLE(raw, at: BWSEFormat.headerCRCFieldOffset) as UInt32
        let actualCRC = headerChecksum(of: data)
        guard actualCRC == expectedCRC else {
            throw .headerCRCMismatch(expected: expectedCRC, actual: actualCRC)
        }
        return try assembleHeader(raw: raw, data: data, version: version, expectedCRC: expectedCRC, totalBytes: totalBytes)
    }

    private static func assembleHeader(
        raw: RawSpan,
        data: Data,
        version: UInt32,
        expectedCRC: UInt32,
        totalBytes: Int
    ) throws(BWSEError) -> BWSEHeader {
        let flags = DKECalibIntegrity.loadLE(raw, at: 12) as UInt32
        let layer = Int(DKECalibIntegrity.loadLE(raw, at: 16) as Int32)
        let d = Int(DKECalibIntegrity.loadLE(raw, at: 20) as Int32)
        let dp = Int(DKECalibIntegrity.loadLE(raw, at: 24) as Int32)
        let ruleCount = Int(DKECalibIntegrity.loadLE(raw, at: 28) as UInt32)
        let hasCompiled = (flags & BWSEFormat.flagCompiled) != 0
        let hasMultiAnchor = (flags & BWSEFormat.flagMultiAnchor) != 0
        if hasMultiAnchor && !hasCompiled {
            throw .invalidBounds(section: "anchorCounts")
        }
        if hasCompiled {
            guard layer >= 0, d > 0, dp > 0, dp <= d else {
                throw .invalidDimensions(layer: layer, hiddenDim: d, projectedDim: dp, ruleCount: ruleCount)
            }
        }
        let totalAnchorCount = hasMultiAnchor
            ? Int(DKECalibIntegrity.loadLE(raw, at: BWSEFormat.totalAnchorCountFieldOffset) as UInt32)
            : (hasCompiled ? ruleCount : 0)
        let ranges = try decodeRanges(raw, hasMultiAnchor: hasMultiAnchor)
        let shape = BWSEHeaderShape(
            hasCompiled: hasCompiled,
            hasMultiAnchor: hasMultiAnchor,
            projectedDim: dp,
            ruleCount: ruleCount,
            totalAnchorCount: totalAnchorCount)
        try validateLayout(totalBytes: totalBytes, shape: shape, ranges: ranges)
        let payloadCRC = DKECalibIntegrity.loadLE(raw, at: BWSEFormat.payloadCRCFieldOffset) as UInt32
        let payloadSHA = Data(DKECalibIntegrity.slice(data, BWSEFormat.sha256FieldOffset ..< BWSEFormat.sha256FieldOffset + 32))
        let metadata: BWSEHeaderMetadata
        do {
            metadata = try JSONDecoder().decode(BWSEHeaderMetadata.self, from: DKECalibIntegrity.slice(data, ranges.meta))
        } catch {
            throw .invalidMetadata(error.localizedDescription)
        }
        guard metadata.hasCompiledPayloads == hasCompiled else {
            throw .invalidMetadata("header compiled flag disagrees with metadata.hasCompiledPayloads")
        }
        return BWSEHeader(
            version: version, flags: flags, layer: layer, hiddenDim: d, projectedDim: dp,
            ruleCount: ruleCount, totalAnchorCount: totalAnchorCount,
            rulesRange: ranges.rules, keysRange: ranges.keys, thresholdsRange: ranges.thresholds,
            targetCountsRange: ranges.targetCounts, targetTokensRange: ranges.targetTokens,
            anchorCountsRange: ranges.anchorCounts, metaRange: ranges.meta,
            payloadCRC32C: payloadCRC, headerCRC32C: expectedCRC, payloadSHA256: payloadSHA, metadata: metadata)
    }

    private static func decodeRanges(_ raw: RawSpan, hasMultiAnchor: Bool) throws(BWSEError) -> BWSESectionRanges {
        let anchorCounts = hasMultiAnchor
            ? try readRange(raw, offsetField: BWSEFormat.anchorCountsRangeFieldOffset, section: "anchorCounts")
            : (0 ..< 0)
        return BWSESectionRanges(
            rules: try readRange(raw, offsetField: 32, section: "rules"),
            keys: try readRange(raw, offsetField: 48, section: "keys"),
            thresholds: try readRange(raw, offsetField: 64, section: "thresholds"),
            targetCounts: try readRange(raw, offsetField: 80, section: "targetCounts"),
            targetTokens: try readRange(raw, offsetField: 96, section: "targetTokens"),
            anchorCounts: anchorCounts,
            meta: try readRange(raw, offsetField: 112, section: "metadata"))
    }

    private static func readRange(_ raw: RawSpan, offsetField: Int, section: String) throws(BWSEError) -> Range<Int> {
        guard let start = Int(exactly: DKECalibIntegrity.loadLE(raw, at: offsetField) as UInt64),
              let count = Int(exactly: DKECalibIntegrity.loadLE(raw, at: offsetField + 8) as UInt64) else {
            throw .integerOverflow
        }
        let (end, ov) = start.addingReportingOverflow(count)
        guard !ov, start >= 0, end >= start else { throw .invalidBounds(section: section) }
        return start ..< end
    }
}

extension BWSECodec {
    fileprivate static func validateLayout(
        totalBytes: Int,
        shape: BWSEHeaderShape,
        ranges: BWSESectionRanges
    ) throws(BWSEError) {
        let page = BWSEFormat.pageAlignment
        guard ranges.meta.lowerBound == BWSEFormat.fixedHeaderBytes, !ranges.meta.isEmpty, ranges.meta.upperBound <= page else {
            throw .invalidBounds(section: "metadata")
        }
        var alignedSections: [(String, Range<Int>)] = [
            ("rules", ranges.rules),
            ("keys", ranges.keys),
            ("thresholds", ranges.thresholds),
            ("targetCounts", ranges.targetCounts),
            ("targetTokens", ranges.targetTokens),
        ]
        if shape.hasMultiAnchor {
            alignedSections.append(("anchorCounts", ranges.anchorCounts))
        }
        for (name, range) in alignedSections {
            guard range.lowerBound >= page, range.lowerBound.isMultiple(of: page) else {
                throw .misalignedOffset(section: name, offset: range.lowerBound)
            }
        }
        guard totalBytes.isMultiple(of: page) else {
            throw .misalignedOffset(section: "fileEnd", offset: totalBytes)
        }
        let endOrdered = shape.hasMultiAnchor
            ? (ranges.targetTokens.upperBound <= ranges.anchorCounts.lowerBound && ranges.anchorCounts.upperBound <= totalBytes)
            : (ranges.targetTokens.upperBound <= totalBytes)
        guard ranges.rules.upperBound <= ranges.keys.lowerBound,
              ranges.keys.upperBound <= ranges.thresholds.lowerBound,
              ranges.thresholds.upperBound <= ranges.targetCounts.lowerBound,
              ranges.targetCounts.upperBound <= ranges.targetTokens.lowerBound,
              endOrdered else {
            throw .invalidBounds(section: "sectionOrder")
        }
        try validateSectionSizes(shape: shape, ranges: ranges)
    }

    private static func validateSectionSizes(
        shape: BWSEHeaderShape,
        ranges: BWSESectionRanges
    ) throws(BWSEError) {
        guard shape.hasCompiled else {
            guard ranges.keys.isEmpty, ranges.thresholds.isEmpty, ranges.targetCounts.isEmpty, ranges.targetTokens.isEmpty else {
                throw .invalidBounds(section: "uncompiledPayload")
            }
            return
        }
        let anchorTotal = shape.hasMultiAnchor ? shape.totalAnchorCount : shape.ruleCount
        let expectedKeys = try checkedProduct(try checkedProduct(anchorTotal, shape.projectedDim), 2)
        let expectedThresholds = try checkedProduct(anchorTotal, 4)
        let expectedCounts = try checkedProduct(shape.ruleCount, 4)
        guard ranges.keys.count == expectedKeys else { throw .invalidBounds(section: "keys") }
        guard ranges.thresholds.count == expectedThresholds else { throw .invalidBounds(section: "thresholds") }
        guard ranges.targetCounts.count == expectedCounts else { throw .invalidBounds(section: "targetCounts") }
        guard ranges.targetTokens.count.isMultiple(of: 4) else { throw .invalidBounds(section: "targetTokens") }
        if shape.hasMultiAnchor {
            guard ranges.anchorCounts.count == expectedCounts else { throw .invalidBounds(section: "anchorCounts") }
        }
    }
}
