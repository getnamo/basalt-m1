import Foundation

public struct FixedRecordFieldDescriptor: Sendable, Equatable {
    public enum Kind: UInt32, Sendable, Equatable, CaseIterable {
        case gateWeight = 0
        case gateScales = 1
        case gateBiases = 2
        case upWeight = 3
        case upScales = 4
        case upBiases = 5
        case downWeight = 6
        case downScales = 7
        case downBiases = 8
    }

    public let kind: Kind
    public let byteOffset: Int
    public let byteCount: Int

    public init(kind: Kind, byteOffset: Int, byteCount: Int) {
        self.kind = kind
        self.byteOffset = byteOffset
        self.byteCount = byteCount
    }
}

public enum FixedRecordPackError: LocalizedError, Equatable, Sendable {
    case truncatedHeader(expected: Int, actual: Int)
    case badMagic
    case unsupportedVersion(UInt32)
    case invalidDimensions(layerCount: Int, expertsPerLayer: Int)
    case invalidQuantization(quantBits: Int, groupSize: Int)
    case misalignedHeader(headerBytes: Int, alignment: Int)
    case misalignedStride(recordStrideBytes: Int, alignment: Int)
    case invalidPayloadSize(payloadBytes: Int, recordStrideBytes: Int)
    case invalidFieldLayout(String)
    case integerOverflow
    case truncatedFile(expected: Int64, actual: Int64)

    public var errorDescription: String? {
        switch self {
        case .truncatedHeader(let expected, let actual):
            "Fixed-record expert pack header truncated: expected at least \(expected) bytes, got \(actual)."
        case .badMagic:
            "Fixed-record expert pack has invalid magic header (expected BEXP)."
        case .unsupportedVersion(let version):
            "Fixed-record expert pack version \(version) is unsupported (expected \(FixedRecordExpertPackHeader.currentVersion))."
        case .invalidDimensions(let layers, let experts):
            "Fixed-record expert pack has invalid dimensions: layers=\(layers), expertsPerLayer=\(experts)."
        case .invalidQuantization(let bits, let groupSize):
            "Fixed-record expert pack has invalid quantization: bits=\(bits), groupSize=\(groupSize)."
        case .misalignedHeader(let headerBytes, let alignment):
            "Fixed-record expert pack header size \(headerBytes) is invalid or not aligned to \(alignment) bytes."
        case .misalignedStride(let stride, let alignment):
            "Fixed-record expert pack record stride \(stride) is invalid or not aligned to \(alignment) bytes."
        case .invalidPayloadSize(let payload, let stride):
            "Fixed-record expert pack payload size \(payload) must be in 1...\(stride)."
        case .invalidFieldLayout(let reason):
            "Fixed-record expert pack has invalid field layout: \(reason)."
        case .integerOverflow:
            "Fixed-record expert pack size or offset calculation overflowed."
        case .truncatedFile(let expected, let actual):
            "Fixed-record expert pack file is truncated: expected at least \(expected) bytes, got \(actual)."
        }
    }
}

public struct FixedRecordExpertPackHeader: Sendable, Equatable {
    public struct Geometry: Sendable, Equatable {
        public let layerCount: Int
        public let expertsPerLayer: Int

        public init(layerCount: Int, expertsPerLayer: Int) {
            self.layerCount = layerCount
            self.expertsPerLayer = expertsPerLayer
        }
    }

    public struct QuantizationSpec: Sendable, Equatable {
        public let bits: Int
        public let groupSize: Int

        public init(bits: Int, groupSize: Int) {
            self.bits = bits
            self.groupSize = groupSize
        }
    }

    public struct RecordLayout: Sendable, Equatable {
        public let headerBytes: Int
        public let recordStrideBytes: Int
        public let payloadBytesPerRecord: Int
        public let fields: [FixedRecordFieldDescriptor]

        public init(
            headerBytes: Int,
            recordStrideBytes: Int,
            payloadBytesPerRecord: Int,
            fields: [FixedRecordFieldDescriptor]
        ) {
            self.headerBytes = headerBytes
            self.recordStrideBytes = recordStrideBytes
            self.payloadBytesPerRecord = payloadBytesPerRecord
            self.fields = fields
        }

        public static func aligned(
            fields: [FixedRecordFieldDescriptor],
            alignment: Int = FixedRecordExpertPackHeader.minimumAlignmentBytes
        ) -> RecordLayout? {
            guard let headerBytes = FixedRecordExpertPackHeader.minimumHeaderBytes(
                fieldCount: fields.count,
                alignment: alignment
            ) else {
                return nil
            }
            var payload = 0
            for field in fields {
                guard field.byteOffset >= 0, field.byteCount >= 0 else { return nil }
                let (end, overflow) = field.byteOffset.addingReportingOverflow(field.byteCount)
                guard !overflow else { return nil }
                if end > payload { payload = end }
            }
            guard payload > 0,
                  let stride = FixedRecordExpertPackHeader.alignUp(payload, to: alignment)
            else {
                return nil
            }
            return RecordLayout(
                headerBytes: headerBytes,
                recordStrideBytes: stride,
                payloadBytesPerRecord: payload,
                fields: fields
            )
        }
    }

    public static let magicWord: UInt32 = 0x5058_4542
    public static let currentVersion: UInt32 = 1
    public static let fixedPrefixBytes = 64
    public static let fieldEntryBytes = 24
    public static let minimumAlignmentBytes = 64
    public static let maxFieldCount = 64

    public let version: UInt32
    public let geometry: Geometry
    public let layout: RecordLayout
    public let quantization: QuantizationSpec

    public init(
        version: UInt32 = currentVersion,
        geometry: Geometry,
        layout: RecordLayout,
        quantization: QuantizationSpec
    ) {
        self.version = version
        self.geometry = geometry
        self.layout = layout
        self.quantization = quantization
    }

    public var layerCount: Int { geometry.layerCount }
    public var expertsPerLayer: Int { geometry.expertsPerLayer }
    public var headerBytes: Int { layout.headerBytes }
    public var recordStrideBytes: Int { layout.recordStrideBytes }
    public var payloadBytesPerRecord: Int { layout.payloadBytesPerRecord }
    public var fields: [FixedRecordFieldDescriptor] { layout.fields }
    public var quantBits: Int { quantization.bits }
    public var groupSize: Int { quantization.groupSize }

    public var totalRecords: Int64? {
        guard layerCount > 0, expertsPerLayer > 0 else { return nil }
        let (count, overflow) = Int64(layerCount).multipliedReportingOverflow(by: Int64(expertsPerLayer))
        return overflow ? nil : count
    }

    public var expectedFileBytes: Int64? {
        guard headerBytes >= Self.fixedPrefixBytes,
              recordStrideBytes > 0,
              let records = totalRecords
        else {
            return nil
        }
        let (payloadTotal, ov1) = records.multipliedReportingOverflow(by: Int64(recordStrideBytes))
        guard !ov1 else { return nil }
        let (total, ov2) = Int64(headerBytes).addingReportingOverflow(payloadTotal)
        return ov2 ? nil : total
    }

    public func field(for kind: FixedRecordFieldDescriptor.Kind) -> FixedRecordFieldDescriptor? {
        fields.first { $0.kind == kind }
    }

    public static func alignUp(_ value: Int, to alignment: Int = minimumAlignmentBytes) -> Int? {
        guard value >= 0, alignment > 0 else { return nil }
        let (added, overflow) = value.addingReportingOverflow(alignment - 1)
        guard !overflow else { return nil }
        return (added / alignment) * alignment
    }

    public static func minimumHeaderBytes(fieldCount: Int, alignment: Int = minimumAlignmentBytes) -> Int? {
        guard fieldCount >= 0, fieldCount <= maxFieldCount,
              alignment >= minimumAlignmentBytes,
              alignment.isMultiple(of: minimumAlignmentBytes),
              let raw = requiredHeaderBytes(fieldCount: fieldCount)
        else {
            return nil
        }
        return alignUp(raw, to: alignment)
    }

    static func requiredHeaderBytes(fieldCount: Int) -> Int? {
        guard fieldCount >= 0 else { return nil }
        let (fieldsBytes, ov1) = fieldCount.multipliedReportingOverflow(by: fieldEntryBytes)
        guard !ov1 else { return nil }
        let (total, ov2) = fixedPrefixBytes.addingReportingOverflow(fieldsBytes)
        return ov2 ? nil : total
    }
}

extension FixedRecordExpertPackHeader {
    public func recordRange(layer: Int, expert: Int) -> Range<Int64>? {
        guard let start = recordStartOffset(layer: layer, expert: expert) else { return nil }
        let (end, overflow) = start.addingReportingOverflow(Int64(recordStrideBytes))
        guard !overflow else { return nil }
        return start ..< end
    }

    public func payloadRange(layer: Int, expert: Int) -> Range<Int64>? {
        guard let start = recordStartOffset(layer: layer, expert: expert) else { return nil }
        let (end, overflow) = start.addingReportingOverflow(Int64(payloadBytesPerRecord))
        guard !overflow else { return nil }
        return start ..< end
    }

    public func fieldRange(
        _ kind: FixedRecordFieldDescriptor.Kind,
        layer: Int,
        expert: Int
    ) -> Range<Int64>? {
        guard let descriptor = field(for: kind),
              descriptor.byteOffset >= 0,
              descriptor.byteCount >= 0,
              let recordStart = recordStartOffset(layer: layer, expert: expert)
        else {
            return nil
        }
        let (fieldEnd, ov0) = descriptor.byteOffset.addingReportingOverflow(descriptor.byteCount)
        guard !ov0, fieldEnd <= payloadBytesPerRecord else { return nil }
        let (start, ov1) = recordStart.addingReportingOverflow(Int64(descriptor.byteOffset))
        guard !ov1 else { return nil }
        let (end, ov2) = start.addingReportingOverflow(Int64(descriptor.byteCount))
        guard !ov2 else { return nil }
        return start ..< end
    }

    private var hasAlignedRecordLayout: Bool {
        headerBytes >= Self.fixedPrefixBytes
            && headerBytes.isMultiple(of: Self.minimumAlignmentBytes)
            && recordStrideBytes > 0
            && recordStrideBytes.isMultiple(of: Self.minimumAlignmentBytes)
            && payloadBytesPerRecord > 0
            && payloadBytesPerRecord <= recordStrideBytes
    }

    private func recordStartOffset(layer: Int, expert: Int) -> Int64? {
        guard hasAlignedRecordLayout,
              layer >= 0, layer < layerCount,
              expert >= 0, expert < expertsPerLayer
        else {
            return nil
        }
        let (layerBase, ov1) = Int64(layer).multipliedReportingOverflow(by: Int64(expertsPerLayer))
        guard !ov1 else { return nil }
        let (recordIndex, ov2) = layerBase.addingReportingOverflow(Int64(expert))
        guard !ov2 else { return nil }
        let (byteDelta, ov3) = recordIndex.multipliedReportingOverflow(by: Int64(recordStrideBytes))
        guard !ov3 else { return nil }
        let (start, ov4) = Int64(headerBytes).addingReportingOverflow(byteDelta)
        return ov4 ? nil : start
    }
}

extension FixedRecordExpertPackHeader {
    public func encodeHeader() -> Data {
        let capacity = max(headerBytes, Self.fixedPrefixBytes + fields.count * Self.fieldEntryBytes)
        var data = Data()
        data.reserveCapacity(capacity)
        Self.appendLE(Self.magicWord, to: &data)
        Self.appendLE(version, to: &data)
        Self.appendLE(UInt32(clamping: layerCount), to: &data)
        Self.appendLE(UInt32(clamping: expertsPerLayer), to: &data)
        Self.appendLE(UInt64(clamping: recordStrideBytes), to: &data)
        Self.appendLE(UInt64(clamping: headerBytes), to: &data)
        Self.appendLE(UInt64(clamping: payloadBytesPerRecord), to: &data)
        Self.appendLE(UInt32(clamping: quantBits), to: &data)
        Self.appendLE(UInt32(clamping: groupSize), to: &data)
        Self.appendLE(UInt32(clamping: fields.count), to: &data)
        Self.appendLE(UInt32(0), to: &data)
        Self.appendLE(UInt64(0), to: &data)
        for descriptor in fields {
            Self.appendLE(descriptor.kind.rawValue, to: &data)
            Self.appendLE(UInt32(0), to: &data)
            Self.appendLE(UInt64(clamping: descriptor.byteOffset), to: &data)
            Self.appendLE(UInt64(clamping: descriptor.byteCount), to: &data)
        }
        if data.count < headerBytes {
            data.append(Data(count: headerBytes - data.count))
        }
        return data
    }

    public static func decodeHeader(
        from data: Data,
        fileSize: Int64
    ) throws(FixedRecordPackError) -> FixedRecordExpertPackHeader {
        try decodeHeader(from: data.bytes, fileSize: fileSize)
    }

    public static func decodeHeader(
        from raw: RawSpan,
        fileSize: Int64
    ) throws(FixedRecordPackError) -> FixedRecordExpertPackHeader {
        guard raw.byteCount >= fixedPrefixBytes else {
            throw .truncatedHeader(expected: fixedPrefixBytes, actual: raw.byteCount)
        }
        let magic: UInt32 = loadLE(raw, at: 0)
        guard magic == magicWord else { throw .badMagic }
        let version: UInt32 = loadLE(raw, at: 4)
        guard version == currentVersion else { throw .unsupportedVersion(version) }
        let layerCount = try checkedInt(loadLE(raw, at: 8) as UInt32)
        let expertsPerLayer = try checkedInt(loadLE(raw, at: 12) as UInt32)
        let recordStrideBytes = try checkedInt(loadLE(raw, at: 16) as UInt64)
        let headerBytes = try checkedInt(loadLE(raw, at: 24) as UInt64)
        let payloadBytesPerRecord = try checkedInt(loadLE(raw, at: 32) as UInt64)
        let quantBits = try checkedInt(loadLE(raw, at: 40) as UInt32)
        let groupSize = try checkedInt(loadLE(raw, at: 44) as UInt32)
        let fieldCount = try checkedInt(loadLE(raw, at: 48) as UInt32)
        try validateHeaderEnvelope(rawByteCount: raw.byteCount, headerBytes: headerBytes, fieldCount: fieldCount)
        let fields = try decodeFields(from: raw, count: fieldCount)
        let header = FixedRecordExpertPackHeader(
            version: version,
            geometry: Geometry(layerCount: layerCount, expertsPerLayer: expertsPerLayer),
            layout: RecordLayout(
                headerBytes: headerBytes,
                recordStrideBytes: recordStrideBytes,
                payloadBytesPerRecord: payloadBytesPerRecord,
                fields: fields
            ),
            quantization: QuantizationSpec(bits: quantBits, groupSize: groupSize)
        )
        try header.validate(fileSize: fileSize)
        return header
    }

    public func validate(fileSize: Int64? = nil) throws(FixedRecordPackError) {
        try validateMetadata()
        try validateAlignment()
        try validateFields()
        guard let expected = expectedFileBytes else { throw .integerOverflow }
        if let fileSize, fileSize < expected {
            throw .truncatedFile(expected: expected, actual: fileSize)
        }
    }
}

extension FixedRecordExpertPackHeader {
    private static func validateHeaderEnvelope(
        rawByteCount: Int,
        headerBytes: Int,
        fieldCount: Int
    ) throws(FixedRecordPackError) {
        guard fieldCount <= maxFieldCount else {
            throw .invalidFieldLayout("field count \(fieldCount) exceeds maximum \(maxFieldCount)")
        }
        guard let minHeader = requiredHeaderBytes(fieldCount: fieldCount) else {
            throw .integerOverflow
        }
        guard headerBytes >= minHeader, headerBytes.isMultiple(of: minimumAlignmentBytes) else {
            throw .misalignedHeader(headerBytes: headerBytes, alignment: minimumAlignmentBytes)
        }
        guard rawByteCount >= headerBytes else {
            throw .truncatedHeader(expected: headerBytes, actual: rawByteCount)
        }
    }

    private func validateMetadata() throws(FixedRecordPackError) {
        guard version == Self.currentVersion else { throw .unsupportedVersion(version) }
        guard layerCount > 0, expertsPerLayer > 0 else {
            throw .invalidDimensions(layerCount: layerCount, expertsPerLayer: expertsPerLayer)
        }
        guard quantBits > 0, quantBits <= 32, groupSize >= 0 else {
            throw .invalidQuantization(quantBits: quantBits, groupSize: groupSize)
        }
    }

    private func validateAlignment() throws(FixedRecordPackError) {
        guard recordStrideBytes > 0, recordStrideBytes.isMultiple(of: Self.minimumAlignmentBytes) else {
            throw .misalignedStride(recordStrideBytes: recordStrideBytes, alignment: Self.minimumAlignmentBytes)
        }
        guard payloadBytesPerRecord > 0, payloadBytesPerRecord <= recordStrideBytes else {
            throw .invalidPayloadSize(payloadBytes: payloadBytesPerRecord, recordStrideBytes: recordStrideBytes)
        }
        guard fields.count <= Self.maxFieldCount else {
            throw .invalidFieldLayout("field count \(fields.count) exceeds maximum \(Self.maxFieldCount)")
        }
        guard let minHeader = Self.requiredHeaderBytes(fieldCount: fields.count) else {
            throw .integerOverflow
        }
        guard headerBytes >= minHeader, headerBytes.isMultiple(of: Self.minimumAlignmentBytes) else {
            throw .misalignedHeader(headerBytes: headerBytes, alignment: Self.minimumAlignmentBytes)
        }
    }

    private func validateFields() throws(FixedRecordPackError) {
        var seen: Set<FixedRecordFieldDescriptor.Kind> = []
        var spans: [(start: Int, end: Int)] = []
        spans.reserveCapacity(fields.count)
        for descriptor in fields {
            guard seen.insert(descriptor.kind).inserted else {
                throw .invalidFieldLayout("duplicate field kind \(descriptor.kind.rawValue)")
            }
            guard descriptor.byteOffset >= 0, descriptor.byteCount >= 0 else {
                throw .invalidFieldLayout("negative offset or count for field \(descriptor.kind.rawValue)")
            }
            let (end, overflow) = descriptor.byteOffset.addingReportingOverflow(descriptor.byteCount)
            guard !overflow else { throw .integerOverflow }
            guard end <= payloadBytesPerRecord else {
                throw .invalidFieldLayout("field \(descriptor.kind.rawValue) end \(end) exceeds payload \(payloadBytesPerRecord)")
            }
            if descriptor.byteCount > 0 {
                spans.append((descriptor.byteOffset, end))
            }
        }
        spans.sort { ($0.start, $0.end) < ($1.start, $1.end) }
        var previousEnd = 0
        for span in spans {
            guard span.start >= previousEnd else {
                throw .invalidFieldLayout("overlapping field at offset \(span.start) before \(previousEnd)")
            }
            previousEnd = span.end
        }
    }

    private static func decodeFields(
        from raw: RawSpan,
        count: Int
    ) throws(FixedRecordPackError) -> [FixedRecordFieldDescriptor] {
        var fields: [FixedRecordFieldDescriptor] = []
        fields.reserveCapacity(count)
        for index in 0 ..< count {
            let base = fixedPrefixBytes + index * fieldEntryBytes
            let rawKind: UInt32 = loadLE(raw, at: base)
            guard let kind = FixedRecordFieldDescriptor.Kind(rawValue: rawKind) else {
                throw .invalidFieldLayout("unknown field kind \(rawKind)")
            }
            let byteOffset = try checkedInt(loadLE(raw, at: base + 8) as UInt64)
            let byteCount = try checkedInt(loadLE(raw, at: base + 16) as UInt64)
            fields.append(FixedRecordFieldDescriptor(kind: kind, byteOffset: byteOffset, byteCount: byteCount))
        }
        return fields
    }

    private static func checkedInt<T: UnsignedInteger>(_ value: T) throws(FixedRecordPackError) -> Int {
        guard let converted = Int(exactly: value) else { throw .integerOverflow }
        return converted
    }

    private static func loadLE<T: FixedWidthInteger & BitwiseCopyable>(_ raw: RawSpan, at offset: Int) -> T {
        T(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: offset, as: T.self))
    }

    private static func appendLE<T: FixedWidthInteger>(_ value: T, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }
}
