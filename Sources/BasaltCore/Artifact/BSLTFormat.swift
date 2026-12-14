import CryptoKit
import Foundation

public struct BSLTSemVer: Sendable, Equatable, Codable {
    public let major: UInt16
    public let minor: UInt16
    public let patch: UInt16
    public init(major: UInt16 = 1, minor: UInt16 = 0, patch: UInt16 = 0) {
        (self.major, self.minor, self.patch) = (major, minor, patch)
    }
    public var stringValue: String { "\(major).\(minor).\(patch)" }
}

public struct BSLTFlags: OptionSet, Sendable, Equatable, Codable {
    public let rawValue: UInt32
    public init(rawValue: UInt32) { self.rawValue = rawValue }
    public static let hasSignatureTrailer = BSLTFlags(rawValue: 1 << 0)
    public static let hasQuantDescriptors = BSLTFlags(rawValue: 1 << 1)
    public static let hasDeclarativeIR = BSLTFlags(rawValue: 1 << 2)
    public static let hasLockDigest = BSLTFlags(rawValue: 1 << 3)
    public static let knownMask: UInt32 = 0x0000_000F
}

public enum BSLTTLVType: UInt16, Sendable, Equatable, CaseIterable, Codable {
    case inferredModelSpec = 1, defaultYAMLProfile = 2, basaltLockDigest = 3, declarativeIR = 4
    case modelConfigJSON = 5, tokenizerBundle = 6, quantizationConfigJSON = 7, customExtension = 8
    public var wireName: String {
        switch self {
        case .inferredModelSpec: "inferred_model_spec"
        case .defaultYAMLProfile: "default_yaml_profile"
        case .basaltLockDigest: "basalt_lock_digest"
        case .declarativeIR: "declarative_ir"
        case .modelConfigJSON: "model_config_json"
        case .tokenizerBundle: "tokenizer_bundle"
        case .quantizationConfigJSON: "quantization_config_json"
        case .customExtension: "custom_extension"
        }
    }
}

public struct BSLTTLVEntry: Sendable, Equatable {
    public let type: BSLTTLVType
    public let flags: UInt16
    public let value: Data
    public init(type: BSLTTLVType, flags: UInt16 = 0, value: Data) {
        (self.type, self.flags, self.value) = (type, flags, value)
    }
}

public enum BSLTTensorDType: UInt8, Sendable, Equatable, CaseIterable, Codable {
    case bool = 0, uint8 = 1, uint16 = 2, uint32 = 3, uint64 = 4
    case int8 = 5, int16 = 6, int32 = 7, int64 = 8
    case float16 = 9, bfloat16 = 10, float32 = 11, float64 = 12, fp8E4M3 = 13, qPackedU32 = 14

    public var wireName: String {
        switch self {
        case .bool: "bool"
        case .uint8: "uint8"
        case .uint16: "uint16"
        case .uint32: "uint32"
        case .uint64: "uint64"
        case .int8: "int8"
        case .int16: "int16"
        case .int32: "int32"
        case .int64: "int64"
        case .float16: "float16"
        case .bfloat16: "bfloat16"
        case .float32: "float32"
        case .float64: "float64"
        case .fp8E4M3: "fp8_e4m3"
        case .qPackedU32: "q_packed_u32"
        }
    }

    public var elementBytes: Int {
        switch self {
        case .bool, .uint8, .int8, .fp8E4M3: 1
        case .uint16, .int16, .float16, .bfloat16: 2
        case .uint32, .int32, .float32, .qPackedU32: 4
        case .uint64, .int64, .float64: 8
        }
    }
}

public struct BSLTTensorFlags: OptionSet, Sendable, Equatable {
    public let rawValue: UInt32
    public init(rawValue: UInt32) { self.rawValue = rawValue }
    public static let rotationMatrix = BSLTTensorFlags(rawValue: 1 << 0)
    public static let scaleOrZeroPoint = BSLTTensorFlags(rawValue: 1 << 1)
    public static let moeExpertPacked = BSLTTensorFlags(rawValue: 1 << 2)
}

public enum BSLTQuantScheme: UInt16, Sendable, Equatable, CaseIterable, Codable {
    case dense = 0, affine = 1, mxfp4 = 2, nvfp4 = 3, nf4 = 4
    case macaqAffine = 5, macaqLearnedLevels = 6, macaqVectorCodebook = 7, macaqMXFP4 = 8
    case flatQuant = 9, lirQuant = 10, moeExpertPacked = 11

    public var wireName: String {
        switch self {
        case .dense: "dense"
        case .affine: "affine"
        case .mxfp4: "mxfp4"
        case .nvfp4: "nvfp4"
        case .nf4: "nf4"
        case .macaqAffine: "macaq_affine"
        case .macaqLearnedLevels: "macaq_learned_levels"
        case .macaqVectorCodebook: "macaq_vector_codebook"
        case .macaqMXFP4: "macaq_mxfp4"
        case .flatQuant: "flatquant"
        case .lirQuant: "lirquant"
        case .moeExpertPacked: "moe_expert_packed"
        }
    }
}

public struct BSLTHeader: Sendable, Equatable {
    public let version: BSLTSemVer
    public let headerSize: UInt16
    public let flags: BSLTFlags
    public let pageSize, tlvCount, tensorCount, quantDescriptorCount, headerCRC32: UInt32
    public let tlvOffset, tlvBytes, tensorTableOffset, quantTableOffset: UInt64
    public let payloadBaseOffset, payloadTotalBytes, trailerOffset, trailerBytes: UInt64
    public let metadataSHA256: Data
}

public struct BSLTTensorDescriptor: Sendable, Equatable {
    public struct PayloadLayout: Sendable, Equatable {
        public let dataOffset, dataByteLength, paddedByteLength: UInt64
        public let payloadSHA256: Data

        public init(dataOffset: UInt64, dataByteLength: UInt64, paddedByteLength: UInt64, payloadSHA256: Data) {
            self.dataOffset = dataOffset
            self.dataByteLength = dataByteLength
            self.paddedByteLength = paddedByteLength
            self.payloadSHA256 = payloadSHA256
        }
    }

    public let name: String
    public let dtype: BSLTTensorDType
    public let shape: [UInt64]
    public let quantDescriptorIndex: UInt32?
    public let flags: BSLTTensorFlags
    public let layout: PayloadLayout

    public var dataOffset: UInt64 { layout.dataOffset }
    public var dataByteLength: UInt64 { layout.dataByteLength }
    public var paddedByteLength: UInt64 { layout.paddedByteLength }
    public var payloadSHA256: Data { layout.payloadSHA256 }

    public init(
        name: String, dtype: BSLTTensorDType, shape: [UInt64],
        quantDescriptorIndex: UInt32? = nil, flags: BSLTTensorFlags = [],
        layout: PayloadLayout
    ) {
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.quantDescriptorIndex = quantDescriptorIndex
        self.flags = flags
        self.layout = layout
    }
}

public struct BSLTQuantDescriptor: Sendable, Equatable {
    public static let unsetIndex: UInt64 = UInt64.max

    public struct Parameters: Sendable, Equatable {
        public let hadamardBlock: UInt8
        public let groupSize, subspaceDim, auxDim: UInt32

        public init(hadamardBlock: UInt8 = 0, groupSize: UInt32 = 0, subspaceDim: UInt32 = 0, auxDim: UInt32 = 0) {
            self.hadamardBlock = hadamardBlock
            self.groupSize = groupSize
            self.subspaceDim = subspaceDim
            self.auxDim = auxDim
        }
    }

    public struct TensorBindings: Sendable, Equatable {
        public let primaryTensorIndex, scaleTensorIndex, zeroPointTensorIndex: UInt64?
        public let rotationATensorIndex, rotationBTensorIndex: UInt64?

        public init(
            primaryTensorIndex: UInt64? = nil, scaleTensorIndex: UInt64? = nil,
            zeroPointTensorIndex: UInt64? = nil, rotationATensorIndex: UInt64? = nil,
            rotationBTensorIndex: UInt64? = nil
        ) {
            self.primaryTensorIndex = primaryTensorIndex
            self.scaleTensorIndex = scaleTensorIndex
            self.zeroPointTensorIndex = zeroPointTensorIndex
            self.rotationATensorIndex = rotationATensorIndex
            self.rotationBTensorIndex = rotationBTensorIndex
        }
    }

    public let scheme: BSLTQuantScheme
    public let bits: UInt8
    public let parameters: Parameters
    public let bindings: TensorBindings
    public let moeExpertStrideBytes: UInt64

    public var hadamardBlock: UInt8 { parameters.hadamardBlock }
    public var groupSize: UInt32 { parameters.groupSize }
    public var subspaceDim: UInt32 { parameters.subspaceDim }
    public var auxDim: UInt32 { parameters.auxDim }
    public var primaryTensorIndex: UInt64? { bindings.primaryTensorIndex }
    public var scaleTensorIndex: UInt64? { bindings.scaleTensorIndex }
    public var zeroPointTensorIndex: UInt64? { bindings.zeroPointTensorIndex }
    public var rotationATensorIndex: UInt64? { bindings.rotationATensorIndex }
    public var rotationBTensorIndex: UInt64? { bindings.rotationBTensorIndex }

    public init(
        scheme: BSLTQuantScheme, bits: UInt8,
        parameters: Parameters = Parameters(),
        bindings: TensorBindings = TensorBindings(),
        moeExpertStrideBytes: UInt64 = 0
    ) {
        self.scheme = scheme
        self.bits = bits
        self.parameters = parameters
        self.bindings = bindings
        self.moeExpertStrideBytes = moeExpertStrideBytes
    }
}

public struct BSLTSignatureTrailer: Sendable, Equatable {
    public static let magicBytes: [UInt8] = [0x42, 0x53, 0x49, 0x47]
    public static let algorithmEd25519Merkle: UInt32 = 1
    public static let byteCount: Int = 144
    public let algorithm: UInt32
    public let merkleRoot, publicKey, signature: Data

    public init(algorithm: UInt32, merkleRoot: Data, publicKey: Data, signature: Data) {
        (self.algorithm, self.merkleRoot, self.publicKey, self.signature) = (algorithm, merkleRoot, publicKey, signature)
    }
}

public struct BSLTArtifactManifest: Sendable, Equatable {
    public let header: BSLTHeader
    public let tlvs: [BSLTTLVEntry]
    public let tensors: [BSLTTensorDescriptor]
    public let quantDescriptors: [BSLTQuantDescriptor]
    public let trailer: BSLTSignatureTrailer?

    public init(
        header: BSLTHeader,
        tlvs: [BSLTTLVEntry],
        tensors: [BSLTTensorDescriptor],
        quantDescriptors: [BSLTQuantDescriptor],
        trailer: BSLTSignatureTrailer? = nil
    ) {
        (self.header, self.tlvs, self.tensors, self.quantDescriptors, self.trailer) = (header, tlvs, tensors, quantDescriptors, trailer)
    }

    public func tlvValue(for type: BSLTTLVType) -> Data? { tlvs.first { $0.type == type }?.value }
}

public enum BSLTCodec {
    public static let magicBytes: [UInt8] = [0x42, 0x53, 0x4C, 0x54]
    public static let fixedHeaderBytes = 160
    public static let pageAlignment = 16_384
    public static let headerCRCFieldOffset = 96
    public static let metadataSHA256Offset = 104
    public static let metadataSHA256Length = 32
    public static let quantDescriptorBytes = 64
    public static let maxTLVCount = 65_536
    public static let maxTensorCount = 1_048_576
    public static let maxMetadataBytes = 128 * 1024 * 1024

    public static func alignUp(_ value: UInt64, to alignment: UInt64 = UInt64(pageAlignment)) -> UInt64? {
        guard alignment > 0 else { return nil }
        let (added, overflow) = value.addingReportingOverflow(alignment - 1)
        return overflow ? nil : (added / alignment) * alignment
    }

    public static func decodeHeader(from raw: RawSpan, fileSize: Int64? = nil) throws(BSLTError) -> BSLTHeader {
        guard raw.byteCount >= fixedHeaderBytes else {
            throw .truncatedData(expected: Int64(fixedHeaderBytes), actual: Int64(raw.byteCount))
        }
        guard (0 ..< 4).allSatisfy({ raw[$0] == magicBytes[$0] }) else { throw .badMagic }
        let version = BSLTSemVer(major: loadLE(raw, at: 4), minor: loadLE(raw, at: 6), patch: loadLE(raw, at: 8))
        guard version.major == 1 else { throw .unsupportedVersion(major: version.major, minor: version.minor, patch: version.patch) }
        let headerSize: UInt16 = loadLE(raw, at: 10)
        let rawFlags: UInt32 = loadLE(raw, at: 12)
        let pageSize: UInt32 = loadLE(raw, at: 16)
        try validatePrefixMetadata(headerSize: headerSize, flags: rawFlags, pageSize: pageSize)
        let storedCRC: UInt32 = loadLE(raw, at: headerCRCFieldOffset)
        let computedCRC = BSLTIntegrity.crc32(raw.extracting(0 ..< headerCRCFieldOffset))
        guard storedCRC == computedCRC else { throw .headerCRCMismatch(expected: storedCRC, actual: computedCRC) }
        guard (loadLE(raw, at: 100) as UInt32) == 0 else { throw .invalidHeader("reserved field must be 0") }
        let header = BSLTHeader(
            version: version, headerSize: headerSize, flags: BSLTFlags(rawValue: rawFlags), pageSize: pageSize,
            tlvCount: loadLE(raw, at: 20), tensorCount: loadLE(raw, at: 40), quantDescriptorCount: loadLE(raw, at: 44),
            headerCRC32: storedCRC, tlvOffset: loadLE(raw, at: 24), tlvBytes: loadLE(raw, at: 32),
            tensorTableOffset: loadLE(raw, at: 48), quantTableOffset: loadLE(raw, at: 56),
            payloadBaseOffset: loadLE(raw, at: 64), payloadTotalBytes: loadLE(raw, at: 72),
            trailerOffset: loadLE(raw, at: 80), trailerBytes: loadLE(raw, at: 88),
            metadataSHA256: copyBytes(raw, from: metadataSHA256Offset, count: metadataSHA256Length))
        try validateHeaderEnvelope(header, fileSize: fileSize)
        return header
    }

    public static func decodeManifest(
        from raw: RawSpan, fileSize: Int64? = nil, verifyMerkle: Bool = true, publicKey: Curve25519.Signing.PublicKey? = nil
    ) throws(BSLTError) -> BSLTArtifactManifest {
        let header = try decodeHeader(from: raw, fileSize: fileSize)
        let metaEnd = try checkedInt(header.payloadBaseOffset)
        guard raw.byteCount >= metaEnd else { throw .truncatedData(expected: Int64(metaEnd), actual: Int64(raw.byteCount)) }
        guard BSLTIntegrity.canonicalMetadataSHA256(raw.extracting(0 ..< metaEnd)) == header.metadataSHA256 else {
            throw .metadataSHA256Mismatch
        }
        let tlvs = try decodeTLVs(from: raw, header: header)
        let quants = try decodeQuantDescriptors(from: raw, header: header)
        let tensors = try decodeTensorDescriptors(from: raw, header: header, fileSize: fileSize ?? Int64(raw.byteCount))
        let trailer = try decodeAndVerifyTrailer(from: raw, header: header, verifyMerkle: verifyMerkle, publicKey: publicKey)
        return BSLTArtifactManifest(header: header, tlvs: tlvs, tensors: tensors, quantDescriptors: quants, trailer: trailer)
    }
}

extension BSLTCodec {
    private static func validatePrefixMetadata(headerSize: UInt16, flags: UInt32, pageSize: UInt32) throws(BSLTError) {
        guard Int(headerSize) >= fixedHeaderBytes, Int(headerSize) <= pageAlignment else {
            throw .invalidHeader("header_size \(headerSize) out of bounds")
        }
        guard (flags & ~BSLTFlags.knownMask) == 0 else {
            throw .invalidHeader("unknown flags 0x\(String(flags, radix: 16))")
        }
        guard pageSize == UInt32(pageAlignment) else {
            throw .invalidAlignment(field: "page_size", value: UInt64(pageSize))
        }
    }

    private static func validateHeaderEnvelope(_ h: BSLTHeader, fileSize: Int64?) throws(BSLTError) {
        guard h.tlvCount <= UInt32(maxTLVCount), h.tensorCount <= UInt32(maxTensorCount),
              h.quantDescriptorCount <= UInt32(maxTensorCount) else { throw .invalidHeader("directory count exceeds limit") }
        guard h.payloadBaseOffset >= UInt64(pageAlignment), h.payloadBaseOffset % UInt64(pageAlignment) == 0 else {
            throw .invalidAlignment(field: "payload_base_offset", value: h.payloadBaseOffset)
        }
        guard h.payloadTotalBytes % UInt64(pageAlignment) == 0 else {
            throw .invalidAlignment(field: "payload_total_bytes", value: h.payloadTotalBytes)
        }
        guard h.payloadBaseOffset <= UInt64(maxMetadataBytes) else { throw .invalidHeader("payload_base_offset exceeds cap") }
        let (payloadEnd, ov1) = h.payloadBaseOffset.addingReportingOverflow(h.payloadTotalBytes)
        guard !ov1 else { throw .integerOverflow }
        try validateTrailerEnvelope(h, payloadEnd: payloadEnd)
        let (expectedEnd, ov2) = payloadEnd.addingReportingOverflow(h.trailerBytes)
        guard !ov2 else { throw .integerOverflow }
        if let fileSize, Int64(bitPattern: expectedEnd) < 0 || fileSize < Int64(expectedEnd) {
            throw .truncatedData(expected: Int64(expectedEnd), actual: fileSize)
        }
    }

    private static func validateTrailerEnvelope(_ h: BSLTHeader, payloadEnd: UInt64) throws(BSLTError) {
        if h.flags.contains(.hasSignatureTrailer) {
            guard h.trailerBytes == UInt64(BSLTSignatureTrailer.byteCount), h.trailerOffset == payloadEnd else {
                throw .invalidSignatureTrailer("unexpected trailer offset or byte count")
            }
        } else if h.trailerOffset != 0 || h.trailerBytes != 0 {
            throw .invalidHeader("trailer fields must be 0 when unsigned")
        }
    }

    private static func decodeTLVs(from raw: RawSpan, header: BSLTHeader) throws(BSLTError) -> [BSLTTLVEntry] {
        guard header.tlvCount > 0 else { return [] }
        let (start, bytes) = (try checkedInt(header.tlvOffset), try checkedInt(header.tlvBytes))
        let (end, ov) = start.addingReportingOverflow(bytes)
        guard !ov, start >= Int(header.headerSize), end <= Int(header.payloadBaseOffset) else {
            throw .invalidTLV("TLV directory out of bounds")
        }
        var (cursor, out) = (start, [BSLTTLVEntry]())
        out.reserveCapacity(Int(header.tlvCount))
        for _ in 0 ..< header.tlvCount {
            guard cursor + 8 <= end else { throw .invalidTLV("truncated TLV header") }
            guard let kind = BSLTTLVType(rawValue: loadLE(raw, at: cursor)) else { throw .invalidTLV("unknown TLV type") }
            let flags: UInt16 = loadLE(raw, at: cursor + 2)
            let length = try checkedInt(loadLE(raw, at: cursor + 4) as UInt32)
            let valStart = cursor + 8
            guard let paddedLen = alignUp(UInt64(length), to: 8), let step = Int(exactly: paddedLen),
                  valStart + length <= end, valStart + step <= end else { throw .invalidTLV("TLV entry out of bounds") }
            out.append(BSLTTLVEntry(type: kind, flags: flags, value: copyBytes(raw, from: valStart, count: length)))
            cursor = valStart + step
        }
        guard cursor == end else { throw .invalidTLV("TLV byte span mismatch") }
        return out
    }

    private static func decodeQuantDescriptors(from raw: RawSpan, header: BSLTHeader) throws(BSLTError) -> [BSLTQuantDescriptor] {
        guard header.quantDescriptorCount > 0 else { return [] }
        let (start, count) = (try checkedInt(header.quantTableOffset), Int(header.quantDescriptorCount))
        let (bytes, ov1) = count.multipliedReportingOverflow(by: quantDescriptorBytes)
        let (end, ov2) = start.addingReportingOverflow(bytes)
        guard !ov1, !ov2, start >= Int(header.headerSize), end <= Int(header.payloadBaseOffset) else {
            throw .invalidQuantDescriptor("quant descriptor table out of bounds")
        }
        var out: [BSLTQuantDescriptor] = []
        out.reserveCapacity(count)
        for i in 0 ..< count {
            let off = start + i * quantDescriptorBytes
            guard let scheme = BSLTQuantScheme(rawValue: loadLE(raw, at: off)) else {
                throw .invalidQuantDescriptor("unknown scheme")
            }
            out.append(BSLTQuantDescriptor(
                scheme: scheme, bits: raw[off + 2],
                parameters: BSLTQuantDescriptor.Parameters(
                    hadamardBlock: raw[off + 3], groupSize: loadLE(raw, at: off + 4),
                    subspaceDim: loadLE(raw, at: off + 8), auxDim: loadLE(raw, at: off + 12)),
                bindings: BSLTQuantDescriptor.TensorBindings(
                    primaryTensorIndex: try optIndex(raw, at: off + 16, limit: header.tensorCount),
                    scaleTensorIndex: try optIndex(raw, at: off + 24, limit: header.tensorCount),
                    zeroPointTensorIndex: try optIndex(raw, at: off + 32, limit: header.tensorCount),
                    rotationATensorIndex: try optIndex(raw, at: off + 40, limit: header.tensorCount),
                    rotationBTensorIndex: try optIndex(raw, at: off + 48, limit: header.tensorCount)),
                moeExpertStrideBytes: loadLE(raw, at: off + 56)))
        }
        return out
    }

    private static func optIndex(_ raw: RawSpan, at off: Int, limit: UInt32) throws(BSLTError) -> UInt64? {
        let v: UInt64 = loadLE(raw, at: off)
        if v == BSLTQuantDescriptor.unsetIndex { return nil }
        guard v < UInt64(limit) else { throw .invalidQuantDescriptor("tensor index out of range") }
        return v
    }
}

extension BSLTCodec {
    private static func decodeTensorDescriptors(
        from raw: RawSpan, header: BSLTHeader, fileSize: Int64
    ) throws(BSLTError) -> [BSLTTensorDescriptor] {
        guard header.tensorCount > 0 else { return [] }
        let start = try checkedInt(header.tensorTableOffset)
        let limit = header.quantDescriptorCount > 0 ? Int(header.quantTableOffset) : Int(header.payloadBaseOffset)
        guard start >= Int(header.headerSize), start <= limit else { throw .invalidTensorDescriptor("tensor table out of bounds") }
        var (cursor, out) = (start, [BSLTTensorDescriptor]())
        var occupied: [(UInt64, UInt64)] = []
        var seen: Set<String> = []
        out.reserveCapacity(Int(header.tensorCount))
        for _ in 0 ..< header.tensorCount {
            let d = try decodeOneTensor(from: raw, cursor: &cursor, limit: limit, header: header, fileSize: fileSize)
            guard seen.insert(d.name).inserted else { throw .invalidTensorDescriptor("duplicate name '\(d.name)'") }
            if d.paddedByteLength > 0 { occupied.append((d.dataOffset, d.dataOffset + d.paddedByteLength)) }
            out.append(d)
        }
        occupied.sort { $0.0 < $1.0 }
        var prevEnd = header.payloadBaseOffset
        for (s, e) in occupied {
            guard s >= prevEnd else { throw .invalidTensorDescriptor("overlapping tensor ranges") }
            prevEnd = e
        }
        return out
    }

    private static func decodeOneTensor(
        from raw: RawSpan, cursor: inout Int, limit: Int, header: BSLTHeader, fileSize: Int64
    ) throws(BSLTError) -> BSLTTensorDescriptor {
        guard cursor + 72 <= limit else { throw .invalidTensorDescriptor("truncated descriptor header") }
        let recBytes = try checkedInt(loadLE(raw, at: cursor) as UInt32)
        let nameLen = Int(loadLE(raw, at: cursor + 4) as UInt16)
        let ndim = Int(raw[cursor + 6])
        guard recBytes >= 72, recBytes % 8 == 0, cursor + recBytes <= limit else {
            throw .invalidTensorDescriptor("invalid record byte size")
        }
        guard nameLen > 0, ndim < 16, let dtype = BSLTTensorDType(rawValue: raw[cursor + 7]) else {
            throw .invalidTensorDescriptor("invalid tensor dtype or rank")
        }
        let rawQ: UInt32 = loadLE(raw, at: cursor + 8)
        let qIdx: UInt32? = rawQ == UInt32.max ? nil : rawQ
        if let qIdx, qIdx >= header.quantDescriptorCount { throw .invalidTensorDescriptor("quant index out of range") }
        let (dataOff, dataLen, padLen): (UInt64, UInt64, UInt64) = (loadLE(raw, at: cursor + 16), loadLE(raw, at: cursor + 24), loadLE(raw, at: cursor + 32))
        try validateTensorPayloadSpan(offset: dataOff, length: dataLen, padded: padLen, header: header, fileSize: fileSize)
        let nameOff = cursor + 72 + ndim * 8
        guard nameOff + nameLen <= cursor + recBytes else { throw .invalidTensorDescriptor("name exceeds record") }
        let shape = (0 ..< ndim).map { loadLE(raw, at: cursor + 72 + $0 * 8) as UInt64 }
        guard let name = String(bytes: copyBytes(raw, from: nameOff, count: nameLen), encoding: .utf8), !name.contains("\0") else {
            throw .invalidTensorDescriptor("invalid tensor name")
        }
        let flags = BSLTTensorFlags(rawValue: loadLE(raw, at: cursor + 12))
        let sha = copyBytes(raw, from: cursor + 40, count: 32)
        cursor += recBytes
        return BSLTTensorDescriptor(
            name: name, dtype: dtype, shape: shape, quantDescriptorIndex: qIdx, flags: flags,
            layout: BSLTTensorDescriptor.PayloadLayout(
                dataOffset: dataOff, dataByteLength: dataLen, paddedByteLength: padLen, payloadSHA256: sha))
    }

    private static func validateTensorPayloadSpan(
        offset: UInt64, length: UInt64, padded: UInt64, header: BSLTHeader, fileSize: Int64
    ) throws(BSLTError) {
        guard offset >= header.payloadBaseOffset, offset % UInt64(pageAlignment) == 0 else {
            throw .invalidAlignment(field: "data_offset", value: offset)
        }
        guard padded % UInt64(pageAlignment) == 0, length <= padded, alignUp(length) == padded else {
            throw .invalidAlignment(field: "padded_byte_length", value: padded)
        }
        let (endOff, ov) = offset.addingReportingOverflow(padded)
        guard !ov, endOff <= header.payloadBaseOffset + header.payloadTotalBytes,
              Int64(bitPattern: endOff) >= 0, Int64(endOff) <= fileSize else {
            throw .invalidTensorDescriptor("tensor payload exceeds bounds")
        }
    }

    private static func decodeAndVerifyTrailer(
        from raw: RawSpan, header: BSLTHeader, verifyMerkle: Bool, publicKey: Curve25519.Signing.PublicKey?
    ) throws(BSLTError) -> BSLTSignatureTrailer? {
        guard header.flags.contains(.hasSignatureTrailer) else { return nil }
        let (tOff, tLen) = (try checkedInt(header.trailerOffset), try checkedInt(header.trailerBytes))
        guard tLen == BSLTSignatureTrailer.byteCount, raw.byteCount >= tOff + tLen else { throw .invalidSignatureTrailer("truncated") }
        guard (0 ..< 4).allSatisfy({ raw[tOff + $0] == BSLTSignatureTrailer.magicBytes[$0] }) else {
            throw .invalidSignatureTrailer("bad trailer magic")
        }
        let alg: UInt32 = loadLE(raw, at: tOff + 4)
        guard alg == BSLTSignatureTrailer.algorithmEd25519Merkle else { throw .invalidSignatureTrailer("unsupported alg \(alg)") }
        let (merkle, pub, sig) = (copyBytes(raw, from: tOff + 8, count: 32), copyBytes(raw, from: tOff + 40, count: 32), copyBytes(raw, from: tOff + 72, count: 64))
        if verifyMerkle {
            let (pStart, pBytes) = (try checkedInt(header.payloadBaseOffset), try checkedInt(header.payloadTotalBytes))
            guard BSLTIntegrity.merkleRoot(payload: raw.extracting(pStart ..< pStart + pBytes)) == merkle else { throw .merkleRootMismatch }
        }
        let key = try resolveVerifierKey(rawPublicKey: pub, expectedKey: publicKey)
        guard key.isValidSignature(sig, for: BSLTIntegrity.signatureMessage(metadataSHA256: header.metadataSHA256, merkleRoot: merkle)) else {
            throw .signatureVerificationFailed
        }
        return BSLTSignatureTrailer(algorithm: alg, merkleRoot: merkle, publicKey: pub, signature: sig)
    }

    private static func resolveVerifierKey(
        rawPublicKey: Data, expectedKey: Curve25519.Signing.PublicKey?
    ) throws(BSLTError) -> Curve25519.Signing.PublicKey {
        if let expectedKey {
            guard expectedKey.rawRepresentation == rawPublicKey else { throw .signatureVerificationFailed }
            return expectedKey
        }
        guard let parsed = try? Curve25519.Signing.PublicKey(rawRepresentation: rawPublicKey) else {
            throw .signatureVerificationFailed
        }
        return parsed
    }

    static func checkedInt<T: UnsignedInteger>(_ v: T) throws(BSLTError) -> Int {
        guard let out = Int(exactly: v) else { throw .integerOverflow }
        return out
    }
    static func loadLE<T: FixedWidthInteger & BitwiseCopyable>(_ raw: RawSpan, at off: Int) -> T {
        T(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: off, as: T.self))
    }
    static func copyBytes(_ raw: RawSpan, from off: Int, count: Int) -> Data {
        guard count > 0 else { return Data() }
        return raw.extracting(off ..< off + count).withUnsafeBytes { buf in
            guard let ptr = buf.baseAddress else { return Data() }
            return Data(bytes: ptr, count: buf.count)
        }
    }
}
