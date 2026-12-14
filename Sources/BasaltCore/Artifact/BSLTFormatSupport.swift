import CryptoKit
import Foundation

public enum BSLTError: LocalizedError, Equatable, Sendable {
    case truncatedData(expected: Int64, actual: Int64)
    case badMagic
    case unsupportedVersion(major: UInt16, minor: UInt16, patch: UInt16)
    case invalidHeader(String)
    case invalidAlignment(field: String, value: UInt64)
    case integerOverflow
    case headerCRCMismatch(expected: UInt32, actual: UInt32)
    case metadataSHA256Mismatch
    case invalidTLV(String)
    case invalidTensorDescriptor(String)
    case invalidQuantDescriptor(String)
    case invalidSignatureTrailer(String)
    case merkleRootMismatch
    case signatureVerificationFailed
    case ioFailure(String)

    public var errorDescription: String? {
        switch self {
        case .truncatedData(let expected, let actual): "BSLT artifact truncated: expected at least \(expected) bytes, got \(actual)."
        case .badMagic: "Invalid .bslt magic header (expected BSLT)."
        case .unsupportedVersion(let ma, let mi, let pa): "Unsupported .bslt format version \(ma).\(mi).\(pa)."
        case .invalidHeader(let r): "Invalid .bslt header: \(r)."
        case .invalidAlignment(let f, let v): "Misaligned .bslt field '\(f)' value \(v) (expected 16384-byte alignment)."
        case .integerOverflow: "BSLT offset or byte length calculation overflowed."
        case .headerCRCMismatch(let e, let a): String(format: "BSLT header CRC32 mismatch (expected 0x%08X, got 0x%08X).", e, a)
        case .metadataSHA256Mismatch: "BSLT metadata SHA-256 verification failed."
        case .invalidTLV(let r): "Invalid .bslt TLV entry: \(r)."
        case .invalidTensorDescriptor(let r): "Invalid .bslt tensor descriptor: \(r)."
        case .invalidQuantDescriptor(let r): "Invalid .bslt quantization descriptor: \(r)."
        case .invalidSignatureTrailer(let r): "Invalid .bslt signature trailer: \(r)."
        case .merkleRootMismatch: "BSLT payload page Merkle root mismatch."
        case .signatureVerificationFailed: "BSLT Ed25519 signature verification failed."
        case .ioFailure(let r): "BSLT I/O failure: \(r)."
        }
    }
}

extension BSLTCodec {
    public static func encodeMetadataRegion(
        tlvs: [BSLTTLVEntry], tensors: [BSLTTensorDescriptor], quantDescriptors: [BSLTQuantDescriptor],
        payloadTotalBytes: UInt64, flags: BSLTFlags, version: BSLTSemVer = BSLTSemVer()
    ) throws(BSLTError) -> (header: BSLTHeader, bytes: Data) {
        guard payloadTotalBytes % UInt64(pageAlignment) == 0 else {
            throw .invalidAlignment(field: "payload_total_bytes", value: payloadTotalBytes)
        }
        let (tlvBlob, tensorBlob, quantBlob) = (try encodeTLVs(tlvs), try encodeTensorDescriptors(tensors), encodeQuantDescriptors(quantDescriptors))
        let tlvOff: UInt64 = tlvs.isEmpty ? 0 : UInt64(fixedHeaderBytes)
        let tOffRaw = UInt64(fixedHeaderBytes) + UInt64(tlvBlob.count)
        let tensorOff: UInt64 = tensors.isEmpty ? 0 : tOffRaw
        let qOffRaw = tOffRaw + UInt64(tensorBlob.count)
        let quantOff: UInt64 = quantDescriptors.isEmpty ? 0 : qOffRaw
        guard let payloadBase = alignUp(max(qOffRaw + UInt64(quantBlob.count), UInt64(pageAlignment))),
              let baseInt = Int(exactly: payloadBase), baseInt <= maxMetadataBytes else { throw .integerOverflow }
        var effectiveFlags = flags
        if !quantDescriptors.isEmpty { effectiveFlags.insert(.hasQuantDescriptors) }
        if tlvs.contains(where: { $0.type == .declarativeIR }) { effectiveFlags.insert(.hasDeclarativeIR) }
        if tlvs.contains(where: { $0.type == .basaltLockDigest }) { effectiveFlags.insert(.hasLockDigest) }
        let (trEnd, trOv) = payloadBase.addingReportingOverflow(payloadTotalBytes)
        if trOv { throw .integerOverflow }
        let trailerOff: UInt64 = effectiveFlags.contains(.hasSignatureTrailer) ? trEnd : 0
        let trailerBytes: UInt64 = effectiveFlags.contains(.hasSignatureTrailer) ? UInt64(BSLTSignatureTrailer.byteCount) : 0
        var env = Data(count: baseInt)
        env.replaceSubrange(0 ..< magicBytes.count, with: magicBytes)
        writeHeaderNums(into: &env, values: [
            (4, UInt64(version.major), 2), (6, UInt64(version.minor), 2), (8, UInt64(version.patch), 2),
            (10, UInt64(fixedHeaderBytes), 2), (12, UInt64(effectiveFlags.rawValue), 4), (16, UInt64(pageAlignment), 4),
            (20, UInt64(tlvs.count), 4), (24, tlvOff, 8), (32, UInt64(tlvBlob.count), 8),
            (40, UInt64(tensors.count), 4), (44, UInt64(quantDescriptors.count), 4), (48, tensorOff, 8),
            (56, quantOff, 8), (64, payloadBase, 8), (72, payloadTotalBytes, 8), (80, trailerOff, 8), (88, trailerBytes, 8),
        ])
        if !tlvBlob.isEmpty { env.replaceSubrange(Int(tlvOff) ..< Int(tlvOff) + tlvBlob.count, with: tlvBlob) }
        if !tensorBlob.isEmpty { env.replaceSubrange(Int(tensorOff) ..< Int(tensorOff) + tensorBlob.count, with: tensorBlob) }
        if !quantBlob.isEmpty { env.replaceSubrange(Int(quantOff) ..< Int(quantOff) + quantBlob.count, with: quantBlob) }
        let crc = BSLTIntegrity.crc32(env.bytes.extracting(0 ..< headerCRCFieldOffset))
        writeHeaderNums(into: &env, values: [(headerCRCFieldOffset, UInt64(crc), 4)])
        let sha = BSLTIntegrity.canonicalMetadataSHA256(env.bytes)
        env.replaceSubrange(metadataSHA256Offset ..< metadataSHA256Offset + metadataSHA256Length, with: sha)
        return (try decodeHeader(from: env.bytes), env)
    }

    private static func encodeTLVs(_ tlvs: [BSLTTLVEntry]) throws(BSLTError) -> Data {
        var out = Data()
        for entry in tlvs {
            guard let len = UInt32(exactly: entry.value.count) else { throw .integerOverflow }
            appendLE(entry.type.rawValue, to: &out)
            appendLE(entry.flags, to: &out)
            appendLE(len, to: &out)
            out.append(entry.value)
            let pad = (8 - (entry.value.count % 8)) % 8
            if pad > 0 { out.append(Data(count: pad)) }
        }
        return out
    }

    private static func encodeTensorDescriptors(_ tensors: [BSLTTensorDescriptor]) throws(BSLTError) -> Data {
        var out = Data()
        for t in tensors {
            let nameBytes = Data(t.name.utf8)
            guard !nameBytes.isEmpty, nameBytes.count <= Int(UInt16.max), t.shape.count < 16, t.payloadSHA256.count == 32 else {
                throw .invalidTensorDescriptor("invalid descriptor '\(t.name)'")
            }
            let rawBytes = 72 + t.shape.count * 8 + nameBytes.count
            let recBytes = ((rawBytes + 7) / 8) * 8
            appendLE(UInt32(recBytes), to: &out)
            appendLE(UInt16(nameBytes.count), to: &out)
            out.append(UInt8(t.shape.count))
            out.append(t.dtype.rawValue)
            appendLE(t.quantDescriptorIndex ?? UInt32.max, to: &out)
            appendLE(t.flags.rawValue, to: &out)
            appendLE(t.dataOffset, to: &out)
            appendLE(t.dataByteLength, to: &out)
            appendLE(t.paddedByteLength, to: &out)
            out.append(t.payloadSHA256)
            for dim in t.shape { appendLE(dim, to: &out) }
            out.append(nameBytes)
            if recBytes > rawBytes { out.append(Data(count: recBytes - rawBytes)) }
        }
        return out
    }

    private static func encodeQuantDescriptors(_ list: [BSLTQuantDescriptor]) -> Data {
        var out = Data()
        out.reserveCapacity(list.count * quantDescriptorBytes)
        for q in list {
            appendLE(q.scheme.rawValue, to: &out)
            out.append(q.bits)
            out.append(q.hadamardBlock)
            appendLE(q.groupSize, to: &out)
            appendLE(q.subspaceDim, to: &out)
            appendLE(q.auxDim, to: &out)
            appendLE(q.primaryTensorIndex ?? BSLTQuantDescriptor.unsetIndex, to: &out)
            appendLE(q.scaleTensorIndex ?? BSLTQuantDescriptor.unsetIndex, to: &out)
            appendLE(q.zeroPointTensorIndex ?? BSLTQuantDescriptor.unsetIndex, to: &out)
            appendLE(q.rotationATensorIndex ?? BSLTQuantDescriptor.unsetIndex, to: &out)
            appendLE(q.rotationBTensorIndex ?? BSLTQuantDescriptor.unsetIndex, to: &out)
            appendLE(q.moeExpertStrideBytes, to: &out)
        }
        return out
    }

    private static func appendLE<T: FixedWidthInteger>(_ v: T, to data: inout Data) {
        var le = v.littleEndian; withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func writeHeaderNums(into buf: inout Data, values: [(Int, UInt64, Int)]) {
        for (off, v, width) in values {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { buf.replaceSubrange(off ..< off + width, with: $0.prefix(width)) }
        }
    }
}

public enum BSLTIntegrity {
    private static let crcTable: [UInt32] = (0 ..< 256).map { idx in
        var c = UInt32(idx)
        for _ in 0 ..< 8 { c = (c & 1) != 0 ? (0xEDB8_8320 ^ (c >> 1)) : (c >> 1) }
        return c
    }

    public static func crc32(_ raw: RawSpan) -> UInt32 {
        var crc: UInt32 = 0xFFFF_FFFF
        for i in 0 ..< raw.byteCount { crc = crcTable[Int((crc ^ UInt32(raw[i])) & 0xFF)] ^ (crc >> 8) }
        return crc ^ 0xFFFF_FFFF
    }

    public static func sha256(_ raw: RawSpan) -> Data {
        var hasher = SHA256()
        raw.withUnsafeBytes { hasher.update(bufferPointer: $0) }
        return Data(hasher.finalize())
    }

    public static func canonicalMetadataSHA256(_ envelope: RawSpan) -> Data {
        var hasher = SHA256()
        envelope.extracting(0 ..< BSLTCodec.metadataSHA256Offset).withUnsafeBytes { hasher.update(bufferPointer: $0) }
        hasher.update(data: Data(count: BSLTCodec.metadataSHA256Length))
        let tail = BSLTCodec.metadataSHA256Offset + BSLTCodec.metadataSHA256Length
        if tail < envelope.byteCount {
            envelope.extracting(tail ..< envelope.byteCount).withUnsafeBytes { hasher.update(bufferPointer: $0) }
        }
        return Data(hasher.finalize())
    }

    public static func merkleRoot(payload: RawSpan) -> Data {
        let page = BSLTCodec.pageAlignment
        let count = payload.byteCount / page
        guard count > 0 else { return Data(SHA256.hash(data: Data())) }
        var nodes: [Data] = []
        nodes.reserveCapacity(count)
        for i in 0 ..< count {
            var h = SHA256()
            h.update(data: [0x00])
            payload.extracting(i * page ..< (i + 1) * page).withUnsafeBytes { h.update(bufferPointer: $0) }
            nodes.append(Data(h.finalize()))
        }
        while nodes.count > 1 {
            var next: [Data] = []
            next.reserveCapacity((nodes.count + 1) / 2)
            var idx = 0
            while idx + 1 < nodes.count {
                var h = SHA256()
                h.update(data: [0x01])
                h.update(data: nodes[idx])
                h.update(data: nodes[idx + 1])
                next.append(Data(h.finalize()))
                idx += 2
            }
            if idx < nodes.count { next.append(nodes[idx]) }
            nodes = next
        }
        return nodes[0]
    }

    public static func signatureMessage(metadataSHA256: Data, merkleRoot: Data) -> Data {
        var msg = Data("BSLT-SIG-v1".utf8)
        msg.append(metadataSHA256)
        msg.append(merkleRoot)
        return msg
    }

    public static func encodeSignatureTrailer(
        metadataSHA256: Data, merkleRoot: Data, signingKey: Curve25519.Signing.PrivateKey
    ) throws(BSLTError) -> Data {
        let msg = signatureMessage(metadataSHA256: metadataSHA256, merkleRoot: merkleRoot)
        let sig: Data
        do { sig = try signingKey.signature(for: msg) }
        catch { throw .invalidSignatureTrailer(error.localizedDescription) }
        var out = Data(BSLTSignatureTrailer.magicBytes)
        var alg = BSLTSignatureTrailer.algorithmEd25519Merkle.littleEndian
        withUnsafeBytes(of: &alg) { out.append(contentsOf: $0) }
        out.append(merkleRoot)
        out.append(signingKey.publicKey.rawRepresentation)
        out.append(sig)
        out.append(Data(count: 8))
        return out
    }
}

public struct BSLTCanonicalSummary: Codable, Equatable, Sendable {
    public struct TLVItem: Codable, Equatable, Sendable {
        public let type: String
        public let typeId: UInt16
        public let flags: UInt16
        public let length: Int
        public let sha256: String
        enum CodingKeys: String, CodingKey { case type, flags, length, sha256; case typeId = "type_id" }
    }

    public struct TensorItem: Codable, Equatable, Sendable {
        public let name: String
        public let dtype: String
        public let shape: [UInt64]
        public let dataOffset, dataByteLength, paddedByteLength: UInt64
        public let payloadSHA256: String
        public let quantDescriptorIndex: UInt32?
        public let flags: UInt32
        enum CodingKeys: String, CodingKey {
            case name, dtype, shape, flags
            case dataOffset = "data_offset", dataByteLength = "data_byte_length"
            case paddedByteLength = "padded_byte_length", payloadSHA256 = "payload_sha256"
            case quantDescriptorIndex = "quant_descriptor_index"
        }
    }

    public struct QuantItem: Codable, Equatable, Sendable {
        public let scheme: String
        public let bits, hadamardBlock: UInt8
        public let groupSize, subspaceDim, auxDim: UInt32
        public let primaryTensorIndex, scaleTensorIndex, zeroPointTensorIndex: UInt64?
        public let rotationATensorIndex, rotationBTensorIndex: UInt64?
        public let moeExpertStrideBytes: UInt64
        enum CodingKeys: String, CodingKey {
            case scheme, bits
            case hadamardBlock = "hadamard_block", groupSize = "group_size"
            case subspaceDim = "subspace_dim", auxDim = "aux_dim"
            case primaryTensorIndex = "primary_tensor_index", scaleTensorIndex = "scale_tensor_index"
            case zeroPointTensorIndex = "zero_point_tensor_index"
            case rotationATensorIndex = "rotation_a_tensor_index", rotationBTensorIndex = "rotation_b_tensor_index"
            case moeExpertStrideBytes = "moe_expert_stride_bytes"
        }
    }

    public let magic, version: String
    public let headerSize: UInt16
    public let flags, pageSize: UInt32
    public let payloadBaseOffset, payloadTotalBytes, trailerOffset, trailerBytes: UInt64
    public let headerCRC32, metadataSHA256: String
    public let tlvs: [TLVItem]
    public let tensors: [TensorItem]
    public let quantDescriptors: [QuantItem]
    public let merkleRoot: String?
    enum CodingKeys: String, CodingKey {
        case magic, version, flags, tlvs, tensors
        case headerSize = "header_size", pageSize = "page_size"
        case payloadBaseOffset = "payload_base_offset", payloadTotalBytes = "payload_total_bytes"
        case trailerOffset = "trailer_offset", trailerBytes = "trailer_bytes"
        case headerCRC32 = "header_crc32", metadataSHA256 = "metadata_sha256"
        case quantDescriptors = "quant_descriptors", merkleRoot = "merkle_root"
    }
}

extension BSLTArtifactManifest {
    public func canonicalSummary() -> BSLTCanonicalSummary {
        BSLTCanonicalSummary(
            magic: "BSLT", version: header.version.stringValue, headerSize: header.headerSize,
            flags: header.flags.rawValue, pageSize: header.pageSize,
            payloadBaseOffset: header.payloadBaseOffset, payloadTotalBytes: header.payloadTotalBytes,
            trailerOffset: header.trailerOffset, trailerBytes: header.trailerBytes,
            headerCRC32: String(format: "0x%08x", header.headerCRC32),
            metadataSHA256: Self.hex(header.metadataSHA256),
            tlvs: tlvs.map {
                BSLTCanonicalSummary.TLVItem(
                    type: $0.type.wireName, typeId: $0.type.rawValue, flags: $0.flags,
                    length: $0.value.count, sha256: Self.hex(Data(SHA256.hash(data: $0.value))))
            },
            tensors: tensors.map {
                BSLTCanonicalSummary.TensorItem(
                    name: $0.name, dtype: $0.dtype.wireName, shape: $0.shape, dataOffset: $0.dataOffset,
                    dataByteLength: $0.dataByteLength, paddedByteLength: $0.paddedByteLength,
                    payloadSHA256: Self.hex($0.payloadSHA256), quantDescriptorIndex: $0.quantDescriptorIndex, flags: $0.flags.rawValue)
            },
            quantDescriptors: quantDescriptors.map {
                BSLTCanonicalSummary.QuantItem(
                    scheme: $0.scheme.wireName, bits: $0.bits, hadamardBlock: $0.hadamardBlock,
                    groupSize: $0.groupSize, subspaceDim: $0.subspaceDim, auxDim: $0.auxDim,
                    primaryTensorIndex: $0.primaryTensorIndex, scaleTensorIndex: $0.scaleTensorIndex,
                    zeroPointTensorIndex: $0.zeroPointTensorIndex, rotationATensorIndex: $0.rotationATensorIndex,
                    rotationBTensorIndex: $0.rotationBTensorIndex, moeExpertStrideBytes: $0.moeExpertStrideBytes)
            },
            merkleRoot: trailer.map { Self.hex($0.merkleRoot) })
    }

    private static func hex(_ data: Data) -> String { data.map { String(format: "%02x", $0) }.joined() }
}
