import BasaltCore
import CryptoKit
import Darwin
import Foundation
import Metal
import MLX

public struct BSLTTensorInput: Sendable {
    public let name: String
    public let dtype: BSLTTensorDType
    public let shape: [UInt64]
    public let data: Data
    public let flags: BSLTTensorFlags
    public let quantDescriptorIndex: UInt32?

    public init(
        name: String, dtype: BSLTTensorDType, shape: [UInt64], data: Data,
        flags: BSLTTensorFlags = [], quantDescriptorIndex: UInt32? = nil
    ) {
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.data = data
        self.flags = flags
        self.quantDescriptorIndex = quantDescriptorIndex
    }
}

public enum BSLTZeroCopyBuffer {
    case metalNoCopy(any MTLBuffer)
    case metalCopied(any MTLBuffer)
    case dataFallback(Data)
}

public enum BSLTMLXBridge {
    public static func bsltDType(from dtype: DType) throws(BSLTError) -> BSLTTensorDType {
        switch dtype {
        case .bool: .bool
        case .uint8: .uint8
        case .uint16: .uint16
        case .uint32: .uint32
        case .uint64: .uint64
        case .int8: .int8
        case .int16: .int16
        case .int32: .int32
        case .int64: .int64
        case .float16: .float16
        case .bfloat16: .bfloat16
        case .float32: .float32
        case .float64: .float64
        default: throw .invalidTensorDescriptor("unsupported MLX dtype \(dtype)")
        }
    }

    public static func mlxDType(from dtype: BSLTTensorDType) -> DType {
        switch dtype {
        case .bool: .bool
        case .uint8, .fp8E4M3: .uint8
        case .uint16: .uint16
        case .uint32, .qPackedU32: .uint32
        case .uint64: .uint64
        case .int8: .int8
        case .int16: .int16
        case .int32: .int32
        case .int64: .int64
        case .float16: .float16
        case .bfloat16: .bfloat16
        case .float32: .float32
        case .float64: .float64
        }
    }

    public static func tensorInput(
        name: String, array: MLXArray, flags: BSLTTensorFlags = [], quantDescriptorIndex: UInt32? = nil
    ) throws(BSLTError) -> BSLTTensorInput {
        let dtype = try bsltDType(from: array.dtype)
        let shape = array.shape.map { UInt64(max(0, $0)) }
        let rawData = UnifiedMemoryBridge.withContiguousRawSpan(of: array) { span in
            span.withUnsafeBytes { buf in
                guard let ptr = buf.baseAddress else { return Data() }
                return Data(bytes: ptr, count: buf.count)
            }
        }
        return BSLTTensorInput(name: name, dtype: dtype, shape: shape, data: rawData, flags: flags, quantDescriptorIndex: quantDescriptorIndex)
    }
}

public enum BSLTWriter {
    public static func write(
        to url: URL,
        tlvs: [BSLTTLVEntry] = [],
        tensors: [BSLTTensorInput],
        quantDescriptors: [BSLTQuantDescriptor] = [],
        flags: BSLTFlags = [],
        signingKey: Curve25519.Signing.PrivateKey? = nil
    ) throws(BSLTError) -> BSLTArtifactManifest {
        let sorted = tensors.sorted { $0.name < $1.name }
        let (payloadTotal, placeholderDescs) = try preparePlaceholderDescriptors(sorted)
        var effectiveFlags = flags
        if signingKey != nil { effectiveFlags.insert(.hasSignatureTrailer) }
        let (probeHeader, _) = try BSLTCodec.encodeMetadataRegion(
            tlvs: tlvs, tensors: placeholderDescs, quantDescriptors: quantDescriptors,
            payloadTotalBytes: payloadTotal, flags: effectiveFlags)
        let positioned = assignOffsets(to: placeholderDescs, baseOffset: probeHeader.payloadBaseOffset)
        let (header, envelope) = try BSLTCodec.encodeMetadataRegion(
            tlvs: tlvs, tensors: positioned, quantDescriptors: quantDescriptors,
            payloadTotalBytes: payloadTotal, flags: effectiveFlags)
        let trailer = try writeAtomicArtifact(
            to: url, envelope: envelope, tensors: sorted,
            descriptors: positioned, header: header, signingKey: signingKey)
        return BSLTArtifactManifest(
            header: header, tlvs: tlvs, tensors: positioned,
            quantDescriptors: quantDescriptors, trailer: trailer)
    }

    public static func writeMLXArrays(
        to url: URL,
        arrays: [String: MLXArray],
        tlvs: [BSLTTLVEntry] = [],
        quantDescriptors: [BSLTQuantDescriptor] = [],
        signingKey: Curve25519.Signing.PrivateKey? = nil
    ) throws(BSLTError) -> BSLTArtifactManifest {
        var inputs: [BSLTTensorInput] = []
        inputs.reserveCapacity(arrays.count)
        for name in arrays.keys.sorted() {
            guard let arr = arrays[name] else { continue }
            inputs.append(try BSLTMLXBridge.tensorInput(name: name, array: arr))
        }
        return try write(to: url, tlvs: tlvs, tensors: inputs, quantDescriptors: quantDescriptors, signingKey: signingKey)
    }

    private static func preparePlaceholderDescriptors(_ tensors: [BSLTTensorInput]) throws(BSLTError) -> (UInt64, [BSLTTensorDescriptor]) {
        var total: UInt64 = 0
        var descs: [BSLTTensorDescriptor] = []
        descs.reserveCapacity(tensors.count)
        for t in tensors {
            let len = UInt64(t.data.count)
            guard let padded = BSLTCodec.alignUp(len) else { throw .integerOverflow }
            let (next, ov) = total.addingReportingOverflow(padded)
            guard !ov else { throw .integerOverflow }
            total = next
            descs.append(BSLTTensorDescriptor(
                name: t.name, dtype: t.dtype, shape: t.shape, quantDescriptorIndex: t.quantDescriptorIndex,
                flags: t.flags,
                layout: BSLTTensorDescriptor.PayloadLayout(
                    dataOffset: UInt64(BSLTCodec.pageAlignment), dataByteLength: len,
                    paddedByteLength: padded, payloadSHA256: Data(SHA256.hash(data: t.data)))))
        }
        return (total, descs)
    }

    private static func assignOffsets(to descs: [BSLTTensorDescriptor], baseOffset: UInt64) -> [BSLTTensorDescriptor] {
        var cursor = baseOffset
        return descs.map { d in
            let out = BSLTTensorDescriptor(
                name: d.name, dtype: d.dtype, shape: d.shape, quantDescriptorIndex: d.quantDescriptorIndex,
                flags: d.flags,
                layout: BSLTTensorDescriptor.PayloadLayout(
                    dataOffset: cursor, dataByteLength: d.dataByteLength,
                    paddedByteLength: d.paddedByteLength, payloadSHA256: d.payloadSHA256))
            cursor += d.paddedByteLength
            return out
        }
    }

    private static func computeMerkleRoot(tensors: [BSLTTensorInput], descriptors: [BSLTTensorDescriptor]) -> Data {
        var leaves: [Data] = []
        let page = BSLTCodec.pageAlignment
        for (input, desc) in zip(tensors, descriptors) {
            let pages = Int(desc.paddedByteLength) / page
            for p in 0 ..< pages {
                var h = SHA256()
                h.update(data: [0x00])
                let start = p * page
                let avail = max(0, min(page, input.data.count - start))
                if avail > 0 {
                    input.data.bytes.extracting(start ..< start + avail).withUnsafeBytes { h.update(bufferPointer: $0) }
                }
                if avail < page { h.update(data: Data(count: page - avail)) }
                leaves.append(Data(h.finalize()))
            }
        }
        guard !leaves.isEmpty else { return Data(SHA256.hash(data: Data())) }
        while leaves.count > 1 {
            var next: [Data] = []
            var idx = 0
            while idx + 1 < leaves.count {
                var h = SHA256()
                h.update(data: [0x01])
                h.update(data: leaves[idx])
                h.update(data: leaves[idx + 1])
                next.append(Data(h.finalize()))
                idx += 2
            }
            if idx < leaves.count { next.append(leaves[idx]) }
            leaves = next
        }
        return leaves[0]
    }

    private static func writeAtomicArtifact(
        to url: URL, envelope: Data, tensors: [BSLTTensorInput],
        descriptors: [BSLTTensorDescriptor], header: BSLTHeader, signingKey: Curve25519.Signing.PrivateKey?
    ) throws(BSLTError) -> BSLTSignatureTrailer? {
        let parent = url.deletingLastPathComponent()
        do { try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true) }
        catch { throw .ioFailure(error.localizedDescription) }
        let temp = parent.appending(component: ".\(url.lastPathComponent).tmp-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: temp) }
        let fd = Darwin.open(temp.path, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0o644)
        guard fd >= 0 else { throw .ioFailure("cannot create '\(temp.path)': errno \(errno)") }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        var signedTrailer: BSLTSignatureTrailer?
        do {
            try handle.write(contentsOf: envelope)
            for (input, desc) in zip(tensors, descriptors) {
                if !input.data.isEmpty { try handle.write(contentsOf: input.data) }
                let pad = Int(desc.paddedByteLength - desc.dataByteLength)
                if pad > 0 { try handle.write(contentsOf: Data(count: pad)) }
            }
            if let signingKey {
                let merkle = computeMerkleRoot(tensors: tensors, descriptors: descriptors)
                let trailerData = try BSLTIntegrity.encodeSignatureTrailer(
                    metadataSHA256: header.metadataSHA256, merkleRoot: merkle, signingKey: signingKey)
                try handle.write(contentsOf: trailerData)
                signedTrailer = BSLTSignatureTrailer(
                    algorithm: BSLTSignatureTrailer.algorithmEd25519Merkle,
                    merkleRoot: merkle,
                    publicKey: signingKey.publicKey.rawRepresentation,
                    signature: Data(trailerData[72 ..< 136])
                )
            }
            try handle.synchronize()
            try handle.close()
            if FileManager.default.fileExists(atPath: url.path) {
                _ = try FileManager.default.replaceItemAt(url, withItemAt: temp)
            } else {
                try FileManager.default.moveItem(at: temp, to: url)
            }
        } catch let err as BSLTError {
            throw err
        } catch {
            throw .ioFailure(error.localizedDescription)
        }
        return signedTrailer
    }
}

public struct BSLTFileMapping: ~Copyable {
    public let url: URL
    public let manifest: BSLTArtifactManifest
    private let descriptorByName: [String: BSLTTensorDescriptor]
    private var fd: Int32
    private var baseAddress: UnsafeRawPointer?
    private var mappedBytes: Int

    public init(
        url: URL, verifyIntegrity: Bool = true, publicKey: Curve25519.Signing.PublicKey? = nil
    ) throws(BSLTError) {
        let rawPath = url.path
        guard !rawPath.isEmpty, !rawPath.contains("\0"),
              !rawPath.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .ioFailure("unsafe .bslt path '\(rawPath)'")
        }
        let opened = Darwin.open(rawPath, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)
        guard opened >= 0 else {
            let reason = errno == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(errno))
            throw .ioFailure(reason)
        }
        var st = Darwin.stat()
        guard Darwin.fstat(opened, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            _ = Darwin.close(opened)
            throw .ioFailure("artifact path must be a regular file")
        }
        guard st.st_size >= Int64(BSLTCodec.fixedHeaderBytes), let mapLen = Int(exactly: st.st_size) else {
            _ = Darwin.close(opened)
            throw .truncatedData(expected: Int64(BSLTCodec.fixedHeaderBytes), actual: Int64(st.st_size))
        }
        let mapped = Darwin.mmap(nil, mapLen, PROT_READ, MAP_PRIVATE, opened, 0)
        guard mapped != MAP_FAILED, let ptr = mapped else {
            let err = errno
            _ = Darwin.close(opened)
            throw .ioFailure("mmap failed: errno \(err)")
        }
        let span = RawSpan(_unsafeStart: UnsafeRawPointer(ptr), byteCount: mapLen)
        let parsed: BSLTArtifactManifest
        do {
            parsed = try BSLTCodec.decodeManifest(from: span, fileSize: Int64(st.st_size), verifyMerkle: verifyIntegrity, publicKey: publicKey)
        } catch {
            _ = Darwin.munmap(ptr, mapLen)
            _ = Darwin.close(opened)
            throw error
        }
        self.url = url
        self.manifest = parsed
        self.descriptorByName = Dictionary(uniqueKeysWithValues: parsed.tensors.map { ($0.name, $0) })
        self.fd = opened
        self.baseAddress = UnsafeRawPointer(ptr)
        self.mappedBytes = mapLen
    }

    public borrowing func tensorDescriptor(named name: String) -> BSLTTensorDescriptor? {
        descriptorByName[name]
    }

    public borrowing func verifyTensorDigests() throws(BSLTError) {
        guard let baseAddress else { throw .ioFailure("mapping is closed") }
        let span = RawSpan(_unsafeStart: baseAddress, byteCount: mappedBytes)
        for desc in manifest.tensors {
            let start = Int(desc.dataOffset)
            let len = Int(desc.dataByteLength)
            guard start >= 0, len >= 0, start + len <= mappedBytes else {
                throw .invalidTensorDescriptor("tensor '\(desc.name)' out of mapped bounds")
            }
            let actual = BSLTIntegrity.sha256(span.extracting(start ..< start + len))
            guard actual == desc.payloadSHA256 else {
                throw .invalidTensorDescriptor("SHA-256 mismatch on tensor '\(desc.name)'")
            }
        }
    }

    public borrowing func tensorData(named name: String) throws(BSLTError) -> Data {
        guard let desc = descriptorByName[name] else { throw .invalidTensorDescriptor("missing tensor '\(name)'") }
        guard desc.dataByteLength > 0 else { return Data() }
        guard let baseAddress, let start = Int(exactly: desc.dataOffset),
              let len = Int(exactly: desc.dataByteLength), start + len <= mappedBytes else {
            throw .invalidTensorDescriptor("tensor '\(name)' out of mapped bounds")
        }
        let span = RawSpan(_unsafeStart: baseAddress.advanced(by: start), byteCount: len)
        return span.withUnsafeBytes { buf in
            guard let ptr = buf.baseAddress else { return Data() }
            return Data(bytes: ptr, count: buf.count)
        }
    }

    public borrowing func loadMetalBuffer(named name: String, device: any MTLDevice) throws(BSLTError) -> BSLTZeroCopyBuffer {
        guard let desc = descriptorByName[name] else { throw .invalidTensorDescriptor("missing tensor '\(name)'") }
        guard desc.paddedByteLength > 0, desc.dataByteLength > 0 else { return .dataFallback(Data()) }
        guard let baseAddress, let start = Int(exactly: desc.dataOffset),
              let paddedLen = Int(exactly: desc.paddedByteLength), start + paddedLen <= mappedBytes,
              start % BSLTCodec.pageAlignment == 0, paddedLen % BSLTCodec.pageAlignment == 0 else {
            throw .invalidAlignment(field: "metal_buffer", value: desc.dataOffset)
        }
        let mutablePtr = UnsafeMutableRawPointer(mutating: baseAddress.advanced(by: start))
        if let zeroCopy = device.makeBuffer(bytesNoCopy: mutablePtr, length: paddedLen, options: .storageModeShared, deallocator: nil) {
            return .metalNoCopy(zeroCopy)
        }
        let copied = try tensorData(named: name)
        if let copiedBuf = copied.withUnsafeBytes({ buf -> (any MTLBuffer)? in
            guard let ptr = buf.baseAddress else { return nil }
            return device.makeBuffer(bytes: ptr, length: buf.count, options: .storageModeShared)
        }) {
            return .metalCopied(copiedBuf)
        }
        return .dataFallback(copied)
    }

    public borrowing func loadMLXArray(named name: String) throws(BSLTError) -> MLXArray {
        guard let desc = descriptorByName[name] else { throw .invalidTensorDescriptor("missing tensor '\(name)'") }
        var shape: [Int] = []
        shape.reserveCapacity(desc.shape.count)
        for dim in desc.shape {
            guard let d = Int(exactly: dim) else { throw .integerOverflow }
            shape.append(d)
        }
        let dtype = BSLTMLXBridge.mlxDType(from: desc.dtype)
        let data = try tensorData(named: name)
        guard !data.isEmpty else { return MLXArray.zeros(shape, dtype: dtype, stream: .cpu) }
        return Device.withDefaultDevice(.cpu) { MLXArray(data, shape, dtype: dtype) }
    }

    public borrowing func loadAllMLXArrays() throws(BSLTError) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(manifest.tensors.count)
        for desc in manifest.tensors {
            out[desc.name] = try loadMLXArray(named: desc.name)
        }
        return out
    }

    public consuming func close() {
        if let baseAddress {
            _ = Darwin.munmap(UnsafeMutableRawPointer(mutating: baseAddress), mappedBytes)
            self.baseAddress = nil
            self.mappedBytes = 0
        }
        if fd >= 0 {
            _ = Darwin.close(fd)
            self.fd = -1
        }
    }

    deinit {
        if let baseAddress {
            _ = Darwin.munmap(UnsafeMutableRawPointer(mutating: baseAddress), mappedBytes)
        }
        if fd >= 0 {
            _ = Darwin.close(fd)
        }
    }
}

private struct BSLTMappingSlot: ~Copyable {
    private var storage = UniqueArray<BSLTFileMapping>()

    mutating func set(_ mapping: consuming BSLTFileMapping) {
        closeAll()
        storage.append(consume mapping)
    }

    mutating func closeAll() {
        while !storage.isEmpty {
            storage.removeLast().close()
        }
    }

    func manifest() throws(BSLTError) -> BSLTArtifactManifest {
        guard storage.count == 1 else { throw .ioFailure("BSLTReader is closed") }
        return storage[0].manifest
    }

    func tensorData(named name: String) throws(BSLTError) -> Data {
        guard storage.count == 1 else { throw .ioFailure("BSLTReader is closed") }
        return try storage[0].tensorData(named: name)
    }

    func verifyDigests() throws(BSLTError) {
        guard storage.count == 1 else { throw .ioFailure("BSLTReader is closed") }
        try storage[0].verifyTensorDigests()
    }

    func loadSnapshot(named name: String) throws(BSLTError) -> MaterializedTensorSnapshot {
        guard storage.count == 1 else { throw .ioFailure("BSLTReader is closed") }
        return MaterializedTensorSnapshot(freezing: try storage[0].loadMLXArray(named: name))
    }

    func loadAllSnapshots() throws(BSLTError) -> [String: MaterializedTensorSnapshot] {
        guard storage.count == 1 else { throw .ioFailure("BSLTReader is closed") }
        let all = try storage[0].loadAllMLXArrays()
        return all.mapValues { MaterializedTensorSnapshot(freezing: $0) }
    }
}

public actor BSLTReader {
    private var slot = BSLTMappingSlot()

    public init() {}

    public func open(
        url: URL, verifyIntegrity: Bool = true, publicKey: Curve25519.Signing.PublicKey? = nil
    ) throws(BSLTError) {
        let mapping = try BSLTFileMapping(url: url, verifyIntegrity: verifyIntegrity, publicKey: publicKey)
        slot.set(mapping)
    }

    public func manifest() throws(BSLTError) -> BSLTArtifactManifest { try slot.manifest() }
    public func tensorData(named name: String) throws(BSLTError) -> Data { try slot.tensorData(named: name) }
    public func verifyTensorDigests() throws(BSLTError) { try slot.verifyDigests() }
    public func loadTensorSnapshot(named name: String) throws(BSLTError) -> MaterializedTensorSnapshot {
        try slot.loadSnapshot(named: name)
    }
    public func loadAllSnapshots() throws(BSLTError) -> [String: MaterializedTensorSnapshot] {
        try slot.loadAllSnapshots()
    }

    public func close() {
        withTaskCancellationShield { slot.closeAll() }
    }
}
