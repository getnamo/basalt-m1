import Foundation

public struct Edge0ExpertPoolGeometry: Sendable, Equatable {
    public let numLayers: Int
    public let expertsPerLayer: Int
    public let latentSize: Int
    public let moeIntermediateSize: Int
    public let gateBytes: Int
    public let upBytes: Int
    public let downBytes: Int
    public let recordBytes: Int

    public init(numLayers: Int, expertsPerLayer: Int, latentSize: Int, moeIntermediateSize: Int) {
        self.numLayers = numLayers
        self.expertsPerLayer = expertsPerLayer
        self.latentSize = latentSize
        self.moeIntermediateSize = moeIntermediateSize
        let gu = Self.gateOrUpBytes(latentSize: latentSize, moeIntermediateSize: moeIntermediateSize)
        let dn = Self.downBytes(latentSize: latentSize, moeIntermediateSize: moeIntermediateSize)
        self.gateBytes = gu
        self.upBytes = gu
        self.downBytes = dn
        self.recordBytes = gu + gu + dn
    }

    public init(manifest: Edge0PackManifest) {
        self.init(
            numLayers: manifest.numLayers,
            expertsPerLayer: manifest.expertsPerLayer,
            latentSize: manifest.latentSize,
            moeIntermediateSize: manifest.moeIntermediateSize
        )
    }

    public static func gateOrUpBytes(latentSize: Int, moeIntermediateSize: Int) -> Int {
        moeIntermediateSize * (latentSize / GGMLType.q3K.block.elements) * GGMLType.q3K.block.bytes
    }

    public static func downBytes(latentSize: Int, moeIntermediateSize: Int) -> Int {
        latentSize * (moeIntermediateSize / GGMLType.iq4NL.block.elements) * GGMLType.iq4NL.block.bytes
    }

    public static func recordBytes(latentSize: Int, moeIntermediateSize: Int) -> Int {
        gateOrUpBytes(latentSize: latentSize, moeIntermediateSize: moeIntermediateSize) * 2
            + downBytes(latentSize: latentSize, moeIntermediateSize: moeIntermediateSize)
    }

    public var gateRangeInRecord: Range<Int> { 0 ..< gateBytes }
    public var upRangeInRecord: Range<Int> { gateBytes ..< (gateBytes + upBytes) }
    public var downRangeInRecord: Range<Int> { (gateBytes + upBytes) ..< recordBytes }

    public func recordOffset(layer: Int, expert: Int) -> Int64? {
        guard layer >= 0, layer < numLayers, expert >= 0, expert < expertsPerLayer else { return nil }
        return Int64(layer * expertsPerLayer + expert) * Int64(recordBytes)
    }
}

public enum Edge0LabelsFormat: Sendable {
    public static func parse(
        _ data: Data,
        numLayers: Int,
        expertsPerLayer: Int,
        numGroups: Int
    ) throws(Edge0PackError) -> [[Int32]] {
        let expected = Int64(numLayers) * Int64(expertsPerLayer) * 4
        guard Int64(data.count) == expected else {
            throw .sizeMismatch(file: "labels.bin", expected: expected, actual: Int64(data.count))
        }
        let raw = data.bytes
        var result: [[Int32]] = []
        result.reserveCapacity(numLayers)
        for layer in 0 ..< numLayers {
            var row: [Int32] = []
            row.reserveCapacity(expertsPerLayer)
            let layerBase = layer * expertsPerLayer
            for expert in 0 ..< expertsPerLayer {
                let rawValue = raw.unsafeLoadUnaligned(fromByteOffset: (layerBase + expert) * 4, as: UInt32.self)
                let label = Int32(bitPattern: UInt32(littleEndian: rawValue))
                guard label >= 0, Int(label) < numGroups else {
                    throw .invalidBinaryData(file: "labels.bin", reason: "layer \(layer) expert \(expert) label \(label) out of range 0..<\(numGroups)")
                }
                row.append(label)
            }
            result.append(row)
        }
        return result
    }
}

public enum Edge0LatentDenseFormat: Sendable {
    public struct Geometry: Sendable, Equatable {
        public let numLayers: Int
        public let numGroups: Int
        public let hiddenSize: Int
        public let latentSize: Int
        public let format: Int

        public init(numLayers: Int, numGroups: Int, hiddenSize: Int, latentSize: Int, format: Int) {
            self.numLayers = numLayers
            self.numGroups = numGroups
            self.hiddenSize = hiddenSize
            self.latentSize = latentSize
            self.format = format
        }

        public init(manifest: Edge0PackManifest) {
            self.init(
                numLayers: manifest.numLayers,
                numGroups: manifest.numGroups,
                hiddenSize: manifest.hiddenSize,
                latentSize: manifest.latentSize,
                format: manifest.latentDenseFormat
            )
        }
    }

    public static func blockBytes(format: Int) -> Int? {
        switch format {
        case 4: 18
        case 8: 34
        default: nil
        }
    }

    public static func layerByteCounts(geometry g: Geometry) -> (dBytes: Int, uBytes: Int)? {
        guard g.numLayers > 0, g.numGroups > 0,
              g.hiddenSize > 0, g.hiddenSize.isMultiple(of: 32),
              g.latentSize > 0, g.latentSize.isMultiple(of: 32),
              let blockBytes = blockBytes(format: g.format)
        else {
            return nil
        }
        let dBytes = g.numGroups * g.latentSize * (g.hiddenSize / 32) * blockBytes
        let uBytes = g.numGroups * g.hiddenSize * (g.latentSize / 32) * blockBytes
        return (dBytes, uBytes)
    }

    public static func expectedFileBytes(
        numLayers: Int,
        numGroups: Int,
        hiddenSize: Int,
        latentSize: Int,
        format: Int
    ) -> Int64? {
        let g = Geometry(numLayers: numLayers, numGroups: numGroups, hiddenSize: hiddenSize, latentSize: latentSize, format: format)
        guard let counts = layerByteCounts(geometry: g) else { return nil }
        let (perLayer, ov1) = Int64(counts.dBytes).addingReportingOverflow(Int64(counts.uBytes))
        guard !ov1 else { return nil }
        let (total, ov2) = Int64(numLayers).multipliedReportingOverflow(by: perLayer)
        return ov2 ? nil : total
    }

    public static func decodeLayer(
        _ data: Data,
        layer: Int,
        geometry g: Geometry
    ) throws(Edge0PackError) -> (down: [Float], up: [Float]) {
        guard let counts = layerByteCounts(geometry: g),
              let want = expectedFileBytes(numLayers: g.numLayers, numGroups: g.numGroups, hiddenSize: g.hiddenSize, latentSize: g.latentSize, format: g.format)
        else {
            throw .invalidGeometry("invalid latent_dense geometry")
        }
        let name = g.format == 4 ? "latent_dense_q4.bin" : "latent_dense_q8.bin"
        guard Int64(data.count) == want else {
            let alt = expectedFileBytes(numLayers: g.numLayers, numGroups: g.numGroups, hiddenSize: g.hiddenSize, latentSize: g.latentSize, format: g.format == 4 ? 8 : 4) ?? 0
            throw .invalidBinaryData(file: name, reason: "size \(data.count) != \(want) (other format wants \(alt))")
        }
        guard layer >= 0, layer < g.numLayers else {
            throw .invalidGeometry("layer \(layer) out of range 0..<\(g.numLayers)")
        }
        let layerOffset = layer * (counts.dBytes + counts.uBytes)
        let dSpan = data.bytes.extracting(layerOffset ..< layerOffset + counts.dBytes)
        let uSpan = data.bytes.extracting(layerOffset + counts.dBytes ..< layerOffset + counts.dBytes + counts.uBytes)
        let count = g.numGroups * g.latentSize * g.hiddenSize
        if g.format == 4 {
            return (GGUFDequant.q4_0Floats(dSpan, count: count), GGUFDequant.q4_0Floats(uSpan, count: count))
        }
        return (GGUFDequant.floats(dSpan, type: .q8_0, count: count), GGUFDequant.floats(uSpan, type: .q8_0, count: count))
    }
}

public enum Edge0ColumnScaleFormat: Sendable {
    public static func parse(_ data: Data, latentSize: Int, fileName: String = "scales.f32") throws(Edge0PackError) -> [Float] {
        let expected = Int64(latentSize) * 4
        guard Int64(data.count) == expected else {
            throw .sizeMismatch(file: fileName, expected: expected, actual: Int64(data.count))
        }
        let raw = data.bytes
        var scales: [Float] = []
        scales.reserveCapacity(latentSize)
        for index in 0 ..< latentSize {
            let bits = UInt32(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: index * 4, as: UInt32.self))
            let val = Float(bitPattern: bits)
            guard val.isFinite else {
                throw .invalidBinaryData(file: fileName, reason: "non-finite scale at index \(index)")
            }
            scales.append(val)
        }
        return scales
    }
}

public enum Edge0RoutingProfileFormat: Sendable {
    public static let magic = "STRP"
    public static let currentVersion: UInt32 = 1
    public static let headerBytes = 24

    public static func parse(
        _ data: Data,
        expectedLayers: Int,
        expectedExperts: Int,
        modelId: String = "edge0"
    ) throws(Edge0PackError) -> (slots: Int, profile: ExpertRoutingProfile) {
        guard data.count >= headerBytes else {
            throw .invalidBinaryData(file: "profile.bin", reason: "header truncated (\(data.count) < \(headerBytes) bytes)")
        }
        guard String(decoding: data.prefix(4), as: UTF8.self) == magic else {
            throw .invalidBinaryData(file: "profile.bin", reason: "bad magic (expected STRP)")
        }
        let raw = data.bytes
        func u32(_ offset: Int) -> UInt32 {
            UInt32(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: offset, as: UInt32.self))
        }
        guard u32(4) == currentVersion else {
            throw .unsupportedFormat("profile.bin version \(u32(4))")
        }
        let nl = Int(u32(8))
        let ne = Int(u32(12))
        let slots = Int(u32(16))
        let rankedCount = Int(u32(20))
        guard nl == expectedLayers, ne == expectedExperts else {
            throw .invalidGeometry("profile.bin geometry \(nl)x\(ne) != expected \(expectedLayers)x\(expectedExperts)")
        }
        guard rankedCount <= slots else {
            throw .invalidBinaryData(file: "profile.bin", reason: "ranked count \(rankedCount) exceeds slots \(slots)")
        }
        let needed = headerBytes + rankedCount * 4
        guard data.count >= needed else {
            throw .sizeMismatch(file: "profile.bin", expected: Int64(needed), actual: Int64(data.count))
        }
        let layerProfiles = try readLayerProfiles(raw: raw, rankedCount: rankedCount, nl: nl, ne: ne)
        let profile = ExpertRoutingProfile(
            modelId: modelId,
            revision: "profile.bin",
            quantization: "q3k",
            totalTokens: rankedCount,
            layers: layerProfiles
        )
        return (slots: slots, profile: profile)
    }

    private static func readLayerProfiles(
        raw: RawSpan,
        rankedCount: Int,
        nl: Int,
        ne: Int
    ) throws(Edge0PackError) -> [ExpertRoutingProfile.LayerProfile] {
        var perLayer: [Int: [Int]] = [:]
        for index in 0 ..< rankedCount {
            let base = headerBytes + index * 4
            let layer = Int(UInt16(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: base, as: UInt16.self)))
            let expert = Int(UInt16(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: base + 2, as: UInt16.self)))
            guard layer < nl, expert < ne else {
                throw .invalidBinaryData(file: "profile.bin", reason: "entry \(index) (\(layer), \(expert)) out of range")
            }
            perLayer[layer, default: []].append(expert)
        }
        return perLayer.keys.sorted().map { layer in
            let ranked = perLayer[layer]!.enumerated().map { rank, expert in
                ExpertRoutingProfile.RankedExpert(
                    expert: expert,
                    count: rankedCount - rank,
                    decayedScore: Double(rankedCount - rank)
                )
            }
            return ExpertRoutingProfile.LayerProfile(layer: layer, rankedExperts: ranked)
        }
    }

    public static func encode(
        slots: Int,
        numLayers: Int,
        expertsPerLayer: Int,
        ranked: [(layer: UInt16, expert: UInt16)]
    ) -> Data {
        var data = Data(magic.utf8)
        func appendLE<T: FixedWidthInteger>(_ value: T) {
            var le = value.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        appendLE(currentVersion)
        appendLE(UInt32(numLayers))
        appendLE(UInt32(expertsPerLayer))
        appendLE(UInt32(slots))
        appendLE(UInt32(ranked.count))
        for item in ranked {
            appendLE(item.layer)
            appendLE(item.expert)
        }
        return data
    }
}

public struct Edge0PLEGGUFHeader: Sendable, Equatable {
    public static let fp8RawType: UInt32 = 24
    public static let expectedFormat = "f8_e4m3"
    public static let tensorName = "per_layer_token_embd.weight"

    public let embedDim: Int
    public let totalRows: Int
    public let dataOffset: Int64
    public let scale: Float

    public var rowBytes: Int { embedDim }

    public static func parse(
        fromHeaderData data: Data,
        fileSize: Int64? = nil,
        path: String = "ple-fp8.gguf"
    ) throws(Edge0PackError) -> Edge0PLEGGUFHeader {
        let info: GGUFHeaderInfo
        do {
            info = try GGUFHeaderInfo.parse(from: data, fileSize: fileSize, path: path)
        } catch {
            throw .invalidBinaryData(file: path, reason: error.localizedDescription)
        }
        return try validate(header: info, fileSize: fileSize, path: path)
    }

    public static func read(from url: URL) throws(Edge0PackError) -> Edge0PLEGGUFHeader {
        let parsed: (header: GGUFHeaderInfo, fileSize: Int64)
        do {
            parsed = try GGUFHeaderInfo.read(from: url)
        } catch {
            throw .invalidBinaryData(file: url.lastPathComponent, reason: error.localizedDescription)
        }
        return try validate(header: parsed.header, fileSize: parsed.fileSize, path: url.lastPathComponent)
    }

    private static func validate(
        header info: GGUFHeaderInfo,
        fileSize: Int64?,
        path: String
    ) throws(Edge0PackError) -> Edge0PLEGGUFHeader {
        if case .string(let fmt) = info.metadata["strata.ple.format"], fmt != expectedFormat {
            throw .unsupportedFormat("strata.ple.format=\(fmt)")
        }
        guard let tensor = info.tensor(tensorName) else {
            throw .invalidBinaryData(file: path, reason: "missing tensor '\(tensorName)'")
        }
        guard tensor.rawType == fp8RawType else {
            throw .unsupportedFormat("\(tensorName) ggml_type=\(tensor.rawType) (expected \(fp8RawType) f8_e4m3)")
        }
        guard tensor.dims.count == 2, tensor.dims[0] > 0, tensor.dims[1] > 0 else {
            throw .invalidGeometry("\(tensorName) dims \(tensor.dims) must be 2D positive")
        }
        let embedDim = tensor.dims[0]
        let totalRows = tensor.dims[1]
        let (payloadBytes, mulOverflow) = Int64(embedDim).multipliedReportingOverflow(by: Int64(totalRows))
        guard !mulOverflow else {
            throw .invalidGeometry("\(tensorName) byte count overflows Int64")
        }
        let (expectedEnd, addOverflow) = tensor.byteOffset.addingReportingOverflow(payloadBytes)
        guard !addOverflow else {
            throw .invalidGeometry("\(tensorName) offset + payload overflows Int64")
        }
        if let fileSize, expectedEnd > fileSize {
            throw .sizeMismatch(file: path, expected: expectedEnd, actual: fileSize)
        }
        let scale: Float = switch info.metadata["strata.ple.scale"] {
        case .float(let v) where v.isFinite && v > 0: Float(v)
        default: 1.0
        }
        return Edge0PLEGGUFHeader(
            embedDim: embedDim,
            totalRows: totalRows,
            dataOffset: tensor.byteOffset,
            scale: scale
        )
    }
}
