import Foundation

public enum Edge0PackError: LocalizedError, Equatable, Sendable {
    case missingFile(String)
    case invalidJSON(String)
    case unknownModelName(String)
    case unsupportedFormat(String)
    case invalidIndexHeader(String)
    case invalidGeometry(String)
    case sizeMismatch(file: String, expected: Int64, actual: Int64)
    case invalidBinaryData(file: String, reason: String)

    public var errorDescription: String? {
        switch self {
        case .missingFile(let name):
            "Edge0 pack missing required file: \(name)."
        case .invalidJSON(let reason):
            "Edge0 pack model.json is invalid: \(reason)."
        case .unknownModelName(let name):
            "Edge0 pack has unknown model_name '\(name)'."
        case .unsupportedFormat(let format):
            "Edge0 pack format '\(format)' is unsupported."
        case .invalidIndexHeader(let reason):
            "Edge0 pack index.txt header is invalid: \(reason)."
        case .invalidGeometry(let reason):
            "Edge0 pack geometry is invalid: \(reason)."
        case .sizeMismatch(let file, let expected, let actual):
            "Edge0 pack '\(file)' size \(actual) does not match expected \(expected) bytes."
        case .invalidBinaryData(let file, let reason):
            "Edge0 pack '\(file)' contains invalid binary data: \(reason)."
        }
    }
}

public enum Edge0ModelVariant: String, Sendable, Equatable, Codable, CaseIterable {
    case edge0_120B = "edge0-120b-q3k"
    case edge0_145B = "edge0-145b-q3k"

    public var displayName: String {
        switch self {
        case .edge0_120B: "Edge0-120B"
        case .edge0_145B: "Edge0-145B"
        }
    }

    public var hiddenSize: Int { 2560 }
    public var moeIntermediateSize: Int { 640 }
    public var numLayers: Int { 48 }
    public var expertsPerLayer: Int { 512 }
    public var numGroups: Int { 8 }
    public var topK: Int { 10 }

    public var latentSize: Int {
        switch self {
        case .edge0_120B: 1280
        case .edge0_145B: 1792
        }
    }

    public var recordSizeBytes: Int {
        switch self {
        case .edge0_120B: 1_164_800
        case .edge0_145B: 1_630_720
        }
    }

    public var defaultLatentDenseFormat: Int {
        switch self {
        case .edge0_120B: 4
        case .edge0_145B: 8
        }
    }

    public init?(modelName: String) {
        switch modelName.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "edge0-120b-q3k", "edge0-120b":
            self = .edge0_120B
        case "edge0-145b-q3k", "edge0-145b":
            self = .edge0_145B
        default:
            return nil
        }
    }
}

public struct Edge0IndexEntry: Sendable, Equatable {
    public let name: String
    public let fileID: Int
    public let kind: Int
    public let srcOffset: Int64
    public let srcBytes: Int64
    public let dstOffset: Int64
    public let dstBytes: Int64
    public let ne0: Int
    public let ne1: Int
}

public struct Edge0IndexManifest: Sendable, Equatable {
    public let alignment: Int
    public let poolBytes: Int64
    public let declaredTensorCount: Int
    public let entries: [Edge0IndexEntry]

    public static func parse(_ text: String) throws(Edge0PackError) -> Edge0IndexManifest {
        var alignment: Int?
        var poolBytes: Int64?
        var tensorCount: Int?
        var entries: [Edge0IndexEntry] = []

        for rawLine in text.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            if line.isEmpty { continue }
            if line.hasPrefix("#") {
                if let parsed = parsePoolHeader(line) {
                    alignment = parsed.alignment
                    poolBytes = parsed.poolBytes
                    tensorCount = parsed.tensors
                }
                continue
            }
            entries.append(try parseEntry(line))
        }

        guard let alignment, alignment > 0, let poolBytes, poolBytes > 0, let tensorCount, tensorCount >= 0 else {
            throw .invalidIndexHeader("missing '# align <N> pool <bytes> tensors <count>' line")
        }
        return Edge0IndexManifest(
            alignment: alignment,
            poolBytes: poolBytes,
            declaredTensorCount: tensorCount,
            entries: entries
        )
    }

    private static func parsePoolHeader(_ line: String) -> (alignment: Int, poolBytes: Int64, tensors: Int)? {
        let tokens = line.dropFirst().split(whereSeparator: \.isWhitespace).map(String.init)
        guard tokens.count == 6,
              tokens[0] == "align", tokens[2] == "pool", tokens[4] == "tensors",
              let align = Int(tokens[1]),
              let pool = Int64(tokens[3]),
              let tensors = Int(tokens[5])
        else {
            return nil
        }
        return (align, pool, tensors)
    }

    private static func parseEntry(_ line: String) throws(Edge0PackError) -> Edge0IndexEntry {
        let cols = line.split(whereSeparator: \.isWhitespace).map(String.init)
        guard cols.count >= 9,
              let fileID = Int(cols[1]),
              let kind = Int(cols[2]),
              let srcOffset = Int64(cols[3]), srcOffset >= 0,
              let srcBytes = Int64(cols[4]), srcBytes >= 0,
              let dstOffset = Int64(cols[5]), dstOffset >= 0,
              let dstBytes = Int64(cols[6]), dstBytes >= 0,
              let ne0 = Int(cols[7]), ne0 >= 0,
              let ne1 = Int(cols[8]), ne1 >= 0
        else {
            throw .invalidIndexHeader("malformed tensor row '\(line)'")
        }
        return Edge0IndexEntry(
            name: cols[0],
            fileID: fileID,
            kind: kind,
            srcOffset: srcOffset,
            srcBytes: srcBytes,
            dstOffset: dstOffset,
            dstBytes: dstBytes,
            ne0: ne0,
            ne1: ne1
        )
    }
}

public struct Edge0PackManifest: Sendable, Equatable {
    public static let supportedPackFormat = "strata pack index v3"
    public static let supportedBuild = "Q3_K"

    public let variant: Edge0ModelVariant
    public let modelName: String
    public let packFormat: String
    public let build: String
    public let numLayers: Int
    public let expertsPerLayer: Int
    public let numGroups: Int
    public let hiddenSize: Int
    public let latentSize: Int
    public let moeIntermediateSize: Int
    public let recordSizeBytes: Int
    public let latentDenseFormat: Int
    public let index: Edge0IndexManifest

    public var expectedExpertsBytes: Int64? {
        let (records, ov1) = Int64(numLayers).multipliedReportingOverflow(by: Int64(expertsPerLayer))
        guard !ov1 else { return nil }
        let (total, ov2) = records.multipliedReportingOverflow(by: Int64(recordSizeBytes))
        return ov2 ? nil : total
    }

    public var expectedLabelsBytes: Int64 {
        Int64(numLayers) * Int64(expertsPerLayer) * 4
    }

    public var expectedLatentDenseBytes: Int64? {
        Edge0LatentDenseFormat.expectedFileBytes(
            numLayers: numLayers,
            numGroups: numGroups,
            hiddenSize: hiddenSize,
            latentSize: latentSize,
            format: latentDenseFormat
        )
    }

    public func expertRecordOffset(layer: Int, expert: Int) -> Int64? {
        guard layer >= 0, layer < numLayers, expert >= 0, expert < expertsPerLayer else { return nil }
        return Int64(layer * expertsPerLayer + expert) * Int64(recordSizeBytes)
    }
}

extension Edge0PackManifest {
    private struct RawModelJSON: Decodable {
        let modelName: String?
        let packFormat: String?
        let build: String?
        let layers: Int?
        let experts: Int?
        let numGroups: Int?
        let hiddenSize: Int?
        let latentDim: Int?
        let moeIntermediateSize: Int?
        let recordSize: Int?
        let env: [String: String]?

        enum CodingKeys: String, CodingKey {
            case modelName = "model_name"
            case packFormat = "pack_format"
            case build
            case layers
            case experts
            case numGroups = "num_groups"
            case hiddenSize = "hidden_size"
            case latentDim = "latent_dim"
            case moeIntermediateSize = "moe_intermediate_size"
            case recordSize = "record_size"
            case env
        }
    }

    public static func validate(
        modelJSON: Data,
        indexText: String,
        expertsFileBytes: Int64,
        labelsFileBytes: Int64? = nil,
        latentDenseFileBytes: Int64? = nil,
        denseFileBytes: Int64? = nil
    ) throws(Edge0PackError) -> Edge0PackManifest {
        let raw = try decodeModelJSON(modelJSON)
        let modelName = try validatedModelName(raw.modelName)
        guard let variant = Edge0ModelVariant(modelName: modelName) else {
            throw .unknownModelName(modelName)
        }
        let packFormat = try validatedPackFormat(raw.packFormat)
        let build = try validatedBuild(raw.build)
        let dims = try validatedDimensions(raw: raw, variant: variant)
        let denseFmt = try validatedDenseFormat(raw.env?["STRATA_LATENT_DENSE_FMT"], defaultFormat: variant.defaultLatentDenseFormat)
        let index = try Edge0IndexManifest.parse(indexText)

        let manifest = Edge0PackManifest(
            variant: variant,
            modelName: modelName,
            packFormat: packFormat,
            build: build,
            numLayers: dims.layers,
            expertsPerLayer: dims.experts,
            numGroups: dims.groups,
            hiddenSize: dims.hidden,
            latentSize: dims.latent,
            moeIntermediateSize: dims.moeIntermediate,
            recordSizeBytes: dims.recordSize,
            latentDenseFormat: denseFmt,
            index: index
        )
        try manifest.validateFileSizes(
            expertsFileBytes: expertsFileBytes,
            labelsFileBytes: labelsFileBytes,
            latentDenseFileBytes: latentDenseFileBytes,
            denseFileBytes: denseFileBytes
        )
        return manifest
    }

    public static func load(directory: URL, validateOptionalSizes: Bool = true) throws(Edge0PackError) -> Edge0PackManifest {
        let modelURL = directory.appending(component: "model.json")
        let indexURL = directory.appending(component: "index.txt")
        let expertsURL = directory.appending(component: "experts.bin")
        let modelData = try readData(at: modelURL, name: "model.json")
        let indexData = try readData(at: indexURL, name: "index.txt")
        guard let indexText = String(data: indexData, encoding: .utf8) else {
            throw .invalidIndexHeader("index.txt is not valid UTF-8")
        }
        let expertsBytes = try fileSize(at: expertsURL, required: true, name: "experts.bin")!
        let labelsBytes = try validateOptionalSizes ? fileSize(at: directory.appending(component: "labels.bin"), required: false, name: "labels.bin") : nil
        let denseBytes = try validateOptionalSizes ? fileSize(at: directory.appending(component: "dense.bin"), required: false, name: "dense.bin") : nil
        let raw = try decodeModelJSON(modelData)
        let variant = raw.modelName.flatMap(Edge0ModelVariant.init(modelName:))
        let fmt = try validatedDenseFormat(raw.env?["STRATA_LATENT_DENSE_FMT"], defaultFormat: variant?.defaultLatentDenseFormat ?? 8)
        let latentName = fmt == 4 ? "latent_dense_q4.bin" : "latent_dense_q8.bin"
        let latentBytes = try validateOptionalSizes ? fileSize(at: directory.appending(component: latentName), required: false, name: latentName) : nil
        return try validate(
            modelJSON: modelData,
            indexText: indexText,
            expertsFileBytes: expertsBytes,
            labelsFileBytes: labelsBytes,
            latentDenseFileBytes: latentBytes,
            denseFileBytes: denseBytes
        )
    }

    private func validateFileSizes(
        expertsFileBytes: Int64,
        labelsFileBytes: Int64?,
        latentDenseFileBytes: Int64?,
        denseFileBytes: Int64?
    ) throws(Edge0PackError) {
        guard let expectedExperts = expectedExpertsBytes else {
            throw .invalidGeometry("experts.bin byte size overflows Int64")
        }
        guard expertsFileBytes == expectedExperts else {
            throw .sizeMismatch(file: "experts.bin", expected: expectedExperts, actual: expertsFileBytes)
        }
        if let labelsFileBytes, labelsFileBytes != expectedLabelsBytes {
            throw .sizeMismatch(file: "labels.bin", expected: expectedLabelsBytes, actual: labelsFileBytes)
        }
        if let latentDenseFileBytes {
            guard let expectedDense = expectedLatentDenseBytes else {
                throw .invalidGeometry("latent_dense byte size overflows Int64")
            }
            guard latentDenseFileBytes == expectedDense else {
                let name = latentDenseFormat == 4 ? "latent_dense_q4.bin" : "latent_dense_q8.bin"
                throw .sizeMismatch(file: name, expected: expectedDense, actual: latentDenseFileBytes)
            }
        }
        if let denseFileBytes, denseFileBytes != index.poolBytes {
            throw .sizeMismatch(file: "dense.bin", expected: index.poolBytes, actual: denseFileBytes)
        }
    }
}

extension Edge0PackManifest {
    private static func decodeModelJSON(_ data: Data) throws(Edge0PackError) -> RawModelJSON {
        do {
            return try JSONDecoder().decode(RawModelJSON.self, from: data)
        } catch {
            throw .invalidJSON(error.localizedDescription)
        }
    }

    private static func validatedModelName(_ raw: String?) throws(Edge0PackError) -> String {
        guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            throw .unknownModelName("")
        }
        return raw
    }

    private static func validatedPackFormat(_ raw: String?) throws(Edge0PackError) -> String {
        guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            throw .unsupportedFormat("")
        }
        guard raw == supportedPackFormat else {
            throw .unsupportedFormat(raw)
        }
        return raw
    }

    private static func validatedBuild(_ raw: String?) throws(Edge0PackError) -> String {
        guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            throw .unsupportedFormat("")
        }
        guard raw.caseInsensitiveCompare(supportedBuild) == .orderedSame || raw.caseInsensitiveCompare("Q3K") == .orderedSame else {
            throw .unsupportedFormat(raw)
        }
        return supportedBuild
    }

    private static func validatedDenseFormat(_ raw: String?, defaultFormat: Int) throws(Edge0PackError) -> Int {
        guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            return defaultFormat
        }
        if raw == "4" { return 4 }
        if raw == "8" { return 8 }
        throw .unsupportedFormat("STRATA_LATENT_DENSE_FMT=\(raw)")
    }

    private static func validatedDimensions(
        raw: RawModelJSON,
        variant: Edge0ModelVariant
    ) throws(Edge0PackError) -> (layers: Int, experts: Int, groups: Int, hidden: Int, latent: Int, moeIntermediate: Int, recordSize: Int) {
        let layers = raw.layers ?? variant.numLayers
        let experts = raw.experts ?? variant.expertsPerLayer
        let groups = raw.numGroups ?? variant.numGroups
        let hidden = raw.hiddenSize ?? variant.hiddenSize
        let latent = raw.latentDim ?? variant.latentSize
        let moeInt = raw.moeIntermediateSize ?? variant.moeIntermediateSize
        guard layers > 0, experts > 0, groups > 0, experts.isMultiple(of: groups),
              hidden > 0, hidden.isMultiple(of: 32),
              latent > 0, latent.isMultiple(of: 256),
              moeInt > 0, moeInt.isMultiple(of: 32)
        else {
            throw .invalidGeometry("invalid layers=\(layers) experts=\(experts) groups=\(groups) hidden=\(hidden) latent=\(latent) moeInt=\(moeInt)")
        }
        let expectedRecord = Edge0ExpertPoolGeometry.recordBytes(latentSize: latent, moeIntermediateSize: moeInt)
        if let declaredRecord = raw.recordSize, declaredRecord != expectedRecord {
            throw .invalidGeometry("record_size \(declaredRecord) != expected \(expectedRecord)")
        }
        return (layers, experts, groups, hidden, latent, moeInt, expectedRecord)
    }

    private static func readData(at url: URL, name: String) throws(Edge0PackError) -> Data {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw .missingFile(name)
        }
        do {
            return try Data(contentsOf: url)
        } catch {
            throw .missingFile("\(name): \(error.localizedDescription)")
        }
    }

    private static func fileSize(at url: URL, required: Bool, name: String) throws(Edge0PackError) -> Int64? {
        guard FileManager.default.fileExists(atPath: url.path) else {
            if required { throw .missingFile(name) }
            return nil
        }
        guard let size = (try? FileManager.default.attributesOfItem(atPath: url.resolvingSymlinksInPath().path)[.size] as? Int64) else {
            throw .missingFile(name)
        }
        return size
    }
}
