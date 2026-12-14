import Foundation

public enum OCIMediaType {
    public static let ociImageIndex = "application/vnd.oci.image.index.v1+json"
    public static let ociImageManifest = "application/vnd.oci.image.manifest.v1+json"
    public static let ociImageConfig = "application/vnd.oci.image.config.v1+json"
    public static let ociEmptyConfig = "application/vnd.oci.empty.v1+json"
    public static let ociLayerTar = "application/vnd.oci.image.layer.v1.tar"
    public static let ociLayerTarGzip = "application/vnd.oci.image.layer.v1.tar+gzip"
    public static let dockerManifest = "application/vnd.docker.distribution.manifest.v2+json"
    public static let dockerManifestList = "application/vnd.docker.distribution.manifest.list.v2+json"

    public static let modelPackConfig = "application/vnd.cncf.model.config.v1+json"
    public static let modelPackWeightRaw = "application/vnd.cncf.model.weight.v1.raw"
    public static let modelPackWeightTar = "application/vnd.cncf.model.weight.v1.tar"
    public static let modelPackWeightTarGzip = "application/vnd.cncf.model.weight.v1.tar+gzip"
    public static let modelPackWeightConfigTar = "application/vnd.cncf.model.weight.config.v1.tar"
    public static let modelPackWeightConfigTarGzip = "application/vnd.cncf.model.weight.config.v1.tar+gzip"
    public static let modelPackDocTar = "application/vnd.cncf.model.doc.v1.tar"
    public static let modelPackCodeTar = "application/vnd.cncf.model.code.v1.tar"
    public static let basaltAdapterTar = "application/vnd.basalt.mlx.adapter.v1.tar"

    public static let spdxJSON = "application/spdx+json"
    public static let cyclonedxJSON = "application/vnd.cyclonedx+json"
    public static let cosignSignature = "application/vnd.dev.cosign.simplesigning.v1+json"
    public static let inTotoAttestation = "application/vnd.in-toto+json"

    public static let acceptedManifestHeaders: String = [
        ociImageIndex,
        ociImageManifest,
        dockerManifestList,
        dockerManifest,
        modelPackConfig,
    ].joined(separator: ", ")

    public static func isIndexMediaType(_ mediaType: String?) -> Bool {
        mediaType == ociImageIndex || mediaType == dockerManifestList
    }

    public static func isModelPackMediaType(_ mediaType: String?) -> Bool {
        guard let mediaType else { return false }
        return mediaType.hasPrefix("application/vnd.cncf.model.") || mediaType == basaltAdapterTar
    }

    public static func isCompressedLayer(_ mediaType: String) -> Bool {
        mediaType.hasSuffix("+gzip") || mediaType.hasSuffix(".gzip") || mediaType.hasSuffix("+zstd")
    }
}

public struct OCIPlatform: Codable, Sendable, Equatable, Hashable {
    public var os: String
    public var architecture: String
    public var variant: String?
    public var osVersion: String?
    public var features: [String]?

    public init(os: String, architecture: String, variant: String? = nil) {
        self.os = os
        self.architecture = architecture
        self.variant = variant
    }

    enum CodingKeys: String, CodingKey {
        case os, architecture, variant, features
        case osVersion = "os.version"
    }

    public static let currentHost: OCIPlatform = {
        #if arch(arm64)
        OCIPlatform(os: "linux", architecture: "arm64")
        #else
        OCIPlatform(os: "linux", architecture: "amd64")
        #endif
    }()
}

public struct OCIDescriptor: Codable, Sendable, Equatable, Hashable {
    public var mediaType: String
    public var digest: String
    public var size: Int64
    public var urls: [String]?
    public var annotations: [String: String]?
    public var platform: OCIPlatform?
    public var artifactType: String?

    public init(
        mediaType: String,
        digest: String,
        size: Int64,
        annotations: [String: String]? = nil,
        platform: OCIPlatform? = nil,
        artifactType: String? = nil
    ) {
        self.mediaType = mediaType
        self.digest = digest
        self.size = size
        self.annotations = annotations
        self.platform = platform
        self.artifactType = artifactType
    }

    public var sha256Hex: String? {
        guard digest.hasPrefix("sha256:"), ContainerImageRef.isValidDigest(digest) else { return nil }
        return String(digest.dropFirst("sha256:".count))
    }
}

public struct OCIManifest: Codable, Sendable, Equatable {
    public var schemaVersion: Int
    public var mediaType: String?
    public var artifactType: String?
    public var config: OCIDescriptor
    public var layers: [OCIDescriptor]
    public var subject: OCIDescriptor?
    public var annotations: [String: String]?

    public init(
        config: OCIDescriptor,
        layers: [OCIDescriptor],
        mediaType: String? = OCIMediaType.ociImageManifest,
        artifactType: String? = nil,
        annotations: [String: String]? = nil
    ) {
        self.schemaVersion = 2
        self.mediaType = mediaType
        self.artifactType = artifactType
        self.config = config
        self.layers = layers
        self.annotations = annotations
    }

    public var isModelPack: Bool {
        OCIMediaType.isModelPackMediaType(config.mediaType)
            || OCIMediaType.isModelPackMediaType(artifactType)
            || layers.contains { OCIMediaType.isModelPackMediaType($0.mediaType) }
    }

    public var totalLayerBytes: Int64 {
        layers.reduce(0) { $0 + max(0, $1.size) }
    }
}

public struct OCIIndex: Codable, Sendable, Equatable {
    public var schemaVersion: Int
    public var mediaType: String?
    public var artifactType: String?
    public var manifests: [OCIDescriptor]
    public var subject: OCIDescriptor?
    public var annotations: [String: String]?

    public init(
        schemaVersion: Int = 2,
        mediaType: String? = OCIMediaType.ociImageIndex,
        artifactType: String? = nil,
        manifests: [OCIDescriptor],
        subject: OCIDescriptor? = nil,
        annotations: [String: String]? = nil
    ) {
        self.schemaVersion = schemaVersion
        self.mediaType = mediaType
        self.artifactType = artifactType
        self.manifests = manifests
        self.subject = subject
        self.annotations = annotations
    }

    public func selectDescriptor(for preferred: OCIPlatform) -> OCIDescriptor? {
        if let exact = manifests.first(where: {
            $0.platform?.architecture == preferred.architecture && $0.platform?.os == preferred.os
        }) {
            return exact
        }
        if let sameArch = manifests.first(where: { $0.platform?.architecture == preferred.architecture }) {
            return sameArch
        }
        return manifests.first
    }
}

public struct OCIModelPackDescriptor: Codable, Sendable, Equatable {
    public var name: String?
    public var createdAt: String?
    public var authors: [String]?
    public var family: String?
    public var version: String?
    public var license: String?

    public init(name: String? = nil, createdAt: String? = nil, authors: [String]? = nil, family: String? = nil, version: String? = nil, license: String? = nil) {
        (self.name, self.createdAt, self.authors, self.family, self.version, self.license) = (name, createdAt, authors, family, version, license)
    }
}

public struct OCIModelPackFilesystem: Codable, Sendable, Equatable {
    public var type: String
    public var diffIds: [String]

    public init(type: String = "layers", diffIds: [String]) {
        (self.type, self.diffIds) = (type, diffIds)
    }

    enum CodingKeys: String, CodingKey {
        case type
        case diffIds = "diff_ids"
    }
}

public struct OCIModelPackMetadata: Codable, Sendable, Equatable {
    public var architecture: String?
    public var format: String?
    public var paramSize: String?
    public var quantization: String?
    public var precision: String?
    public var capabilities: [String]?

    public init(architecture: String? = nil, format: String? = "mlx", paramSize: String? = nil, quantization: String? = nil, precision: String? = nil, capabilities: [String]? = nil) {
        (self.architecture, self.format, self.paramSize, self.quantization, self.precision, self.capabilities) = (architecture, format, paramSize, quantization, precision, capabilities)
    }
}

public struct OCIModelPackConfig: Codable, Sendable, Equatable {
    public var descriptor: OCIModelPackDescriptor?
    public var modelfs: OCIModelPackFilesystem
    public var config: OCIModelPackMetadata?

    public init(descriptor: OCIModelPackDescriptor? = nil, modelfs: OCIModelPackFilesystem, config: OCIModelPackMetadata? = nil) {
        (self.descriptor, self.modelfs, self.config) = (descriptor, modelfs, config)
    }
}

public struct OCIRootFS: Codable, Sendable, Equatable {
    public var type: String
    public var diffIds: [String]

    public init(type: String = "layers", diffIds: [String]) {
        (self.type, self.diffIds) = (type, diffIds)
    }

    enum CodingKeys: String, CodingKey {
        case type
        case diffIds = "diff_ids"
    }
}

public struct OCIContainerRuntimeConfig: Codable, Sendable, Equatable {
    public var env: [String]?
    public var entrypoint: [String]?
    public var cmd: [String]?
    public var workingDir: String?
    public var labels: [String: String]?

    enum CodingKeys: String, CodingKey {
        case env = "Env", entrypoint = "Entrypoint", cmd = "Cmd", workingDir = "WorkingDir", labels = "Labels"
    }
}

public struct OCIImageConfig: Codable, Sendable, Equatable {
    public var architecture: String?
    public var os: String?
    public var rootfs: OCIRootFS?
    public var config: OCIContainerRuntimeConfig?
}

public struct HFContainerRepoInfo: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var name: String?
    public var namespace: String?
    public var `private`: Bool
    public var tags: [String]
    public var totalSize: Int64?
    public var lastModified: String?
    public var xetEnabled: Bool?
    public var isModelPack: Bool?

    public init(
        id: String,
        `private`: Bool = false,
        tags: [String] = [],
        totalSize: Int64? = nil,
        isModelPack: Bool? = nil
    ) {
        self.id = id
        let parts = id.split(separator: "/", maxSplits: 1).map(String.init)
        self.namespace = parts.count == 2 ? parts[0] : nil
        self.name = parts.count == 2 ? parts[1] : id
        self.private = `private`
        self.tags = tags
        self.totalSize = totalSize
        self.isModelPack = isModelPack
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let decodedId = try container.decodeIfPresent(String.self, forKey: .id)
        let decodedNamespace = try container.decodeIfPresent(String.self, forKey: .namespace)
        let decodedName = try container.decodeIfPresent(String.self, forKey: .name)
        if let decodedId {
            self.id = decodedId
        } else if let decodedNamespace, let decodedName {
            self.id = "\(decodedNamespace)/\(decodedName)"
        } else {
            self.id = decodedName ?? ""
        }
        self.name = decodedName
        self.namespace = decodedNamespace
        self.private = try container.decodeIfPresent(Bool.self, forKey: .private) ?? false
        self.tags = try container.decodeIfPresent([String].self, forKey: .tags) ?? []
        self.totalSize = try container.decodeIfPresent(Int64.self, forKey: .totalSize)
        self.lastModified = try container.decodeIfPresent(String.self, forKey: .lastModified)
        self.xetEnabled = try container.decodeIfPresent(Bool.self, forKey: .xetEnabled)
        self.isModelPack = try container.decodeIfPresent(Bool.self, forKey: .isModelPack)
    }

    enum CodingKeys: String, CodingKey {
        case id, name, namespace, `private`, tags, totalSize, lastModified, xetEnabled, isModelPack
    }
}

public struct ContainerInspection: Codable, Sendable, Equatable {
    public var ref: String
    public var digest: String
    public var mediaType: String
    public var artifactType: String?
    public var isModelPack: Bool
    public var platforms: [OCIPlatform]
    public var totalSizeBytes: Int64
    public var layers: [OCIDescriptor]
    public var diffIds: [String]
    public var modelPackConfig: OCIModelPackConfig?
    public var referrers: [OCIDescriptor]
    public var tags: [String]

    public init(
        ref: String,
        digest: String,
        mediaType: String,
        isModelPack: Bool,
        totalSizeBytes: Int64,
        layers: [OCIDescriptor]
    ) {
        self.ref = ref
        self.digest = digest
        self.mediaType = mediaType
        self.isModelPack = isModelPack
        self.totalSizeBytes = totalSizeBytes
        self.layers = layers
        self.platforms = []
        self.diffIds = []
        self.referrers = []
        self.tags = []
    }
}
