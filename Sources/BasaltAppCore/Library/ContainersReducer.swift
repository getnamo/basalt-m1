import BasaltCore
import Foundation

public struct LibraryContainerRepo: Sendable, Equatable, Identifiable {
    public var id: String { ref }
    public var ref: String
    public var tags: [String]
    public var sizeBytes: Int64
    public var isModelPack: Bool
    public var isLocal: Bool
    public var isPrivate: Bool
    public var digest: String?

    public init(ref: String, sizeBytes: Int64 = 0, isModelPack: Bool = false, isLocal: Bool = false) {
        self.ref = ref
        self.tags = []
        self.sizeBytes = sizeBytes
        self.isModelPack = isModelPack
        self.isLocal = isLocal
        self.isPrivate = false
    }
}

public struct ContainerTransferJob: Sendable, Equatable, Identifiable {
    public enum Kind: String, Sendable, Equatable {
        case pull
        case push
    }

    public var id: String { ref }
    public var ref: String
    public var kind: Kind
    public var done: Int64 = 0
    public var total: Int64 = 0
    public var layer: Int = 0
    public var totalLayers: Int = 1
    public var transferPath: String = "oci-v2"
    public var active: Bool = true
    public var digest: String?
    public var error: String?

    public init(ref: String, kind: Kind) {
        self.ref = ref
        self.kind = kind
    }

    public var fraction: Double {
        guard total > 0 else { return 0 }
        return min(1.0, Double(done) / Double(total))
    }
}

public struct ContainerLibraryState: Sendable, Equatable {
    public enum Tab: String, Sendable, CaseIterable, Equatable {
        case models
        case containers
    }

    public var selectedTab: Tab = .models
    public var local: [LibraryContainerRepo] = []
    public var hub: [LibraryContainerRepo] = []
    public var runtimes: [ContainerRuntimeProbeResult] = []
    public var transfers: [String: ContainerTransferJob] = [:]
    public var servingRef: String?

    public init() {}

    public var activeRuntime: ContainerRuntimeProbeResult? {
        runtimes.first(where: \.healthy) ?? runtimes.first(where: { !$0.executablePath.isEmpty }) ?? runtimes.first
    }
}

extension LibraryReducer {
    public static func isContainerRef(_ raw: String) -> Bool {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard ContainerImageRef.isHuggingFaceReference(trimmed) else { return false }
        return (try? ContainerImageRef.parse(trimmed)) != nil
    }

    static func reduceContainers(_ state: inout LibraryState, _ action: LibraryAction) -> [LibraryEffect] {
        switch action {
        case .selectTab(let tab):
            state.containers.selectedTab = tab
            return tab == .containers ? [.listContainers] : []
        case .containersListed(let local, let hub, let runtimes):
            state.containers.local = local
            state.containers.hub = hub
            state.containers.runtimes = runtimes
            return []
        case .pullContainer(let rawRef):
            return startContainerPull(&state, rawRef: rawRef)
        case .containerProgressed(let ref, let job):
            state.containers.transfers[ref] = job
            return []
        case .containerCompleted(let ref, let digest):
            state.containers.transfers[ref]?.active = false
            state.containers.transfers[ref]?.digest = digest
            return [.listContainers, .list]
        case .containerFailed(let ref, let message):
            state.containers.transfers[ref]?.active = false
            state.containers.transfers[ref]?.error = message
            return []
        case .cancelContainerTransfer(let ref):
            state.containers.transfers[ref] = nil
            return [.cancelContainerTransfer(ref)]
        case .serveContainer(let ref):
            state.containers.servingRef = ref
            state.loading = ref
            state.problem = nil
            return [.load(ref)]
        default:
            return []
        }
    }

    private static func startContainerPull(_ state: inout LibraryState, rawRef: String) -> [LibraryEffect] {
        let trimmed = rawRef.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let parsed = try? ContainerImageRef.parse(trimmed) else {
            state.problem = "Invalid container ref: \(trimmed)"
            return []
        }
        guard state.containers.transfers[parsed.canonical]?.active != true else { return [] }
        state.problem = nil
        state.containers.transfers[parsed.canonical] = ContainerTransferJob(ref: parsed.canonical, kind: .pull)
        return [.pullContainer(parsed.canonical)]
    }

    static func startContainerPush(
        _ state: inout LibraryState,
        sourceId: String,
        ref: ContainerImageRef,
        isPrivate: Bool
    ) -> [LibraryEffect] {
        state.publishDraft = nil
        state.problem = nil
        state.containers.selectedTab = .containers
        state.containers.transfers[ref.canonical] = ContainerTransferJob(ref: ref.canonical, kind: .push)
        return [.pushContainer(source: sourceId, ref: ref.canonical, isPrivate: isPrivate)]
    }
}
