import Foundation
import BasaltCore
import BasaltHarness

package struct ReadModelSource: Sendable {
    private static let logger = BasaltLogger(module: "ReadModelSource")

    package let orchestrator: any ModelOrchestrating
    package let defaultModelId: String
    package let pipelines: PipelineRegistry?
    package let compose: ComposeControl?
    package let harnessLibrary: HarnessExperienceLibrary?

    package init(
        orchestrator: any ModelOrchestrating,
        defaultModelId: String = "",
        pipelines: PipelineRegistry? = nil,
        compose: ComposeControl? = nil,
        harnessLibrary: HarnessExperienceLibrary? = nil
    ) {
        self.orchestrator = orchestrator
        self.defaultModelId = defaultModelId
        self.pipelines = pipelines
        self.compose = compose
        self.harnessLibrary = harnessLibrary
    }

    package func snapshot(includePersistedSearches: Bool = false) async -> BasaltReadModel {
        let state = await orchestrator.readModelState()
        let core = await orchestrator.telemetry.coreState
        let systems = await pipelines?.allSystems() ?? [:]
        let composeStatus = await compose?.status()

        let facts = ModelFacts(
            id: state.currentId,
            loaded: state.loaded,
            ramMB: state.telemetry.modelRAMMB,
            chip: state.telemetry.chipModel,
            totalRAMGB: state.telemetry.totalRAMGB
        )
        let graphs = Self.collectGraphs(from: systems)
        let runs = core.runReceipts
        let persistedSearches = includePersistedSearches ? await loadPersistedSearches() : []
        let searches = Self.mergeSearchRuns(persisted: persistedSearches, live: core.searchRuns)
        let composeModel: ComposeReadModel?
        if composeStatus != nil || !graphs.isEmpty || !runs.isEmpty || !searches.isEmpty {
            let status = composeStatus ?? ComposeStatus(
                name: ComposeSpec.defaultPipeline,
                pipelines: graphs.map(\.name),
                models: [],
                spentToday: 0
            )
            composeModel = ComposeReadModel(
                status: status,
                graphs: graphs,
                runs: runs,
                searches: searches
            )
        } else {
            composeModel = nil
        }
        return BasaltReadModel(telemetry: state.telemetry, model: facts, compose: composeModel)
    }

    private func loadPersistedSearches() async -> [ComposeSearchRun] {
        guard let harnessLibrary else { return [] }
        do {
            let recent = try await harnessLibrary.recentSearchRuns(limit: TelemetryCore.maxRunReceipts * 4)
            return recent
                .filter { $0.kind == .composeGraph }
                .prefix(TelemetryCore.maxRunReceipts)
                .reversed()
                .map(ComposeSearchRun.init)
        } catch {
            Self.logger.warn("Failed to load persisted search runs: \(error.localizedDescription)")
            return []
        }
    }

    package static func mergeSearchRuns(
        persisted: [ComposeSearchRun],
        live: [ComposeSearchRun]
    ) -> [ComposeSearchRun] {
        var seen: Set<String> = []
        var indexed: [(order: Int, timestamp: Double, run: ComposeSearchRun)] = []
        indexed.reserveCapacity(persisted.count + live.count)
        for run in persisted where seen.insert(run.id).inserted {
            indexed.append((indexed.count, sortTimestamp(for: run.createdAt), run))
        }
        for run in live where seen.insert(run.id).inserted {
            indexed.append((indexed.count, sortTimestamp(for: run.createdAt), run))
        }
        indexed.sort { lhs, rhs in
            if lhs.timestamp != rhs.timestamp { return lhs.timestamp < rhs.timestamp }
            return lhs.order < rhs.order
        }
        let sorted = indexed.map(\.run)
        guard sorted.count > TelemetryCore.maxRunReceipts else { return sorted }
        return Array(sorted.suffix(TelemetryCore.maxRunReceipts))
    }

    private static func sortTimestamp(for createdAt: String?) -> Double {
        guard let raw = createdAt?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            return .infinity
        }
        if let epoch = Double(raw), epoch.isFinite {
            return epoch
        }
        let withFractional = ISO8601DateFormatter()
        withFractional.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let date = withFractional.date(from: raw) {
            return date.timeIntervalSince1970
        }
        let plain = ISO8601DateFormatter()
        plain.formatOptions = [.withInternetDateTime]
        if let date = plain.date(from: raw) {
            return date.timeIntervalSince1970
        }
        return .infinity
    }

    private static func collectGraphs(from systems: [String: PipelineSystem]) -> [ComposeGraphSummary] {
        var byName: [String: ComposeGraphSpec] = [:]
        for name in systems.keys.sorted() {
            guard let graph = systems[name]?.graph else { continue }
            for (subName, subSpec) in graph.allGraphs {
                byName[subName] = subSpec
            }
            byName[graph.name] = graph.spec
        }
        return byName.keys.sorted().compactMap { name in
            byName[name].map { ComposeGraphSummary(name: name, spec: $0) }
        }
    }
}

private extension ModelOrchestrating {
    func readModelState() async -> (telemetry: ServerTelemetrySnapshot, loaded: Bool, currentId: String) {
        let telemetry = await telemetrySnapshot()
        let loaded = await isLoaded
        let currentId = currentModelId
        return (telemetry, loaded, currentId)
    }
}
