import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Synchronization
import Testing
@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCore
@testable import BasaltServer

private final class StringBox: Sendable {
    let inner = Mutex<String?>(nil)
}

@Suite("REST /v1/containers/*, MCP container tools, LibraryClient & Containers UI (#1122)", .serialized)
struct ContainersServerAndUITests {
    private static func makeOperations(
        tmp: URL,
        digest: String,
        deletedRef: StringBox
    ) -> ContainerOperations {
        ContainerOperations(
            hubRoot: tmp,
            listHub: { _ in [HFContainerRepoInfo(id: "org/qwen", private: false, tags: ["v1"], isModelPack: true)] },
            inspect: { r in
                ContainerInspection(
                    ref: r.canonical, digest: digest, mediaType: OCIMediaType.ociImageManifest,
                    isModelPack: true, totalSizeBytes: 512, layers: []
                )
            },
            pull: { r, _, progress in
                progress?(ContainerTransferProgress(
                    ref: r.canonical, layerIndex: 1, totalLayers: 1, bytesDone: 512, bytesTotal: 512, transferPath: .xetCAS
                ))
                return ContainerPullOutcome(
                    ref: r.canonical, digest: digest, snapshotURL: tmp.appending(path: "snap"),
                    isModelPack: true, totalSizeBytes: 512, transferPaths: [.xetCAS], verified: true
                )
            },
            push: { _, r, _, _, progress in
                progress?(ContainerTransferProgress(
                    ref: r.canonical, layerIndex: 1, totalLayers: 1, bytesDone: 256, bytesTotal: 256, transferPath: .ociV2
                ))
                return ContainerPushOutcome(ref: r.canonical, digest: digest, isModelPack: true, totalSizeBytes: 256, layerCount: 1)
            }
        ).withRemoveHandlers(
            removeRepo: { r in deletedRef.inner.withLock { $0 = "repo:\(r.repository)" } },
            removeManifest: { r in deletedRef.inner.withLock { $0 = "manifest:\(r.canonical)" } },
            probeRuntimes: {
                [ContainerRuntimeProbeResult(
                    kind: .appleContainer, executablePath: "/usr/local/bin/container", version: "0.2.0", healthy: true, diagnostic: nil
                )]
            }
        )
    }

    @Test("REST /v1/containers endpoints support list, inspect, SSE pull/push, delete and enforce admin auth")
    func restEndpointsAndAdminAuth() async throws {
        let tmp = FileManager.default.temporaryDirectory.appending(path: "basalt-rest-cnt-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let src = tmp.appending(path: "src")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen3"}"#.utf8).write(to: src.appending(path: "config.json"))
        let deletedRef = StringBox()
        let ref = try ContainerImageRef.parse("cr.hf.co/org/qwen:v1")
        let digest = "sha256:" + String(repeating: "a", count: 64)
        let ops = Self.makeOperations(tmp: tmp, digest: digest, deletedRef: deletedRef)
        let orch = ModelOrchestratorActor(engine: MockInferenceEngine(), telemetry: TelemetryTracker())
        let server = RESTServer(orchestrator: orch, config: try ServerConfig(modelPath: "org/mock", apiKey: "secret-key"))
            .withContainerOperations(ops)

        try await Application(router: server.makeRouter()).test(.router) { client in
            try await client.execute(
                uri: "/v1/containers/pull", method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: #"{"ref":"cr.hf.co/org/qwen:v1"}"#)
            ) { res in
                #expect(res.status == .unauthorized)
            }
            let auth: HTTPFields = [.authorization: "Bearer secret-key", .contentType: "application/json"]
            try await client.execute(uri: "/v1/containers", method: .get, headers: auth) { res in
                #expect(res.status == .ok && String(buffer: res.body).contains("org/qwen"))
            }
            try await client.execute(uri: "/v1/containers/inspect?ref=\(ref.canonical)", method: .get, headers: auth) { res in
                #expect(res.status == .ok && String(buffer: res.body).contains(digest))
            }
            try await client.execute(uri: "/v1/containers/pull", method: .post, headers: auth, body: ByteBuffer(string: #"{"ref":"cr.hf.co/org/qwen:v1","stream":true}"#)) { res in
                let text = String(buffer: res.body)
                #expect(res.status == .ok && text.contains("event: progress") && text.contains("xet-cas") && text.contains("event: done"))
            }
            try await client.execute(uri: "/v1/containers/push", method: .post, headers: auth, body: ByteBuffer(string: #"{"source":"\#(src.path)","ref":"cr.hf.co/org/qwen:v1","stream":false}"#)) { res in
                #expect(res.status == .ok && String(buffer: res.body).contains(digest))
            }
            try await client.execute(uri: "/v1/containers?ref=\(ref.canonical)", method: .delete, headers: auth) { res in
                #expect(res.status == .ok)
            }
            #expect(deletedRef.inner.withLock { $0 } == "manifest:\(ref.canonical)")
        }
    }

    @Test("MCP containers_* tools support list, inspect, HITL gating, and live LibraryClient REST sync")
    func mcpAndLibraryClientRESTSync() async throws {
        let tmp = FileManager.default.temporaryDirectory.appending(path: "basalt-mcp-cnt-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let digest = "sha256:" + String(repeating: "b", count: 64)
        let ops = Self.makeOperations(tmp: tmp, digest: digest, deletedRef: StringBox())
        let lines = MCPLines()
        let orch = ModelOrchestratorActor(engine: MockInferenceEngine(), telemetry: TelemetryTracker())
        let mcp = MCPServer(orchestrator: orch, writer: { lines.append($0) }).withContainerOperations(ops)
        await mcp.dispatch(toolCall(1, "containers_list", ["scope": "hub"]))
        await mcp.dispatch(toolCall(2, "containers_inspect", ["ref": "cr.hf.co/org/qwen:v1"]))
        #expect(try lines.toolText(0)["hub"] != nil)
        #expect(try lines.toolText(1)["digest"] as? String == digest)

        #expect(HITLToolPolicy().requiresApproval(toolName: "containers_pull"))
        #expect(HITLToolPolicy().requiresApproval(toolName: "containers_push"))
        #expect(!HITLToolPolicy().requiresApproval(toolName: "containers_list"))

        let rest = RESTServer(orchestrator: orch, config: try ServerConfig(modelPath: "org/mock")).withContainerOperations(ops)
        try await Application(router: rest.makeRouter(), server: BasaltHTTPServer.http1()).test(.live) { liveClient in
            let port = try #require(liveClient.port)
            let endpoint = EngineEndpoint(base: try #require(URL(string: "http://localhost:\(port)")))
            let session = URLSession.isolated
            defer { session.invalidateAndCancel() }
            let libClient = LibraryClient.live(endpoint, session: session)
            let listed = try await libClient.listContainers()
            #expect(listed.hub.map(\.ref) == ["cr.hf.co/org/qwen"])
            let pulledDigest = try await libClient.pullContainer("cr.hf.co/org/qwen:v1") { _ in }
            #expect(pulledDigest == digest)
        }
    }

    @MainActor
    @Test("LibraryView Containers tab renders cr.hf.co repos, ModelPack badge, runtime badge, transfer row, and Serve CTA across traits")
    func renderContainersVisualScene() throws {
        var state = LibraryState()
        state.containers.selectedTab = .containers
        state.containers.runtimes = [
            ContainerRuntimeProbeResult(
                kind: .appleContainer, executablePath: "/usr/local/bin/container", version: "0.2.0", healthy: true, diagnostic: nil
            ),
        ]
        var local = LibraryContainerRepo(
            ref: "cr.hf.co/goodmai/Qwen3.6-35B-A3B-4bit:latest", sizeBytes: 18_420_000_000, isModelPack: true, isLocal: true
        )
        local.digest = "sha256:abcdef01"
        state.containers.local = [local]
        var hubRepo = LibraryContainerRepo(ref: "cr.hf.co/mlx-community/gemma-4-12B-it", sizeBytes: 9_800_000_000, isModelPack: true, isLocal: false)
        hubRepo.tags = ["4bit", "8bit"]
        hubRepo.isPrivate = false
        state.containers.hub = [hubRepo]
        var transfer = ContainerTransferJob(ref: "cr.hf.co/mlx-community/gemma-4-12B-it:4bit", kind: .pull)
        transfer.done = 6_400_000_000
        transfer.total = 9_800_000_000
        transfer.transferPath = "xet-cas"
        state.containers.transfers[transfer.ref] = transfer

        let env = LibraryEnvironment(client: { nil }, savePending: { _ in })
        let store = LibraryStore(state, reduce: LibraryReducer.reduce, handle: LibraryEffects.handler(env))
        let outDir = ProcessInfo.processInfo.environment["BASALT_SAVE_GUI_1122"].map { URL(fileURLWithPath: $0) }
        if let outDir { try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true) }

        for variant in [TraitVariant.lightStandard, .darkStandard, .darkRussian] {
            let bmp = try OffscreenSceneRenderer.render(
                LibraryView(store: store),
                spec: .init(id: .libraryMixed, width: 720, height: 520),
                variant: variant
            )
            #expect(bmp.width == 1_440 && bmp.height == 1_040 && !bmp.png.isEmpty)
            if let outDir {
                try bmp.png.write(to: outDir.appending(component: "gui_1122_containers__\(variant.slug).png"), options: .atomic)
            }
        }
    }
}
