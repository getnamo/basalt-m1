import BasaltCore
@testable import BasaltInference
@testable import BasaltServer
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import Testing

@Suite("Middleware Auth, JSONNesting Compose Limits & WSC Experimental Gate Audit")
struct JSONNestingAndMiddlewareAuditTests {
    @Test("Virtual keys are forbidden on /v1/models/compose and /v1/xray/tokens; middleware enforces 256 KB compose body limit")
    func virtualKeysBlockedAndComposeBodyLimitEnforced() async throws {
        typealias Limit = JSONNestingLimitMiddleware<BasicRequestContext>
        #expect(Limit.bodyLimit(for: "/v1/models/compose") == ModelsComposeController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/api/v1/models/compose") == ModelsComposeController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/v1//models/compose/") == ModelsComposeController.bodyLimit)

        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "mock")
        let vk = VirtualKey(key: "vk-audit-tenant-0001", id: "tenant-audit", maxBudget: 0)
        let config = try ServerConfig(
            modelPath: "mock",
            apiKey: "master-audit-secret",
            access: .init(virtualKeys: [vk])
        )
        let server = RESTServer(orchestrator: orchestrator, config: config)
        let app = Application(router: server.makeRouter())
        let vkHeaders: HTTPFields = [.authorization: "Bearer vk-audit-tenant-0001", .contentType: "application/json"]
        let masterHeaders: HTTPFields = [.authorization: "Bearer master-audit-secret", .contentType: "application/json"]

        try await app.test(.router) { client in
            for path in ["/v1/models/compose", "/api/v1/models/compose", "/v1/xray/tokens", "/api/v1/xray/tokens"] {
                try await client.execute(uri: path, method: .post, headers: vkHeaders, body: ByteBuffer(string: "{}")) { res in
                    #expect(res.status == .forbidden, "\(path) returned \(res.status)")
                }
            }
            for inspectPath in ["/v1/xray/inspect", "/api/v1/xray/inspect"] {
                try await client.execute(uri: inspectPath, method: .get, headers: vkHeaders) { res in
                    #expect(res.status == .forbidden, "\(inspectPath) returned \(res.status)")
                }
            }
            let xrayChatBody = ByteBuffer(string: #"{"messages":[{"role":"user","content":"hi"}],"xray_trace":true}"#)
            try await client.execute(uri: "/v1/chat/completions", method: .post, headers: vkHeaders, body: xrayChatBody) { res in
                #expect(res.status == .forbidden)
            }
            let oversized = ByteBuffer(string: #"{"model":""# + String(repeating: "a", count: ModelsComposeController.bodyLimit + 32) + #""}"#)
            try await client.execute(uri: "/v1/models/compose", method: .post, headers: masterHeaders, body: oversized) { res in
                #expect(res.status == .contentTooLarge)
                #expect(res.headers[.contentType]?.contains("application/json") == true)
            }
            let oversizedContainer = ByteBuffer(string: #"{"ref":""# + String(repeating: "a", count: ContainersController.bodyLimit + 32) + #""}"#)
            try await client.execute(uri: "/v1/containers/pull", method: .post, headers: masterHeaders, body: oversizedContainer) { res in
                #expect(res.status == .contentTooLarge)
                #expect(res.headers[.contentType]?.contains("application/json") == true)
            }
        }
    }

    @Test("Middleware bodyLimit and admin paths stay aligned across video, container, audio, and /api/v1/compose routes")
    func middlewareBodyLimitAndAdminRouteParity() {
        typealias Limit = JSONNestingLimitMiddleware<BasicRequestContext>
        #expect(Limit.bodyLimit(for: "/v1/videos/generations") == VideoGenerationController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/v1/containers/pull") == ContainersController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/v1/containers/push") == ContainersController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/api/v1/containers/pull") == ContainersController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/api/v1/containers/push") == ContainersController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/v1/audio/speech") == AudioSpeechController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/v1/audio/music") == AudioMusicController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/api/v1/compose/plan") == ComposeController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/api/v1/compose/apply") == ComposeController.bodyLimit)
        #expect(Limit.bodyLimit(for: "/api/v1/compose/diff") == ComposeController.bodyLimit)

        for path in ["/v1/xray/inspect", "/api/v1/xray/inspect", "/v1/compose/plan", "/api/v1/compose/plan", "/api/v1/compose/apply"] {
            let req = Request(
                head: .init(method: .post, scheme: nil, authority: nil, path: path, headerFields: [:]),
                body: .init(buffer: ByteBuffer())
            )
            #expect(APIKeyAuthenticator<BasicRequestContext>.isAdminRequest(req), "expected admin check on \(path)")
        }
    }

    @Test("REST /v1/models/convert refuses zero-dequant combined with qat_refine or non-rtn recipe")
    func restConvertRefusesZeroDequantWithQATOrSINQ() async throws {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "mock")
        let hub = ModelHubOperations(converter: UniversalConverterTests.StubConversionService()) { _, _ in
            URL(fileURLWithPath: "/tmp")
        }
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "mock")).withModelHub(hub)
        let app = Application(router: server.makeRouter())
        let jsonHeaders: HTTPFields = [.contentType: "application/json"]

        var qatReq = ModelConversionRequest(source: "org/base", outputId: "local/out", target: .affine(bits: 4, groupSize: 64), stream: false)
        qatReq.adapter = "hf:org/qa"
        qatReq.adapterMergeMode = .zeroDequant
        qatReq.qatRefine = true

        var sinqReq = ModelConversionRequest(source: "org/base", outputId: "local/out", target: .affine(bits: 4, groupSize: 64), recipe: "sinq", stream: false)
        sinqReq.adapter = "hf:org/qa"
        sinqReq.adapterMergeMode = .zeroDequant

        let requests = [qatReq, sinqReq]
        try await app.test(.router) { client in
            for req in requests {
                let body = ByteBuffer(bytes: try JSONEncoder().encode(req))
                try await client.execute(uri: "/v1/models/convert", method: .post, headers: jsonHeaders, body: body) { res in
                    #expect(res.status == .badRequest)
                }
            }
        }
    }

    @Test("loadServedAdapter and attachAnyAdapterDirectory refuse wsc_residual before reading corrupt/missing .bwst weights")
    func wscExperimentalGateFailsFastBeforeReadingWeights() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "wsc-gate-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(#"{"fine_tune_type":"wsc_residual"}"#.utf8).write(to: dir.appending(component: "adapter_config.json"))

        let model = try TinyModel.make(.qwen3Small)
        do {
            _ = try MLXInferenceEngine.loadServedAdapter(
                at: dir,
                into: model,
                allowExperimentalWSC: false,
                refused: { .invalidRequestStructure(details: $0) }
            )
            Issue.record("expected experimental gate refusal before loading .bwst")
        } catch {
            #expect(error.localizedDescription.contains("--experimental-wsc-adapter"))
        }

        do {
            _ = try MLXInferenceEngine.attachAnyAdapterDirectory(dir, to: model, allowExperimentalWSC: false)
            Issue.record("expected experimental gate refusal in attachAnyAdapterDirectory")
        } catch {
            #expect(error.localizedDescription.contains("--experimental-wsc-adapter"))
        }
    }
}
