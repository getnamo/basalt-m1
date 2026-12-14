import ArgumentParser
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLX
import NIOCore
import Testing
@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private actor RecordingComposeService: AdapterCompositionService {
    private(set) var lastRequest: AdapterComposeRequest?
    private(set) var lastCacheRoot: URL?

    func compose(_ request: AdapterComposeRequest, cacheRoot: URL) async throws -> AdapterComposeResult {
        lastRequest = request
        lastCacheRoot = cacheRoot
        return AdapterComposeResult(
            outputId: request.outputId,
            outputPath: cacheRoot.appending(path: request.outputId).path,
            mode: request.mode,
            sourceNames: request.sources.map(\.name)
        )
    }
}

private actor RecordingConvertServiceForMoE: ModelConversionService {
    private(set) var lastRequest: BasaltCore::ModelConversionRequest?

    func plan(
        source: String,
        target: QuantizationTarget,
        budgetGB: Double?,
        pvTune: Bool,
        qatRefine: Bool = false,
        cacheRoot: URL
    ) async throws -> BasaltCore::ModelConversionPlan {
        BasaltCore::ModelConversionPlan(
            sourceId: source,
            sourceFormat: "mlx",
            target: target.specString,
            supportsPVTune: target.supportsPVTune,
            footprint: .init(
                sourceBytes: 1024,
                estimatedOutputBytes: 512,
                peakConversionRAMBytes: 2048,
                availableRAMBytes: 8192,
                fitsConversionOnThisMac: true,
                outputFitsInference: true
            ),
            warnings: []
        )
    }

    func convert(
        _ request: BasaltCore::ModelConversionRequest,
        cacheRoot: URL,
        onProgress: @escaping @Sendable (BasaltCore::ModelConversionProgress) -> Void
    ) async throws -> BasaltCore::ModelConversionResult {
        lastRequest = request
        return BasaltCore::ModelConversionResult(outputId: request.outputId, bytesBefore: 1024, bytesAfter: 512, shards: 1)
    }
}

@Suite("MoE-LoRA CLI, Compose v2, REST, MCP, and macOS ConvertModelSheet parity (#1136, #546)", .serialized)
struct MoELoRASurfaceTests {
    @Test("CLI Train, Distill, Compose, and Convert commands parse MoE-LoRA flags and reject invalid combinations")
    func cliParsingAndRefusals() throws {
        let train = try TrainSubcommand.parse([
            "org/model", "--dataset", "d.jsonl", "--adapter-method", "moe-lora",
            "--rank", "4", "--moe-experts", "4", "--moe-top-k", "2",
            "--no-moe-shared-a", "--moe-load-balance-weight", "0.02",
        ])
        let resolved = try train.adapter.resolveMethod(fallbackRank: train.rank, moeOptions: train.moeOptions)
        #expect(resolved == AdapterMethod.moeLoRA(MoELoRAConfig(rank: 4, numExperts: 4, topK: 2, sharedA: false, scale: 10.0, loadBalanceWeight: 0.02)))

        let distill = try DistillSubcommand.parse([
            "org/model", "--prompts", "p.jsonl", "--teacher-url", "http://127.0.0.1:8080/v1", "--teacher-model", "t",
            "--moe-experts", "3", "--moe-top-k", "1", "--moe-shared-a",
        ])
        let distillMethod = try distill.adapter.resolveMethod(fallbackRank: distill.rank, moeOptions: distill.moeOptions)
        #expect(distillMethod == AdapterMethod.moeLoRA(MoELoRAConfig(rank: 16, numExperts: 3, topK: 1, sharedA: true, scale: 10.0, loadBalanceWeight: 0.01)))

        let compose = try ComposeAdaptersSubcommand.parse([
            "org/model", "--adapter", "a=/tmp/a", "--adapter", "b=/tmp/b", "--mode", "moe",
            "--moe-top-k", "1", "--moe-shared-a", "--moe-dataset", "cal.jsonl",
            "--moe-iterations", "12", "--moe-load-balance-weight", "0.03", "--output", "/tmp/moe",
        ])
        #expect(compose.moeOptions.moeSharedA && compose.moeOptions.moeDataset == "cal.jsonl" && compose.moeOptions.moeIterations == 12 && compose.moeOptions.moeLoadBalanceWeight == 0.03)

        let convert = try ConvertSubcommand.parse(["org/model", "--to", "dense:bf16", "--out", "/tmp/out", "--adapter", "/tmp/moe", "--moe-fuse-mean"])
        #expect(convert.moeFuseMean && convert.adapter == "/tmp/moe")

        let invalidCLI: [[String]] = [
            ["org/model", "--dataset", "d.jsonl", "--adapter-method", "lora", "--moe-experts", "4"],
            ["org/model", "--dataset", "d.jsonl", "--moe-experts", "4", "--vera-rank", "8"],
            ["org/model", "--dataset", "d.jsonl", "--moe-experts", "1"],
            ["org/model", "--dataset", "d.jsonl", "--moe-experts", "4", "--moe-top-k", "5"],
        ]
        for args in invalidCLI {
            #expect(throws: (any Error).self, "\(args)") { _ = try TrainSubcommand.parse(args) }
        }
        #expect(throws: (any Error).self) {
            _ = try ConvertSubcommand.parse(["org/model", "--to", "dense:bf16", "--out", "/tmp/out", "--moe-fuse-mean"])
        }
    }

    @Test("Compose v2 YAML parses method: moe_lora with moe_* parameters and exposes them in ComposeSchema")
    func composeV2MoELoRAAndSchema() throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "compose-moe-yaml-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        let yamlURL = scratch.appending(component: "basalt-compose.yml")
        let yaml = """
        version: 2
        name: moe-test
        models:
          qwen:
            source: org/tiny
        adapters:
          router_expert:
            base: qwen
            method: moe_lora
            rank: 4
            moe_experts: 3
            moe_top_k: 2
            moe_shared_a: false
            moe_load_balance_weight: 0.025
            corpus:
              source: ./data.jsonl
              max_rows: 8
            iterations: 4
        pipeline:
          answer:
            model: qwen
            adapter: router_expert
        """
        try Data(yaml.utf8).write(to: yamlURL)
        let spec = try ComposeFile.load(yamlURL.path, context: ComposeContext())
        #expect(spec.issues.isEmpty)
        let adapter = try #require(spec.adapters["router_expert"])
        let expectedMethod = AdapterMethod.moeLoRA(MoELoRAConfig(rank: 4, numExperts: 3, topK: 2, sharedA: false, scale: 10.0, loadBalanceWeight: 0.025))
        #expect(adapter.method == expectedMethod)
        #expect(ComposeSchema.jsonSchema.contains("\"moe_lora\"") && ComposeSchema.jsonSchema.contains("\"moe_load_balance_weight\""))
    }
}

extension MoELoRASurfaceTests {
    @Test("REST POST /v1/models/compose enforces repo-id allowlist, busy 409 lock, and forwards valid compose requests")
    func restModelsComposeGuardAndDispatch() async throws {
        let composer = RecordingComposeService()
        let converter = RecordingConvertServiceForMoE()
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orchestrator.loadModel(path: "mock")
        let hub = ModelHubOperations(converter: converter, composer: composer) { _, _ in FileManager.default.temporaryDirectory }
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "mock")).withModelHub(hub)
        let app = Application(router: server.makeRouter())

        try await app.test(.router) { client in
            let badBodies = [
                #"{"model":"org/base","output_id":"local/out","mode":"moe","sources":[{"name":"a","adapter":"/tmp/secret"},{"name":"b","adapter":"org/b"}]}"#,
                #"{"model":"org/base","output_id":"local/out","mode":"moe","sources":[{"name":"a","adapter":"org/a"},{"name":"b","adapter":"org/b"}],"calibration_dataset_path":"/etc/passwd"}"#,
                #"{"model":"/tmp/local","output_id":"local/out","mode":"ties","sources":[{"name":"a","adapter":"org/a"}]}"#,
                #"{"model":"org/base","output_id":"/tmp/escape","mode":"ties","sources":[{"name":"a","adapter":"org/a"}]}"#,
            ]
            for raw in badBodies {
                let status = try await client.execute(
                    uri: "/v1/models/compose", method: .post, headers: [.contentType: "application/json"],
                    body: ByteBuffer(bytes: Data(raw.utf8))
                ) { $0.status }
                #expect(status == .badRequest, "\(raw)")
            }

            let validBody = #"{"model":"org/base","output_id":"local/moe-composed","mode":"moe","moe_top_k":1,"moe_shared_a":true,"sources":[{"name":"sql","adapter":"org/sql","weight":1.0},{"name":"math","adapter":"hf:org/math","weight":0.8}],"calibration_examples":[{"prompt":"1+1","completion":"2"}]}"#
            let okResp = try await client.execute(
                uri: "/v1/models/compose", method: .post, headers: [.contentType: "application/json"],
                body: ByteBuffer(bytes: Data(validBody.utf8))
            ) { ($0.status, Data($0.body.readableBytesView)) }
            #expect(okResp.0 == .ok)
            let decoded = try JSONDecoder().decode(AdapterComposeResult.self, from: okResp.1)
            #expect(decoded.outputId == "local/moe-composed" && decoded.mode == .moe && decoded.sourceNames == ["sql", "math"])

            let busyJob = try #require(await hub.conversionCoordinator.tryBegin())
            defer { await hub.conversionCoordinator.finish(busyJob) }
            let conflictStatus = try await client.execute(
                uri: "/v1/models/compose", method: .post, headers: [.contentType: "application/json"],
                body: ByteBuffer(bytes: Data(validBody.utf8))
            ) { $0.status }
            #expect(conflictStatus == .conflict)
            await hub.conversionCoordinator.finish(busyJob)

            let badConvert = #"{"source":"org/base","output_id":"local/out","target":"dense:bf16","moe_fuse_mean":true,"stream":false}"#
            let badConvStatus = try await client.execute(
                uri: "/v1/models/convert", method: .post, headers: [.contentType: "application/json"],
                body: ByteBuffer(bytes: Data(badConvert.utf8))
            ) { $0.status }
            #expect(badConvStatus == .badRequest)

            let okConvert = #"{"source":"org/base","output_id":"local/out","target":"dense:bf16","adapter":"org/moe","moe_fuse_mean":true,"stream":false}"#
            let okConvStatus = try await client.execute(
                uri: "/v1/models/convert", method: .post, headers: [.contentType: "application/json"],
                body: ByteBuffer(bytes: Data(okConvert.utf8))
            ) { $0.status }
            #expect(okConvStatus == .ok)
        }
        #expect(await composer.lastRequest?.sources.map(\.adapter) == ["hf:org/sql", "hf:org/math"])
        #expect(await converter.lastRequest?.moeFuseMean == true)
    }
}

extension MoELoRASurfaceTests {
    @Test("MCP train_experts and distill parse moe_lora args and HITL includes adapter_compose")
    func mcpTrainAndDistillMoELoRAArgs() throws {
        #expect(HITLToolPolicy.defaultMutatingTools.contains("adapter_compose"))
        let mcpTrain = try TrainRequest(mcp: [
            "heldOut": ["What is 2+2?"],
            "adapterMethod": "moe_lora",
            "rank": 4,
            "moeExperts": 3,
            "moeTopK": 2,
            "moeSharedA": false,
            "moeLoadBalanceWeight": 0.02,
        ])
        #expect(mcpTrain.method == AdapterMethod.moeLoRA(MoELoRAConfig(rank: 4, numExperts: 3, topK: 2, sharedA: false, scale: 10.0, loadBalanceWeight: 0.02)))

        let mcpDistill = try DistillRequest(mcp: [
            "prompts": "p.jsonl",
            "teacherUrl": "http://127.0.0.1:8080/v1",
            "teacherModel": "teacher",
            "heldOut": ["Explain gravity."],
            "adapterMethod": "moe_lora",
            "moeExperts": 4,
            "moeTopK": 1,
        ])
        #expect(mcpDistill.method == AdapterMethod.moeLoRA(MoELoRAConfig(rank: 16, numExperts: 4, topK: 1, sharedA: true, scale: 10.0, loadBalanceWeight: 0.01)))
    }

    @Test("MCP adapter_compose runs live on TinyModel and leaves live model unchanged")
    func mcpAdapterComposeLiveOnTinyModel() async throws {

        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let beforeLogits = try await WeightDeltaTests.logits(container)
        let model = try TinyModel.make(.qwen3)
        let dir0 = try MoELoRACompositionAndDoRATests.writeLoRADir(for: model, rank: 2, seed: 1101)
        let dir1 = try MoELoRACompositionAndDoRATests.writeLoRADir(for: model, rank: 2, seed: 1102)
        let outDir = FileManager.default.temporaryDirectory.appending(path: "mcp-compose-out-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: dir0)
            try? FileManager.default.removeItem(at: dir1)
            try? FileManager.default.removeItem(at: outDir)
        }

        let capturer = OutputCapturer()
        let server = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine)) { capturer.capture($0) }
            .withResearchTools(true)
        let payload: [String: Any] = [
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": [
                "name": "adapter_compose",
                "arguments": [
                    "mode": "moe",
                    "moeTopK": 2,
                    "moeSharedA": true,
                    "output": outDir.path,
                    "sources": [
                        ["name": "s0", "adapter": dir0.path],
                        ["name": "s1", "adapter": dir1.path],
                    ],
                ],
            ],
        ]
        let rawLine = String(decoding: try JSONSerialization.data(withJSONObject: payload), as: UTF8.self)
        await server.dispatch(rawLine)
        let line = try #require(capturer.lines.first)
        #expect(line.contains("\"result\"") && !line.contains("\"error\"") && line.contains(outDir.lastPathComponent))
        let saved = try MoELoRAAdapterContainer.from(directory: outDir)
        #expect(saved.configuration.moeParameters.sharedA == true)
        #expect(try await WeightDeltaTests.logits(container) == beforeLogits)
    }

    @MainActor
    @Test("ConvertModelSheet toggles moeFuseMean with adapterRepoId and renders cleanly in Light, Dark, and Russian (#546)")
    func convertModelSheetMoEFuseMeanRender() throws {
        var state = LibraryState()
        var draft = ConversionDraft(sourceId: "mlx-community/gemma-4-12B-it-qat-4bit", sourceBytes: 7_500_000_000)
        draft.adapterRepoId = "local/gemma4-moe-composed"
        draft.moeFuseMean = true
        #expect(draft.toRequest().moeFuseMean == true)

        state.convertDraft = draft
        var cleared = draft
        cleared.adapterRepoId = ""
        _ = LibraryReducer.reduce(&state, .updateConvertDraft(cleared))
        #expect(state.convertDraft?.moeFuseMean == false && state.convertDraft?.toRequest().moeFuseMean == false)

        var restored = try #require(state.convertDraft)
        restored.adapterRepoId = "local/gemma4-moe-composed"
        restored.moeFuseMean = true
        _ = LibraryReducer.reduce(&state, .updateConvertDraft(restored))
        #expect(state.convertDraft?.moeFuseMean == true && state.convertDraft?.toRequest().moeFuseMean == true)

        let env = LibraryEnvironment(client: { nil }, savePending: { _ in })
        let store = LibraryStore(state, reduce: LibraryReducer.reduce, handle: LibraryEffects.handler(env))
        for variant in [TraitVariant.lightStandard, .darkStandard, .darkRussian] {
            let bmp = try OffscreenSceneRenderer.render(
                ConvertModelSheet(store: store),
                spec: .init(id: .libraryMixed, width: 580, height: 740),
                variant: variant
            )
            #expect(bmp.width == 1_160 && bmp.height == 1_480 && !bmp.png.isEmpty)
        }
    }
}
