@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import Testing

@Suite("Edge0 manifest validation, TinyModel.qwen4ExpLatent, basalt fit tiers, and Compose catalog (#643)", .serialized)
struct Edge0ManifestAndFitTests {
    private struct ModelJSONSpec {
        var modelName = "edge0-120b-q3k"
        var packFormat = "strata pack index v3"
        var build = "Q3_K"
        var layers: Int?
        var experts: Int?
        var groups: Int?
        var hidden: Int?
        var latent: Int?
        var moeInt: Int?
        var recordSize: Int?
        var denseFmt: String? = "4"
    }

    private static func makeModelJSON(_ spec: ModelJSONSpec = .init()) throws -> Data {
        var obj: [String: Any] = [
            "model_name": spec.modelName,
            "pack_format": spec.packFormat,
            "build": spec.build,
        ]
        if let layers = spec.layers { obj["layers"] = layers }
        if let experts = spec.experts { obj["experts"] = experts }
        if let groups = spec.groups { obj["num_groups"] = groups }
        if let hidden = spec.hidden { obj["hidden_size"] = hidden }
        if let latent = spec.latent { obj["latent_dim"] = latent }
        if let moeInt = spec.moeInt { obj["moe_intermediate_size"] = moeInt }
        if let recordSize = spec.recordSize { obj["record_size"] = recordSize }
        if let denseFmt = spec.denseFmt { obj["env"] = ["STRATA_LATENT_DENSE_FMT": denseFmt] }
        return try JSONSerialization.data(withJSONObject: obj)
    }

    private static let sampleIndexText = """
        # strata pack index v3
        # align 64 pool 4096 tensors 1
        blk.0.ffn_down_exps.scale 0 2 0 2048 0 2048 512 0 0 0 1 0 0 0 0 0 0 0
        """

    @Test("TinyModel.Family.qwen4ExpLatent constructs a valid Qwen4ExpModel with GroupLatentMoEMixer and non-contiguous labels")
    func tinyModelQwen4ExpLatentBuildsAndDecodes() throws {
        let model = try TinyModel.make(.qwen4ExpLatent)
        let typed = try #require(model as? Qwen4ExpModel)
        #expect(typed.configuration.base.modelType == "qwen4_exp_latent")
        #expect(typed.configuration.latentSize == 32)
        #expect(typed.configuration.latentGroups == 2)
        #expect(typed.configuration.expertLabels == [0, 1, 0, 1, 1, 0, 1, 0])
        #expect(typed.model.layers.allSatisfy { $0.mlp is GroupLatentMoEMixer })

        let tokens = try LookupFixture.baseline(typed, prompt: [4, 17, 29, 8], maxTokens: 6)
        #expect(tokens.count == 6)
    }

    @Test("Edge0PackManifest validates canonical 120B and 145B 48x512xrecordSize geometry and refuses unknown models or formats")
    func manifestValidationAndRefusals() throws {
        let m120 = try Edge0PackManifest.validate(
            modelJSON: try Self.makeModelJSON(ModelJSONSpec(modelName: "edge0-120b-q3k", denseFmt: "4")),
            indexText: Self.sampleIndexText,
            expertsFileBytes: Int64(48 * 512) * 1_164_800,
            labelsFileBytes: Int64(48 * 512 * 4),
            latentDenseFileBytes: 1_415_577_600,
            denseFileBytes: 4096
        )
        #expect(m120.variant == .edge0_120B && m120.recordSizeBytes == 1_164_800)
        #expect(m120.expertRecordOffset(layer: 1, expert: 3) == Int64(515) * 1_164_800)

        let m145 = try Edge0PackManifest.validate(
            modelJSON: try Self.makeModelJSON(ModelJSONSpec(modelName: "edge0-145b-q3k", denseFmt: "8")),
            indexText: Self.sampleIndexText,
            expertsFileBytes: Int64(48 * 512) * 1_630_720,
            labelsFileBytes: Int64(48 * 512 * 4),
            latentDenseFileBytes: 3_743_416_320,
            denseFileBytes: 4096
        )
        #expect(m145.variant == .edge0_145B && m145.recordSizeBytes == 1_630_720)

        #expect(throws: Edge0PackError.unknownModelName("mystery-999b")) {
            _ = try Edge0PackManifest.validate(
                modelJSON: try Self.makeModelJSON(ModelJSONSpec(modelName: "mystery-999b")),
                indexText: Self.sampleIndexText,
                expertsFileBytes: 0
            )
        }
        #expect(throws: Edge0PackError.unsupportedFormat("NVFP4")) {
            _ = try Edge0PackManifest.validate(
                modelJSON: try Self.makeModelJSON(ModelJSONSpec(build: "NVFP4")),
                indexText: Self.sampleIndexText,
                expertsFileBytes: 0
            )
        }
        #expect(throws: Edge0PackError.unsupportedFormat("strata pack index v2")) {
            _ = try Edge0PackManifest.validate(
                modelJSON: try Self.makeModelJSON(ModelJSONSpec(packFormat: "strata pack index v2")),
                indexText: Self.sampleIndexText,
                expertsFileBytes: 0
            )
        }
        #expect(throws: Edge0PackError.unsupportedFormat("STRATA_LATENT_DENSE_FMT=6")) {
            _ = try Edge0PackManifest.validate(
                modelJSON: try Self.makeModelJSON(ModelJSONSpec(denseFmt: "6")),
                indexText: Self.sampleIndexText,
                expertsFileBytes: 0
            )
        }
        #expect(throws: Edge0PackError.self) {
            _ = try Edge0PackManifest.validate(
                modelJSON: try Self.makeModelJSON(),
                indexText: "blk.0.x 0 0 0 0 0 0 1 1\n",
                expertsFileBytes: Int64(48 * 512) * 1_164_800
            )
        }
        #expect(throws: Edge0PackError.sizeMismatch(file: "experts.bin", expected: Int64(48 * 512) * 1_164_800, actual: 1024)) {
            _ = try Edge0PackManifest.validate(
                modelJSON: try Self.makeModelJSON(),
                indexText: Self.sampleIndexText,
                expertsFileBytes: 1024
            )
        }
        #expect(throws: Edge0PackError.invalidGeometry("record_size 999 != expected 1164800")) {
            _ = try Edge0PackManifest.validate(
                modelJSON: try Self.makeModelJSON(ModelJSONSpec(recordSize: 999)),
                indexText: Self.sampleIndexText,
                expertsFileBytes: Int64(48 * 512) * 1_164_800
            )
        }
    }

    @Test("MemoryEvaluator Edge0 tier arithmetic matches 24/32-36/48/64/96-128 GB plan with SSD PLE")
    func edge0FitTierArithmetic() {
        let r24 = MemoryEvaluator.edge0Recommendation(for: .gb24)
        #expect(r24.variant == .edge0_120B && r24.mode == .streaming && !r24.mtpEnabled && !r24.ngramResident)
        #expect(r24.latentDenseFormat == 4 && r24.workingSetCapGB == 14.0 && r24.plannedArenaGB >= 4.5 && r24.fitsTargetSpeed)

        let r24Big = MemoryEvaluator.edge0Recommendation(for: .gb24, variant: .edge0_145B)
        #expect(r24Big.mode == .streaming && !r24Big.fitsTargetSpeed)

        let r36 = MemoryEvaluator.edge0Recommendation(for: .gb36)
        #expect(r36.variant == .edge0_145B && r36.mode == .streaming && r36.fitsTargetSpeed && r36.plannedArenaGB >= 13.5)

        let r48 = MemoryEvaluator.edge0Recommendation(for: .gb48)
        #expect(r48.variant == .edge0_145B && r48.latentDenseFormat == 8 && r48.mode == .streaming && r48.plannedArenaGB >= 22.5)

        let r64 = MemoryEvaluator.edge0Recommendation(for: .gb64)
        #expect(r64.variant == .edge0_120B && r64.mode == .resident && r64.mtpEnabled && !r64.ngramResident)

        let r64Big = MemoryEvaluator.edge0Recommendation(for: .gb64, variant: .edge0_145B)
        #expect(r64Big.mode == .streaming && r64Big.workingSetCapGB <= 38.45)

        for tier in [ComposeMemoryTier.gb96, .gb128] {
            let rec = MemoryEvaluator.edge0Recommendation(for: tier)
            #expect(rec.variant == .edge0_145B && rec.mode == .resident && rec.mtpEnabled && !rec.ngramResident)
        }
    }

    @Test("ModelFitAnalyzer and MemoryEvaluator exclude ple-fp8.gguf as SSD-resident and stream experts.bin on Edge0 directories")
    func edge0DirectoryFitClassification() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "edge0-fit-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let (layers, experts, groups, hidden, latent, moeInt) = (2, 4, 2, 64, 256, 32)
        let recordBytes = Edge0ExpertPoolGeometry.recordBytes(latentSize: latent, moeIntermediateSize: moeInt)
        let expertsSize = layers * experts * recordBytes
        let denseSize = 4096
        let indexText = "# strata pack index v3\n# align 64 pool \(denseSize) tensors 1\nblk.0.attn_q.weight 0 0 0 64 0 64 64 64 0 0 1 0 0 0 0 0 0 0\n"
        try Self.makeModelJSON(ModelJSONSpec(
            modelName: "edge0-120b-q3k", layers: layers, experts: experts, groups: groups,
            hidden: hidden, latent: latent, moeInt: moeInt, denseFmt: "4"
        )).write(to: dir.appending(component: "model.json"))
        try Data(indexText.utf8).write(to: dir.appending(component: "index.txt"))
        try Data(count: expertsSize).write(to: dir.appending(component: "experts.bin"))
        try Data(count: denseSize).write(to: dir.appending(component: "dense.bin"))
        let ldBytes = Edge0LatentDenseFormat.expectedFileBytes(
            numLayers: layers, numGroups: groups, hiddenSize: hidden, latentSize: latent, format: 4
        )!
        try Data(count: Int(ldBytes)).write(to: dir.appending(component: "latent_dense_q4.bin"))
        try Data(count: 20_000_000).write(to: dir.appending(component: "ple-fp8.gguf"))

        let summary = try #require(ModelFitAnalyzer.edge0PackSummary(in: dir))
        #expect(summary.expertBytes.rawValue == Int64(expertsSize))
        #expect(summary.ssdResidentPLEBytes.rawValue == 20_000_000)
        #expect(summary.latentDenseBytes.rawValue == ldBytes)

        let evaluator = MemoryEvaluator()
        let resources = SystemProfiler.SystemResources(
            totalRAM: 24 * 1_073_741_824,
            availableRAM: 20 * 1_073_741_824,
            cpuCores: 12,
            gpuName: "M4 Pro",
            gpuMemory: 14 * 1_073_741_824,
            diskSpace: 0,
            osVersion: "27",
            chipModel: "M4 Pro"
        )
        let assessment = await evaluator.evaluate(directory: dir, modelId: "edge0-synth", resources: resources, contextLength: 0)
        #expect(assessment.requiredRAMBytes < 1_000_000)
        #expect(assessment.fitsInMemory)
        let streamed = ModelFitAnalyzer.classifyDirectory(
            dir,
            workingSetBudget: ByteCount(150_000),
            streaming: ExpertStreaming(cacheBytes: ByteCount(32_000))
        )
        #expect(streamed.fitLevel == .moeTieredStreaming && streamed.streaming?.expertCache.rawValue == 32_000)
    }

    @Test("ComposeProfileCatalog resolves 24 GB streamed and 64 GB resident Edge0 rows without ComposeSpec issues")
    func composeProfileCatalogEdge0Rows() throws {
        let p24 = try #require(ComposeProfileCatalog.resolve(id: "24gb-edge0-120b-q3k"))
        let p64 = try #require(ComposeProfileCatalog.resolve(id: "64gb-edge0-120b-q3k"))
        #expect(p24.tier == .gb24 && p24.primaryModel == "Edge0/Edge0-120B-q3k" && p24.yaml.contains("expert_streaming: true"))
        #expect(p64.tier == .gb64 && p64.primaryModel == "Edge0/Edge0-120B-q3k" && p64.yaml.contains("smallm_kernel: true"))

        let spec24 = try ComposeFile.load("24gb-edge0-120b-q3k")
        let spec64 = try ComposeFile.load("64gb-edge0-120b-q3k")
        #expect(spec24.issues.isEmpty && spec64.issues.isEmpty)
        #expect(spec24.experimental.expertStreaming == true && spec24.experimental.expertCacheGB == 5.5)
        #expect(spec64.experimental.smallMKernel == true && !spec64.experimental.expertStreaming)
    }
}
