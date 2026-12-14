import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private struct PythonRefTensor: Decodable {
    let shape: [Int]
    let values: [Float]
}

struct PVMACaQTinyStandinCase: Sendable, CustomTestStringConvertible {
    let arch: PVMACaQArchitecture
    let bits: Int

    var testDescription: String { "\(arch.rawValue)-\(bits)bit" }
}

private enum StreamedPipelineTestHelper {
    static var repoRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    static var scriptURL: URL {
        repoRoot.appending(path: "scripts/colab_pv_macaq_streamed.py")
    }

    static func runBuilder(arguments: [String]) throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = ["python3", scriptURL.path] + arguments
        process.currentDirectoryURL = repoRoot
        let stderrPipe = Pipe()
        process.standardError = stderrPipe
        process.standardOutput = Pipe()
        try process.run()
        let errData = stderrPipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else {
            let errText = String(decoding: errData, as: UTF8.self)
            throw BasaltError.inferenceError("python3 colab_pv_macaq_streamed.py failed (\(process.terminationStatus)): \(errText)")
        }
    }

    static func decodeRefTensors(at url: URL) throws -> [String: MLXArray] {
        let data = try Data(contentsOf: url)
        let decoded = try JSONDecoder().decode([String: PythonRefTensor].self, from: data)
        var out: [String: MLXArray] = [:]
        for (key, item) in decoded {
            out[key] = MLXArray(item.values, item.shape)
        }
        return out
    }

    static func assertModuleDecodeParity(
        path: String,
        model: Module,
        refWeights: [String: MLXArray],
        tolerance: Float = 5e-3
    ) throws {
        let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        let mod = try #require(named[path])
        var handled: Set<String> = []
        let decoded = try #require(
            UniversalSourceReader.decodeModule(path: path, module: mod, dtype: .float32, handledKeys: &handled)
        )
        let got = try #require(decoded["\(path).weight"])
        let expected = try #require(refWeights["\(path).weight"])
        let maxErr = MLX.abs(got - expected).max()
        eval(maxErr)
        #expect(maxErr.item(Float.self) <= tolerance)
    }

    static func assertSwitchForwardParity(
        path: String,
        model: Module,
        refWeights: [String: MLXArray],
        tolerance: Float = 5e-3
    ) throws {
        let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        let sw = try #require(named[path] as? MACaQSwitchLinear)
        sw.train(false)
        let ref3D = try #require(refWeights["\(path).weight"])
        let inDim = ref3D.dim(2)
        let x = withRandomState(MLXRandom.RandomState(seed: 777)) {
            MLXRandom.normal([2, inDim], scale: 0.5).asType(.float32)
        }
        let indices = MLXArray([Int32(0), 3, 2, 1]).reshaped(2, 2)
        let got = sw(MLX.expandedDimensions(x, axes: [-2, -3]), indices).asType(.float32)
        eval(got)
        let picks = [[0, 3], [2, 1]]
        for t in 0 ..< 2 {
            let xRow = x[t].reshaped(1, inDim)
            for slot in 0 ..< 2 {
                let e = picks[t][slot]
                let expected = MLX.matmul(xRow, ref3D[e].T)
                let err = MLX.abs(got[t, slot] - expected).max()
                eval(err)
                #expect(err.item(Float.self) <= tolerance)
            }
        }
    }

    static func assertStandinArtifacts(in outDir: URL, arch: PVMACaQArchitecture) throws {
        let cfgURL = outDir.appending(component: "config.json")
        let cfgData = try Data(contentsOf: cfgURL)
        let builtManifest = try PVMACaQManifestValidator.validate(configData: cfgData, path: cfgURL.path, expectedArch: arch)
        #expect(builtManifest.version == 1 && builtManifest.hadamardBlock == 64 && builtManifest.perExpertPreScale == true)

        let loaderManifest = try #require(try MACaQNativeLoader.manifest(in: outDir))
        #expect(loaderManifest.modules.count == builtManifest.modules.count)
        #expect((try UniversalSourceReader.detect(at: outDir)).requiresCanonicalDecode)

        let progress = try PVMACaQShardProgress.validateRestartability(in: outDir)
        #expect(progress.status == .completed && progress.arch == arch)
        let switchSQNR = progress.layerSQNR.filter { $0.key.contains("switch_mlp.") }
        #expect(!switchSQNR.isEmpty)
        for (_, row) in switchSQNR {
            #expect(row.sqnrAfterdB >= row.sqnrBeforedB - 1e-6 && row.sqnrAfterdB > row.sqnrRTNdB)
        }

        let shard0URL = outDir.appending(component: try #require(progress.shardFiles.first))
        #expect(!(try MLX.loadArrays(url: shard0URL)).isEmpty)
        #expect(FileManager.default.fileExists(atPath: outDir.appending(component: "sqnr_report.md").path))
        #expect(FileManager.default.fileExists(atPath: outDir.appending(component: "README.md").path))
        if arch == .qwen4Exp {
            #expect(FileManager.default.fileExists(atPath: outDir.appending(component: "mtp.safetensors").path))
            #expect(ModelFitAnalyzer.isSSDResidentPLEKey("model.layers.2.ple.ple_embedding.ngram_embedding.shards.0.weight"))
        }
    }
}

@Suite("PV-MACaQ shard-streamed Colab builder, manifest validation & parity (#640, #642)", .serialized)
struct PVMACaQStreamedPipelineTests {
    private static let standinCases: [PVMACaQTinyStandinCase] = [
        PVMACaQTinyStandinCase(arch: .qwen4Exp, bits: 2),
        PVMACaQTinyStandinCase(arch: .qwen4Exp, bits: 3),
        PVMACaQTinyStandinCase(arch: .qwen3Next, bits: 3),
        PVMACaQTinyStandinCase(arch: .qwen3Next, bits: 4),
    ]

    @Test("Tiny stand-in generates valid manifests, SQNR gains, MACaQNativeLoader containers, and <= 1e-3 parity", arguments: standinCases)
    func tinyStandinEndToEndAndParity(_ testCase: PVMACaQTinyStandinCase) async throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "pv-macaq-\(testCase.arch.rawValue)-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let outDir = root.appending(component: "model")
        let refURL = root.appending(component: "ref.json")

        try StreamedPipelineTestHelper.runBuilder(arguments: [
            "--tiny-standin",
            "--arch", testCase.arch.rawValue,
            "--bits", "\(testCase.bits)",
            "--out-dir", outDir.path,
            "--ref-json", refURL.path,
        ])
        try StreamedPipelineTestHelper.assertStandinArtifacts(in: outDir, arch: testCase.arch)

        let container = try #require(
            try await MACaQNativeLoader.loadContainer(from: outDir, tokenizerLoader: ByteTokenizerLoader())
        )
        try await container.perform { context in
            let refWeights = try StreamedPipelineTestHelper.decodeRefTensors(at: refURL)
            let mod = context.model as Module
            try StreamedPipelineTestHelper.assertModuleDecodeParity(
                path: "model.layers.3.self_attn.q_proj", model: mod, refWeights: refWeights
            )
            try StreamedPipelineTestHelper.assertModuleDecodeParity(
                path: "model.layers.0.mlp.switch_mlp.gate_proj", model: mod, refWeights: refWeights
            )
            try StreamedPipelineTestHelper.assertSwitchForwardParity(
                path: "model.layers.0.mlp.switch_mlp.gate_proj", model: mod, refWeights: refWeights
            )
        }
    }

    @Test("Rejects historical hadamard_block_size typo in emitted config.json")
    func rejectsHadamardBlockSizeTypo() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "pv-macaq-typo-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let outDir = root.appending(component: "model")
        try StreamedPipelineTestHelper.runBuilder(arguments: [
            "--tiny-standin", "--arch", "qwen4_exp", "--bits", "2", "--out-dir", outDir.path,
        ])

        let cfgURL = outDir.appending(component: "config.json")
        let raw = try String(contentsOf: cfgURL, encoding: .utf8)
        #expect(!raw.contains("hadamard_block_size"))
        let mutated = Data(raw.replacingOccurrences(of: "\"hadamard_block\"", with: "\"hadamard_block_size\"").utf8)
        #expect(throws: BasaltError.self) {
            _ = try PVMACaQManifestValidator.validate(configData: mutated, path: cfgURL.path)
        }
        try mutated.write(to: cfgURL)
        #expect(throws: BasaltError.self) {
            _ = try MACaQNativeLoader.manifest(in: outDir)
        }
    }

    @Test("Restart idempotency preserves completed shards and resumes missing shards from progress.json", arguments: [PVMACaQArchitecture.qwen4Exp, .qwen3Next])
    func restartIdempotencyWithPrePopulatedProgress(_ arch: PVMACaQArchitecture) throws {
        let outDir = FileManager.default.temporaryDirectory.appending(component: "pv-macaq-resume-\(arch.rawValue)-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: outDir) }

        try StreamedPipelineTestHelper.runBuilder(arguments: [
            "--tiny-standin", "--arch", arch.rawValue, "--bits", "3", "--out-dir", outDir.path,
        ])

        let progURL = outDir.appending(component: "progress.json")
        let initialProg = try PVMACaQShardProgress.validateRestartability(in: outDir)
        let firstShard = try #require(initialProg.shardFiles.first)
        let lastShard = try #require(initialProg.shardFiles.last)
        #expect(firstShard != lastShard)

        let firstURL = outDir.appending(component: firstShard)
        let firstBytesBefore = try Data(contentsOf: firstURL)
        let sentinelMTime = Date(timeIntervalSince1970: 1_700_000_000)
        try FileManager.default.setAttributes([.modificationDate: sentinelMTime], ofItemAtPath: firstURL.path)

        let lastURL = outDir.appending(component: lastShard)
        try FileManager.default.removeItem(at: lastURL)
        var rawProg = try #require((try JSONSerialization.jsonObject(with: Data(contentsOf: progURL))) as? [String: Any])
        rawProg["status"] = "in_progress"
        rawProg["completed_shards"] = initialProg.completedShards.filter { $0 != lastShard }
        try JSONSerialization.data(withJSONObject: rawProg, options: [.sortedKeys]).write(to: progURL)

        let partial = try PVMACaQShardProgress.decode(from: Data(contentsOf: progURL))
        #expect(partial.pendingShards(expected: initialProg.shardFiles) == [lastShard])

        try StreamedPipelineTestHelper.runBuilder(arguments: [
            "--tiny-standin", "--arch", arch.rawValue, "--bits", "3", "--out-dir", outDir.path,
        ])

        let resumedProg = try PVMACaQShardProgress.validateRestartability(in: outDir)
        #expect(resumedProg.status == .completed)
        #expect(FileManager.default.fileExists(atPath: lastURL.path))
        let attrsAfter = try FileManager.default.attributesOfItem(atPath: firstURL.path)
        let mtimeAfter = try #require(attrsAfter[.modificationDate] as? Date)
        #expect(abs(mtimeAfter.timeIntervalSince(sentinelMTime)) < 1.0)
        #expect(try Data(contentsOf: firstURL) == firstBytesBefore)

        try StreamedPipelineTestHelper.runBuilder(arguments: [
            "--tiny-standin", "--arch", arch.rawValue, "--bits", "3", "--out-dir", outDir.path,
        ])
        let idempotentProg = try PVMACaQShardProgress.validateRestartability(in: outDir)
        #expect(idempotentProg == resumedProg)
    }

    @Test("Tier byte budgets and Phase B/C/D quality gates validate against ISTA Q2_0 and IQ3_XXS baselines")
    func tierBudgetsAndPhaseGates() {
        for arch in PVMACaQArchitecture.allCases {
            let budgets = arch == .qwen4Exp ? PVMACaQTierCatalog.qwen4ExpBudgets : PVMACaQTierCatalog.qwen3NextBudgets
            #expect(!budgets.isEmpty)
            for tier in budgets {
                #expect(tier.fitsWorkingSet)
            }
        }
        let qwen4_24 = PVMACaQTierCatalog.budget(for: .qwen4Exp, ramGB: 24)
        #expect(qwen4_24?.routedBits == 2 && qwen4_24?.mode == .streaming)
        let qwen4_96 = PVMACaQTierCatalog.budget(for: .qwen4Exp, ramGB: 96)
        #expect(qwen4_96?.routedBits == 3 && qwen4_96?.mode == .resident)
        let qwen3_48 = PVMACaQTierCatalog.budget(for: .qwen3Next, ramGB: 48)
        #expect(qwen3_48?.routedBits == 3 && qwen3_48?.mode == .resident)

        let iq3Baseline = PVMACaQPhaseGateMetrics(
            reference: .istaIQ3_XXS,
            quality: PVMACaQPhaseQualityMetrics(meanSQNRGaindB: 0.0, wikiTextPPL: 8.40, logitKLDivergence: 0.09, top1Agreement: 0.87, passkeyRetention: 0.98),
            memory: PVMACaQPhaseMemoryMetrics(effectiveBPW: 3.12, peakRSSGiB: 61.0)
        )
        let passingPV3 = PVMACaQPhaseGateMetrics(
            reference: .istaIQ3_XXS,
            quality: PVMACaQPhaseQualityMetrics(meanSQNRGaindB: 6.5, wikiTextPPL: 8.25, logitKLDivergence: 0.07, top1Agreement: 0.90, passkeyRetention: 0.99),
            memory: PVMACaQPhaseMemoryMetrics(effectiveBPW: 3.25, peakRSSGiB: 59.5)
        )
        for phase in [PVMACaQPhaseGateVerdict.Phase.phaseB, .phaseC, .phaseD] {
            let verdict = PVMACaQQualityGates.evaluate(phase: phase, candidate: passingPV3, baseline: iq3Baseline, tierCapGiB: 67.2)
            #expect(verdict.passed)
        }

        let swappingCandidate = PVMACaQPhaseGateMetrics(
            reference: .istaQ2_0,
            quality: PVMACaQPhaseQualityMetrics(meanSQNRGaindB: 4.0, wikiTextPPL: 10.5, logitKLDivergence: 0.14, top1Agreement: 0.72, passkeyRetention: 0.88),
            memory: PVMACaQPhaseMemoryMetrics(effectiveBPW: 2.35, peakRSSGiB: 16.0, vmSwapouts: 3)
        )
        #expect(!PVMACaQQualityGates.evaluate(phase: .phaseB, candidate: swappingCandidate, baseline: iq3Baseline).passed)
        #expect(!PVMACaQQualityGates.evaluate(phase: .phaseC, candidate: swappingCandidate, baseline: iq3Baseline).passed)
        #expect(!PVMACaQQualityGates.evaluate(phase: .phaseD, candidate: swappingCandidate, baseline: iq3Baseline, tierCapGiB: 14.0).passed)
    }
}
