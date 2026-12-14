import ArgumentParser
import BasaltDKECore
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("WhiteningCalibrator & Per-Key τ_i Engine (#1031)", .serialized)
struct WhiteningCalibratorTests {
    @Test("Synthetic anisotropic data with extreme outlier spikes whitens covariance toward identity")
    func anisotropicOutlierWhitening() throws {
        let d = 16
        let dp = 12
        let sampleCount = 1_500
        let samples = Self.makeRotatedAnisotropicSamples(d: d, dp: dp, count: sampleCount)

        var singleBatch = try CovarianceAccumulator(hiddenDim: d)
        try singleBatch.update(batch: samples, count: sampleCount)

        var chunked = try CovarianceAccumulator(hiddenDim: d)
        try chunked.update(vector: Array(samples[0 ..< d]))
        try chunked.update(batch: Array(samples[d ..< (300 * d)]), count: 299)
        try chunked.update(batch: Array(samples[(300 * d)...]), count: sampleCount - 300)

        #expect(chunked.count == sampleCount)
        let covSingle = singleBatch.covariance()
        let covChunked = chunked.covariance()
        for idx in 0 ..< covSingle.count {
            #expect(abs(covSingle[idx] - covChunked[idx]) <= 1e-6 * max(1.0, abs(covSingle[idx])))
        }

        let fit = try chunked.fitWhitening(projectedDim: dp, relativeFloor: 1e-3, absoluteFloor: 1e-6)
        #expect(fit.projectedDim == dp && fit.rawEigenvalues[0] > 500_000)
        #expect(fit.flooredEigenvalues.allSatisfy { $0.isFinite && $0 >= 1e-6 } == true)
        #expect(fit.mu.allSatisfy(\.isFinite) && fit.wWhit.allSatisfy(\.isFinite))

        var whitenedAcc = try CovarianceAccumulator(hiddenDim: dp)
        let xform = fit.transform
        for idx in 0 ..< sampleCount {
            let z = xform.project(Array(samples[(idx * d) ..< ((idx + 1) * d)]))
            let zFinite = z.allSatisfy { $0.isFinite }
            #expect(zFinite)
            try whitenedAcc.update(vector: z)
        }
        let whiteCov = whitenedAcc.covariance()
        for row in 0 ..< dp {
            for col in 0 ..< dp {
                let target = row == col ? 1.0 : 0.0
                #expect(abs(whiteCov[row * dp + col] - target) < 0.02)
            }
        }
    }

    @Test("FP32 projection before FP16 conversion prevents overflow and NaN on large residual spikes")
    func fp32BeforeFP16Stability() {
        let d = 16
        let dp = 8
        let mu = [Float](repeating: 0.5, count: d)
        var wWhit = [Float](repeating: 0, count: dp * d)
        for row in 0 ..< dp { wWhit[row * d + row] = 0.01 }
        let xform = WhiteningTransform(mu: mu, wWhit: wWhit, hiddenDim: d, projectedDim: dp)

        var spike = [Float](repeating: 0.5, count: d)
        spike[0] = 120_000.0
        spike[1] = -95_000.0
        let unitCPU = xform.projectAndNormalize(spike)
        #expect(unitCPU.count == dp && unitCPU.allSatisfy(\.isFinite))
        let cpuNormSq = unitCPU.reduce(0.0) { $0 + Double($1) * Double($1) }
        #expect(abs(cpuNormSq - 1.0) < 1e-5)

        let bits = xform.projectAndNormalizeFP16Bits(spike, count: 1)
        let fp16NormSq = bits.map { Double(Float16(bitPattern: $0)) }.reduce(0.0) { $0 + $1 * $1 }
        #expect(bits.allSatisfy { !Float16(bitPattern: $0).isNaN && Float16(bitPattern: $0).isFinite })
        #expect(abs(fp16NormSq - 1.0) < 1e-2)

        let zeroOut = xform.projectAndNormalize(mu)
        #expect(zeroOut.allSatisfy { $0 == 0 && $0.isFinite })
    }

    @Test("StratifiedResidualReservoir preserves deterministic capacity without exceeding negBankSize")
    func reservoirSampling() {
        var r1 = StratifiedResidualReservoir(capacity: 16, hiddenDim: 2, seed: 42)
        var r2 = StratifiedResidualReservoir(capacity: 16, hiddenDim: 2, seed: 42)
        for step in 0 ..< 100 {
            let row = [Float(step), Float(-step)]
            r1.append(batch: row, count: 1)
            r2.append(batch: row, count: 1)
        }
        #expect(r1.totalSeen == 100 && r1.storedCount == 16)
        #expect(r1.samples == r2.samples)
    }

    private static func makeRotatedAnisotropicSamples(d: Int, dp: Int, count: Int) -> [Float] {
        var scales = [Double](repeating: 1.0, count: d)
        scales[0] = 1_000.0
        scales[1] = 25.0
        for idx in dp ..< d { scales[idx] = 0.0 }
        let rawU = (0 ..< d).map { Double(($0 % 5) + 1) }
        let norm = rawU.reduce(0.0) { $0 + $1 * $1 }.squareRoot()
        let householderU = rawU.map { $0 / norm }
        var rng = SplitMix64(seed: 0xABCD_1234)
        var samples: [Float] = []
        samples.reserveCapacity(count * d)
        for _ in 0 ..< count {
            var row = [Double](repeating: 0, count: d)
            var i = 0
            while i < d {
                let u1 = max(1e-12, Double.random(in: 0 ..< 1, using: &rng))
                let u2 = Double.random(in: 0 ..< 1, using: &rng)
                let mag = (-2.0 * log(u1)).squareRoot()
                row[i] = mag * cos(2.0 * .pi * u2) * scales[i]
                if i + 1 < d { row[i + 1] = mag * sin(2.0 * .pi * u2) * scales[i + 1] }
                i += 2
            }
            let dotU = zip(row, householderU).reduce(0.0) { $0 + $1.0 * $1.1 }
            for col in 0 ..< d { samples.append(Float(row[col] - 2.0 * dotU * householderU[col])) }
        }
        return samples
    }
}

extension WhiteningCalibratorTests {
    @Test("Round-trip .dke-calib enforces 16 KiB section alignment, magic header, and exact payload")
    func roundTripAlignedFormat() throws {
        let meta = DKECalibMetadata(modelFP: "abc123", tokSHA256: "tok456", quantProfile: "4-bit (group 64)")
        let shape = DKECalibShape(layer: 23, hiddenDim: 64, projectedDim: 16, negCount: 40)
        let mu = (0 ..< 64).map { Float($0) * 0.25 }
        let wWhit = (0 ..< 16 * 64).map { Float($0 % 17) * 0.05 }
        let bNeg = (0 ..< 40 * 16).map { Float16(Float($0 % 11) * 0.1).bitPattern }
        let artifact = try DKECalibArtifact(metadata: meta, shape: shape, mu: mu, wWhit: wWhit, bNegBits: bNeg)

        let encoded = try DKECalibFormat.encode(artifact)
        #expect(encoded.count >= DKECalibFormat.pageAlignment)
        #expect(encoded.count.isMultiple(of: DKECalibFormat.pageAlignment))
        #expect(Array(encoded.prefix(8)) == DKECalibFormat.magicBytes)

        let tempURL = FileManager.default.temporaryDirectory.appending(component: "dke-\(UUID().uuidString).dke-calib")
        defer { try? FileManager.default.removeItem(at: tempURL) }
        try DKECalibFormat.write(artifact, to: tempURL)

        let header = try DKECalibFormat.readHeader(from: tempURL)
        #expect(header.layer == 23 && header.hiddenDim == 64 && header.projectedDim == 16 && header.negCount == 40)
        #expect(header.muOffset.isMultiple(of: 16_384))
        #expect(header.wOffset.isMultiple(of: 16_384))
        #expect(header.bNegOffset.isMultiple(of: 16_384))
        #expect(header.metadata == meta)

        let decoded = try DKECalibFormat.read(from: tempURL)
        #expect(decoded == artifact)
    }

    @Test("Corrupted magic, header CRC32C, payload checksum, or truncated buffer fail cleanly")
    func corruptionDetection() throws {
        let meta = DKECalibMetadata(modelFP: "m", tokSHA256: "t", quantProfile: "q")
        let shape = DKECalibShape(layer: 2, hiddenDim: 8, projectedDim: 4, negCount: 2)
        let artifact = try DKECalibArtifact(
            metadata: meta, shape: shape,
            mu: [Float](repeating: 1, count: 8),
            wWhit: [Float](repeating: 0.5, count: 32),
            bNegBits: [UInt16](repeating: Float16(0.25).bitPattern, count: 8))
        let valid = try DKECalibFormat.encode(artifact)

        var badMagic = valid
        badMagic[0] = 0x58
        #expect(throws: DKECalibError.badMagic) { _ = try DKECalibFormat.decode(from: badMagic) }

        var badVersion = valid
        badVersion[8] = 9
        #expect(throws: DKECalibError.unsupportedVersion(9)) { _ = try DKECalibFormat.decode(from: badVersion) }

        var badHeader = valid
        badHeader[16] ^= 0x01
        do {
            _ = try DKECalibFormat.decode(from: badHeader)
            Issue.record("Expected headerCRCMismatch")
        } catch DKECalibError.headerCRCMismatch {}

        var badPayload = valid
        badPayload[DKECalibFormat.pageAlignment] ^= 0xFF
        do {
            _ = try DKECalibFormat.decode(from: badPayload)
            Issue.record("Expected payloadCRCMismatch")
        } catch DKECalibError.payloadCRCMismatch {}

        let truncated = Data(valid.prefix(4_096))
        #expect(throws: DKECalibError.truncatedFile(expected: 16_384, actual: 4_096)) {
            _ = try DKECalibFormat.decode(from: truncated)
        }

        let badShape = DKECalibShape(layer: 0, hiddenDim: 4, projectedDim: 8, negCount: 1)
        #expect(throws: DKECalibError.invalidDimensions(layer: 0, hiddenDim: 4, projectedDim: 8, negCount: 1)) {
            _ = try DKECalibArtifact(metadata: meta, shape: badShape, mu: [0, 0, 0, 0], wWhit: [], bNegBits: [])
        }
        #expect(DKECalibError.badMagic.errorDescription?.contains("DKEC") == true)
    }
}

extension WhiteningCalibratorTests {
    @Test("POT GPD quantile and 95% UCL track exponential tail and bound held-out false positives")
    func potGpdTailCalibration() {
        var rng = SplitMix64(seed: 0x1357_2468)
        let rate = 10.0
        let sampleCount = 20_000
        let bgScores: [Float] = (0 ..< sampleCount).map { _ in
            let u = max(1e-12, Double.random(in: 0 ..< 1, using: &rng))
            return Float(-log(u) / rate)
        }
        let estimate = EVTThresholdEngine.estimateThreshold(backgroundScores: bgScores, hardNegativeScores: [])
        #expect(!estimate.usedFallback)
        #expect(estimate.evtQuantileUCL >= estimate.evtPointEstimate)
        #expect(estimate.evtPointEstimate > 0.90 && estimate.evtPointEstimate < 1.45)
        #expect(estimate.sigma > 0.05 && estimate.sigma < 0.20)

        var heldOutFalsePositives = 0
        for _ in 0 ..< sampleCount {
            let u = max(1e-12, Double.random(in: 0 ..< 1, using: &rng))
            let score = Float(-log(u) / rate)
            if score >= estimate.threshold { heldOutFalsePositives += 1 }
        }
        #expect(heldOutFalsePositives <= 3)
    }

    @Test("Hard-negative bank dominance raises tau_i above max same-subject hard negative by delta_hard")
    func hardNegativeDominanceAndFallback() {
        var rng = SplitMix64(seed: 0x9988_7766)
        let bg: [Float] = (0 ..< 4_000).map { _ in Float.random(in: -0.25 ... 0.30, using: &rng) }
        let hard: [Float] = [0.42, 0.58, 0.64]
        let cfg = DKEThresholdConfig(hardNegativeMargin: 0.05)
        let estimate = EVTThresholdEngine.estimateThreshold(backgroundScores: bg, hardNegativeScores: hard, config: cfg)
        #expect(estimate.hardNegativeMax > 0.63)
        #expect(Double(estimate.threshold) >= 0.64 + 0.05 - 1e-5)

        let emptyEst = EVTThresholdEngine.estimateThreshold(backgroundScores: [], hardNegativeScores: [0.3], config: cfg)
        #expect(emptyEst.usedFallback && abs(Double(emptyEst.threshold) - 0.35) < 1e-4)

        let smallEst = EVTThresholdEngine.estimateThreshold(backgroundScores: [0.1, 0.2, 0.3], hardNegativeScores: [])
        #expect(smallEst.usedFallback && abs(Double(smallEst.threshold) - 0.3) < 1e-4)
    }
}

extension WhiteningCalibratorTests {
    @Test("WhiteningCalibrator calibrates TinyModel qwen3 and flint at default floor(0.65*L) layer")
    func tinyModelCalibrationAndThresholding() async throws {
        let model = try TinyModel.make(.qwen3)
        let tokenizer = ByteTokenizer()
        let tokens = (0 ..< 96).map { Int32(($0 % 200) + 1) }
        let batches = WhiteningCalibrator.packTokenBatches(tokens, batchTokens: 32)
        let config = WhiteningCalibrationConfig(projectedDim: 16, minTokens: 64, negBankSize: 48, batchTokens: 32)

        let tempModelDir = FileManager.default.temporaryDirectory.appending(component: "dke-meta-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempModelDir) }
        try FileManager.default.createDirectory(at: tempModelDir, withIntermediateDirectories: true)
        try Data("{\"quantization\":{\"bits\":4,\"group_size\":64}}".utf8).write(to: tempModelDir.appending(component: "config.json"))
        try Data("{\"version\":\"1.0\"}".utf8).write(to: tempModelDir.appending(component: "tokenizer.json"))

        let (artifact, report) = try WhiteningCalibrator.calibrate(
            model: model, tokenizer: tokenizer, tokenBatches: batches, config: config, modelDirectory: tempModelDir)
        #expect(report.layer == 2 && report.hiddenDim == 64 && report.projectedDim == 16)
        #expect(report.tokensProcessed == 96 && report.negBankSize == 48)
        #expect(!report.metadata.modelFP.isEmpty && report.metadata.tokSHA256.count == 64)
        #expect(report.metadata.quantProfile.contains("4-bit"))

        let encoded = try DKECalibFormat.encode(artifact)
        let reloaded = try DKECalibFormat.decode(from: encoded)
        #expect(reloaded == artifact)

        var rawKey = [Float](repeating: 0, count: artifact.hiddenDim)
        rawKey[0] = 5.0
        var hardNeg = [Float](repeating: 0, count: artifact.hiddenDim)
        hardNeg[1] = 2.0
        let est = try WhiteningCalibrator.estimateThresholdFromRaw(artifact: reloaded, rawKey: rawKey, rawHardNegatives: [hardNeg])
        #expect(est.threshold.isFinite && est.hardNegativeMax.isFinite)

        var spike = [Float](repeating: 0, count: artifact.hiddenDim)
        spike[0] = 100_000.0
        let mlxOut = WhiteningCalibrator.transform(for: reloaded).projectAndNormalize(MLXArray(spike, [1, artifact.hiddenDim]))
        eval(mlxOut)
        let mlxVals = mlxOut.asArray(Float.self)
        let mlxNormSq = mlxVals.reduce(0.0) { $0 + Double($1) * Double($1) }
        #expect(mlxOut.dtype == .float16 && mlxVals.allSatisfy(\.isFinite) && abs(mlxNormSq - 1.0) < 1e-2)

        let container = try TinyModel.container(.flint)
        let (flintArtifact, flintReport) = try await WhiteningCalibrator.calibrate(container: container, tokenIDs: tokens, config: config)
        #expect(flintReport.layer == 2 && flintArtifact.hiddenDim == 64)

        #expect(throws: BasaltError.self) {
            _ = try WhiteningCalibrator.calibrate(
                model: model, tokenizer: tokenizer, tokenBatches: batches,
                config: WhiteningCalibrationConfig(projectedDim: 16, minTokens: 1_000))
        }
    }

    @Test("DKECommand.Calibrate parses options, rejects invalid inputs, and extracts JSONL documents")
    func cliParsingAndCorpusExtraction() throws {
        let cmd = try #require(try DKECommand.parseAsRoot([
            "calibrate", "--model", "org/model", "--calib-data", "/tmp/c.jsonl", "--out", "/tmp/out.dke-calib",
            "--layer", "23", "--projected-dim", "128", "--min-tokens", "64", "--neg-bank-size", "1024", "--json",
        ]) as? DKECommand.Calibrate)
        #expect(cmd.layer == 23 && cmd.projectedDim == 128 && cmd.minTokens == 64 && cmd.negBankSize == 1024 && cmd.json)
        let cfg = cmd.makeConfig()
        #expect(cfg.layer == 23 && cfg.projectedDim == 128 && cfg.resolvedMinTokens(hiddenDim: 64) == 64)

        for args in [
            ["calibrate", "--model", "m", "--calib-data", "c", "--out", "", "--projected-dim", "16"],
            ["calibrate", "--model", "m", "--calib-data", "c", "--out", "o.dke-calib", "--projected-dim", "0"],
            ["calibrate", "--model", "m", "--calib-data", "c", "--out", "o.dke-calib", "--min-tokens", "1"],
        ] {
            do {
                _ = try DKECommand.parseAsRoot(args)
                Issue.record("Expected validation error for \(args)")
            } catch {
                #expect(DKECommand.exitCode(for: error) == .validationFailure)
            }
        }

        let jsonl = """
        {"text":"Alpha calibration line."}
        {"messages":[{"role":"user","content":"Question?"},{"role":"assistant","content":"Answer."}]}
        """
        let docs = DKECommand.Calibrate.extractJSONLTexts(jsonl)
        #expect(docs.count == 2)
        let tokenizer = ByteTokenizer()
        let ids = WhiteningCalibrator.tokenizeDocuments(docs, tokenizer: tokenizer, maxTokens: 16)
        let packed = WhiteningCalibrator.packTokenBatches(ids, batchTokens: 8)
        let total = packed.reduce(0) { $0 + $1.dim(1) }
        #expect(total == 16 && packed.count == 2)
    }
}
