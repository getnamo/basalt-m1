import ArgumentParser
import CoreGraphics
import Foundation
import Hummingbird
import HummingbirdTesting
import HTTPTypes
import ImageIO
import MLX
import MLXEmbedders
import MLXLMCommon
import MLXNN
import NIOCore
import Testing
import UniformTypeIdentifiers
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

struct CubicCrossModalGame {
    let nImg = 3
    let nTxt = 2
    let constant = 0.25
    let linear: [Double] = [0.4, -0.3, 0.7, 0.5, -0.2]
    let crossPairs: [[Double]] = [
        [0.8, -0.5],
        [-0.4, 0.6],
        [0.2, 0.9],
    ]
    let imgPair01 = 0.35
    let cubic013 = 0.6
    let cubic034 = -0.45

    func evaluate(_ coalition: CrossModalCoalition) -> Double {
        let x: [Double] = [
            coalition.containsImage(0) ? 1.0 : 0.0,
            coalition.containsImage(1) ? 1.0 : 0.0,
            coalition.containsImage(2) ? 1.0 : 0.0,
            coalition.containsText(0) ? 1.0 : 0.0,
            coalition.containsText(1) ? 1.0 : 0.0,
        ]
        var total = constant
        for i in 0 ..< 5 { total += linear[i] * x[i] }
        for i in 0 ..< 3 {
            for j in 0 ..< 2 { total += crossPairs[i][j] * x[i] * x[3 + j] }
        }
        total += imgPair01 * x[0] * x[1]
        total += cubic013 * x[0] * x[1] * x[3]
        total += cubic034 * x[0] * x[3] * x[4]
        return total
    }

    func analyticalFirstOrder(p: Double) -> (image: [Double], text: [Double]) {
        let p2 = p * p
        let img0 = linear[0] + p * (crossPairs[0][0] + crossPairs[0][1] + imgPair01) + p2 * (cubic013 + cubic034)
        let img1 = linear[1] + p * (crossPairs[1][0] + crossPairs[1][1] + imgPair01) + p2 * cubic013
        let img2 = linear[2] + p * (crossPairs[2][0] + crossPairs[2][1])
        let txt0 = linear[3] + p * (crossPairs[0][0] + crossPairs[1][0] + crossPairs[2][0]) + p2 * (cubic013 + cubic034)
        let txt1 = linear[4] + p * (crossPairs[0][1] + crossPairs[1][1] + crossPairs[2][1]) + p2 * cubic034
        return ([img0, img1, img2], [txt0, txt1])
    }

    func analyticalCrossMatrix(p: Double) -> [[Double]] {
        [
            [crossPairs[0][0] + p * (cubic013 + cubic034), crossPairs[0][1] + p * cubic034],
            [crossPairs[1][0] + p * cubic013, crossPairs[1][1]],
            [crossPairs[2][0], crossPairs[2][1]],
        ]
    }
}

private struct StubProxySurrogate: CrossModalProxySurrogate {
    let tagValue: Double

    func estimate(from dataset: CrossModalCoalitionDataset) throws(BasaltError) -> CrossModalProxyEstimate {
        try dataset.validateFinite()
        let img = [Double](repeating: tagValue, count: dataset.imagePlayerCount)
        let txt = [Double](repeating: -tagValue, count: dataset.textPlayerCount)
        let mat = [[Double]](
            repeating: [Double](repeating: tagValue * 0.5, count: dataset.textPlayerCount),
            count: dataset.imagePlayerCount
        )
        return CrossModalProxyEstimate(imageScores: img, textScores: txt, crossModalMatrix: mat, surrogateR2: 0.99, msrResidualApplied: true)
    }
}

@Suite("FIxLIP weighted 2nd-order Banzhaf, ProxySHAP math, Unicode splitting, and validation caps (#1193)")
struct FIxLIPCrossModalCoreTests {
    @Test("Exact weighted 2nd-order Banzhaf matches analytical closed form within 1e-9 across p in {0.25, 0.5, 0.75}",
          arguments: [0.25, 0.5, 0.75])
    func exactBanzhafAnalyticalParity(p: Double) throws {
        let game = CubicCrossModalGame()
        let coalitions = CrossModalCoalitionSampler.exactCoalitions(imageCount: game.nImg, textCount: game.nTxt)
        let values = coalitions.map(game.evaluate)
        let dataset = CrossModalCoalitionDataset(
            imagePlayerCount: game.nImg, textPlayerCount: game.nTxt, maskProb: p,
            coalitions: coalitions, values: values, anchors: CrossModalAnchors(empty: values[0], full: values[values.count - 1]))
        let solved = try CrossModalBanzhafSolver.solveExact(dataset: dataset)
        let expectedFirst = game.analyticalFirstOrder(p: p)
        let expectedMatrix = game.analyticalCrossMatrix(p: p)
        for i in 0 ..< game.nImg {
            #expect(abs(solved.imageScores[i] - expectedFirst.image[i]) < 1e-9)
        }
        for j in 0 ..< game.nTxt {
            #expect(abs(solved.textScores[j] - expectedFirst.text[j]) < 1e-9)
        }
        for i in 0 ..< game.nImg {
            for j in 0 ..< game.nTxt {
                #expect(abs(solved.crossModalMatrix[i][j] - expectedMatrix[i][j]) < 1e-9)
            }
        }
    }

    @Test("Empirical MSR and ProxySHAP ridge surrogate converge toward exact 2nd-order Banzhaf and honor custom surrogate seam")
    func msrAndProxySHAPConvergenceAndSeam() throws {
        let game = CubicCrossModalGame()
        let p = 0.5
        let sampled = CrossModalCoalitionSampler.sampleCoalitions(
            imageCount: game.nImg, textCount: game.nTxt, budget: 2_048, maskProb: p, seed: 42)
        let values = sampled.map(game.evaluate)
        let dataset = CrossModalCoalitionDataset(
            imagePlayerCount: game.nImg, textPlayerCount: game.nTxt, maskProb: p,
            coalitions: sampled, values: values, anchors: CrossModalAnchors(empty: game.constant, full: game.evaluate(CrossModalCoalition(imageMask: 7, textMask: 3))))
        let msr = try CrossModalBanzhafSolver.solveMSR(dataset: dataset)
        let proxy = try CrossModalBanzhafSolver.solve(dataset: dataset, method: .proxyshap, exact: false)
        let expectedFirst = game.analyticalFirstOrder(p: p)
        let expectedMatrix = game.analyticalCrossMatrix(p: p)
        for i in 0 ..< game.nImg {
            #expect(abs(msr.imageScores[i] - expectedFirst.image[i]) < 0.12)
            #expect(abs(proxy.imageScores[i] - expectedFirst.image[i]) < 0.12)
        }
        for i in 0 ..< game.nImg {
            for j in 0 ..< game.nTxt {
                #expect(abs(proxy.crossModalMatrix[i][j] - expectedMatrix[i][j]) < 0.25)
            }
        }
        #expect((proxy.surrogateR2 ?? 0) > 0.90)
        let custom = try CrossModalBanzhafSolver.solve(
            dataset: dataset, method: .proxyshap, exact: false, surrogate: StubProxySurrogate(tagValue: 1.25))
        #expect(custom.imageScores == [1.25, 1.25, 1.25])
        #expect(custom.textScores == [-1.25, -1.25])
        let ridgeProxy = try CrossModalBanzhafSolver.solve(
            dataset: dataset, method: .proxyshap, exact: false, surrogate: CrossModalRidgeProxySurrogate())
        for i in 0 ..< game.nImg {
            #expect(abs(ridgeProxy.imageScores[i] - expectedFirst.image[i]) < 0.12)
        }
        for i in 0 ..< game.nImg {
            for j in 0 ..< game.nTxt {
                #expect(abs(ridgeProxy.crossModalMatrix[i][j] - expectedMatrix[i][j]) < 0.25)
            }
        }
        #expect((ridgeProxy.surrogateR2 ?? 0) > 0.90)
        let treeNoMSR = try CrossModalProxySHAPSurrogate(applyMSRResidual: false).estimate(from: dataset)
        #expect(!treeNoMSR.msrResidualApplied && (treeNoMSR.surrogateR2 ?? 0) > 0.90)
    }

    @Test("Deletion and insertion curves are monotone on positive additive games with insertion AUC > deletion AUC")
    func curveMonotonicityAndAUC() throws {
        let weights = [0.1, 0.9, 0.4, 1.5]
        let schedule = CrossModalBanzhafSolver.curveSchedule(imageScores: weights, curveSteps: 4)
        func evalMask(_ mask: UInt64) -> Double {
            weights.enumerated().reduce(0.0) { acc, pair in
                acc + ((mask & (UInt64(1) << pair.offset)) != 0 ? pair.element : 0.0)
            }
        }
        let deletion = schedule.deletion.map { CrossModalCurvePoint(fraction: $0.fraction, maskedPatches: $0.masked, score: evalMask($0.mask)) }
        let insertion = schedule.insertion.map { CrossModalCurvePoint(fraction: $0.fraction, maskedPatches: $0.masked, score: evalMask($0.mask)) }
        for i in 0 ..< (deletion.count - 1) {
            #expect(deletion[i + 1].score <= deletion[i].score + 1e-12)
            #expect(insertion[i + 1].score >= insertion[i].score - 1e-12)
        }
        let delAUC = try #require(try CrossModalBanzhafSolver.trapezoidalAUC(deletion))
        let insAUC = try #require(try CrossModalBanzhafSolver.trapezoidalAUC(insertion))
        #expect(insAUC > delAUC)
        #expect(abs((delAUC + insAUC) - weights.reduce(0, +)) < 1e-9)
    }

    @Test("Solver and AUC fail closed on NaN or Infinity inputs and rank tied interactions in strict weak order")
    func failClosedNonFiniteAndStrictOrder() throws {
        let coalitions = CrossModalCoalitionSampler.exactCoalitions(imageCount: 1, textCount: 1)
        let nanDataset = CrossModalCoalitionDataset(
            imagePlayerCount: 1, textPlayerCount: 1, maskProb: 0.5,
            coalitions: coalitions, values: [0.0, 1.0, Double.nan, 2.0], anchors: CrossModalAnchors(empty: 0.0, full: 2.0))
        #expect(throws: BasaltError.self) { _ = try CrossModalBanzhafSolver.solveExact(dataset: nanDataset) }
        #expect(throws: BasaltError.self) { _ = try CrossModalBanzhafSolver.solveMSR(dataset: nanDataset) }
        #expect(throws: BasaltError.self) { _ = try CrossModalRidgeProxySurrogate().estimate(from: nanDataset) }
        #expect(throws: BasaltError.self) { _ = try CrossModalProxySHAPSurrogate().estimate(from: nanDataset) }
        let overflowDataset = CrossModalCoalitionDataset(
            imagePlayerCount: 1, textPlayerCount: 1, maskProb: 0.5,
            coalitions: coalitions,
            values: [1e160, -1e160, 1e160, -1e160],
            anchors: CrossModalAnchors(empty: 0.0, full: 0.0))
        let overflowErr = #expect(throws: BasaltError.self) {
            _ = try CrossModalProxySHAPSurrogate(applyMSRResidual: false).estimate(from: overflowDataset)
        }
        if case .nonFiniteLogits = overflowErr {} else {
            Issue.record("expected nonFiniteLogits, got \(String(describing: overflowErr))")
        }
        let infAnchor = CrossModalCoalitionDataset(
            imagePlayerCount: 1, textPlayerCount: 1, maskProb: 0.5,
            coalitions: coalitions, values: [0.0, 1.0, 1.0, 2.0], anchors: CrossModalAnchors(empty: 0.0, full: Double.infinity))
        #expect(throws: BasaltError.self) { _ = try CrossModalBanzhafSolver.solveExact(dataset: infAnchor) }
        #expect(throws: BasaltError.self) {
            _ = try CrossModalBanzhafSolver.trapezoidalAUC([
                CrossModalCurvePoint(fraction: 0.0, maskedPatches: 0, score: 1.0),
                CrossModalCurvePoint(fraction: 1.0, maskedPatches: 1, score: Double.nan),
            ])
        }
        let spans = CrossModalTextSpanSplitter.split("alpha beta")
        let ranked = CrossModalBanzhafSolver.rankedInteractions(
            matrix: [[0.5, -0.5], [-0.5, 0.5]], spans: spans, gridCols: 2, limit: 4)
        #expect(ranked.map { "\($0.patchIndex):\($0.textSpanIndex)" } == ["0:0", "1:1", "0:1", "1:0"])
    }

    @Test("Unicode-safe text span splitter handles Turkish dotted I, combining accents, and ZWJ emoji without index traps")
    func unicodeSafeSpanSplitting() {
        let text = "  İSTANBUL   café\t👨‍👩‍👧‍👦  東京  "
        let spans = CrossModalTextSpanSplitter.split(text)
        #expect(spans.map(\.text) == ["İSTANBUL", "café", "👨‍👩‍👧‍👦", "東京"])
        let utf8 = Data(text.utf8)
        for span in spans {
            let sliced = String(decoding: utf8[span.utf8Start ..< span.utf8End], as: UTF8.self)
            #expect(sliced == span.text)
        }
    }

    @Test("CLI O_NOFOLLOW refuses symlinks and directories and preserves logical extension")
    func symlinkRefusalAndLogicalExtension() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "fixlip-io-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let png = try VisionParityReference.solidPNG(width: 8, height: 8, rgb: (0.2, 0.7, 0.4))
        let fileURL = dir.appending(component: "sample.png")
        try png.data.write(to: fileURL)
        let linkURL = dir.appending(component: "link.png")
        try FileManager.default.createSymbolicLink(at: linkURL, withDestinationURL: fileURL)

        let loaded = try XrayVLMAttrCommand.readImageFile(at: fileURL.path)
        #expect(loaded.mime == "image/png" && loaded.data == png.data)
        #expect(throws: BasaltError.self) { _ = try XrayVLMAttrCommand.readImageFile(at: linkURL.path) }
        #expect(throws: BasaltError.self) { _ = try XrayVLMAttrCommand.readImageFile(at: dir.path) }
    }

    @Test("Validation enforces SigLIP-2 and VLM cap and conflict matrix")
    func validationCapAndConflictMatrix() throws {
        let png = try VisionParityReference.solidPNG(width: 8, height: 8, rgb: (0.2, 0.7, 0.4))
        let loaded = try ImageInput(data: png.data, mime: "image/png")
        let req = CrossModalAttributionRequest(image: loaded, text: "a b", gridRows: 2, gridCols: 2, method: .fixlip, budget: 32)
        try req.validate(for: .siglip2)

        func expectRefused(_ backend: CrossModalAttributionBackend, _ mutate: (inout CrossModalAttributionRequest) -> Void) {
            var copy = req
            mutate(&copy)
            #expect(throws: BasaltError.self) { try copy.validate(for: backend) }
        }
        expectRefused(.siglip2) { $0.gridRows = 9; $0.gridCols = 8 }
        expectRefused(.vlm) { $0.gridRows = 5; $0.gridCols = 4; $0.targetTokenID = 1; $0.foilTokenID = 2 }
        expectRefused(.siglip2) { $0.text = (0 ..< 33).map { "w\($0)" }.joined(separator: " ") }
        expectRefused(.siglip2) { $0.gridRows = 4; $0.gridCols = 3; $0.exact = true }
        expectRefused(.siglip2) { $0.exact = true; $0.method = .proxyshap }
        expectRefused(.siglip2) { $0.budget = 4_097 }
        expectRefused(.vlm) { $0.budget = 257; $0.targetTokenID = 1; $0.foilTokenID = 2 }
        expectRefused(.siglip2) { $0.maskProb = 0.04 }
        expectRefused(.siglip2) { $0.objective = .vlmLogitMargin }
        expectRefused(.siglip2) { $0.targetTokenID = 1 }
        expectRefused(.vlm) { $0.objective = .cosine; $0.targetTokenID = 1; $0.foilTokenID = 2 }
        expectRefused(.vlm) { $0.targetTokenID = 1 }
        expectRefused(.vlm) { $0.targetTokenID = 2; $0.foilTokenID = 2 }
    }
}

private enum FIxLIPTestFixtures {
    static func makeTempDir(_ prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func gradientPNG(width: Int, height: Int) throws -> (data: Data, url: String) {
        var pixels: [Float] = []
        pixels.reserveCapacity(width * height * 3)
        for y in 0 ..< height {
            for x in 0 ..< width {
                pixels.append(Float(x + 1) / Float(width + 1))
                pixels.append(Float(y + 1) / Float(height + 1))
                pixels.append(Float((x + y) % max(1, width)) / Float(max(1, width)))
            }
        }
        let encoded = try ImagePNGCodec.encodePixels(
            pixels, dimensions: ImageDimensions(width: width, height: height), channels: 3, format: .png)
        return (encoded.data, "data:image/png;base64,\(encoded.data.base64EncodedString())")
    }

    static func pixelMaskedReference(
        net: SigLIP2Model,
        prepared: PreparedVisionImage,
        mask: UInt64,
        gridRows: Int,
        gridCols: Int,
        patchSize: Int
    ) -> [Float] {
        let h = prepared.pixelValuesHWC.dim(0)
        let w = prepared.pixelValuesHWC.dim(1)
        let rows = max(1, min(gridRows, prepared.gridHeight))
        let cols = max(1, min(gridCols, prepared.gridWidth))
        var keepFlags: [Bool] = []
        keepFlags.reserveCapacity(h * w)
        for y in 0 ..< h {
            let py = min(prepared.gridHeight - 1, y / patchSize)
            let cellRow = min(rows - 1, (py * rows) / prepared.gridHeight)
            for x in 0 ..< w {
                let px = min(prepared.gridWidth - 1, x / patchSize)
                let cellCol = min(cols - 1, (px * cols) / prepared.gridWidth)
                let cell = cellRow * cols + cellCol
                keepFlags.append((mask & (UInt64(1) << cell)) != 0)
            }
        }
        let maskArr = MLXArray(keepFlags, [h, w, 1])
        let maskedPixels = MLX.where(maskArr, prepared.pixelValuesHWC, zeros(like: prepared.pixelValuesHWC))
        let maskedPrepared = PreparedVisionImage(
            pixelValuesHWC: maskedPixels, gridHeight: prepared.gridHeight, gridWidth: prepared.gridWidth)
        let pooled = net.encodeImages([maskedPrepared]).asType(.float32).MLXEmbedders::l2Normalized()
        eval(pooled)
        return pooled.asArray(Float.self)
    }

    static func makeQuantizableSigLIP2(mode: QuantizationMode, groupSize: Int) throws -> (SigLIP2Model, VisionPreprocessorConfig) {
        let visionJSON = """
            {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4,
             "num_channels": 3, "image_size": 16, "patch_size": 8, "hidden_act": "gelu_pytorch_tanh", "layer_norm_eps": 1e-6}
            """
        let textJSON = """
            {"vocab_size": 32, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4,
             "max_position_embeddings": 8, "hidden_act": "gelu_pytorch_tanh", "layer_norm_eps": 1e-6, "projection_size": 32}
            """
        let vCfg = try JSONDecoder.json5().decode(SigLIP2VisionConfiguration.self, from: Data(visionJSON.utf8))
        let tCfg = try JSONDecoder.json5().decode(SigLIP2TextConfiguration.self, from: Data(textJSON.utf8))
        let net = withRandomState(MLXRandom.RandomState(seed: mode == .mxfp4 ? 711 : 709)) {
            SigLIP2Model(vision: vCfg, text: tCfg)
        }
        MLXNN.quantize(model: net, groupSize: groupSize, bits: 4, mode: mode)
        net.train(false)
        eval(net)
        let preproc = VisionPreprocessorConfig(
            mean: [0.5, 0.5, 0.5], std: [0.5, 0.5, 0.5], scaleBeforeNormalize: 1.0,
            targetHeight: 16, targetWidth: 16, patchSize: 8, maxNumPatches: 4, isNaFlex: false, resample: .bilinear)
        return (net, preproc)
    }
}

@Suite("FIxLIP SigLIP-2 parity, quantized weights, and CLI integration (#1193, #228)", .serialized)
struct FIxLIPCrossModalSigLIP2Tests {
    @Test("SigLIP-2 cached patch-token blending matches naive pixel-masking within 1e-5 on FixRes and NaFlex",
          arguments: [false, true])
    func siglip2CachedPatchParityDense(naFlex: Bool) async throws {
        let dir = try FIxLIPTestFixtures.makeTempDir("fixlip-siglip2-\(naFlex)")
        defer { try? FileManager.default.removeItem(at: dir) }
        _ = try SigLIP2ParityFixture.create(at: dir, naFlex: naFlex)
        let container = try await VisionEmbeddingContainer.load(id: "tiny/siglip2", directory: dir)
        let img = try FIxLIPTestFixtures.gradientPNG(width: 8, height: 8)
        let masks: [UInt64] = [0, 1, 5, 10, 15]
        let (cached, pixelMasked) = try await container.encodeCachedAndPixelMaskedForTest(
            image: try ImageInput(url: img.url), masks: masks, gridRows: 2, gridCols: 2)
        for idx in masks.indices {
            #expect(cached[idx].allSatisfy { $0.isFinite })
            let maxDiff = zip(cached[idx], pixelMasked[idx]).map { abs($0 - $1) }.max() ?? 1.0
            #expect(maxDiff < 1e-5)
        }
    }

    @Test("Quantized affine-4bit and MXFP4 SigLIP-2 cached patch blending matches pixel-masking within 1e-5 without raw .weight reads")
    func siglip2QuantizedCachedPatchParity() throws {
        let img = try FIxLIPTestFixtures.gradientPNG(width: 16, height: 16)
        let imgInput = try ImageInput(url: img.url)
        let masks: [UInt64] = [0, 1, 6, 15]
        for (mode, groupSize) in [(QuantizationMode.affine, 32), (QuantizationMode.mxfp4, 32)] {
            let (net, preproc) = try FIxLIPTestFixtures.makeQuantizableSigLIP2(mode: mode, groupSize: groupSize)
            let prepared = try VisionImagePreprocessor.preprocess(imgInput, config: preproc)
            let cached = try VisionEmbeddingContainer.encodeCachedImageMasksForTest(
                masks, net: net, prepared: prepared, gridRows: 2, gridCols: 2)
            for (idx, mask) in masks.enumerated() {
                let ref = FIxLIPTestFixtures.pixelMaskedReference(
                    net: net, prepared: prepared, mask: mask, gridRows: 2, gridCols: 2, patchSize: preproc.patchSize)
                #expect(cached[idx].allSatisfy { $0.isFinite })
                let maxDiff = zip(cached[idx], ref).map { abs($0 - $1) }.max() ?? 1.0
                #expect(maxDiff < 1e-5)
            }
        }
    }

    @Test("End-to-end SigLIP-2 exact FIxLIP, ProxySHAP, BesideDecode wrapper, and CLI parser + formatter")
    func siglip2EndToEndAndCLI() async throws {
        let dir = try FIxLIPTestFixtures.makeTempDir("fixlip-e2e")
        defer { try? FileManager.default.removeItem(at: dir) }
        _ = try SigLIP2ParityFixture.create(at: dir, naFlex: false)
        let service = try await EmbeddingService(embeddingModel: (id: "tiny/siglip2", directory: dir), rerankModel: nil)
        let img = try FIxLIPTestFixtures.gradientPNG(width: 8, height: 8)
        let input = try ImageInput(url: img.url)

        var exactReq = CrossModalAttributionRequest(image: input, text: "a b", gridRows: 2, gridCols: 2, method: .fixlip, budget: 32)
        exactReq.exact = true
        exactReq.curveSteps = 4
        let exactReport = try await service.attributeCrossModal(exactReq, yieldingTo: nil)
        #expect(exactReport.backend == .siglip2 && exactReport.exact)
        #expect(exactReport.coalitionCount == 64)
        #expect(exactReport.uniqueImageEvaluations == 16 && exactReport.uniqueTextEvaluations == 4)
        #expect(exactReport.imagePatchScores.count == 4 && exactReport.textSpanScores.count == 2)
        #expect(exactReport.heatmap.count == 2 && exactReport.heatmap[0].count == 2)
        #expect(exactReport.heatmap.flatMap { $0 }.allSatisfy { $0 >= 0.0 && $0 <= 1.0 })
        #expect(exactReport.deletionAUC != nil && exactReport.insertionAUC != nil)
        #expect(XrayFormatter.formatVLMAttribution(exactReport).contains("Cross-Modal Attribution (siglip2, exact"))

        var proxyReq = CrossModalAttributionRequest(image: input, text: "a b", gridRows: 2, gridCols: 2, method: .proxyshap, budget: 32)
        proxyReq.seed = 7
        proxyReq.curveSteps = 2
        let wrapped = try #require(BesideDecodeEmbeddingEngine.serving(service, besideDecode: true) as? any CrossModalAttributing)
        let proxyReport = try await wrapped.attributeCrossModal(proxyReq, yieldingTo: nil)
        #expect(proxyReport.method == .proxyshap && proxyReport.surrogateR2 != nil)

        let parsed = try #require(try XrayCommand.parseAsRoot([
            "vlm-attr", dir.path, "--image", "/tmp/a.png", "--text", "a b",
            "--grid-rows", "2", "--grid-cols", "2", "--exact", "--json",
        ]) as? XrayVLMAttrCommand)
        #expect(parsed.exact && parsed.json && parsed.gridRows == 2 && XrayVLMAttrCommand.detectBackend(at: dir.path) == .siglip2)
    }
}

@Suite("FIxLIP VLM smoke, REST /v1/xray/vlm-attribution, and MCP integration (#1193, #228)", .serialized)
struct FIxLIPCrossModalVLMRESTMCPTests {
    @Test("Tiny VLM .gemma4Vision smoke produces finite Banzhaf attribution and text-only .qwen3Small is refused")
    func tinyVLMSmokeAndTextRefusal() async throws {
        let img = try FIxLIPTestFixtures.gradientPNG(width: 8, height: 8)
        let input = try ImageInput(url: img.url)
        var req = CrossModalAttributionRequest(image: input, text: "cat dog", gridRows: 2, gridCols: 1, method: .fixlip, budget: 16)
        req.exact = true
        req.targetTokenID = 1
        req.foilTokenID = 2
        req.curveSteps = 2

        let vlmEngine = try await TinyModel.engine(.gemma4Vision)
        let report = try await vlmEngine.runVLMAttribution(req)
        #expect(report.backend == .vlm && report.objective == .vlmLogitMargin)
        #expect(report.targetTokenID == 1 && report.foilTokenID == 2)
        #expect(report.coalitionCount == 16)
        #expect(report.imagePatchScores.count == 2 && report.imagePatchScores.allSatisfy { $0.isFinite })
        #expect(report.textSpanScores.count == 2 && report.textSpanScores.allSatisfy { $0.isFinite })
        #expect(report.deletionAUC != nil && report.insertionAUC != nil)

        let textEngine = try await TinyModel.engine(.qwen3Small)
        do {
            _ = try await textEngine.runVLMAttribution(req)
            Issue.record("expected text-only model refusal")
        } catch {
            guard case .invalidRequestStructure = error else {
                Issue.record("expected invalidRequestStructure, got \(error)")
                return
            }
        }
    }

    @Test("REST /v1/xray/vlm-attribution enforces 403 gating, admin auth, 413 body limit, 400 validation, and 200 SigLIP-2 + VLM parity")
    func restVLMAttributionGatingAndExecution() async throws {
        let dir = try FIxLIPTestFixtures.makeTempDir("fixlip-rest")
        defer { try? FileManager.default.removeItem(at: dir) }
        _ = try SigLIP2ParityFixture.create(at: dir, naFlex: false)
        let service = try await EmbeddingService(embeddingModel: (id: "tiny/siglip2", directory: dir), rerankModel: nil)
        let vlmEngine = try await TinyModel.engine(.gemma4Vision)
        let orchestrator = ModelOrchestratorActor(engine: vlmEngine)
        let img = try FIxLIPTestFixtures.gradientPNG(width: 8, height: 8)
        let validBody = #"{"image":"\#(img.url)","text":"a b","gridRows":2,"gridCols":2,"exact":true,"curveSteps":2}"#

        let disabledApp = Application(
            router: RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "tiny-vlm"), embeddings: service).makeRouter())
        try await disabledApp.test(.router) { client in
            try await client.execute(
                uri: "/v1/xray/vlm-attribution", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(string: validBody)
            ) { #expect($0.status == .forbidden) }
        }

        #expect(JSONNestingLimitMiddleware<BasicRequestContext>.bodyLimit(for: "/v1/xray/vlm-attribution") == XrayController.vlmBodyLimit)
        #expect(JSONNestingLimitMiddleware<BasicRequestContext>.bodyLimit(for: "/api/v1/xray/vlm-attribution") == XrayController.vlmBodyLimit)

        let authConfig = try ServerConfig(
            modelPath: "tiny-vlm", apiKey: "admin-key",
            access: .init(virtualKeys: [VirtualKey(key: "tenant-key", id: "tenant")]))
        let enabledApp = Application(
            router: RESTServer(orchestrator: orchestrator, config: authConfig, embeddings: service)
                .withResearchTools(true).makeRouter())
        try await enabledApp.test(.router) { client in
            try await client.execute(
                uri: "/v1/xray/vlm-attribution", method: .post,
                headers: [.contentType: "application/json", .authorization: "Bearer tenant-key"],
                body: ByteBuffer(string: validBody)
            ) { #expect($0.status == .forbidden) }

            try await client.execute(
                uri: "/v1/xray/vlm-attribution", method: .post,
                headers: [.contentType: "application/json", .authorization: "Bearer admin-key"],
                body: ByteBuffer(string: #"{"image":"\#(img.url)","text":"a b","objective":"vlm_logit_margin","backend":"siglip2"}"#)
            ) { #expect($0.status == .badRequest) }

            try await client.execute(
                uri: "/v1/xray/vlm-attribution", method: .post,
                headers: [.contentType: "application/json", .authorization: "Bearer admin-key"],
                body: ByteBuffer(string: validBody)
            ) { res in
                #expect(res.status == .ok)
                let report = try JSONDecoder().decode(CrossModalAttributionReport.self, from: Data(res.body.readableBytesView))
                #expect(report.backend == .siglip2 && report.coalitionCount == 64)
            }

            let vlmBody = #"{"image":"\#(img.url)","text":"cat dog","backend":"vlm","gridRows":2,"gridCols":1,"exact":true,"targetTokenID":1,"foilTokenID":2,"curveSteps":1}"#
            try await client.execute(
                uri: "/v1/xray/vlm-attribution", method: .post,
                headers: [.contentType: "application/json", .authorization: "Bearer admin-key"],
                body: ByteBuffer(string: vlmBody)
            ) { res in
                #expect(res.status == .ok)
                let report = try JSONDecoder().decode(CrossModalAttributionReport.self, from: Data(res.body.readableBytesView))
                #expect(report.backend == .vlm && report.targetTokenID == 1)
            }

            let oversized = Data(repeating: UInt8(ascii: " "), count: XrayController.vlmBodyLimit + 64)
            try await client.execute(
                uri: "/v1/xray/vlm-attribution", method: .post,
                headers: [.contentType: "application/json", .authorization: "Bearer admin-key"],
                body: ByteBuffer(bytes: oversized)
            ) { #expect($0.status == .contentTooLarge) }
        }
    }

    @Test("MCP vlm_attribution enforces research gating and runs on SigLIP-2 via withEmbeddings")
    func mcpVLMAttributionTool() async throws {
        let dir = try FIxLIPTestFixtures.makeTempDir("fixlip-mcp")
        defer { try? FileManager.default.removeItem(at: dir) }
        _ = try SigLIP2ParityFixture.create(at: dir, naFlex: false)
        let service = try await EmbeddingService(embeddingModel: (id: "tiny/siglip2", directory: dir), rerankModel: nil)
        let orchestrator = ModelOrchestratorActor(engine: ScriptedResearchEngine([]))
        let img = try FIxLIPTestFixtures.gradientPNG(width: 8, height: 8)
        let callLine = #"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"vlm_attribution","arguments":{"image":"\#(img.url)","text":"a b","gridRows":2,"gridCols":2,"exact":true,"curveSteps":2}}}"#

        let disabledCapturer = OutputCapturer()
        let disabledServer = MCPServer(orchestrator: orchestrator) { disabledCapturer.capture($0) }.withEmbeddings(service)
        await disabledServer.dispatch(callLine)
        #expect(disabledCapturer.lines.first?.contains("-32601") == true)

        let enabledCapturer = OutputCapturer()
        let enabledServer = MCPServer(orchestrator: orchestrator) { enabledCapturer.capture($0) }
            .withResearchTools(true)
            .withEmbeddings(service)
        await enabledServer.dispatch(callLine)
        let reply = try #require(enabledCapturer.lines.first)
        let envelope = try #require(try JSONSerialization.jsonObject(with: Data(reply.utf8)) as? [String: Any])
        let resultObj = try #require(envelope["result"] as? [String: Any])
        let contentArr = try #require(resultObj["content"] as? [[String: Any]])
        let payloadText = try #require(contentArr.first?["text"] as? String)
        let decoded = try JSONDecoder().decode(CrossModalAttributionReport.self, from: Data(payloadText.utf8))
        #expect(decoded.backend == .siglip2 && decoded.coalitionCount == 64 && decoded.imagePatchScores.count == 4)
    }
}
