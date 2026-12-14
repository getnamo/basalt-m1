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

@Suite("FIxLIP Wave 12 self-fix regressions (exact mapping, bounds, EXIF, OpenAPI, 413)", .serialized)
struct FIxLIPWave12RegressionTests {
    @Test("Exact solver handles permuted coalitions and refuses duplicate, missing, or out-of-range bitmasks")
    func solveExactPermutationAndValidation() throws {
        let game = CubicCrossModalGame()
        let p = 0.5
        let canonical = CrossModalCoalitionSampler.exactCoalitions(imageCount: game.nImg, textCount: game.nTxt)
        let permuted = Array(canonical.reversed())
        let permutedDataset = CrossModalCoalitionDataset(
            imagePlayerCount: game.nImg, textPlayerCount: game.nTxt, maskProb: p,
            coalitions: permuted, values: permuted.map(game.evaluate),
            anchors: CrossModalAnchors(empty: game.evaluate(canonical[0]), full: game.evaluate(canonical[canonical.count - 1])))
        let solved = try CrossModalBanzhafSolver.solveExact(dataset: permutedDataset)
        let expectedFirst = game.analyticalFirstOrder(p: p)
        let expectedMatrix = game.analyticalCrossMatrix(p: p)
        for i in 0 ..< game.nImg { #expect(abs(solved.imageScores[i] - expectedFirst.image[i]) < 1e-9) }
        for j in 0 ..< game.nTxt { #expect(abs(solved.textScores[j] - expectedFirst.text[j]) < 1e-9) }
        for i in 0 ..< game.nImg {
            for j in 0 ..< game.nTxt { #expect(abs(solved.crossModalMatrix[i][j] - expectedMatrix[i][j]) < 1e-9) }
        }
        let invalidSets: [[CrossModalCoalition]] = [
            Array(canonical.dropLast()) + [canonical[0]],
            [CrossModalCoalition(imageMask: UInt64(1) << game.nImg, textMask: 0)] + Array(canonical.dropFirst()),
            [CrossModalCoalition(imageMask: 0, textMask: UInt64(1) << game.nTxt)] + Array(canonical.dropFirst()),
        ]
        for badCoalitions in invalidSets {
            let bad = CrossModalCoalitionDataset(
                imagePlayerCount: game.nImg, textPlayerCount: game.nTxt, maskProb: p,
                coalitions: badCoalitions, values: canonical.map(game.evaluate),
                anchors: CrossModalAnchors(empty: 0.0, full: 1.0))
            #expect(throws: BasaltError.self) { _ = try CrossModalBanzhafSolver.solveExact(dataset: bad) }
        }
        let shortDataset = CrossModalCoalitionDataset(
            imagePlayerCount: game.nImg, textPlayerCount: game.nTxt, maskProb: p,
            coalitions: Array(canonical.dropLast()), values: Array(canonical.dropLast()).map(game.evaluate),
            anchors: CrossModalAnchors(empty: 0.0, full: 1.0))
        #expect(throws: BasaltError.self) { _ = try CrossModalBanzhafSolver.solveExact(dataset: shortDataset) }
    }

    @Test("Pre-decode header bounds refuse 1x16385 image and EXIF orientation aligns cells before masking")
    func vlmPreDecodeBoundsAndEXIFOrientation() async throws {
        let oversizedPixels = [Float](repeating: 0.5, count: 16_385 * 3)
        let oversizedPNG = try ImagePNGCodec.encodePixels(
            oversizedPixels, dimensions: ImageDimensions(width: 1, height: 16_385), channels: 3, format: .png)
        let oversizedInput = try ImageInput(data: oversizedPNG.data, mime: "image/png")
        #expect(throws: BasaltError.self) { _ = try VLMAttributionHelpers.inspectImageHeader(oversizedInput.data) }
        let vlmEngine = try await TinyModel.engine(.gemma4Vision)
        var oversizedReq = CrossModalAttributionRequest(
            image: oversizedInput, text: "cat dog", gridRows: 2, gridCols: 1, method: .fixlip, budget: 16)
        oversizedReq.exact = true
        oversizedReq.targetTokenID = 1
        oversizedReq.foilTokenID = 2
        await #expect(throws: BasaltError.self) { _ = try await vlmEngine.runVLMAttribution(oversizedReq) }

        let exifData = try Self.makeOrientedTestImageData(orientation: 6)
        #expect(try VLMAttributionHelpers.inspectImageHeader(exifData) == 6)
        let rawDecoded = try ImagePNGCodec.decodePixels(exifData)
        #expect(rawDecoded.width == 4 && rawDecoded.height == 2)
        let oriented = VLMAttributionHelpers.orientDecoded(rawDecoded, orientation: 6)
        #expect(oriented.width == 2 && oriented.height == 4)
        #expect(oriented.rgba(x: 0, y: 0).r > 0.7 && oriented.rgba(x: 0, y: 0).b < 0.3)
        #expect(oriented.rgba(x: 0, y: 3).b > 0.7 && oriented.rgba(x: 0, y: 3).r < 0.3)
        let maskedTop = try VLMAttributionHelpers.maskedCIImage(decoded: oriented, mask: 1, gridRows: 2, gridCols: 1)
        #expect(Int(maskedTop.extent.width) == 2 && Int(maskedTop.extent.height) == 4)

        var exifReq = CrossModalAttributionRequest(
            image: try ImageInput(data: exifData, mime: "image/jpeg"),
            text: "cat dog", gridRows: 2, gridCols: 1, method: .proxyshap, budget: 16)
        exifReq.targetTokenID = 1
        exifReq.foilTokenID = 2
        exifReq.curveSteps = 2
        let report = try await vlmEngine.runVLMAttribution(exifReq)
        #expect(report.imagePatchScores.count == 2 && report.imagePatchScores.allSatisfy(\.isFinite))
        #expect(report.surrogateR2 != nil)
    }

    @Test("REST openAPISpec documents all Wave 12 /v1/xray/* and /v1/telemetry/frontier paths and postJSON returns structured 413")
    func restOpenAPISpecAndPostJSON413() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let app = Application(
            router: RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "tiny-qwen3"))
                .withResearchTools(true).makeRouter())
        try await app.test(.router) { client in
            try await client.execute(uri: "/api/v1/openapi.json", method: .get) { res in
                #expect(res.status == .ok)
                let root = try #require(try JSONSerialization.jsonObject(with: Data(res.body.readableBytesView)) as? [String: Any])
                let paths = try #require(root["paths"] as? [String: Any])
                for (path, method) in Self.expectedOpenAPIXrayPaths {
                    let entry = try #require(paths[path] as? [String: Any], "missing OpenAPI path \(path)")
                    #expect(entry[method] != nil, "missing method \(method) for \(path)")
                }
            }
        }
        let directRouter = Router(context: BasicRequestContext.self)
        XrayController(orchestrator: orchestrator, researchTools: true).add(to: directRouter.group("/v1"))
        let directApp = Application(router: directRouter)
        try await directApp.test(.router) { client in
            let oversized = Data(repeating: UInt8(ascii: " "), count: XrayController.interactionsBodyLimit + 64)
            try await client.execute(
                uri: "/v1/xray/interactions", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(bytes: oversized)
            ) { res in
                #expect(res.status == .contentTooLarge)
                let body = try #require(try JSONSerialization.jsonObject(with: Data(res.body.readableBytesView)) as? [String: Any])
                #expect((body["type"] as? String) == "error")
            }
        }
    }

    private static let expectedOpenAPIXrayPaths: [(String, String)] = [
        ("/v1/xray/inspect", "get"), ("/v1/xray/depth", "post"), ("/v1/xray/outliers", "post"),
        ("/v1/xray/causal", "post"), ("/v1/xray/reward-sarm", "post"), ("/v1/xray/reward-sarm/steer", "post"),
        ("/v1/xray/reward-shap", "post"), ("/v1/xray/circuit", "post"), ("/v1/xray/kl-decompose", "post"),
        ("/v1/xray/interactions", "post"), ("/v1/xray/faithfulness", "post"), ("/v1/xray/vlm-attribution", "post"),
        ("/v1/xray/tokens", "post"), ("/v1/telemetry/frontier", "get"),
    ]

    private static func makeOrientedTestImageData(orientation: Int) throws -> Data {
        let (width, height) = (4, 2)
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0 ..< height {
            for x in 0 ..< width {
                let idx = (y * width + x) * 4
                let isLeft = x < 2
                bytes[idx] = isLeft ? 255 : 0
                bytes[idx + 1] = 0
                bytes[idx + 2] = isLeft ? 0 : 255
            }
        }
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)
        let provider = try #require(CGDataProvider(data: Data(bytes) as CFData))
        let cgImage = try #require(CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: width * 4, space: colorSpace, bitmapInfo: bitmapInfo,
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
        let out = NSMutableData()
        let dest = try #require(CGImageDestinationCreateWithData(out as CFMutableData, UTType.jpeg.identifier as CFString, 1, nil))
        let props: CFDictionary = [kCGImagePropertyOrientation: orientation, kCGImageDestinationLossyCompressionQuality: 1.0] as CFDictionary
        CGImageDestinationAddImage(dest, cgImage, props)
        #expect(CGImageDestinationFinalize(dest))
        return out as Data
    }
}
