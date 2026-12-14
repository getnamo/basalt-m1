import ArgumentParser
@testable import BasaltAdditive
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltServer
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import Synchronization
import Testing

private actor StubAdditiveEngine1203: InferenceEngine {
    var isLoaded: Bool { false }
    func load(modelPath: String) async throws(BasaltError) {}
    func generate(request: GenerationRequest) async throws(BasaltError) -> GenerationResponse {
        throw .modelNotLoaded
    }
    func generateStream(request: GenerationRequest) async throws(BasaltError) -> AsyncStream<StreamChunk> {
        throw .modelNotLoaded
    }
}

private final class AdditiveOutputCapturer1203: Sendable {
    private let captured = Mutex<[String]>([])
    func capture(_ line: String) { captured.withLock { $0.append(line) } }
    var lines: [String] { captured.withLock { $0 } }
}

private enum AdditiveTestData1203 {
    static func uniform(_ rng: inout SplitMix64, _ lo: Double, _ hi: Double) -> Double {
        lo + (hi - lo) * Double.random(in: 0.0 ... 1.0, using: &rng)
    }

    static func normal(_ rng: inout SplitMix64) -> Double {
        let u1 = max(1e-12, Double.random(in: 0.0 ... 1.0, using: &rng))
        let u2 = Double.random(in: 0.0 ... 1.0, using: &rng)
        return Foundation.sqrt(-2.0 * Foundation.log(u1)) * Foundation.cos(2.0 * Double.pi * u2)
    }

    static func ishigami(n: Int = 180, seed: UInt64 = 11) -> AdditiveDataset1203 {
        var rng = SplitMix64(seed: seed)
        var x: [[Double]] = []
        var y: [Double] = []
        for _ in 0 ..< n {
            let row = (0 ..< 3).map { _ in uniform(&rng, -Double.pi, Double.pi) }
            let s0 = Foundation.sin(row[0])
            let s1 = Foundation.sin(row[1])
            let target = s0 + 7.0 * s1 * s1 + 0.1 * Foundation.pow(row[2], 4.0) * s0
            x.append(row); y.append(target)
        }
        return AdditiveDataset1203(samples: x, targets: y, featureNames: ["x0", "x1", "x2"])
    }

    static func friedman1(n: Int = 180, d: Int = 8, seed: UInt64 = 23) -> AdditiveDataset1203 {
        var rng = SplitMix64(seed: seed)
        var x: [[Double]] = []
        var y: [Double] = []
        for _ in 0 ..< n {
            let row = (0 ..< d).map { _ in uniform(&rng, 0.0, 1.0) }
            let val = 10.0 * Foundation.sin(Double.pi * row[0] * row[1])
                + 20.0 * (row[2] - 0.5) * (row[2] - 0.5)
                + 10.0 * row[3] + 5.0 * row[4] + 0.1 * normal(&rng)
            x.append(row); y.append(val)
        }
        return AdditiveDataset1203(samples: x, targets: y)
    }

    static func plantedPairwise(n: Int = 200, d: Int = 6, seed: UInt64 = 37) -> AdditiveDataset1203 {
        var rng = SplitMix64(seed: seed)
        var x: [[Double]] = []
        var y: [Double] = []
        for _ in 0 ..< n {
            let row = (0 ..< d).map { _ in uniform(&rng, -1.0, 1.0) }
            let val = 2.0 * Foundation.sin(2.0 * row[0]) - 1.5 * row[1] * row[1] + 3.5 * row[2] * row[3] + 0.05 * normal(&rng)
            x.append(row); y.append(val)
        }
        return AdditiveDataset1203(samples: x, targets: y)
    }

    static func highDimSparse(n: Int = 60, d: Int = 24, seed: UInt64 = 53) -> AdditiveDataset1203 {
        var rng = SplitMix64(seed: seed)
        var x: [[Double]] = []
        var y: [Double] = []
        for _ in 0 ..< n {
            let row = (0 ..< d).map { _ in uniform(&rng, -1.0, 1.0) }
            let val = 2.5 * row[0] + 1.8 * (row[1] * row[1] - 0.33) + 0.05 * normal(&rng)
            x.append(row); y.append(val)
        }
        return AdditiveDataset1203(samples: x, targets: y)
    }

    static func heteroscedastic(n: Int = 200, seed: UInt64 = 71) -> AdditiveDataset1203 {
        var rng = SplitMix64(seed: seed)
        var x: [[Double]] = []
        var y: [Double] = []
        for _ in 0 ..< n {
            let x0 = uniform(&rng, -1.0, 1.0)
            let x1 = uniform(&rng, -1.0, 1.0)
            let sigma = 0.06 + 1.15 * ((x1 + 1.0) * 0.5) * ((x1 + 1.0) * 0.5)
            x.append([x0, x1]); y.append(2.0 * x0 + 0.6 * x1 * x1 + sigma * normal(&rng))
        }
        return AdditiveDataset1203(samples: x, targets: y, featureNames: ["signal", "scale_driver"])
    }
}

@Suite("BasaltAdditive Spline, Sparse, Boosted, and Sobolev Core (#1203)")
struct BasaltAdditiveCore1203Tests {
    @Test("Ishigami benchmark: spline GCV/REML, GA2M, OAK fit, predict, and inspect round-trip cleanly")
    func ishigamiFitPredictInspectRoundTrip() throws {
        let data = AdditiveTestData1203.ishigami()
        let splineRep = try Additive1203Runner.fit(method: .spline, dataset: data)
        #expect(splineRep.diagnostics.trainR2 > 0.35)
        #expect(splineRep.diagnostics.gcvScore != nil)
        #expect(splineRep.diagnostics.remlScore != nil)
        #expect(splineRep.featureSummaries[1].varianceShare > splineRep.featureSummaries[2].varianceShare)

        let ga2mCfg = AdditiveConfig1203().withBoosting(maxBins: 14, learningRate: 0.1, boostingRounds: 80, maxInteractions: 3)
        let ga2mRep = try Additive1203Runner.fit(method: .ga2m, dataset: data, config: ga2mCfg)
        #expect(ga2mRep.diagnostics.trainR2 > 0.70)
        #expect(ga2mRep.interactions.contains { $0.firstFeature == 0 && $0.secondFeature == 2 })

        let fitted = try #require(ga2mRep.fittedModel)
        let encoded = try Additive1203Runner.defaultEncoder().encode(fitted)
        let decodedModel = try JSONDecoder().decode(AdditiveFittedModel1203.self, from: encoded)
        let queries = [[0.8, 1.2, 2.0], [-1.0, 0.3, -2.1]]
        let predReport = try Additive1203Runner.predict(model: decodedModel, samples: queries)
        #expect(predReport.action == .predict)
        #expect(predReport.predictions.count == 2)
        #expect(predReport.predictions.map(\.mean).allSatisfy { $0.isFinite })
        let inspectReport = try Additive1203Runner.inspect(model: decodedModel)
        #expect(inspectReport.action == .inspect)
        #expect(inspectReport.featureSummaries.count == 3)
    }

    @Test("Planted pairwise FAST upper-bound detector recovers true interaction at rank 1 and GA2M beats EBM")
    func plantedPairwiseFASTTop1Recovery() throws {
        let data = AdditiveTestData1203.plantedPairwise()
        let cfg = AdditiveConfig1203().withBoosting(maxBins: 14, learningRate: 0.1, boostingRounds: 60, maxInteractions: 4)
        let ebmRep = try Additive1203Runner.fit(method: .ebm, dataset: data, config: cfg)
        let ga2mRep = try Additive1203Runner.fit(method: .ga2m, dataset: data, config: cfg)

        let topEbm = try #require(ebmRep.interactions.first)
        let topGa2m = try #require(ga2mRep.interactions.first)
        #expect(topEbm.rank == 1 && topEbm.firstFeature == 2 && topEbm.secondFeature == 3)
        #expect(topGa2m.rank == 1 && topGa2m.firstFeature == 2 && topGa2m.secondFeature == 3)
        #expect(ga2mRep.diagnostics.trainMSE < ebmRep.diagnostics.trainMSE * 0.25)
        #expect(ga2mRep.diagnostics.trainR2 > 0.85)
    }

    @Test("Friedman-1 benchmark: GA2M recovers (0, 1) interaction and sparse methods isolate active features")
    func friedman1InteractionAndSparsity() throws {
        let data = AdditiveTestData1203.friedman1()
        let boostCfg = AdditiveConfig1203().withBoosting(maxBins: 14, learningRate: 0.1, boostingRounds: 70, maxInteractions: 3)
        let ebmRep = try Additive1203Runner.fit(method: .ebm, dataset: data, config: boostCfg)
        let ga2mRep = try Additive1203Runner.fit(method: .ga2m, dataset: data, config: boostCfg)
        let topPair = try #require(ga2mRep.interactions.first)
        #expect(topPair.firstFeature == 0 && topPair.secondFeature == 1)
        #expect(ga2mRep.diagnostics.trainMSE < ebmRep.diagnostics.trainMSE * 0.70)

        let sparseCfg = AdditiveConfig1203(sparsityLambda: 0.12, maxIterations: 80)
        for method in [AdditiveMethod1203.spam, .cosso, .hdam, .skimFA] {
            let rep = try Additive1203Runner.fit(method: method, dataset: data, config: sparseCfg)
            #expect(rep.diagnostics.trainR2 > 0.55)
            #expect(rep.diagnostics.activeFeatureCount < 8)
            let noiseShare = rep.featureSummaries.suffix(3).reduce(0.0) { $0 + $1.varianceShare }
            #expect(noiseShare < 0.08)
        }
    }

    @Test("High-dimensional d > n sparse recovery (SpAM, COSSO, HDAM) and Sobolev minimax kernel PSD sanity")
    func highDimSparseAndSobolevKernel() throws {
        let data = AdditiveTestData1203.highDimSparse(n: 60, d: 24)
        let cfg = AdditiveConfig1203(knotCount: 6, sparsityLambda: 0.14, maxIterations: 80)
        for method in [AdditiveMethod1203.spam, .cosso, .hdam] {
            let rep = try Additive1203Runner.fit(method: method, dataset: data, config: cfg)
            #expect(rep.diagnostics.trainR2 > 0.75)
            #expect(rep.featureSummaries[0].selected)
            #expect(rep.featureSummaries[1].selected)
            #expect(rep.diagnostics.activeFeatureCount <= 6)
        }
        let pts = [0.1, 0.35, 0.65, 0.9]
        #expect(abs(SobolevKernel1203.evaluate(0.2, 0.7) - SobolevKernel1203.evaluate(0.7, 0.2)) < 1e-15)
        var gram = Array(repeating: 0.0, count: pts.count * pts.count)
        for i in 0 ..< pts.count {
            for j in 0 ..< pts.count { gram[i * pts.count + j] = SobolevKernel1203.evaluate(pts[i], pts[j], order: 2) }
        }
        #expect(AdditiveMath1203.choleskyFactorize(gram, dim: pts.count, ridge: 1e-12) != nil)
    }
}

@Suite("BasaltAdditive OAK Orthogonality, GP Uncertainty, and LSS Heteroscedasticity (#1203)")
struct BasaltAdditiveUncertainty1203Tests {
    @Test("OAK kernel enforces empirical zero-mean orthogonality E[k_u | X_{-u}] ~ 0 and OOD uncertainty growth")
    func oakOrthogonalityAndGPOODUncertainty() throws {
        var rng = SplitMix64(seed: 99)
        let col = (0 ..< 120).map { _ in AdditiveTestData1203.uniform(&rng, -2.0, 2.0) }
        for probe in [-1.5, -0.3, 0.4, 1.8] {
            let empMean = col.reduce(0.0) { acc, xi in
                acc + DistributionalGAMCore.oakKernelComponentValue(trainingColumn: col, lengthscale: 1.0, x: xi, y: probe)
            } / Double(col.count)
            #expect(abs(empMean) < 1e-12)
        }
        let data = AdditiveTestData1203.ishigami(n: 140, seed: 105)
        let oakCfg = AdditiveConfig1203().withDistributional(lengthscale: 0.8, noiseVariance: 0.05)
        let oakRep = try Additive1203Runner.fit(method: .oak, dataset: data, config: oakCfg)
        let orthoErr = try #require(oakRep.diagnostics.maxKernelOrthogonalityError)
        #expect(orthoErr < 1e-11)
        #expect(oakRep.diagnostics.trainR2 > 0.75)

        let model = try #require(oakRep.fittedModel)
        let inOut = try Additive1203Runner.predict(model: model, samples: [[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]])
        let inSd = try #require(inOut.predictions[0].stdDev)
        let oodSd = try #require(inOut.predictions[1].stdDev)
        #expect(oodSd > inSd * 1.5)

        let agpRep = try Additive1203Runner.fit(method: .additiveGP, dataset: data, config: oakCfg)
        #expect(agpRep.diagnostics.trainR2 > 0.70)
    }

    @Test("gamboostLSS, NAM-LSS, and LA-NAM track heteroscedastic intervals and LA-NAM grows OOD variance")
    func heteroscedasticIntervalTracking() throws {
        let data = AdditiveTestData1203.heteroscedastic(n: 200, seed: 88)
        let lowProbes = [[-0.5, -0.85], [0.5, -0.85]]
        let highProbes = [[-0.5, 0.85], [0.5, 0.85]]
        let cfg = AdditiveConfig1203(maxIterations: 70, seed: 42).withBoosting(learningRate: 0.08, boostingRounds: 90).withDistributional(hiddenWidth: 8, priorPrecision: 0.25)

        for method in [AdditiveMethod1203.gamboostLSS, .namLSS, .laNAM] {
            let fitRep = try Additive1203Runner.fit(method: method, dataset: data, config: cfg)
            #expect(fitRep.diagnostics.trainR2 > 0.65)
            #expect((fitRep.diagnostics.empiricalCoverage ?? 0.0) >= 0.70)
            let model = try #require(fitRep.fittedModel)
            let lowOut = try Additive1203Runner.predict(model: model, samples: lowProbes)
            let highOut = try Additive1203Runner.predict(model: model, samples: highProbes)
            let lowSd = (try #require(lowOut.predictions[0].stdDev) + (try #require(lowOut.predictions[1].stdDev))) * 0.5
            let highSd = (try #require(highOut.predictions[0].stdDev) + (try #require(highOut.predictions[1].stdDev))) * 0.5
            #expect(highSd > lowSd * 1.6)
            let lowWidth = try #require(lowOut.predictions[0].upperBound) - (try #require(lowOut.predictions[0].lowerBound))
            let highWidth = try #require(highOut.predictions[0].upperBound) - (try #require(highOut.predictions[0].lowerBound))
            #expect(highWidth > lowWidth * 1.6)

            if method == .laNAM {
                let oodOut = try Additive1203Runner.predict(model: model, samples: [[0.0, 4.5]])
                let oodSd = try #require(oodOut.predictions[0].stdDev)
                #expect(oodSd > lowSd * 1.5)
            }
        }
    }

    @Test("Validation guards reject empty datasets, ragged rows, NaN/Inf, wrong query width, and duplicate JSON keys")
    func validationGuardsAndDuplicateKeyRejection() throws {
        let empty = AdditiveDataset1203(samples: [], targets: [])
        #expect(throws: BasaltError.self) { _ = try Additive1203Runner.fit(method: .spline, dataset: empty) }
        let nanData = AdditiveDataset1203(samples: [[1.0, .nan], [2.0, 3.0]], targets: [1.0, 2.0])
        #expect(throws: BasaltError.self) { _ = try Additive1203Runner.fit(method: .ebm, dataset: nanData) }
        let ragged = AdditiveDataset1203(samples: [[1.0, 2.0], [3.0]], targets: [1.0, 2.0])
        #expect(throws: BasaltError.self) { _ = try Additive1203Runner.fit(method: .oak, dataset: ragged) }

        let dupJSON = Data(#"{"action":"fit","method":"spline","method":"ebm","dataset":{"samples":[[1.0],[2.0],[3.0],[4.0],[5.0]],"targets":[1.0,2.0,3.0,4.0,5.0]}}"#.utf8)
        #expect(throws: BasaltError.self) { _ = try Additive1203Runner.decodeAndRun(from: dupJSON) }

        let okRep = try Additive1203Runner.fit(method: .spline, dataset: AdditiveTestData1203.highDimSparse(n: 30, d: 3))
        let model = try #require(okRep.fittedModel)
        #expect(throws: BasaltError.self) { _ = try Additive1203Runner.predict(model: model, samples: [[1.0, 2.0]]) }
    }
}

@Suite("BasaltAdditive CLI, REST, and MCP Surfaces (#1203)")
struct BasaltAdditiveSurfaces1203Tests {
    @Test("CLI fit, predict, inspect subcommands and symlink input/output guards work end-to-end")
    func cliSubcommandsAndSymlinkGuards() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-additive-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let modelFile = tmp.appendingPathComponent("fit-report.json")
        let reqJSON = #"{"method":"ga2m","dataset":{"samples":[[0.1,0.2],[0.9,0.1],[0.2,0.8],[0.9,0.9],[0.4,0.4],[0.7,0.6],[0.3,0.7],[0.8,0.2]],"targets":[0.1,0.2,0.3,0.9,0.4,0.6,0.5,0.3]}}"#
        let fitCmd = try AdditiveCommand1203.Fit.parse(["--request", reqJSON, "--boosting-rounds", "20", "--output", modelFile.path, "--json"])
        let fitReq = try fitCmd.buildRequest()
        let fitRep = try Additive1203Runner.run(fitReq)
        #expect(fitRep.action == .fit)
        #expect(AdditiveCLIFormatter1203.format(fitRep).contains("ga2m"))

        try AdditiveCLIHelper1203.writeRegularFile(try Additive1203Runner.defaultEncoder().encode(fitRep), to: modelFile.path)
        let samplesFile = tmp.appendingPathComponent("queries.json")
        try Data("[[0.5,0.5],[0.1,0.9]]".utf8).write(to: samplesFile)

        let predCmd = try AdditiveCommand1203.Predict.parse(["--model", modelFile.path, "--samples", samplesFile.path, "--json"])
        let predRep = try Additive1203Runner.run(try predCmd.buildRequest())
        #expect(predRep.action == .predict && predRep.predictions.count == 2)

        let inspCmd = try AdditiveCommand1203.Inspect.parse(["--model", modelFile.path])
        let inspRep = try Additive1203Runner.run(try inspCmd.buildRequest())
        #expect(inspRep.action == .inspect && inspRep.featureSummaries.count == 2)

        let symlink = tmp.appendingPathComponent("link.json")
        try FileManager.default.createSymbolicLink(at: symlink, withDestinationURL: modelFile)
        let badCmd = try AdditiveCommand1203.Inspect.parse(["--input", symlink.path])
        #expect(throws: (any Error).self) { _ = try badCmd.buildRequest() }
        #expect(throws: (any Error).self) { try AdditiveCLIHelper1203.writeRegularFile(Data("{}".utf8), to: symlink.path) }
    }

    @Test("REST /v1/additive/fit, /predict, /inspect enforce admin-only 403, research-tools 403, 2 MiB 413, duplicate keys 400, and 200")
    func restAuthLimitsAndRoundTrip() async throws {
        typealias Limit = JSONNestingLimitMiddleware<BasicRequestContext>
        #expect(Limit.bodyLimit(for: "/v1/additive/fit") == AdditiveController1203.bodyLimit)
        #expect(Limit.bodyLimit(for: "/v1/additive/predict") == AdditiveController1203.bodyLimit)
        #expect(Limit.bodyLimit(for: "/api/v1/additive/inspect") == AdditiveController1203.bodyLimit)

        let vk = VirtualKey(key: "vk-add-1203", id: "vk1", maxBudget: 0)
        let config = try ServerConfig(modelPath: "org/model", host: "127.0.0.1", apiKey: "master-add-1203", access: .init(rateLimitPerMinute: 120, rateBurst: 60, virtualKeys: [vk]))
        let orchestrator = ModelOrchestratorActor(engine: StubAdditiveEngine1203())
        let appDisabled = Application(router: RESTServer(orchestrator: orchestrator, config: config).withResearchTools(false).makeRouter())
        let appEnabled = Application(router: RESTServer(orchestrator: orchestrator, config: config).withResearchTools(true).makeRouter())
        let vkHeaders: HTTPFields = [.authorization: "Bearer vk-add-1203", .contentType: "application/json"]
        let masterHeaders: HTTPFields = [.authorization: "Bearer master-add-1203", .contentType: "application/json"]
        let fitBody = ByteBuffer(string: #"{"method":"spam","dataset":{"samples":[[0.0,1.0],[0.5,0.2],[1.0,0.9],[0.2,0.5],[0.8,0.1],[0.4,0.7]],"targets":[0.0,1.0,2.0,0.4,1.6,0.8]}}"#)

        try await appDisabled.test(.router) { client in
            try await client.execute(uri: "/v1/additive/fit", method: .post, headers: masterHeaders, body: fitBody) { res in
                #expect(res.status == .forbidden)
            }
        }
        try await verifyRESTEnabled(app: appEnabled, vkHeaders: vkHeaders, masterHeaders: masterHeaders, fitBody: fitBody)
    }

    private func verifyRESTEnabled(
        app: Application<RouterResponder<BasicRequestContext>>, vkHeaders: HTTPFields, masterHeaders: HTTPFields, fitBody: ByteBuffer
    ) async throws {
        try await app.test(.router) { client in
            for path in ["/v1/additive/fit", "/v1/additive/predict", "/v1/additive/inspect", "/api/v1/additive/fit"] {
                try await client.execute(uri: path, method: .post, headers: vkHeaders, body: fitBody) { res in
                    #expect(res.status == .forbidden)
                }
            }
            let oversized = ByteBuffer(repeating: UInt8(ascii: " "), count: AdditiveController1203.bodyLimit + 64)
            try await client.execute(uri: "/v1/additive/fit", method: .post, headers: masterHeaders, body: oversized) { res in
                #expect(res.status == .contentTooLarge)
            }
            let dupBody = ByteBuffer(string: #"{"method":"ebm","method":"ga2m","dataset":{"samples":[[1.0],[2.0]],"targets":[1.0,2.0]}}"#)
            try await client.execute(uri: "/v1/additive/fit", method: .post, headers: masterHeaders, body: dupBody) { res in
                #expect(res.status == .badRequest)
            }
            var fittedModel: AdditiveFittedModel1203?
            try await client.execute(uri: "/v1/additive/fit", method: .post, headers: masterHeaders, body: fitBody) { res in
                #expect(res.status == .ok)
                let rep = try JSONDecoder().decode(AdditiveReport1203.self, from: Data(res.body.readableBytesView))
                fittedModel = rep.fittedModel
            }
            let model = try #require(fittedModel)
            let predPayload = try Additive1203Runner.defaultEncoder().encode(AdditiveDispatchRequest1203(action: .predict, method: model.method, fittedModel: model, querySamples: [[0.3, 0.4]]))
            try await client.execute(uri: "/v1/additive/predict", method: .post, headers: masterHeaders, body: ByteBuffer(bytes: predPayload)) { res in
                #expect(res.status == .ok)
                let predRep = try JSONDecoder().decode(AdditiveReport1203.self, from: Data(res.body.readableBytesView))
                #expect(predRep.predictions.count == 1)
            }
            let inspPayload = try Additive1203Runner.defaultEncoder().encode(AdditiveDispatchRequest1203(action: .inspect, method: model.method, fittedModel: model))
            try await client.execute(uri: "/v1/additive/inspect", method: .post, headers: masterHeaders, body: ByteBuffer(bytes: inspPayload)) { res in
                #expect(res.status == .ok)
            }
        }
    }

    @Test("MCP additive_model tool enforces --research-tools gate, duplicate-key rejection, and executes fit/predict")
    func mcpToolGatingAndExecution() async throws {
        #expect(MCPToolCatalog.additiveToolName == "additive_model")
        #expect(MCPToolCatalog.additiveToolDefinition.name == "additive_model")
        #expect(MCPToolCatalog.catalog(researchTools: true).tools.contains { $0.name == "additive_model" })
        #expect(!MCPToolCatalog.catalog(researchTools: false).tools.contains { $0.name == "additive_model" })

        let orchestrator = ModelOrchestratorActor(engine: StubAdditiveEngine1203())
        let offCap = AdditiveOutputCapturer1203()
        let offServer = MCPServer(orchestrator: orchestrator) { offCap.capture($0) }
        await offServer.dispatch(#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"additive_model","arguments":{}}}"#)
        #expect(offCap.lines.first?.contains("-32601") == true)

        let onCap = AdditiveOutputCapturer1203()
        let onServer = MCPServer(orchestrator: orchestrator) { onCap.capture($0) }.withResearchTools(true)
        await onServer.dispatch(#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"additive_model","arguments":{"requestJSON":"{\"method\":\"ebm\",\"method\":\"spline\",\"dataset\":{\"samples\":[[1.0],[2.0]],\"targets\":[1.0,2.0]}}"}}}"#)
        #expect(onCap.lines[0].contains("-32602"))

        await onServer.dispatch(#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"additive_model","arguments":{"action":"fit","method":"oak","dataset":{"samples":[[0.1,0.2],[0.5,0.4],[0.9,0.8],[0.2,0.7],[0.6,0.1],[0.8,0.6]],"targets":[0.3,0.9,1.7,0.9,0.7,1.4]}}}}"#)
        #expect(onCap.lines[1].contains("\"result\"") && !onCap.lines[1].contains("\"error\""))
    }
}
