import BasaltCore
import BasaltHarness
import Darwin
import Foundation
import HTTPTypes
import Hummingbird

package struct TrainingValuationHTTPPayload: Sendable, Codable {
    package var method: DataValuationMethod = .inRunShapley
    package var importanceMethod: GlobalImportanceMethod?
    package var datasetPath: String?
    package var validationPath: String?
    package var samples: [String]?
    package var validationSamples: [String]?
    package var pairs: [PreferencePair]?
    package var validationPairs: [PreferencePair]?
    package var game: InlineCoalitionGameSpec?
    package var validationFraction: Double = 0.2
    package var pruneBottomFraction: Double = 0.0
    package var betaAlpha: Double = 4.0
    package var betaBeta: Double = 1.0
    package var iterations: Int = 1
    package var learningRate: Float = 1e-4
    package var maxSeqLen: Int = 512
    package var budget: Int = 128
    package var paired: Bool = true
    package var confidenceLevel: Double = 0.95
    package var seed: UInt64 = 42
    package var outputPath: String?
    package var topK: Int?

    enum CodingKeys: String, CodingKey {
        case method, importanceMethod, datasetPath, validationPath, samples, validationSamples
        case pairs, validationPairs, game, validationFraction, pruneBottomFraction
        case betaAlpha, betaBeta, iterations, learningRate, maxSeqLen, budget, paired
        case confidenceLevel, seed, outputPath, topK
    }

    package init() {}

    package init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        method = try c.decodeIfPresent(DataValuationMethod.self, forKey: .method) ?? .inRunShapley
        importanceMethod = try c.decodeIfPresent(GlobalImportanceMethod.self, forKey: .importanceMethod)
        datasetPath = try c.decodeIfPresent(String.self, forKey: .datasetPath)
        validationPath = try c.decodeIfPresent(String.self, forKey: .validationPath)
        samples = try c.decodeIfPresent([String].self, forKey: .samples)
        validationSamples = try c.decodeIfPresent([String].self, forKey: .validationSamples)
        pairs = try c.decodeIfPresent([PreferencePair].self, forKey: .pairs)
        validationPairs = try c.decodeIfPresent([PreferencePair].self, forKey: .validationPairs)
        game = try c.decodeIfPresent(InlineCoalitionGameSpec.self, forKey: .game)
        validationFraction = try c.decodeIfPresent(Double.self, forKey: .validationFraction) ?? 0.2
        pruneBottomFraction = try c.decodeIfPresent(Double.self, forKey: .pruneBottomFraction) ?? 0.0
        betaAlpha = try c.decodeIfPresent(Double.self, forKey: .betaAlpha) ?? 4.0
        betaBeta = try c.decodeIfPresent(Double.self, forKey: .betaBeta) ?? 1.0
        iterations = try c.decodeIfPresent(Int.self, forKey: .iterations) ?? 1
        learningRate = try c.decodeIfPresent(Float.self, forKey: .learningRate) ?? 1e-4
        maxSeqLen = try c.decodeIfPresent(Int.self, forKey: .maxSeqLen) ?? 512
        budget = try c.decodeIfPresent(Int.self, forKey: .budget) ?? 128
        paired = try c.decodeIfPresent(Bool.self, forKey: .paired) ?? true
        confidenceLevel = try c.decodeIfPresent(Double.self, forKey: .confidenceLevel) ?? 0.95
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 42
        outputPath = try c.decodeIfPresent(String.self, forKey: .outputPath)
        topK = try c.decodeIfPresent(Int.self, forKey: .topK)
    }

    func toValuationRequest() -> DataValuationRequest {
        var req = DataValuationRequest(
            method: method,
            pruneBottomFraction: pruneBottomFraction,
            validationFraction: validationFraction,
            betaAlpha: betaAlpha,
            betaBeta: betaBeta
        )
        req.datasetPath = datasetPath
        req.validationPath = validationPath
        req.samples = samples
        req.validationSamples = validationSamples
        req.pairs = pairs
        req.validationPairs = validationPairs
        req.game = game
        req.iterations = iterations
        req.learningRate = learningRate
        req.maxSeqLen = maxSeqLen
        req.seed = seed
        req.outputPath = outputPath
        req.topK = topK
        return req
    }
}

package enum TrainingValuationPathGuard {
    package static func defaultAllowedRoots(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        currentDirectory: String = FileManager.default.currentDirectoryPath
    ) -> [URL] {
        HarnessLoader.allowedRoots(environment: environment, currentDirectory: currentDirectory)
            + DataValuationFileReader.configuredRoots(environment: environment)
    }

    package static func validateInputPath(_ rawPath: String, allowedRoots: [URL]) throws(BasaltError) -> String {
        try DataValuationFileReader.readRegularFile(at: rawPath, allowedRoots: allowedRoots).path
    }

    package static func validateOutputPath(_ rawPath: String, allowedRoots: [URL]) throws(BasaltError) -> String {
        guard !allowedRoots.isEmpty else {
            throw .invalidRequestStructure(details: "data_valuation: outputPath denied because no allowed roots are configured")
        }
        let expanded = (rawPath as NSString).expandingTildeInPath
        guard !expanded.isEmpty, !expanded.contains("\0") else {
            throw .invalidRequestStructure(details: "data_valuation: outputPath cannot be empty")
        }
        let dest = URL(fileURLWithPath: expanded).standardizedFileURL
        var st = stat()
        if Darwin.lstat(dest.path, &st) == 0, (st.st_mode & S_IFMT) == S_IFLNK {
            throw .invalidRequestStructure(details: "data_valuation: outputPath cannot be a symbolic link")
        }
        let canonicalRoots = allowedRoots.map { $0.resolvingSymlinksInPath().standardizedFileURL.path }
        let resolvedParent = dest.deletingLastPathComponent().resolvingSymlinksInPath().standardizedFileURL.path
        let candidate = URL(fileURLWithPath: resolvedParent).appending(component: dest.lastPathComponent).standardizedFileURL.path
        guard DataValuationFileReader.isContained(candidate, in: canonicalRoots) else {
            throw .invalidRequestStructure(details: "data_valuation: outputPath must reside inside an allowed root")
        }
        return candidate
    }
}

struct TrainingValuationController: Sendable {
    static let bodyLimit = 2 * 1024 * 1024
    static let routePath = "/v1/training/data-valuation"

    let orchestrator: any ModelOrchestrating
    var researchTools: Bool = false
    var toolFilter: MCPToolFilter = .standard
    var allowedRoots: [URL]? = nil

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/training/data-valuation", use: dataValuation)
    }

    @Sendable
    func dataValuation(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows("data_valuation", researchTools: researchTools) else {
            return XrayController.researchDisabledResponse(tool: "data_valuation")
        }
        let buffer: ByteBuffer
        do {
            buffer = try await request.body.collect(upTo: Self.bodyLimit)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return ProviderErrorResponse.response(
                status: .contentTooLarge,
                message: "Request body exceeds \(Self.bodyLimit) byte limit.",
                path: Self.routePath
            )
        }
        let payload: TrainingValuationHTTPPayload
        do {
            payload = try JSONDecoder().decode(TrainingValuationHTTPPayload.self, from: Data(buffer.readableBytesView))
        } catch {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: "Invalid \(Self.routePath) body: \(error.localizedDescription)",
                error: error,
                shape: .openAI
            )
        }
        return await execute(payload)
    }

    private func execute(_ payload: TrainingValuationHTTPPayload) async -> Response {
        do {
            if let importanceMethod = payload.importanceMethod {
                guard let game = payload.game else {
                    throw BasaltError.invalidRequestStructure(details: "data_valuation: importanceMethod requires inline game")
                }
                let config = GlobalImportanceConfig(
                    method: importanceMethod,
                    budget: payload.budget,
                    paired: payload.paired,
                    seed: payload.seed,
                    confidenceLevel: payload.confidenceLevel,
                    topK: payload.topK
                )
                let report = try GlobalImportanceCore.evaluateInlineGame(game, config: config)
                return XrayController.jsonResponse(try Self.encodeJSON(report))
            }
            var req = payload.toValuationRequest()
            try req.validate()
            if req.game != nil {
                let report = try DataValuationCore.evaluateInlineGame(req)
                return XrayController.jsonResponse(try Self.encodeJSON(report))
            }
            let roots = allowedRoots ?? TrainingValuationPathGuard.defaultAllowedRoots()
            if let path = req.datasetPath {
                req.datasetPath = try TrainingValuationPathGuard.validateInputPath(path, allowedRoots: roots)
            }
            if let valPath = req.validationPath {
                req.validationPath = try TrainingValuationPathGuard.validateInputPath(valPath, allowedRoots: roots)
            }
            if let outPath = req.outputPath {
                req.outputPath = try TrainingValuationPathGuard.validateOutputPath(outPath, allowedRoots: roots)
            }
            let validated = req
            let report = try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runDataValuation(validated)
            }
            return XrayController.jsonResponse(try Self.encodeJSON(report))
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.routePath)
        }
    }

    private static func encodeJSON<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf",
            negativeInfinity: "-inf",
            nan: "nan"
        )
        return try encoder.encode(value)
    }
}
