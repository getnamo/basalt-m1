import ArgumentParser
import BasaltCore
import BasaltInference
import BasaltWSC
import Foundation

struct WSCOptions: ParsableArguments {
    @Option(
        name: .customLong("wsc"),
        help: "Path to a compiled .bwst Weight-Space Compiler n-gram archive for entropy-gated Mode A logit fusion"
    )
    var path: String?

    @Option(
        name: .customLong("wsc-lambda-max"),
        help: "Maximum table fusion weight lambda_max in [0, 0.95] (default: 0.30)"
    )
    var lambdaMax: Float = WSCFusionConfig.defaultLambdaMax

    @Option(
        name: .customLong("wsc-h0"),
        help: "Entropy gate midpoint H_0 in nats (default: 2.0)"
    )
    var h0: Float = WSCFusionConfig.defaultH0

    @Option(
        name: .customLong("wsc-tau-h"),
        help: "Entropy gate temperature tau_H in nats, positive (default: 0.5)"
    )
    var tauH: Float = WSCFusionConfig.defaultTauH

    @Option(
        name: .customLong("wsc-n0"),
        help: "Context count smoothing constant N_0 >= 0 (default: 100)"
    )
    var n0: Float = WSCFusionConfig.defaultN0

    @Option(
        name: .customLong("wsc-timeout-ms"),
        help: "Non-blocking Tier-2 prefetch budget in milliseconds (default: 1.5)"
    )
    var timeoutMs: Double = WSCFusionConfig.defaultTimeoutMs

    @Flag(
        name: .customLong("wsc-in-thinking"),
        help: "Keep WSC Mode A logit fusion active inside <think> reasoning blocks (default: false)"
    )
    var inThinking: Bool = false

    func validate() throws {
        do {
            _ = try resolvedConfig(alwaysValidateParameters: true)
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    func resolvedConfig(alwaysValidateParameters: Bool = false) throws(BasaltError) -> WSCFusionConfig? {
        guard path != nil || alwaysValidateParameters else { return nil }
        let expanded = path.map { ($0 as NSString).expandingTildeInPath }
        var config = WSCFusionConfig(
            bwstPath: expanded,
            lambdaMax: lambdaMax,
            h0: h0,
            tauH: tauH,
            n0: n0,
            inThinking: inThinking)
        config.timeoutMs = timeoutMs
        try config.validate()
        return path == nil ? nil : config
    }

    func configure(_ configuration: inout EngineConfiguration, archive: (any WSCArchiveLookup)? = nil) throws(BasaltError) {
        configuration.wscFusion = try resolvedConfig()
        configuration.wscArchiveLookup = archive
    }
}

extension ServeCommand {
    typealias WSCLookupProvider = @Sendable (
        _ archiveURL: URL,
        _ modelPath: String,
        _ config: WSCFusionConfig
    ) async throws -> (any WSCArchiveLookup)?

    static let defaultWSCLookupProvider: WSCLookupProvider = { archiveURL, modelPath, config in
        guard FileManager.default.fileExists(atPath: archiveURL.path) else {
            throw BasaltError.invalidRequestStructure(details: "--wsc archive does not exist at \(archiveURL.path)")
        }
        let expectedTokSHA = WSCCommand.Compile.optionalTokenizerSHA256(forModelPath: modelPath)
        do {
            let archive = try BWSTArchive.open(
                url: archiveURL,
                expectedTokenizerSHA256: expectedTokSHA,
                validation: .full)
            let cacheConfig = WSCTieredCacheConfiguration(wscTimeoutMs: config.timeoutMs)
            return try WSCTieredCache(archive: archive, configuration: cacheConfig)
        } catch let error as BWSTError {
            throw BasaltError.invalidRequestStructure(
                details: "failed to open --wsc archive at \(archiveURL.path): \(error.localizedDescription)")
        }
    }

    func prepareWSC(
        for engine: MLXInferenceEngine,
        modelPath: String,
        provider: WSCLookupProvider = Self.defaultWSCLookupProvider
    ) async throws {
        guard let config = try wsc.resolvedConfig(), let path = config.bwstPath else { return }
        let url = URL(fileURLWithPath: path)
        let lookup = try await provider(url, modelPath, config)
        await engine.configureWSC(config, archive: lookup)
        if lookup != nil {
            let modeLabel = experimental.wscAdapter ? "WSC Mode A+B" : "WSC Mode A"
            log("\(modeLabel): \(bold(url.path)) (lambda_max=\(config.lambdaMax), H0=\(config.h0), tau_H=\(config.tauH), N0=\(config.n0), in_thinking=\(config.inThinking))")
        } else {
            log("\(yellow("[warn]")) --wsc \(url.path): archive lookup provider is not wired yet; continuing without WSC fusion")
        }
    }
}
