import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltInference
import BasaltWSC
import Foundation
import Tokenizers

extension WSCCommand {
    struct TrainAdapter: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "train-adapter",
            abstract: "Co-train an experimental Mode B residual bottleneck adapter over a frozen .bwst archive (#1038)"
        )

        @Option(name: .long, help: "Frozen .bwst domain archive path")
        var wsc: String

        @Option(name: .long, help: "Domain training corpus directory or file (.txt, .md, .jsonl, .u32, .tokens, .bin)")
        var corpus: String

        @Option(name: .long, help: "Model directory or cached Hugging Face repository ID")
        var model: String

        @Option(name: .long, help: "Output directory for the saved wsc_residual adapter")
        var out: String

        @Option(name: .customLong("replay-corpus"), help: "Optional general replay corpus directory or file")
        var replayCorpus: String?

        @Option(name: .customLong("eval-corpus"), help: "Optional held-out evaluation corpus directory or file")
        var evalCorpus: String?

        @Option(name: .customLong("replay-fraction"), help: "General replay batch fraction in [0, 1) (default: 0.15)")
        var replayFraction: Float = 0.15

        @Option(name: .customLong("table-dropout"), help: "Per-token .bwst table dropout probability in [0, 1] (default: 0.3)")
        var tableDropout: Float = 0.3

        @Option(name: .customLong("bottleneck-dim"), help: "Residual MLP bottleneck width (default: 1024)")
        var bottleneckDim: Int = 1024

        @Option(name: .customLong("top-k"), help: "Maximum pooled continuations per position (default: 8)")
        var topK: Int = 8

        @Option(name: .customLong("n0"), help: "Context count smoothing constant N0 (default: 100)")
        var n0: Float = WSCFusionConfig.defaultN0

        @Option(name: .long, help: "Training optimizer steps (default: 50)")
        var iterations: Int = 50

        @Option(name: .customLong("batch-size"), help: "Sequences per step (default: 2)")
        var batchSize: Int = 2

        @Option(name: .customLong("learning-rate"), help: "AdamW learning rate (default: 1e-4)")
        var learningRate: Float = 1e-4

        @Option(name: .customLong("max-seq-len"), help: "Maximum sequence length (default: 256)")
        var maxSeqLen: Int = 256

        @Option(name: .long, help: "Deterministic SplitMix64 seed (default: 42)")
        var seed: UInt64 = 42

        @Flag(name: .long, help: "Print machine-readable JSON training result")
        var json: Bool = false

        func buildTrainConfig() throws -> WSCModeBTrainConfig {
            let residual = WSCResidualConfig(
                bottleneckDim: bottleneckDim,
                tableDropout: tableDropout,
                replayFraction: replayFraction,
                n0: n0,
                topK: topK
            )
            let config = WSCModeBTrainConfig(
                residualConfig: residual,
                iterations: iterations,
                batchSize: batchSize,
                learningRate: learningRate,
                maxSeqLen: maxSeqLen,
                seed: seed
            )
            do {
                try config.validate()
            } catch {
                throw ValidationError(error.localizedDescription)
            }
            return config
        }

        func validate() throws {
            _ = try buildTrainConfig()
            let expandedWSC = (wsc as NSString).expandingTildeInPath
            guard FileManager.default.fileExists(atPath: expandedWSC) else {
                throw ValidationError("--wsc archive does not exist at \(expandedWSC)")
            }
        }
    }
}

extension WSCCommand.TrainAdapter {
    mutating func run() async throws {
        let config = try buildTrainConfig()
        let modelDir = try AuditVocabSubcommand.resolveModelDirectory(model)
        let (tokSHA, _) = try WSCCommand.Compile.inspectTokenizer(in: modelDir)
        let tokenizer = try await loadCorpusTokenizerIfNeeded(modelDir: modelDir)
        let domainSeqs = try Self.loadCorpusSequences(
            at: (corpus as NSString).expandingTildeInPath,
            tokenizer: tokenizer,
            maxLength: maxSeqLen + 1
        )
        let replaySeqs = try replayCorpus.map {
            try Self.loadCorpusSequences(
                at: ($0 as NSString).expandingTildeInPath,
                tokenizer: tokenizer,
                maxLength: maxSeqLen + 1
            )
        } ?? []
        let evalSeqs = try evalCorpus.map {
            try Self.loadCorpusSequences(
                at: ($0 as NSString).expandingTildeInPath,
                tokenizer: tokenizer,
                maxLength: maxSeqLen + 1
            )
        } ?? []
        let bwstURL = URL(fileURLWithPath: (wsc as NSString).expandingTildeInPath)
        let outURL = URL(fileURLWithPath: (out as NSString).expandingTildeInPath)
        let result = try await GPULock.withLock(timeout: .seconds(300)) {
            var engineConfig = EngineConfiguration.standard
            engineConfig.promptCacheBytes = 0
            let engine = MLXInferenceEngine(engineConfig)
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelDir.path)
            return try await engine.trainWSCModeBAdapter(
                bwstURL: bwstURL,
                corpus: WSCModeBCorpus(domain: domainSeqs, replay: replaySeqs, eval: evalSeqs),
                config: config,
                saveTo: outURL,
                expectedTokenizerSHA256: tokSHA
            )
        }
        if json {
            try Self.printJSON(result)
        } else {
            Self.printSummary(result, outputURL: outURL)
        }
    }

    private func loadCorpusTokenizerIfNeeded(modelDir: URL) async throws -> (any Tokenizers.Tokenizer)? {
        var paths = [(corpus as NSString).expandingTildeInPath]
        if let replayCorpus { paths.append((replayCorpus as NSString).expandingTildeInPath) }
        if let evalCorpus { paths.append((evalCorpus as NSString).expandingTildeInPath) }
        var needsText = false
        for path in paths {
            let files = try WSCCommand.Compile.collectCorpusFiles(at: URL(fileURLWithPath: path))
            if files.contains(where: { !WSCCommand.Compile.isBinaryTokenFile($0) }) {
                needsText = true
                break
            }
        }
        guard needsText else { return nil }
        return try await MLXInferenceEngine.upstreamTokenizer(at: modelDir)
    }
}

extension WSCCommand.TrainAdapter {
    static func loadCorpusSequences(
        at path: String,
        tokenizer: (any Tokenizers.Tokenizer)?,
        maxLength: Int
    ) throws -> [[Int32]] {
        let files = try WSCCommand.Compile.collectCorpusFiles(at: URL(fileURLWithPath: path))
        var sequences: [[Int32]] = []
        for url in files {
            if WSCCommand.Compile.isBinaryTokenFile(url) {
                try appendBinarySequences(from: url, maxLength: maxLength, into: &sequences)
                continue
            }
            guard let tokenizer else {
                throw ValidationError("Tokenizer required to encode text corpus file \(url.lastPathComponent)")
            }
            let isJSONL = url.pathExtension.lowercased() == "jsonl"
            try WSCCommand.Compile.streamLines(at: url) { lineBytes throws(BWSTError) in
                let rawLine = String(decoding: lineBytes, as: UTF8.self)
                guard let lineText = WSCCommand.Compile.extractLineText(rawLine, isJSONL: isJSONL) else { return }
                let encoded = tokenizer.encode(text: lineText, addSpecialTokens: false).map { Int32($0) }
                appendChunked(encoded, maxLength: maxLength, into: &sequences)
            }
        }
        guard !sequences.isEmpty else {
            throw ValidationError("No usable sequences with >=2 tokens found under \(path)")
        }
        return sequences
    }

    private static func appendBinarySequences(
        from url: URL,
        maxLength: Int,
        into sequences: inout [[Int32]]
    ) throws(BWSTError) {
        var reader = try BinaryFileReader(opening: url.path)
        var byteBuf: [UInt8] = []
        var carry: [UInt8] = []
        var tokenBuf: [UInt32] = []
        var current: [Int32] = []
        do {
            while true {
                let n = try reader.readAvailable(into: &byteBuf, upTo: 65_536)
                if n == 0 { break }
                carry.append(contentsOf: byteBuf[0 ..< n])
                let aligned = (carry.count / 4) * 4
                if aligned > 0 {
                    WSCCommand.Compile.unpackLittleEndianTokens(from: carry, alignedCount: aligned, into: &tokenBuf)
                    carry.removeFirst(aligned)
                    for id in tokenBuf {
                        current.append(Int32(truncatingIfNeeded: id))
                        if current.count >= maxLength {
                            sequences.append(current)
                            current.removeAll(keepingCapacity: true)
                        }
                    }
                }
            }
            reader.close()
        } catch {
            reader.close()
            throw error
        }
        if current.count >= 2 { sequences.append(current) }
    }

    private static func appendChunked(
        _ tokens: [Int32],
        maxLength: Int,
        into sequences: inout [[Int32]]
    ) {
        guard tokens.count >= 2 else { return }
        var start = 0
        while start + 1 < tokens.count {
            let end = min(tokens.count, start + maxLength)
            if end - start >= 2 {
                sequences.append(Array(tokens[start ..< end]))
            }
            start = end
        }
    }

    private static func printSummary(_ result: WSCModeBTrainResult, outputURL: URL) {
        print("Saved wsc_residual adapter: \(outputURL.path)")
        print("  Embed layer:  \(result.embedPath)")
        print("  Steps:        \(result.stepsRun)")
        print("  Final loss:   \(String(format: "%.4f", result.finalLoss))")
        print("  Gate:         \(result.initialGateValue) -> \(result.finalGateValue)")
        print("  Mix rows:     domain=\(result.domainRowsUsed), replay=\(result.replayRowsUsed)")
        if let initEval = result.initialEvalLoss, let finalEval = result.finalEvalLoss {
            print("  Eval loss:    \(String(format: "%.4f", initEval)) -> \(String(format: "%.4f", finalEval))")
        }
        if let emptyEval = result.finalEmptyTableEvalLoss {
            print("  Empty table:  \(String(format: "%.4f", emptyEval))")
        }
    }

    private static func printJSON(_ result: WSCModeBTrainResult) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(result)
        print(String(decoding: data, as: UTF8.self))
    }
}
