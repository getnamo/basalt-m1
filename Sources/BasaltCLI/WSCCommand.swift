import ArgumentParser
import BasaltCore
import BasaltInference
import BasaltWSC
import CryptoKit
import Foundation
import Tokenizers

struct WSCCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "wsc",
        abstract: "BasaltWSC streaming n-gram table compiler and utilities",
        subcommands: [Compile.self, TrainAdapter.self]
    )

    struct Compile: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "compile",
            abstract: "Compile a tokenized or text corpus into a 16 KiB-aligned .bwst file"
        )

        @Option(name: .long, help: "Input corpus directory or file (.txt, .md, .jsonl, .u32, .tokens, .bin)")
        var corpus: String

        @Option(name: .long, help: "Model directory or cached Hugging Face repository ID")
        var model: String

        @Option(name: .long, help: "Output .bwst file path")
        var out: String

        @Option(name: .customLong("top-k"), help: "Top-K continuations retained per context (8, 16, or 32)")
        var topK: Int = 8

        @Option(name: .customLong("min-count"), help: "Minimum corpus count c_min before pruning")
        var minCount: UInt32 = 3

        @Option(name: .customLong("memory-budget-mb"), help: "Working RAM budget in MiB for external merge-sort")
        var memoryBudgetMB: Int = 2048

        @Option(name: .customLong("min-n"), help: "Minimum n-gram order in 2...8")
        var minN: Int = 2

        @Option(name: .customLong("max-n"), help: "Maximum n-gram order in 2...8")
        var maxN: Int = 8

        @Flag(name: .long, help: "Emit fixed-width K-slot payloads instead of variable-length records")
        var fixedLength: Bool = false

        @Flag(name: .long, help: "Output summary metrics in JSON")
        var json: Bool = false

        func validate() throws {
            guard minN >= 2, maxN >= minN, maxN <= 8 else {
                throw ValidationError("--min-n and --max-n must satisfy 2 <= min-n <= max-n <= 8")
            }
            guard BWSTFormat.validTopKValues.contains(topK) else {
                throw ValidationError("--top-k must be 8, 16, or 32")
            }
            guard minCount >= 1 else {
                throw ValidationError("--min-count must be >= 1")
            }
            guard memoryBudgetMB >= 1 else {
                throw ValidationError("--memory-budget-mb must be >= 1")
            }
        }

        mutating func run() async throws {
            let modelDir = try AuditVocabSubcommand.resolveModelDirectory(model)
            let (tokSHA, vocabSize) = try Self.inspectTokenizer(in: modelDir)
            let files = try Self.collectCorpusFiles(at: URL(fileURLWithPath: (corpus as NSString).expandingTildeInPath))
            let needsTextTokenizer = files.contains { !Self.isBinaryTokenFile($0) }
            let tokenizer: (any Tokenizers.Tokenizer)? = needsTextTokenizer
                ? try await MLXInferenceEngine.upstreamTokenizer(at: modelDir)
                : nil
            let config = try CorpusCompileConfiguration(
                tokenizerSHA256: tokSHA,
                vocabSize: vocabSize,
                orderRange: minN ... maxN,
                pruning: CorpusPruningPolicy(topK: topK, minCount: minCount, variableLengthPayload: !fixedLength),
                memoryBudget: .megabytes(memoryBudgetMB)
            )
            let outURL = URL(fileURLWithPath: (out as NSString).expandingTildeInPath)
            let report = try CorpusCompiler.compile(to: outURL, configuration: config) { stream throws(BWSTError) in
                for url in files {
                    try Self.ingestFile(url, tokenizer: tokenizer, into: &stream)
                }
            }
            if json {
                try Self.printJSON(report)
            } else {
                Self.printSummary(report, outputURL: outURL)
            }
        }
    }
}

extension WSCCommand.Compile {
    static func optionalTokenizerSHA256(forModelPath path: String) -> [UInt8]? {
        guard let modelDir = try? AuditVocabSubcommand.resolveModelDirectory(path) else { return nil }
        return try? inspectTokenizer(in: modelDir).0
    }

    static func inspectTokenizer(in modelDir: URL) throws -> ([UInt8], UInt32) {
        let candidates = ["tokenizer.json", "tokenizer.model", "tokenizer_config.json"]
        guard let digestBytes = candidates.lazy.compactMap({ name -> [UInt8]? in
            let url = modelDir.appending(path: name)
            guard let data = try? Data(contentsOf: url) else { return nil }
            return Array(SHA256.hash(data: data))
        }).first else {
            throw ValidationError("No tokenizer file found in \(modelDir.path)")
        }
        let vocabSize = try resolveVocabSize(in: modelDir)
        return (digestBytes, vocabSize)
    }

    private static func resolveVocabSize(in modelDir: URL) throws -> UInt32 {
        var maxCount = 0
        if let cfgData = try? Data(contentsOf: modelDir.appending(path: "config.json")),
           let cfg = try? JSONSerialization.jsonObject(with: cfgData) as? [String: Any] {
            let textCfg = cfg["text_config"] as? [String: Any]
            if let v = (cfg["vocab_size"] ?? textCfg?["vocab_size"]) as? Int {
                maxCount = max(maxCount, v)
            }
        }
        if let tokData = try? Data(contentsOf: modelDir.appending(path: "tokenizer.json")),
           let tok = try? JSONSerialization.jsonObject(with: tokData) as? [String: Any] {
            let modelDict = tok["model"] as? [String: Any]
            if let vocab = modelDict?["vocab"] as? [String: Any] { maxCount = max(maxCount, vocab.count) }
            if let vocabArr = modelDict?["vocab"] as? [Any] { maxCount = max(maxCount, vocabArr.count) }
            if let added = tok["added_tokens"] as? [[String: Any]] {
                for entry in added {
                    if let id = entry["id"] as? Int { maxCount = max(maxCount, id + 1) }
                }
            }
        }
        guard maxCount > 0 else {
            return BWSTFormat.maxVocabTokenID + 1
        }
        return UInt32(min(maxCount, Int(BWSTFormat.maxVocabTokenID) + 1))
    }

    static func collectCorpusFiles(at url: URL) throws -> [URL] {
        let resolvedRoot = url.resolvingSymlinksInPath()
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: resolvedRoot.path, isDirectory: &isDir) else {
            throw ValidationError("Corpus path does not exist: \(url.path)")
        }
        if !isDir.boolValue { return [url] }
        let allowedExtensions: Set<String> = ["txt", "md", "jsonl", "u32", "tokens", "bin"]
        guard let enumerator = FileManager.default.enumerator(
            at: resolvedRoot,
            includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey]
        ) else {
            throw ValidationError("Failed to enumerate corpus directory: \(url.path)")
        }
        var found: [URL] = []
        while let item = enumerator.nextObject() as? URL {
            let ext = item.pathExtension.lowercased()
            guard allowedExtensions.contains(ext) else { continue }
            let target = item.resolvingSymlinksInPath()
            let values = try? target.resourceValues(forKeys: [.isRegularFileKey])
            guard values?.isRegularFile == true else { continue }
            found.append(item)
        }
        guard !found.isEmpty else {
            throw ValidationError("No supported corpus files found under \(url.path)")
        }
        return found.sorted { $0.path < $1.path }
    }

    static func isBinaryTokenFile(_ url: URL) -> Bool {
        let ext = url.pathExtension.lowercased()
        return ext == "u32" || ext == "tokens" || ext == "bin"
    }
}

extension WSCCommand.Compile {
    private static func ingestFile(
        _ url: URL,
        tokenizer: (any Tokenizers.Tokenizer)?,
        into stream: inout TokenCorpusStream
    ) throws(BWSTError) {
        if isBinaryTokenFile(url) {
            try ingestBinaryTokens(url, into: &stream)
            return
        }
        guard let tokenizer else {
            throw .invalidConfiguration("Tokenizer not loaded for text corpus file \(url.lastPathComponent)")
        }
        let isJSONL = url.pathExtension.lowercased() == "jsonl"
        try streamLines(at: url) { lineBytes throws(BWSTError) in
            let rawLine = String(decoding: lineBytes, as: UTF8.self)
            guard let lineText = extractLineText(rawLine, isJSONL: isJSONL) else { return }
            let encoded = tokenizer.encode(text: lineText, addSpecialTokens: false)
            guard !encoded.isEmpty else { return }
            var tokenBuf: [UInt32] = []
            tokenBuf.reserveCapacity(encoded.count)
            for id in encoded {
                guard id >= 0 else { continue }
                tokenBuf.append(UInt32(truncatingIfNeeded: id))
            }
            try stream.appendDocument(tokenBuf.span)
        }
    }

    static func streamLines(
        at url: URL,
        handle: ([UInt8]) throws(BWSTError) -> Void
    ) throws(BWSTError) {
        var reader = try BinaryFileReader(opening: url.path)
        var chunkBuf: [UInt8] = []
        var lineBuf: [UInt8] = []
        while true {
            let n = try reader.readAvailable(into: &chunkBuf, upTo: 65_536)
            if n == 0 { break }
            for i in 0 ..< n {
                let byte = chunkBuf[i]
                if byte == 0x0A || byte == 0x0D {
                    if !lineBuf.isEmpty {
                        try handle(lineBuf)
                        lineBuf.removeAll(keepingCapacity: true)
                    }
                } else {
                    lineBuf.append(byte)
                }
            }
        }
        reader.close()
        if !lineBuf.isEmpty {
            try handle(lineBuf)
        }
    }

    private static func ingestBinaryTokens(_ url: URL, into stream: inout TokenCorpusStream) throws(BWSTError) {
        var reader = try BinaryFileReader(opening: url.path)
        var byteBuf: [UInt8] = []
        var carry: [UInt8] = []
        var tokenBuf: [UInt32] = []
        tokenBuf.reserveCapacity(16_384)
        while true {
            let n = try reader.readAvailable(into: &byteBuf, upTo: 65_536)
            if n == 0 { break }
            carry.append(contentsOf: byteBuf[0 ..< n])
            let alignedCount = (carry.count / 4) * 4
            if alignedCount > 0 {
                unpackLittleEndianTokens(from: carry, alignedCount: alignedCount, into: &tokenBuf)
                try stream.appendStreamChunk(tokenBuf.span)
                carry.removeFirst(alignedCount)
            }
        }
        reader.close()
        stream.endStreamDocument()
    }

    static func unpackLittleEndianTokens(
        from bytes: borrowing [UInt8],
        alignedCount: Int,
        into tokenBuf: inout [UInt32]
    ) {
        let span = RawSpan(elements: bytes.span).extracting(0 ..< alignedCount)
        tokenBuf.removeAll(keepingCapacity: true)
        var offset = 0
        while offset + 4 <= alignedCount {
            tokenBuf.append(BWSTByteCodec.loadLE(span, at: offset))
            offset += 4
        }
    }

    static func extractLineText(_ rawLine: String, isJSONL: Bool) -> String? {
        guard isJSONL else { return rawLine.isEmpty ? nil : rawLine }
        guard let data = rawLine.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let content = (obj["text"] ?? obj["content"]) as? String,
              !content.isEmpty
        else {
            return nil
        }
        return content
    }

    private static func printSummary(_ report: CorpusCompileReport, outputURL: URL) {
        print("Compiled .bwst: \(outputURL.path)")
        print("  Tokens:       \(report.totalTokens)")
        print("  Contexts:     \(report.contextCount)")
        print("  Continuations:\(report.continuationCount)")
        print("  MPHF:         \(report.mphfByteCount) bytes (\(String(format: "%.3f", report.mphfBitsPerKey)) bits/key)")
        print("  Output size:  \(report.outputByteCount) bytes")
        print("  Compression:  \(String(format: "%.2fx", report.compressionRatio)) (raw=\(report.rawTableByteCount) bytes)")
    }

    private static func printJSON(_ report: CorpusCompileReport) throws {
        struct JSONPayload: Encodable {
            let totalTokens: UInt64
            let contextCount: UInt64
            let continuationCount: UInt64
            let mphfByteCount: Int
            let mphfBitsPerKey: Double
            let outputByteCount: UInt64
            let rawTableByteCount: UInt64
            let compressionRatio: Double
            let tokenizerSHA256: String
        }
        let payload = JSONPayload(
            totalTokens: report.totalTokens,
            contextCount: report.contextCount,
            continuationCount: report.continuationCount,
            mphfByteCount: report.mphfByteCount,
            mphfBitsPerKey: report.mphfBitsPerKey,
            outputByteCount: report.outputByteCount,
            rawTableByteCount: report.rawTableByteCount,
            compressionRatio: report.compressionRatio,
            tokenizerSHA256: BWSTFormat.hexString(report.header.tokenizerSHA256)
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(payload)
        print(String(decoding: data, as: UTF8.self))
    }
}
