import ArgumentParser
import BasaltCore
import BasaltInference
import Darwin
import Foundation

extension VerifyCommand {
    struct Decontaminate: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "decontaminate",
            abstract: "Check candidate corpus against benchmark sets using adaptive n-grams and MinHash LSH"
        )

        @Option(name: .long, help: "Path to candidate JSONL or text corpus")
        var candidates: String

        @Option(name: .long, help: "Path to benchmark JSONL or text file")
        var benchmarks: String

        @Option(name: .customLong("max-contamination-pct"), help: "Maximum allowed contamination percentage in [0, 100]")
        var maxContaminationPct: Double = 0.0

        @Option(name: .customLong("min-letters"), help: "Minimum alphabetic letters per benchmark/candidate (default 10)")
        var minLetters: Int = 10

        @Option(name: .customLong("minhash-threshold"), help: "MinHash Jaccard threshold in (0, 1]")
        var minHashThreshold: Double = 0.8

        @Flag(name: .long, help: "Emit JSON report")
        var json: Bool = false

        func validate() throws {
            guard !candidates.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  !benchmarks.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("--candidates and --benchmarks must be non-empty")
            }
            guard maxContaminationPct.isFinite, (0.0 ... 100.0).contains(maxContaminationPct) else {
                throw ValidationError("--max-contamination-pct must be finite in 0...100")
            }
            guard minLetters >= 1 else { throw ValidationError("--min-letters must be >= 1") }
            guard minHashThreshold.isFinite, minHashThreshold > 0, minHashThreshold <= 1 else {
                throw ValidationError("--minhash-threshold must be finite in (0, 1]")
            }
        }

        mutating func run() async throws {
            let candidateData = try VerifyVaultCLIHelper.readRegularFile(at: candidates)
            let benchmarkData = try VerifyVaultCLIHelper.readRegularFile(at: benchmarks)
            let candidateDocs = VerifyVaultCLIHelper.parseDocuments(candidateData, prefix: "cand")
            let benchmarkDocs = VerifyVaultCLIHelper.parseDocuments(benchmarkData, prefix: "bench")
            var cfg = DecontaminationConfig()
            cfg.maxContaminationPct = maxContaminationPct
            cfg.minLetters = minLetters
            cfg.minHashSimilarityThreshold = minHashThreshold
            let index = try DecontaminationCore.buildIndex(benchmarks: benchmarkDocs, config: cfg)
            let report = try DecontaminationCore.evaluate(candidates: candidateDocs, index: index)
            if json {
                print(try VerifyVaultCLIHelper.encodeJSONString(report))
            } else {
                print("decontaminate: contaminated=\(report.contaminatedCandidateCount)/\(report.totalCandidates) pct=\(String(format: "%.2f", report.contaminationPct))% excluded_templates=\(report.excludedTemplateNgrams) passed=\(report.passed)")
            }
            if !report.passed { throw ExitCode.failure }
        }
    }

    struct Attest: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "attest",
            abstract: "Collect or verify SHA-256 run attestation manifest in a split-plane research vault"
        )

        @Option(name: .customLong("vault-root"), help: "Vault root directory strictly outside workspace")
        var vaultRoot: String

        @Option(name: .customLong("workspace-root"), help: "Workspace root directory")
        var workspaceRoot: String = FileManager.default.currentDirectoryPath

        @Option(name: .customLong("run-id"), help: "Run identifier for manifest creation")
        var runId: String?

        @Option(name: .long, help: "Optional compose YAML file path to attest")
        var compose: String?

        @Option(name: .customLong("model-dir"), help: "Optional model directory to hash weights and tokenizer")
        var modelDir: String?

        @Option(name: .customLong("model-id"), help: "Model identifier recorded in attestation manifest")
        var modelId: String = "unknown"

        @Option(name: .long, help: "Manifest filename inside vault root")
        var manifest: String = ResearchVaultIO.manifestFileName

        @Flag(name: .long, help: "Verify existing attestation manifest instead of writing a new one")
        var verify: Bool = false

        @Flag(name: .long, help: "Emit JSON output")
        var json: Bool = false

        mutating func run() async throws {
            let cfg = SplitPlaneVaultConfig(vaultRoot: vaultRoot, workspaceRoot: workspaceRoot)
            let vault = try ResearchVaultIO(config: cfg)
            let composeYAML = try compose.map { String(decoding: try VerifyVaultCLIHelper.readRegularFile(at: $0), as: UTF8.self) }
            let result: RunAttestationManifest
            if verify {
                result = try await vault.verifyAttestation(relativePath: manifest, composeYAML: composeYAML)
            } else {
                let resolvedRunId = runId?.trimmingCharacters(in: .whitespacesAndNewlines)
                let id = (resolvedRunId?.isEmpty == false) ? resolvedRunId! : "run-\(UUID().uuidString.prefix(8))"
                let req = VaultAttestationRequest(
                    runId: id,
                    composeYAML: composeYAML,
                    modelId: modelId,
                    modelDirectory: modelDir.map { URL(fileURLWithPath: $0) }
                )
                result = try await vault.collectAndWriteAttestation(req)
            }
            if json {
                print(try VerifyVaultCLIHelper.encodeJSONString(result))
            } else {
                print("attest: run=\(result.payload.runId) sha256=\(result.manifestSHA256) files=\(result.payload.datasetDigests.count)")
            }
        }
    }
}

private enum VerifyVaultCLIHelper {
    static let maxReadBytes: Int64 = 64 * 1024 * 1024

    static func readRegularFile(at rawPath: String) throws -> Data {
        let expanded = (rawPath as NSString).expandingTildeInPath
        guard !expanded.isEmpty, !expanded.contains("\0") else {
            throw ValidationError("invalid file path '\(rawPath)'")
        }
        let fd = Darwin.open(expanded, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else {
            let reason = errno == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(errno))
            throw ValidationError("cannot open '\(rawPath)': \(reason)")
        }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            _ = Darwin.close(fd)
            throw ValidationError("'\(rawPath)' must be a regular file")
        }
        guard st.st_size >= 0, st.st_size <= maxReadBytes else {
            _ = Darwin.close(fd)
            throw ValidationError("'\(rawPath)' exceeds \(maxReadBytes) byte limit")
        }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        return try handle.read(upToCount: Int(maxReadBytes) + 1) ?? Data()
    }

    static func parseDocuments(_ data: Data, prefix: String) -> [DecontaminationDocument] {
        let text = String(decoding: data, as: UTF8.self)
        var docs: [DecontaminationDocument] = []
        for (idx, line) in text.split(whereSeparator: \.isNewline).enumerated() {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            if trimmed.hasPrefix("{"),
               let obj = try? JSONSerialization.jsonObject(with: Data(trimmed.utf8)) as? [String: Any],
               let body = (obj["text"] as? String) ?? (obj["prompt"] as? String) ?? (obj["problem"] as? String) ?? (obj["question"] as? String) {
                let id = (obj["id"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? "\(prefix)-\(idx)"
                docs.append(DecontaminationDocument(id: id, text: body))
            } else {
                docs.append(DecontaminationDocument(id: "\(prefix)-\(idx)", text: trimmed))
            }
        }
        return docs
    }

    static func encodeJSONString<T: Encodable>(_ value: T) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        let data = try encoder.encode(value)
        return String(decoding: data, as: UTF8.self)
    }
}
