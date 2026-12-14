#!/usr/bin/env swift
import Foundation

struct GateError: Error, CustomStringConvertible {
    let description: String
}

struct GateOptions {
    var models: [String] = [
        "kakoka/Slonik-27B-oQ4e-mtp",
        "mlx-community/Inkling-2-Mini-oQ4e-mtp",
        "mlx-community/gemma-4-12B-it-qat-4bit",
    ]
    var clusters = "1024,2048,4096"
    var probes = "8,16,32,64"
    var reductions = "rawRows,normalizedRows,innerProductAugmented"
    var decodeTokens = 128
    var configuration = "release"
    var assistantPath: String?
    var dryRun = false
}

struct ModelGateResult {
    let model: String
    let resolvedPath: String
    let exitCode: Int32
    let wallSeconds: Double
    let logPath: String
    let shareLine: String?
    let kc1Verdict: String
    let bestRecallLine: String?
    let kc3Line: String?
    let skipReason: String?
}

let usage = """
    Usage:
      swift scripts/bench_clustered_head_gate.swift [options]

    Runs ClusteredOutputHeadRealModelTests (#937 Gate C) sequentially per cached model:
      - Kill criterion 1: output projection share of an MTP draft step (< 15% -> NO-GO)
      - Kill criterion 2: exact top-1 and top-8 recall vs clusters K and probes P
      - Kill criterion 3: draft acceptance rate, end-to-end decode tok/s, and lossless check

    Options:
      --models LIST         comma-separated HF repo ids or local snapshot paths
      --clusters LIST       cluster counts K (default: 1024,2048,4096)
      --probes LIST         probe counts P (default: 8,16,32,64)
      --reductions LIST     reductions (default: rawRows,normalizedRows,innerProductAugmented)
      --decode-tokens N     tokens decoded for kill criterion 3 (default: 128)
      --configuration CFG   swift test build configuration: release or debug (default: release)
      --assistant PATH      explicit Gemma 4 assistant repo id or snapshot path
      --dry-run             resolve cached models and print planned commands without running
      -h, --help            show this help
    """

func parseOptions(_ arguments: [String]) throws -> GateOptions? {
    var options = GateOptions()
    var index = 1
    while index < arguments.count {
        let arg = arguments[index]
        switch arg {
        case "-h", "--help":
            return nil
        case "--dry-run":
            options.dryRun = true
        case "--models":
            index += 1
            let list = try requireValue(arguments, index, flag: arg)
                .split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
            guard !list.isEmpty else { throw GateError(description: "--models cannot be empty") }
            options.models = list
        case "--clusters":
            index += 1
            options.clusters = try requireValue(arguments, index, flag: arg)
        case "--probes":
            index += 1
            options.probes = try requireValue(arguments, index, flag: arg)
        case "--reductions":
            index += 1
            options.reductions = try requireValue(arguments, index, flag: arg)
        case "--decode-tokens":
            index += 1
            let raw = try requireValue(arguments, index, flag: arg)
            guard let count = Int(raw), count >= 16 else {
                throw GateError(description: "--decode-tokens must be an integer >= 16")
            }
            options.decodeTokens = count
        case "--configuration":
            index += 1
            let cfg = try requireValue(arguments, index, flag: arg)
            guard cfg == "release" || cfg == "debug" else {
                throw GateError(description: "--configuration must be release or debug")
            }
            options.configuration = cfg
        case "--assistant":
            index += 1
            options.assistantPath = try requireValue(arguments, index, flag: arg)
        default:
            throw GateError(description: "unknown option: \(arg)")
        }
        index += 1
    }
    return options
}

func requireValue(_ args: [String], _ index: Int, flag: String) throws -> String {
    guard index < args.count else { throw GateError(description: "\(flag) requires a value") }
    return args[index]
}

func resolveModelDirectory(_ identifier: String) -> String? {
    let fm = FileManager.default
    var isDir: ObjCBool = false
    if fm.fileExists(atPath: identifier, isDirectory: &isDir), isDir.boolValue {
        return URL(fileURLWithPath: identifier).standardizedFileURL.path
    }
    let home = fm.homeDirectoryForCurrentUser
    let cacheDir = home.appending(path: ".cache/huggingface/hub/models--\(identifier.replacingOccurrences(of: "/", with: "--"))")
    let refsMain = cacheDir.appending(path: "refs/main")
    if let rev = try? String(contentsOf: refsMain, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines),
       !rev.isEmpty {
        let candidate = cacheDir.appending(path: "snapshots/\(rev)")
        if fm.fileExists(atPath: candidate.appending(path: "config.json").path) {
            return candidate.path
        }
    }
    let snapshotsDir = cacheDir.appending(path: "snapshots")
    guard let entries = try? fm.contentsOfDirectory(atPath: snapshotsDir.path) else { return nil }
    for entry in entries.sorted().reversed() {
        let candidate = snapshotsDir.appending(path: entry)
        if fm.fileExists(atPath: candidate.appending(path: "config.json").path) {
            return candidate.path
        }
    }
    return nil
}

func sanitizedTag(_ model: String) -> String {
    model.map { ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") ? $0 : "_" }
        .reduce(into: "") { $0.append($1) }
}

func buildEnvironment(resolvedPath: String, options: GateOptions) -> [String: String] {
    var env = ProcessInfo.processInfo.environment
    env["BASALT_E2E"] = "1"
    env["BASALT_E2E_CLUSTERED_HEAD_MODEL_PATH"] = resolvedPath
    env["BASALT_E2E_CLUSTERED_HEAD_CLUSTERS"] = options.clusters
    env["BASALT_E2E_CLUSTERED_HEAD_PROBES"] = options.probes
    env["BASALT_E2E_CLUSTERED_HEAD_REDUCTIONS"] = options.reductions
    env["BASALT_E2E_CLUSTERED_HEAD_DECODE_TOKENS"] = String(options.decodeTokens)
    if let assistantPath = options.assistantPath {
        env["BASALT_E2E_CLUSTERED_HEAD_ASSISTANT_PATH"] = assistantPath
    }
    return env
}

func parseMetrics(from logText: String) -> (share: String?, verdict: String, bestRecall: String?, kc3: String?, skip: String?) {
    var share: String?
    var verdict = "UNKNOWN"
    var bestRecall: String?
    var bestTop1 = -1.0
    var kc3: String?
    var skip: String?
    for rawLine in logText.split(whereSeparator: \.isNewline) {
        let line = String(rawLine)
        if line.contains(" share vocabulary ") {
            share = line
            if line.contains("kc1_verdict NO-GO") { verdict = "NO-GO (< 15%)" }
            else if line.contains("kc1_verdict GO") { verdict = "GO (>= 15%)" }
        } else if line.contains(" recall clusters ") {
            if let range = line.range(of: "top-1 ") {
                let tail = line[range.upperBound...].prefix { $0.isNumber || $0 == "." }
                if let top1 = Double(tail), top1 >= bestTop1 {
                    bestTop1 = top1
                    bestRecall = line
                }
            }
        } else if line.contains(" kill-criterion-3 ") {
            kc3 = line
        } else if line.contains(" skip ") {
            skip = line
        }
    }
    return (share, verdict, bestRecall, kc3, skip)
}

func runModelGate(
    model: String,
    resolvedPath: String,
    options: GateOptions,
    repoRoot: String,
    stamp: String
) throws -> ModelGateResult {
    let logsDir = "\(repoRoot)/logs"
    try FileManager.default.createDirectory(atPath: logsDir, withIntermediateDirectories: true)
    let logPath = "\(logsDir)/clustered-head-gate-\(stamp)-\(sanitizedTag(model)).log"
    FileManager.default.createFile(atPath: logPath, contents: nil)
    let logURL = URL(fileURLWithPath: logPath)
    let logHandle = try FileHandle(forWritingTo: logURL)
    let process = Process()
    process.currentDirectoryURL = URL(fileURLWithPath: repoRoot)
    process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    process.arguments = [
        "swift", "test", "-c", options.configuration,
        "--filter", "ClusteredOutputHeadRealModelTests",
    ]
    process.environment = buildEnvironment(resolvedPath: resolvedPath, options: options)
    process.standardOutput = logHandle
    process.standardError = logHandle
    let start = Date()
    try process.run()
    process.waitUntilExit()
    try logHandle.close()
    let wall = Date().timeIntervalSince(start)
    let text = (try? String(contentsOf: logURL, encoding: .utf8)) ?? ""
    let parsed = parseMetrics(from: text)
    return ModelGateResult(
        model: model, resolvedPath: resolvedPath, exitCode: process.terminationStatus,
        wallSeconds: wall, logPath: logPath, shareLine: parsed.share, kc1Verdict: parsed.verdict,
        bestRecallLine: parsed.bestRecall, kc3Line: parsed.kc3, skipReason: parsed.skip)
}

func renderReport(_ results: [ModelGateResult], options: GateOptions) -> String {
    var lines = [
        "# Clustered Output Head (#937) Gate C Report",
        "",
        "- Configuration: `\(options.configuration)`",
        "- Sweep: clusters=`\(options.clusters)`, probes=`\(options.probes)`, reductions=`\(options.reductions)`, decode_tokens=`\(options.decodeTokens)`",
        "",
        "| Model | Exit | Wall (s) | KC1 Verdict | Log |",
        "|---|---:|---:|---|---|",
    ]
    for item in results {
        lines.append("| `\(item.model)` | \(item.exitCode) | \(String(format: "%.1f", item.wallSeconds)) | \(item.kc1Verdict) | `\(item.logPath)` |")
    }
    lines.append("")
    for item in results {
        lines.append("## `\(item.model)`")
        if let share = item.shareLine { lines.append("- KC1: `\(share)`") }
        if let recall = item.bestRecallLine { lines.append("- KC2 (best top-1): `\(recall)`") }
        if let kc3 = item.kc3Line { lines.append("- KC3: `\(kc3)`") }
        if let skip = item.skipReason { lines.append("- Skip: `\(skip)`") }
        lines.append("")
    }
    return lines.joined(separator: "\n")
}

func main() throws {
    guard let options = try parseOptions(CommandLine.arguments) else {
        print(usage)
        return
    }
    let repoRoot = FileManager.default.currentDirectoryPath
    let fmt = DateFormatter()
    fmt.dateFormat = "yyyyMMdd-HHmmss"
    let stamp = fmt.string(from: Date())
    var resolvedPairs: [(model: String, path: String)] = []
    for model in options.models {
        if let path = resolveModelDirectory(model) {
            resolvedPairs.append((model, path))
        } else {
            fputs("WARN: model not found in local cache or path: \(model)\n", stderr)
        }
    }
    guard !resolvedPairs.isEmpty else {
        throw GateError(description: "no requested models were found locally")
    }
    if options.dryRun {
        for pair in resolvedPairs {
            print("DRY-RUN \(pair.model) -> \(pair.path)")
            var envParts = [
                "BASALT_E2E=1",
                "BASALT_E2E_CLUSTERED_HEAD_MODEL_PATH=\"\(pair.path)\"",
                "BASALT_E2E_CLUSTERED_HEAD_CLUSTERS=\"\(options.clusters)\"",
                "BASALT_E2E_CLUSTERED_HEAD_PROBES=\"\(options.probes)\"",
                "BASALT_E2E_CLUSTERED_HEAD_REDUCTIONS=\"\(options.reductions)\"",
                "BASALT_E2E_CLUSTERED_HEAD_DECODE_TOKENS=\"\(options.decodeTokens)\"",
            ]
            if let assistantPath = options.assistantPath {
                envParts.append("BASALT_E2E_CLUSTERED_HEAD_ASSISTANT_PATH=\"\(assistantPath)\"")
            }
            print("  \(envParts.joined(separator: " ")) swift test -c \(options.configuration) --filter ClusteredOutputHeadRealModelTests")
        }
        return
    }
    var results: [ModelGateResult] = []
    for pair in resolvedPairs {
        print("Running #937 Gate C for \(pair.model) (\(pair.path))...")
        let result = try runModelGate(
            model: pair.model, resolvedPath: pair.path, options: options, repoRoot: repoRoot, stamp: stamp)
        print("Finished \(pair.model): exit=\(result.exitCode) kc1=\(result.kc1Verdict) wall=\(String(format: "%.1f", result.wallSeconds))s log=\(result.logPath)")
        results.append(result)
    }
    let report = renderReport(results, options: options)
    let reportPath = "\(repoRoot)/logs/clustered-head-gate-\(stamp).md"
    try report.write(toFile: reportPath, atomically: true, encoding: .utf8)
    print(report)
    print("Report written to \(reportPath)")
    if results.contains(where: { $0.exitCode != 0 }) {
        exit(1)
    }
}

do {
    try main()
} catch {
    fputs("ERROR: \(error)\n", stderr)
    exit(2)
}
