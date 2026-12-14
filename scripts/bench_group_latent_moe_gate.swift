#!/usr/bin/env swift
import Foundation

struct GateError: Error, CustomStringConvertible {
    let description: String
}

struct CmdOutput {
    let status: Int32
    let stdout: String
    let stderr: String
    let wallSeconds: Double
    let peakFootprintBytes: Int64?
}

struct S1Row {
    let model: String
    let arm: String
    let origBytes: Int64?
    let compBytes: Int64?
    let ratio: String
    let kl: Double
    let top1: Double
    let ppl: Double
    let tokPerSec: Double
    let peakMB: String
}

struct GateOptions {
    var models: [String] = [
        "mlx-community/gemma-4-26B-A4B-it-qat-4bit",
        "nvidia/Qwen3.6-35B-A3B-NVFP4-mlx",
    ]
    var phase: String = "all"
    var groups: [Int] = [1, 4, 8]
    var ratios: [Double] = [0.5, 0.7]
    var includeInputOnly = true
    var maxLayers: Int? = nil
    var evalBatches = 5
    var evalSeqLen = 1000
    var decodeTokens = 64
    var dryRun = false
}

let root = FileManager.default.currentDirectoryPath
let lockDir = "/private/tmp/basalt-gpu.lock"
let logDir = "\(root)/logs"
let stamp: String = {
    let fmt = DateFormatter()
    fmt.dateFormat = "yyyyMMdd-HHmmss"
    return fmt.string(from: Date())
}()
let logPath = "\(logDir)/grouplatent-gate-c-\(stamp).log"

func parseIntList(_ raw: String, flag: String) throws -> [Int] {
    let vals = raw.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }.filter { $0 > 0 }
    guard !vals.isEmpty else { throw GateError(description: "invalid \(flag)") }
    return vals
}

func parseDoubleList(_ raw: String, flag: String) throws -> [Double] {
    let vals = raw.split(separator: ",").compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }.filter { $0 > 0 && $0 <= 1.0 }
    guard !vals.isEmpty else { throw GateError(description: "invalid \(flag)") }
    return vals
}

func nextPositiveInt(_ args: [String], index: inout Int, flag: String, minVal: Int = 1) throws -> Int {
    index += 1
    guard index < args.count, let v = Int(args[index]), v >= minVal else {
        throw GateError(description: "invalid \(flag)")
    }
    return v
}

func nextValue(_ args: [String], index: inout Int, flag: String) throws -> String {
    index += 1
    guard index < args.count else { throw GateError(description: "\(flag) requires value") }
    return args[index]
}

func applyNumericOption(_ arg: String, args: [String], index: inout Int, opts: inout GateOptions) throws -> Bool {
    switch arg {
    case "--max-layers": opts.maxLayers = try nextPositiveInt(args, index: &index, flag: arg)
    case "--eval-batches": opts.evalBatches = try nextPositiveInt(args, index: &index, flag: arg)
    case "--eval-seq-len": opts.evalSeqLen = try nextPositiveInt(args, index: &index, flag: arg, minVal: 16)
    case "--decode-tokens": opts.decodeTokens = try nextPositiveInt(args, index: &index, flag: arg)
    default: return false
    }
    return true
}

func parseOptions(_ args: [String]) throws -> GateOptions {
    var opts = GateOptions()
    var i = 1
    while i < args.count {
        let arg = args[i]
        switch arg {
        case "--dry-run": opts.dryRun = true
        case "--no-input-only": opts.includeInputOnly = false
        case "--phase":
            let val = try nextValue(args, index: &i, flag: arg)
            guard ["s0", "s1", "all"].contains(val) else { throw GateError(description: "invalid --phase") }
            opts.phase = val
        case "--models":
            let raw = try nextValue(args, index: &i, flag: arg)
            opts.models = raw.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        case "--groups": opts.groups = try parseIntList(try nextValue(args, index: &i, flag: arg), flag: arg)
        case "--ratios": opts.ratios = try parseDoubleList(try nextValue(args, index: &i, flag: arg), flag: arg)
        default:
            if !(try applyNumericOption(arg, args: args, index: &i, opts: &opts)) {
                throw GateError(description: "unknown option: \(arg)")
            }
        }
        i += 1
    }
    return opts
}

func logLine(_ line: String) {
    let ts = ISO8601DateFormatter().string(from: Date())
    let entry = "[\(ts)] \(line)"
    print(entry)
    try? FileManager.default.createDirectory(atPath: logDir, withIntermediateDirectories: true)
    let data = Data((entry + "\n").utf8)
    if let handle = FileHandle(forWritingAtPath: logPath) {
        _ = try? handle.seekToEnd()
        try? handle.write(contentsOf: data)
        try? handle.close()
    } else {
        FileManager.default.createFile(atPath: logPath, contents: data)
    }
}

func runSync(_ exe: String, _ args: [String], env: [String: String]? = nil, measureRSS: Bool = false) throws -> CmdOutput {
    let start = Date()
    let tmpDir = FileManager.default.temporaryDirectory
    let outFile = tmpDir.appending(component: "gl644-out-\(UUID().uuidString).txt")
    let errFile = tmpDir.appending(component: "gl644-err-\(UUID().uuidString).txt")
    FileManager.default.createFile(atPath: outFile.path, contents: nil)
    FileManager.default.createFile(atPath: errFile.path, contents: nil)
    defer {
        try? FileManager.default.removeItem(at: outFile)
        try? FileManager.default.removeItem(at: errFile)
    }
    let outHandle = try FileHandle(forWritingTo: outFile)
    let errHandle = try FileHandle(forWritingTo: errFile)
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: measureRSS ? "/usr/bin/time" : exe)
    proc.arguments = measureRSS ? (["-l", exe] + args) : args
    var merged = ProcessInfo.processInfo.environment
    if let env { for (k, v) in env { merged[k] = v } }
    proc.environment = merged
    proc.standardOutput = outHandle
    proc.standardError = errHandle
    try proc.run()
    proc.waitUntilExit()
    try? outHandle.close()
    try? errHandle.close()
    let stdout = (try? String(contentsOf: outFile, encoding: .utf8)) ?? ""
    let stderr = (try? String(contentsOf: errFile, encoding: .utf8)) ?? ""
    return CmdOutput(
        status: proc.terminationStatus,
        stdout: stdout,
        stderr: stderr,
        wallSeconds: Date().timeIntervalSince(start),
        peakFootprintBytes: measureRSS ? parsePeakFootprint(stderr) : nil)
}

func parsePeakFootprint(_ stderr: String) -> Int64? {
    for line in stderr.split(whereSeparator: \.isNewline) {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        if trimmed.hasSuffix("peak memory footprint"),
           let first = trimmed.split(separator: " ").first,
           let bytes = Int64(first) {
            return bytes
        }
    }
    return nil
}

func formatMB(_ bytes: Int64?) -> String {
    guard let bytes else { return "-" }
    return String(format: "%.1f MB", Double(bytes) / (1024 * 1024))
}

func resolveModelSnapshot(_ modelID: String) throws -> String {
    let direct = URL(filePath: modelID).resolvingSymlinksInPath()
    if FileManager.default.fileExists(atPath: direct.appending(component: "config.json").path) {
        return direct.path
    }
    let cacheName = "models--" + modelID.replacingOccurrences(of: "/", with: "--")
    let snapshots = FileManager.default.homeDirectoryForCurrentUser
        .appending(path: ".cache/huggingface/hub/\(cacheName)/snapshots")
    guard let entries = try? FileManager.default.contentsOfDirectory(
        at: snapshots, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]
    ) else {
        throw GateError(description: "Cached snapshot not found for \(modelID)")
    }
    for dir in entries.sorted(by: { $0.lastPathComponent > $1.lastPathComponent }) {
        let resolved = dir.resolvingSymlinksInPath()
        if FileManager.default.fileExists(atPath: resolved.appending(component: "config.json").path) {
            return resolved.path
        }
    }
    throw GateError(description: "No valid snapshot with config.json for \(modelID)")
}

func withGPULock<T>(_ body: () throws -> T) throws -> T {
    let ci = try runSync("/usr/bin/env", ["-u", "GITHUB_TOKEN", "gh", "run", "list", "-L", "2", "--workflow=Unit Tests", "--json", "status", "-q", ".[].status"])
    if ci.stdout.contains("in_progress") || ci.stdout.contains("queued") {
        throw GateError(description: "CI Unit Tests is active; refusing GPU lock")
    }
    let ownerPath = "\(lockDir)/owner"
    let myPID = "\(ProcessInfo.processInfo.processIdentifier)"
    while true {
        do {
            try FileManager.default.createDirectory(atPath: lockDir, withIntermediateDirectories: false)
            try myPID.write(toFile: ownerPath, atomically: true, encoding: .utf8)
            break
        } catch {
            if let existing = try? String(contentsOfFile: ownerPath, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines),
               let existingPID = Int(existing) {
                let ps = try? runSync("/bin/ps", ["-p", "\(existingPID)"])
                if ps?.status != 0 {
                    try? FileManager.default.removeItem(atPath: lockDir)
                    continue
                }
            }
            Thread.sleep(forTimeInterval: 2.0)
        }
    }
    defer {
        if let existing = try? String(contentsOfFile: ownerPath, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines),
           existing == myPID {
            try? FileManager.default.removeItem(atPath: lockDir)
        }
    }
    return try body()
}

func parseS1Row(from output: String, model: String, peakMB: String) -> S1Row? {
    for line in output.split(whereSeparator: \.isNewline) {
        guard let range = line.range(of: "GROUPLATENT-S1-ROW") else { continue }
        let tail = String(line[range.upperBound...]).trimmingCharacters(in: .whitespaces)
        let cleaned = tail.hasPrefix(":") ? String(tail.dropFirst()).trimmingCharacters(in: .whitespaces) : tail
        let cols = cleaned.split(separator: "|").map { $0.trimmingCharacters(in: .whitespaces) }
        guard cols.count >= 8 else { continue }
        return S1Row(
            model: model,
            arm: cols[0],
            origBytes: Int64(cols[1]),
            compBytes: Int64(cols[2]),
            ratio: cols[3],
            kl: Double(cols[4]) ?? .nan,
            top1: Double(cols[5]) ?? .nan,
            ppl: Double(cols[6]) ?? .nan,
            tokPerSec: Double(cols[7]) ?? .nan,
            peakMB: peakMB)
    }
    return nil
}

func runSwiftTestGate(filter: String, env: [String: String], label: String) throws -> CmdOutput {
    var merged = env
    merged["BASALT_GPU_LOCK"] = "/private/tmp/basalt-gpu-child-\(ProcessInfo.processInfo.processIdentifier).lock"
    let out = try runSync("/usr/bin/swift", ["test", "-c", "release", "--filter", filter], env: merged, measureRSS: true)
    let wall = String(format: "%.1fs", out.wallSeconds)
    let peak = formatMB(out.peakFootprintBytes)
    if out.status != 0 {
        logLine("FAIL \(label) | status=\(out.status) | time=\(wall) | peak=\(peak) | tail=\(out.stderr.suffix(600))")
        throw GateError(description: "\(label) failed with exit \(out.status)")
    }
    logLine("PASS \(label) | time=\(wall) | peak=\(peak)")
    return out
}

func runS0ForModel(_ modelID: String, snapshot: String, opts: GateOptions) throws {
    var env: [String: String] = [
        "BASALT_E2E_644_S0": "1",
        "BASALT_E2E_644_MODEL_PATH": snapshot,
    ]
    if let maxLayers = opts.maxLayers { env["BASALT_E2E_644_MAX_LAYERS"] = "\(maxLayers)" }
    let out = try runSwiftTestGate(
        filter: "GroupLatentMoESpikeTests.realModelS0LayerSpectrumSweep",
        env: env,
        label: "S0[\(modelID)]")
    for line in (out.stdout + "\n" + out.stderr).split(whereSeparator: \.isNewline) {
        if line.contains("GROUPLATENT summary") || line.contains("GROUPLATENT verdict") {
            logLine("  \(line)")
        }
    }
}

func buildArmSpecs(opts: GateOptions) -> [(arm: String, groups: Int, ratio: Double, compressOutput: Bool)] {
    var arms: [(String, Int, Double, Bool)] = [
        ("teacher", 1, 1.0, true),
        ("affine3", 1, 1.0, true),
        ("affine2", 1, 1.0, true),
    ]
    for groups in opts.groups {
        for ratio in opts.ratios {
            arms.append(("gl", groups, ratio, true))
            if opts.includeInputOnly {
                arms.append(("gl", groups, ratio, false))
            }
        }
    }
    return arms
}

func runS1ForModel(_ modelID: String, snapshot: String, opts: GateOptions) throws -> [S1Row] {
    let teacherDir = FileManager.default.temporaryDirectory
        .appending(component: "basalt-gl644-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: teacherDir) }
    var rows: [S1Row] = []
    for spec in buildArmSpecs(opts: opts) {
        var env: [String: String] = [
            "BASALT_E2E_644_S1": "1",
            "BASALT_E2E_644_MODEL_PATH": snapshot,
            "BASALT_E2E_644_ARM": spec.arm,
            "BASALT_E2E_644_GROUPS": "\(spec.groups)",
            "BASALT_E2E_644_RATIO": String(format: "%.2f", spec.ratio),
            "BASALT_E2E_644_COMPRESS_OUTPUT": spec.compressOutput ? "1" : "0",
            "BASALT_E2E_644_EVAL_BATCHES": "\(opts.evalBatches)",
            "BASALT_E2E_644_EVAL_SEQ_LEN": "\(opts.evalSeqLen)",
            "BASALT_E2E_644_DECODE_TOKENS": "\(opts.decodeTokens)",
            "BASALT_E2E_644_TEACHER_DIR": teacherDir.path,
        ]
        if let maxLayers = opts.maxLayers { env["BASALT_E2E_644_MAX_LAYERS"] = "\(maxLayers)" }
        let tag = spec.arm == "gl"
            ? "gl-G\(spec.groups)-r\(String(format: "%.1f", spec.ratio))-\(spec.compressOutput ? "io" : "in")"
            : spec.arm
        let out = try runSwiftTestGate(
            filter: "GroupLatentRealModelS1GateTests.realModelS1EqualByteArm",
            env: env,
            label: "S1[\(modelID)][\(tag)]")
        if let row = parseS1Row(from: out.stdout + "\n" + out.stderr, model: modelID, peakMB: formatMB(out.peakFootprintBytes)) {
            rows.append(row)
        }
    }
    return rows
}

func printMarkdownSummary(_ rows: [S1Row]) {
    guard !rows.isEmpty else { return }
    logLine("## #644 Group-Latent MoE S1 Equal-Byte Gate C Table")
    logLine("| Model | Arm | Byte Ratio | Mean KL | Top-1 | PPL | Decode tok/s | Peak Footprint | Gate |")
    logLine("|---|---|---:|---:|---:|---:|---:|---:|---|")
    let affine3ByModel = Dictionary(rows.filter { $0.arm == "affine3" }.map { ($0.model, $0) }, uniquingKeysWith: { a, _ in a })
    for row in rows {
        let verdict: String
        if row.arm == "teacher" || row.arm == "affine3" || row.arm == "affine2" {
            verdict = "baseline"
        } else {
            let qualityOK = row.kl.isFinite && row.kl <= 0.05 && row.top1 >= 0.90
            let beatsPlain: Bool
            if let base = affine3ByModel[row.model], let comp = row.compBytes, let baseComp = base.compBytes {
                beatsPlain = comp <= baseComp && row.kl < base.kl
            } else {
                beatsPlain = false
            }
            verdict = (qualityOK && beatsPlain) ? "GO" : "NO-GO"
        }
        logLine(String(
            format: "| %@ | %@ | %@ | %.4f | %.2f%% | %.3f | %.2f | %@ | %@ |",
            row.model, row.arm, row.ratio, row.kl, row.top1 * 100.0, row.ppl, row.tokPerSec, row.peakMB, verdict))
    }
}

func run() throws {
    let opts = try parseOptions(CommandLine.arguments)
    let resolved = try opts.models.map { ($0, try resolveModelSnapshot($0)) }
    if opts.dryRun {
        let arms = buildArmSpecs(opts: opts).count
        print("bench_group_latent_moe_gate.swift dry-run OK | phase=\(opts.phase) | models=\(resolved.count) | s1_arms_per_model=\(arms)")
        for (modelID, path) in resolved { print("  \(modelID) -> \(path)") }
        return
    }
    var allRows: [S1Row] = []
    try withGPULock {
        for (modelID, snapshot) in resolved {
            if opts.phase == "s0" || opts.phase == "all" {
                try runS0ForModel(modelID, snapshot: snapshot, opts: opts)
            }
            if opts.phase == "s1" || opts.phase == "all" {
                allRows += try runS1ForModel(modelID, snapshot: snapshot, opts: opts)
            }
        }
    }
    printMarkdownSummary(allRows)
    logLine("Group-Latent Gate C completed. Log: \(logPath)")
}

do {
    try run()
} catch {
    fputs("GROUP-LATENT GATE C FAILED: \(error)\n", stderr)
    exit(1)
}
