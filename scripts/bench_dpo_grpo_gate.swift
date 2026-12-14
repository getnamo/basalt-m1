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

struct GateOptions {
    var models: [String] = [
        "ai-sage/GigaEdge-LLM",
        "mlx-community/gemma-4-12B-it-qat-4bit",
        "KRAFTON/Raon-1-mini-mlx",
    ]
    var dryRun = false
    var skipGRPO = false
    var skipDPO = false
    var grpoRounds = 3
    var grpoGroupSize = 4
    var dpoIterations = 4
}

let root = FileManager.default.currentDirectoryPath
let releaseBin = "\(root)/.build/out/Products/Release/Basalt"
let pairsFixture = "\(root)/scripts/fixtures/dpo_gate_pairs.jsonl"
let tasksFixture = "\(root)/scripts/fixtures/dpo_grpo_gate_tasks.jsonl"
let lockDir = "/private/tmp/basalt-gpu.lock"
let logDir = "\(root)/logs"
let stamp: String = {
    let fmt = DateFormatter()
    fmt.dateFormat = "yyyyMMdd-HHmmss"
    return fmt.string(from: Date())
}()
let logPath = "\(logDir)/dpo-grpo-gate-c-\(stamp).log"

func parseOptions(_ args: [String]) throws -> GateOptions {
    var opts = GateOptions()
    var index = 1
    while index < args.count {
        let arg = args[index]
        switch arg {
        case "--dry-run":
            opts.dryRun = true
        case "--skip-grpo":
            opts.skipGRPO = true
        case "--skip-dpo":
            opts.skipDPO = true
        case "--models":
            index += 1
            guard index < args.count else { throw GateError(description: "--models requires a comma-separated list") }
            opts.models = args[index].split(separator: ",").map { String($0).trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        case "--grpo-rounds":
            index += 1
            guard index < args.count, let v = Int(args[index]), v > 0 else { throw GateError(description: "invalid --grpo-rounds") }
            opts.grpoRounds = v
        case "--grpo-group-size":
            index += 1
            guard index < args.count, let v = Int(args[index]), v >= 2 else { throw GateError(description: "invalid --grpo-group-size") }
            opts.grpoGroupSize = v
        case "--dpo-iterations":
            index += 1
            guard index < args.count, let v = Int(args[index]), v > 0 else { throw GateError(description: "invalid --dpo-iterations") }
            opts.dpoIterations = v
        default:
            throw GateError(description: "unknown option: \(arg)")
        }
        index += 1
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
    let outFile = tmpDir.appending(component: "dpo-grpo-out-\(UUID().uuidString).txt")
    let errFile = tmpDir.appending(component: "dpo-grpo-err-\(UUID().uuidString).txt")
    FileManager.default.createFile(atPath: outFile.path, contents: nil)
    FileManager.default.createFile(atPath: errFile.path, contents: nil)
    defer {
        try? FileManager.default.removeItem(at: outFile)
        try? FileManager.default.removeItem(at: errFile)
    }
    let outHandle = try FileHandle(forWritingTo: outFile)
    let errHandle = try FileHandle(forWritingTo: errFile)
    let proc = Process()
    if measureRSS {
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/time")
        proc.arguments = ["-l", exe] + args
    } else {
        proc.executableURL = URL(fileURLWithPath: exe)
        proc.arguments = args
    }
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
    var peak: Int64?
    if measureRSS {
        for line in stderr.split(whereSeparator: \.isNewline) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasSuffix("peak memory footprint"),
               let first = trimmed.split(separator: " ").first,
               let bytes = Int64(first) {
                peak = bytes
                break
            }
        }
    }
    return CmdOutput(status: proc.terminationStatus, stdout: stdout, stderr: stderr, wallSeconds: Date().timeIntervalSince(start), peakFootprintBytes: peak)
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

func formatMB(_ bytes: Int64?) -> String {
    guard let bytes else { return "-" }
    return String(format: "%.1f MB", Double(bytes) / (1024 * 1024))
}

func validateFixtures() throws {
    for path in [pairsFixture, tasksFixture] {
        guard FileManager.default.isReadableFile(atPath: path) else {
            throw GateError(description: "Missing fixture: \(path)")
        }
        let lines = try String(contentsOfFile: path, encoding: .utf8)
            .split(whereSeparator: \.isNewline)
            .filter { !$0.allSatisfy(\.isWhitespace) }
        guard lines.count >= 4 else {
            throw GateError(description: "Fixture too small: \(path) (\(lines.count) rows)")
        }
        for (idx, line) in lines.enumerated() {
            guard let _ = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else {
                throw GateError(description: "Invalid JSONL at \(path):\(idx + 1)")
            }
        }
    }
}

func runTrain(label: String, args: [String]) throws -> CmdOutput {
    let childLock = "/private/tmp/basalt-gpu-child-\(ProcessInfo.processInfo.processIdentifier).lock"
    let res = try runSync(releaseBin, ["models", "train"] + args, env: ["BASALT_GPU_LOCK": childLock], measureRSS: true)
    let rss = formatMB(res.peakFootprintBytes)
    let wall = String(format: "%.2fs", res.wallSeconds)
    if res.status != 0 {
        logLine("FAIL \(label) | status=\(res.status) | time=\(wall) | peak=\(rss) | stderr=\(res.stderr.prefix(1200))")
        throw GateError(description: "\(label) failed with exit \(res.status)")
    }
    let summary = res.stdout.split(whereSeparator: \.isNewline).joined(separator: " | ")
    logLine("PASS \(label) | time=\(wall) | peak=\(rss) | \(summary)")
    return res
}

func verifyAdapterReload(model: String, adapterDir: String, port: Int, tag: String) throws {
    let tmpDir = FileManager.default.temporaryDirectory
    let outFile = tmpDir.appending(component: "dpo-grpo-reload-out-\(UUID().uuidString).txt")
    let errFile = tmpDir.appending(component: "dpo-grpo-reload-err-\(UUID().uuidString).txt")
    FileManager.default.createFile(atPath: outFile.path, contents: nil)
    FileManager.default.createFile(atPath: errFile.path, contents: nil)
    let outHandle = try FileHandle(forWritingTo: outFile)
    let errHandle = try FileHandle(forWritingTo: errFile)
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: releaseBin)
    proc.arguments = [
        "serve", "--model", model, "--rest", "--port", "\(port)",
        "--adapter", "aligned=\(adapterDir)", "--default-adapter", "aligned",
    ]
    proc.standardOutput = outHandle
    proc.standardError = errHandle
    var launched = false
    var waited = false
    defer {
        if launched && !waited {
            if proc.isRunning { proc.terminate() }
            proc.waitUntilExit()
        }
        try? outHandle.close()
        try? errHandle.close()
        try? FileManager.default.removeItem(at: outFile)
        try? FileManager.default.removeItem(at: errFile)
    }
    try proc.run()
    launched = true
    let baseURL = "http://127.0.0.1:\(port)"
    var ready = false
    for _ in 0 ..< 120 {
        if !proc.isRunning { break }
        if let check = try? runSync("/usr/bin/curl", ["-sf", "\(baseURL)/api/v1/stats"]), check.status == 0 {
            ready = true
            break
        }
        Thread.sleep(forTimeInterval: 1.0)
    }
    guard ready else {
        if proc.isRunning { proc.terminate() }
        proc.waitUntilExit()
        waited = true
        try? errHandle.close()
        let err = (try? String(contentsOf: errFile, encoding: .utf8)) ?? ""
        throw GateError(description: "Serve failed to start for \(tag): \(err.suffix(400))")
    }
    let payload = #"{"model":"\#(model)","messages":[{"role":"user","content":"Compute (17 * 23) + 19. Reply with the integer only."}],"max_tokens":16,"temperature":0.0}"#
    let chat = try runSync("/usr/bin/curl", ["-sf", "-X", "POST", "\(baseURL)/v1/chat/completions", "-H", "Content-Type: application/json", "-d", payload])
    guard chat.status == 0 else { throw GateError(description: "Reload chat probe failed on \(tag): \(chat.stderr)") }
    let stats = try runSync("/usr/bin/curl", ["-sf", "\(baseURL)/api/v1/stats"])
    guard stats.status == 0 else { throw GateError(description: "Failed to read /api/v1/stats for \(tag)") }
    logLine("RELOAD OK \(tag) | statsBytes=\(stats.stdout.count)")
}

func sanitizeTag(_ model: String) -> String {
    model.replacingOccurrences(of: "/", with: "-").lowercased()
}

func runModelGate(model: String, index: Int, opts: GateOptions, scratch: URL) throws {
    let tag = sanitizeTag(model)
    let inspect = try runSync(releaseBin, ["models", "inspect", model, "--json"])
    guard inspect.status == 0,
          let data = inspect.stdout.data(using: .utf8),
          let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
          json["intact"] as? Bool == true else {
        throw GateError(description: "Model snapshot not intact: \(model)")
    }
    let isLarge = model.contains("12B") || model.contains("mini") || model.contains("27B")
    let rank = isLarge ? "8" : "4"
    let lr = isLarge ? "2e-5" : "5e-5"
    if !opts.skipDPO {
        let dpoOut = scratch.appending(component: "\(tag)-dpo").path
        _ = try runTrain(label: "\(tag)-dpo", args: [
            model, "--dpo-pairs", pairsFixture, "--dpo-beta", "0.1",
            "--iterations", "\(opts.dpoIterations)", "--batch-size", "1", "--max-seq-len", "128",
            "--rank", rank, "--learning-rate", lr, "--check-gate", "--output", dpoOut,
        ])
        try verifyAdapterReload(model: model, adapterDir: dpoOut, port: 18820 + index * 2, tag: "\(tag)-dpo")
    }
    if !opts.skipGRPO {
        let grpoOut = scratch.appending(component: "\(tag)-grpo").path
        let res = try runTrain(label: "\(tag)-grpo", args: [
            model, "--grpo", "--grpo-dynamic-sampling", "--grpo-tasks-file", tasksFixture,
            "--grpo-verifier", "arithmetic", "--grpo-group-size", "\(opts.grpoGroupSize)",
            "--grpo-rounds", "\(opts.grpoRounds)", "--grpo-ppo-epochs", "1",
            "--grpo-max-tokens", "24", "--grpo-temperature", "0.9", "--grpo-beta-kl", "0.04",
            "--rank", rank, "--learning-rate", lr, "--check-gate", "--output", grpoOut,
        ])
        if res.stdout.contains("updates: 0,") {
            logLine("WARN \(tag)-grpo had zero reward-variance updates; inspect task difficulty or temperature")
        }
        try verifyAdapterReload(model: model, adapterDir: grpoOut, port: 18821 + index * 2, tag: "\(tag)-grpo")
    }
}

func run() throws {
    let opts = try parseOptions(CommandLine.arguments)
    try validateFixtures()
    if opts.dryRun {
        print("bench_dpo_grpo_gate.swift dry-run OK | models=\(opts.models.joined(separator: ",")) | pairs=\(pairsFixture) | tasks=\(tasksFixture)")
        return
    }
    guard FileManager.default.isExecutableFile(atPath: releaseBin) else {
        throw GateError(description: "Release binary missing at \(releaseBin); build Release first")
    }
    let scratch = FileManager.default.temporaryDirectory.appending(path: "basalt-dpo-grpo-gate-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: scratch) }
    try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    try withGPULock {
        for (idx, model) in opts.models.enumerated() {
            try runModelGate(model: model, index: idx, opts: opts, scratch: scratch)
        }
    }
    logLine("DPO/GRPO Gate C completed. Log: \(logPath)")
}

do {
    try run()
} catch {
    fputs("DPO/GRPO GATE C FAILED: \(error)\n", stderr)
    exit(1)
}
