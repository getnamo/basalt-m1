#!/usr/bin/env swift
import Foundation

struct StepError: Error, CustomStringConvertible {
    let description: String
}

struct CmdResult {
    let status: Int32
    let stdout: String
    let stderr: String
    let wallSeconds: Double
    let peakFootprintBytes: Int64?
}

let root = FileManager.default.currentDirectoryPath
let releaseBin = "\(root)/.build/out/Products/Release/Basalt"
let lockDir = "/private/tmp/basalt-gpu.lock"
let dateStamp = {
    let fmt = DateFormatter()
    fmt.dateFormat = "yyyyMMdd-HHmmss"
    return fmt.string(from: Date())
}()
let logDir = "\(root)/logs"
let logPath = "\(logDir)/ppo-align-gate-c-\(dateStamp).log"

func log(_ line: String) {
    let ts = ISO8601DateFormatter().string(from: Date())
    let entry = "[\(ts)] \(line)"
    print(entry)
    let data = Data((entry + "\n").utf8)
    if let handle = FileHandle(forWritingAtPath: logPath) {
        _ = try? handle.seekToEnd()
        try? handle.write(contentsOf: data)
        try? handle.close()
    } else {
        FileManager.default.createFile(atPath: logPath, contents: data)
    }
}

func runSync(_ exe: String, _ args: [String], env: [String: String]? = nil, measureRSS: Bool = false) throws -> CmdResult {
    let start = Date()
    let tmpDir = FileManager.default.temporaryDirectory
    let outFile = tmpDir.appending(component: "gatec-out-\(UUID().uuidString).txt")
    let errFile = tmpDir.appending(component: "gatec-err-\(UUID().uuidString).txt")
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
    var mergedEnv = ProcessInfo.processInfo.environment
    if let env { for (k, v) in env { mergedEnv[k] = v } }
    proc.environment = mergedEnv
    proc.standardOutput = outHandle
    proc.standardError = errHandle
    try proc.run()
    proc.waitUntilExit()
    try? outHandle.close()
    try? errHandle.close()
    let elapsed = Date().timeIntervalSince(start)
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
    return CmdResult(status: proc.terminationStatus, stdout: stdout, stderr: stderr, wallSeconds: elapsed, peakFootprintBytes: peak)
}

func withGPULock<T>(_ body: () throws -> T) throws -> T {
    let ci = try runSync("/usr/bin/env", ["-u", "GITHUB_TOKEN", "gh", "run", "list", "-L", "2", "--workflow=Unit Tests", "--json", "status", "-q", ".[].status"])
    if ci.stdout.contains("in_progress") || ci.stdout.contains("queued") {
        throw StepError(description: "CI Unit Tests is active; refusing GPU lock")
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

func checkPreconditions(models: [String]) throws {
    try FileManager.default.createDirectory(atPath: logDir, withIntermediateDirectories: true)
    let commit = try runSync("/usr/bin/git", ["rev-parse", "--short", "HEAD"]).stdout.trimmingCharacters(in: .whitespacesAndNewlines)
    let chip = try runSync("/usr/sbin/sysctl", ["-n", "machdep.cpu.brand_string"]).stdout.trimmingCharacters(in: .whitespacesAndNewlines)
    let memStr = try runSync("/usr/sbin/sysctl", ["-n", "hw.memsize"]).stdout.trimmingCharacters(in: .whitespacesAndNewlines)
    let memGB = (Double(memStr) ?? 0) / (1024 * 1024 * 1024)
    log("Gate C start | commit=\(commit) | chip=\(chip) | ram=\(String(format: "%.1f", memGB)) GB")

    let attrs = try FileManager.default.attributesOfFileSystem(forPath: root)
    let freeBytes = (attrs[.systemFreeSize] as? NSNumber)?.int64Value ?? 0
    let freeGiB = Double(freeBytes) / (1024 * 1024 * 1024)
    log("Free disk: \(String(format: "%.1f", freeGiB)) GiB")
    guard freeGiB >= 6.0 else { throw StepError(description: "Free disk \(freeGiB) GiB < 6 GiB") }
    guard FileManager.default.isExecutableFile(atPath: releaseBin) else {
        throw StepError(description: "Release binary missing at \(releaseBin)")
    }
    for repo in models {
        let res = try runSync(releaseBin, ["models", "inspect", repo, "--json"])
        guard res.status == 0,
              let data = res.stdout.data(using: .utf8),
              let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              json["intact"] as? Bool == true else {
            throw StepError(description: "Model snapshot not intact: \(repo)")
        }
        let rev = (json["path"] as? String).map { URL(fileURLWithPath: $0).lastPathComponent } ?? "-"
        log("Inspect OK: \(repo) rev=\(rev) size=\(json["totalSizeFormatted"] ?? "-")")
    }
}

func writeFixtures(in dir: URL) throws -> (pairs: String, kto: String, prompts: String, ptx: String, sft: String) {
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    let pairs = dir.appending(component: "pairs.jsonl").path
    let kto = dir.appending(component: "kto.jsonl").path
    let prompts = dir.appending(component: "prompts.jsonl").path
    let ptx = dir.appending(component: "ptx.jsonl").path
    let sft = dir.appending(component: "sft.jsonl").path

    let pairsText = [
        #"{"prompt":"Explain gravity briefly.","chosen":"Gravity is the attractive force between objects with mass.","rejected":"zzzz qqqq xxxx kkkk"}"#,
        #"{"prompt":"Name a prime number.","chosen":"Seven is a prime number because it has no positive divisors other than one and seven.","rejected":"vvvv wwww jjjj xxxx"}"#,
        #"{"prompt":"What color is a clear daytime sky?","chosen":"A clear daytime sky appears blue due to Rayleigh scattering.","rejected":"kkkk mmmm nnnn zzzz"}"#,
        #"{"prompt":"Give a polite greeting.","chosen":"Good morning, I hope your day is going well.","rejected":"qqqq xxxx vvvv rrrr"}"#,
    ].joined(separator: "\n")
    let ktoText = [
        #"{"prompt":"Explain gravity briefly.","completion":"Gravity attracts masses together.","label":true}"#,
        #"{"prompt":"Name a prime number.","completion":"Eleven is prime.","label":true}"#,
        #"{"prompt":"What color is the sky?","completion":"zzzz qqqq xxxx kkkk","label":false}"#,
        #"{"prompt":"Give a greeting.","completion":"vvvv wwww jjjj xxxx","label":false}"#,
    ].joined(separator: "\n")
    let promptsText = [
        #"{"prompt":"Explain gravity briefly."}"#,
        #"{"prompt":"Name a prime number."}"#,
    ].joined(separator: "\n")
    let ptxText = [
        #"{"prompt":"Define photosynthesis.","completion":"Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen."}"#,
        #"{"text":"Water boils at 100 degrees Celsius at standard atmospheric pressure."}"#,
    ].joined(separator: "\n")
    let sftText = [
        #"{"messages":[{"role":"user","content":"Explain gravity briefly."},{"role":"assistant","content":"Gravity pulls objects with mass toward each other."}]}"#,
        #"{"messages":[{"role":"user","content":"Name a prime number."},{"role":"assistant","content":"Five is a prime number."}]}"#,
    ].joined(separator: "\n")

    try pairsText.write(toFile: pairs, atomically: true, encoding: .utf8)
    try ktoText.write(toFile: kto, atomically: true, encoding: .utf8)
    try promptsText.write(toFile: prompts, atomically: true, encoding: .utf8)
    try ptxText.write(toFile: ptx, atomically: true, encoding: .utf8)
    try sftText.write(toFile: sft, atomically: true, encoding: .utf8)
    return (pairs, kto, prompts, ptx, sft)
}

func formatMB(_ bytes: Int64?) -> String {
    guard let bytes else { return "-" }
    return String(format: "%.1f MB", Double(bytes) / (1024 * 1024))
}

func runTrainStep(label: String, args: [String]) throws -> CmdResult {
    let childLock = "/private/tmp/basalt-gpu-child-\(ProcessInfo.processInfo.processIdentifier).lock"
    let res = try runSync(releaseBin, ["models", "train"] + args, env: ["BASALT_GPU_LOCK": childLock], measureRSS: true)
    let rss = formatMB(res.peakFootprintBytes)
    let time = String(format: "%.2fs", res.wallSeconds)
    if res.status != 0 {
        log("FAIL \(label) status=\(res.status) time=\(time) peak=\(rss) stderr=\(res.stderr.prefix(1500))")
        throw StepError(description: "\(label) failed with exit \(res.status)")
    }
    let summary = res.stdout.split(whereSeparator: \.isNewline).joined(separator: " | ")
    log("PASS \(label) | time=\(time) | peakFootprint=\(rss) | \(summary)")
    return res
}

func serveAndCaptureTelemetry(model: String, adapter: String?, port: Int, tag: String) throws {
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: releaseBin)
    var args = ["serve", "--model", model, "--rest", "--port", "\(port)"]
    if let adapter {
        args += ["--adapter", "aligned=\(adapter)", "--default-adapter", "aligned"]
    }
    proc.arguments = args
    let outPipe = Pipe()
    let errPipe = Pipe()
    proc.standardOutput = outPipe
    proc.standardError = errPipe
    try proc.run()
    defer {
        if proc.isRunning { proc.terminate() }
        proc.waitUntilExit()
    }

    let baseURL = "http://127.0.0.1:\(port)"
    var ready = false
    for _ in 0 ..< 90 {
        if !proc.isRunning { break }
        if let check = try? runSync("/usr/bin/curl", ["-sf", "\(baseURL)/api/v1/stats"]), check.status == 0 {
            ready = true
            break
        }
        Thread.sleep(forTimeInterval: 1.0)
    }
    guard ready else {
        let err = String(decoding: errPipe.fileHandleForReading.availableData, as: UTF8.self)
        throw StepError(description: "Serve failed to become ready for \(tag): \(err.suffix(400))")
    }

    for prompt in ["Explain gravity in one sentence.", "Explain gravity in one sentence, and give an example."] {
        let payload = #"{"model":"\#(model)","messages":[{"role":"user","content":"\#(prompt)"}],"max_tokens":24,"temperature":0.0}"#
        let chat = try runSync("/usr/bin/curl", [
            "-sf", "-X", "POST", "\(baseURL)/v1/chat/completions",
            "-H", "Content-Type: application/json",
            "-d", payload,
        ])
        guard chat.status == 0 else {
            throw StepError(description: "Chat request failed on \(tag): \(chat.stderr)")
        }
    }

    let statsRes = try runSync("/usr/bin/curl", ["-sf", "\(baseURL)/api/v1/stats"])
    let frontierRes = try runSync("/usr/bin/curl", ["-sf", "\(baseURL)/v1/telemetry/frontier"])
    guard statsRes.status == 0, frontierRes.status == 0 else {
        throw StepError(description: "Failed to fetch telemetry for \(tag)")
    }
    try statsRes.stdout.write(toFile: "\(logDir)/\(tag).stats.json", atomically: true, encoding: .utf8)
    try frontierRes.stdout.write(toFile: "\(logDir)/\(tag).frontier.json", atomically: true, encoding: .utf8)

    if let data = statsRes.stdout.data(using: .utf8),
       let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
        let health = json["health"] as? [String: Any]
        let cache = json["cache"] as? [String: Any]
        let slo = json["servingSLO"] as? [String: Any]
        log("TELEMETRY \(tag) | stats=\(tag).stats.json | frontier=\(tag).frontier.json | health=\(health ?? [:]) | cacheHits=\(cache?["hits"] ?? "-")/\(cache?["misses"] ?? "-") | regime=\(slo?["regime"] ?? "-") | decodeTPS=\(slo?["decode_tokens_per_second"] ?? "-")")
    } else {
        log("TELEMETRY \(tag) saved (\(statsRes.stdout.count)B stats, \(frontierRes.stdout.count)B frontier)")
    }
}

typealias GateCFixtures = (pairs: String, kto: String, prompts: String, ptx: String, sft: String)

func runGemmaBlock(scratch: URL, fix: GateCFixtures) throws {
    try withGPULock {
        let gemma = "mlx-community/gemma-4-12B-it-qat-4bit"
        _ = try runTrainStep(label: "gemma4-simpo", args: [
            gemma, "--dpo-pairs", fix.pairs, "--simpo", "--iterations", "4", "--batch-size", "1",
            "--max-seq-len", "128", "--rank", "8", "--learning-rate", "5e-5", "--output", scratch.appending(component: "gemma4-simpo").path,
        ])
        _ = try runTrainStep(label: "gemma4-orpo", args: [
            gemma, "--dpo-pairs", fix.pairs, "--orpo", "--iterations", "4", "--batch-size", "1",
            "--max-seq-len", "128", "--rank", "8", "--learning-rate", "5e-5", "--output", scratch.appending(component: "gemma4-orpo").path,
        ])
        _ = try runTrainStep(label: "gemma4-kto-ema", args: [
            gemma, "--kto-data", fix.kto, "--kto-z0-ema-decay", "0.9", "--iterations", "4", "--batch-size", "1",
            "--max-seq-len", "128", "--rank", "8", "--learning-rate", "1e-5", "--output", scratch.appending(component: "gemma4-kto").path,
        ])
        let gPPOOut = scratch.appending(component: "gemma4-ppo").path
        _ = try runTrainStep(label: "gemma4-ppo-ptx", args: [
            gemma, "--ppo", "--ppo-reward-pairs", fix.pairs, "--ppo-prompts", fix.prompts,
            "--ppo-ptx-dataset", fix.ptx, "--ppo-ptx-weight", "0.1",
            "--ppo-rounds", "2", "--ppo-rollouts", "2", "--ppo-epochs", "1", "--ppo-max-tokens", "8",
            "--max-seq-len", "128", "--rank", "8", "--learning-rate", "5e-5", "--output", gPPOOut,
        ])
        try serveAndCaptureTelemetry(model: gemma, adapter: gPPOOut, port: 18411, tag: "gemma4-12b-ppo")
        let qRef = "\(FileManager.default.homeDirectoryForCurrentUser.path)/.cache/basalt-e2e/quality-ref/reference-google--gemma-4-12B-it.jsonl.gz"
        let qOut = "\(logDir)/gemma4-12b.quality.json"
        let qRes = try runSync(releaseBin, ["models", "quality", gemma, "--reference", qRef, "--limit", "8", "--json", qOut], measureRSS: true)
        guard qRes.status == 0 else {
            throw StepError(description: "Quality suite failed on gemma4: \(qRes.stderr.suffix(400))")
        }
        log("PASS gemma4-quality-8 | time=\(String(format: "%.2fs", qRes.wallSeconds)) | peakFootprint=\(formatMB(qRes.peakFootprintBytes)) | json=\(qOut)")
    }
}

func runNemotronAndGigaEdgeBlocks(scratch: URL, fix: GateCFixtures) throws {
    try withGPULock {
        let nemotron = "goodmai/NVIDIA-Nemotron-3-Nano-4B-4bit"
        let nPPOOut = scratch.appending(component: "nemotron-ppo").path
        _ = try runTrainStep(label: "nemotron-simpo", args: [
            nemotron, "--dpo-pairs", fix.pairs, "--simpo", "--iterations", "4", "--batch-size", "1",
            "--max-seq-len", "128", "--rank", "8", "--learning-rate", "5e-5", "--output", scratch.appending(component: "nemotron-simpo").path,
        ])
        _ = try runTrainStep(label: "nemotron-ppo-ptx", args: [
            nemotron, "--ppo", "--ppo-reward-pairs", fix.pairs, "--ppo-prompts", fix.prompts,
            "--ppo-ptx-dataset", fix.ptx, "--ppo-ptx-weight", "0.1",
            "--ppo-rounds", "2", "--ppo-rollouts", "2", "--ppo-epochs", "1", "--ppo-max-tokens", "8",
            "--max-seq-len", "128", "--rank", "8", "--learning-rate", "5e-5", "--output", nPPOOut,
        ])
        try serveAndCaptureTelemetry(model: nemotron, adapter: nPPOOut, port: 18412, tag: "nemotron-4b-ppo")
    }
    try withGPULock {
        let giga = "ai-sage/GigaEdge-LLM"
        let gigaPPO = scratch.appending(component: "giga-ppo").path
        _ = try runTrainStep(label: "gigaedge-sft-simpo", args: [
            giga, "--dataset", fix.sft, "--dpo-pairs", fix.pairs, "--simpo", "--iterations", "3", "--batch-size", "1",
            "--max-seq-len", "128", "--rank", "8", "--learning-rate", "5e-5", "--output", scratch.appending(component: "giga-twostage").path,
        ])
        _ = try runTrainStep(label: "gigaedge-ppo-ptx", args: [
            giga, "--ppo", "--ppo-reward-pairs", fix.pairs, "--ppo-prompts", fix.prompts,
            "--ppo-ptx-dataset", fix.ptx, "--ppo-ptx-weight", "0.1",
            "--ppo-rounds", "2", "--ppo-rollouts", "2", "--ppo-epochs", "1", "--ppo-max-tokens", "8",
            "--max-seq-len", "128", "--rank", "8", "--learning-rate", "5e-5", "--output", gigaPPO,
        ])
        try serveAndCaptureTelemetry(model: giga, adapter: gigaPPO, port: 18413, tag: "gigaedge-ppo")
    }
}

func runRefusalAndRaonBlock(scratch: URL, fix: GateCFixtures) throws {
    try withGPULock {
        let retnet = "fla-hub/retnet-1.3B-100B"
        let retnetOut = scratch.appending(component: "retnet-ppo-refused").path
        let childLock = "/private/tmp/basalt-gpu-child-\(ProcessInfo.processInfo.processIdentifier).lock"
        let refuseRes = try runSync(releaseBin, [
            "models", "train", retnet, "--ppo", "--ppo-reward-pairs", fix.pairs, "--ppo-rounds", "1", "--output", retnetOut,
        ], env: ["BASALT_GPU_LOCK": childLock], measureRSS: true)
        guard refuseRes.status != 0,
              refuseRes.stderr.contains("ForwardProbe") || refuseRes.stdout.contains("ForwardProbe"),
              !FileManager.default.fileExists(atPath: retnetOut) else {
            throw StepError(description: "Expected ForwardProbe refusal for \(retnet), got status=\(refuseRes.status)")
        }
        log("PASS refusal-retnet | status=\(refuseRes.status) | msg=\(refuseRes.stderr.split(whereSeparator: \.isNewline).first ?? "")")
        let raon = "KRAFTON/Raon-1-nano-mlx"
        _ = try runTrainStep(label: "raon-1-nano-simpo", args: [
            raon, "--dpo-pairs", fix.pairs, "--simpo", "--iterations", "2", "--batch-size", "1",
            "--max-seq-len", "128", "--rank", "4", "--learning-rate", "2e-5", "--output", scratch.appending(component: "raon-simpo").path,
        ])
        _ = try runTrainStep(label: "raon-1-nano-ppo", args: [
            raon, "--ppo", "--ppo-reward-pairs", fix.pairs, "--ppo-prompts", fix.prompts,
            "--ppo-rounds", "1", "--ppo-rollouts", "1", "--ppo-epochs", "1", "--ppo-max-tokens", "6",
            "--max-seq-len", "128", "--rank", "4", "--learning-rate", "2e-5", "--output", scratch.appending(component: "raon-ppo").path,
        ])
    }
}

func runAll() throws {
    let models = [
        "mlx-community/gemma-4-12B-it-qat-4bit",
        "goodmai/NVIDIA-Nemotron-3-Nano-4B-4bit",
        "ai-sage/GigaEdge-LLM",
        "KRAFTON/Raon-1-nano-mlx",
        "fla-hub/retnet-1.3B-100B",
    ]
    try checkPreconditions(models: models)
    let scratch = FileManager.default.temporaryDirectory.appending(path: "basalt-gate-c-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: scratch) }
    let fix = try writeFixtures(in: scratch)
    try runGemmaBlock(scratch: scratch, fix: fix)
    try runNemotronAndGigaEdgeBlocks(scratch: scratch, fix: fix)
    try runRefusalAndRaonBlock(scratch: scratch, fix: fix)
    log("Gate C completed successfully. Log: \(logPath)")
}

do {
    try runAll()
} catch {
    log("GATE C FAILED: \(error)")
    exit(1)
}
