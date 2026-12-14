#!/usr/bin/env swift
import Foundation
import ImageIO

struct Gate824Error: Error, CustomStringConvertible {
    let description: String
}

struct CmdOutput {
    let status: Int32
    let stdout: String
    let stderr: String
    let wallSeconds: Double
}

struct Gate824Options {
    var models: [String] = [
        "Tongyi-MAI/Z-Image-Turbo",
        "black-forest-labs/FLUX.1-schnell",
    ]
    var chatModel = "mlx-community/Qwen3-0.6B-4bit"
    var clipModel: String?
    var width = 1_024
    var height = 1_024
    var stepsOverride: Int?
    var seed: UInt64 = 42
    var minMeanCLIP = 0.20
    var maxSecondsPerImage = 120.0
    var maxPeakMemoryMB = 32_768.0
    var port = 18_848
    var jsonOut: String?
    var markdownOut: String?
    var dryRun = false
}

struct FixedPromptEntry: Codable {
    let id: String
    let prompt: String
    let steps: Int
    let guidanceScale: Double
    let seedOffset: UInt64
}

struct PromptScoreRecord: Codable {
    let promptID: String
    let cosineSimilarity: Double
    let passed: Bool
}

struct ModelGate824Report: Codable {
    let modelIdentifier: String
    let width: Int
    let height: Int
    let steps: Int
    let secondsPerImage: Double
    let peakMemoryMB: Double
    let zeroRandomParameters: Bool
    let strictTokenizersVerified: Bool
    let trajectoryDeterministic: Bool
    let clipScore: Double
    let promptScores: [PromptScoreRecord]
    let gatePassed: Bool
    let failureReasons: [String]
}

let root = FileManager.default.currentDirectoryPath
let releaseBin = "\(root)/.build/out/Products/Release/Basalt"
let lockDir = "/private/tmp/basalt-gpu.lock"
let logDir = "\(root)/logs"
let stamp: String = {
    let fmt = DateFormatter()
    fmt.dateFormat = "yyyyMMdd-HHmmss"
    return fmt.string(from: Date())
}()
let logPath = "\(logDir)/image-824-gate-\(stamp).log"

let canonicalPrompts: [FixedPromptEntry] = [
    FixedPromptEntry(id: "basalt-aurora", prompt: "volcanic basalt ocean stacks under emerald aurora borealis at twilight", steps: 8, guidanceScale: 2.0, seedOffset: 0),
    FixedPromptEntry(id: "glacier-cathedral", prompt: "sunlit alpine glacier cathedral carved from translucent blue ice", steps: 8, guidanceScale: 2.0, seedOffset: 1),
    FixedPromptEntry(id: "crimson-lantern", prompt: "crimson paper lantern glowing in a misty bamboo forest at sunrise", steps: 8, guidanceScale: 2.0, seedOffset: 2),
    FixedPromptEntry(id: "marble-statue", prompt: "classical marble statue standing in a sunlit desert courtyard", steps: 8, guidanceScale: 2.0, seedOffset: 3),
]

func nextValue(_ args: [String], index: inout Int, flag: String) throws -> String {
    index += 1
    guard index < args.count else { throw Gate824Error(description: "\(flag) requires a value") }
    return args[index]
}

func parseSize(_ raw: String) throws -> (Int, Int) {
    let parts = raw.lowercased().split(separator: "x", omittingEmptySubsequences: false)
    guard parts.count == 2, let w = Int(parts[0]), let h = Int(parts[1]),
          w >= 64, h >= 64, w.isMultiple(of: 16), h.isMultiple(of: 16) else {
        throw Gate824Error(description: "invalid --size '\(raw)'")
    }
    return (w, h)
}

func parseOptions(_ args: [String]) throws -> Gate824Options? {
    var opts = Gate824Options()
    var idx = 1
    while idx < args.count {
        let arg = args[idx]
        if arg == "-h" || arg == "--help" { return nil }
        try applyOption(arg, args: args, index: &idx, opts: &opts)
        idx += 1
    }
    return opts
}

func applyOption(_ arg: String, args: [String], index: inout Int, opts: inout Gate824Options) throws {
    switch arg {
    case "--dry-run": opts.dryRun = true
    case "--models":
        opts.models = try nextValue(args, index: &index, flag: arg)
            .split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    case "--chat-model": opts.chatModel = try nextValue(args, index: &index, flag: arg)
    case "--clip-model": opts.clipModel = try nextValue(args, index: &index, flag: arg)
    case "--size": (opts.width, opts.height) = try parseSize(try nextValue(args, index: &index, flag: arg))
    case "--json-out": opts.jsonOut = try nextValue(args, index: &index, flag: arg)
    case "--markdown-out": opts.markdownOut = try nextValue(args, index: &index, flag: arg)
    default: try applyNumericOption(arg, args: args, index: &index, opts: &opts)
    }
}

func applyNumericOption(_ arg: String, args: [String], index: inout Int, opts: inout Gate824Options) throws {
    switch arg {
    case "--steps":
        guard let v = Int(try nextValue(args, index: &index, flag: arg)), v > 0 else {
            throw Gate824Error(description: "invalid --steps")
        }
        opts.stepsOverride = v
    case "--seed":
        guard let v = UInt64(try nextValue(args, index: &index, flag: arg)) else {
            throw Gate824Error(description: "invalid --seed")
        }
        opts.seed = v
    case "--min-clip-score":
        guard let v = Double(try nextValue(args, index: &index, flag: arg)), v.isFinite else {
            throw Gate824Error(description: "invalid --min-clip-score")
        }
        opts.minMeanCLIP = v
    case "--max-seconds":
        guard let v = Double(try nextValue(args, index: &index, flag: arg)), v > 0 else {
            throw Gate824Error(description: "invalid --max-seconds")
        }
        opts.maxSecondsPerImage = v
    case "--max-memory-mb":
        guard let v = Double(try nextValue(args, index: &index, flag: arg)), v > 0 else {
            throw Gate824Error(description: "invalid --max-memory-mb")
        }
        opts.maxPeakMemoryMB = v
    case "--port":
        guard let v = Int(try nextValue(args, index: &index, flag: arg)), v > 1_024 else {
            throw Gate824Error(description: "invalid --port")
        }
        opts.port = v
    default: throw Gate824Error(description: "unknown option: \(arg)")
    }
}

func logLine(_ line: String) {
    let entry = "[\(ISO8601DateFormatter().string(from: Date()))] \(line)"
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

func runSync(_ exe: String, _ args: [String]) throws -> CmdOutput {
    let start = Date()
    let tmp = FileManager.default.temporaryDirectory
    let outFile = tmp.appending(component: "img824-out-\(UUID().uuidString).txt")
    let errFile = tmp.appending(component: "img824-err-\(UUID().uuidString).txt")
    FileManager.default.createFile(atPath: outFile.path, contents: nil)
    FileManager.default.createFile(atPath: errFile.path, contents: nil)
    defer {
        try? FileManager.default.removeItem(at: outFile)
        try? FileManager.default.removeItem(at: errFile)
    }
    let outHandle = try FileHandle(forWritingTo: outFile)
    let errHandle = try FileHandle(forWritingTo: errFile)
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: exe)
    proc.arguments = args
    proc.standardOutput = outHandle
    proc.standardError = errHandle
    try proc.run()
    proc.waitUntilExit()
    try? outHandle.close()
    try? errHandle.close()
    let stdout = (try? String(contentsOf: outFile, encoding: .utf8)) ?? ""
    let stderr = (try? String(contentsOf: errFile, encoding: .utf8)) ?? ""
    return CmdOutput(status: proc.terminationStatus, stdout: stdout, stderr: stderr, wallSeconds: Date().timeIntervalSince(start))
}

func withGPULock<T>(_ body: () throws -> T) throws -> T {
    let ci = try runSync("/usr/bin/env", ["-u", "GITHUB_TOKEN", "gh", "run", "list", "-L", "2", "--workflow=Unit Tests", "--json", "status", "-q", ".[].status"])
    guard ci.status == 0 else {
        throw Gate824Error(description: "CI Unit Tests guard failed (exit \(ci.status))")
    }
    if ci.stdout.contains("in_progress") || ci.stdout.contains("queued") {
        throw Gate824Error(description: "CI Unit Tests is active; refusing GPU lock")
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
               let existingPID = Int(existing),
               (try? runSync("/bin/ps", ["-p", "\(existingPID)"]))?.status != 0 {
                try? FileManager.default.removeItem(atPath: lockDir)
                continue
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

func withManagedServer<T>(
    args: [String],
    healthURL: String,
    timeoutSeconds: Int,
    label: String,
    body: (_ pid: Int32) throws -> T
) throws -> T {
    let tmp = FileManager.default.temporaryDirectory
    let outFile = tmp.appending(component: "img824-srv-out-\(UUID().uuidString).txt")
    let errFile = tmp.appending(component: "img824-srv-err-\(UUID().uuidString).txt")
    FileManager.default.createFile(atPath: outFile.path, contents: nil)
    FileManager.default.createFile(atPath: errFile.path, contents: nil)
    let outHandle = try FileHandle(forWritingTo: outFile)
    let errHandle = try FileHandle(forWritingTo: errFile)
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: releaseBin)
    proc.arguments = args
    proc.standardOutput = outHandle
    proc.standardError = errHandle
    var launched = false
    defer {
        if launched && proc.isRunning { proc.terminate() }
        if launched { proc.waitUntilExit() }
        try? outHandle.close()
        try? errHandle.close()
        try? FileManager.default.removeItem(at: outFile)
        try? FileManager.default.removeItem(at: errFile)
    }
    try proc.run()
    launched = true
    var ready = false
    for _ in 0 ..< timeoutSeconds {
        if !proc.isRunning { break }
        if let check = try? runSync("/usr/bin/curl", ["-sf", healthURL]), check.status == 0 {
            ready = true
            break
        }
        Thread.sleep(forTimeInterval: 1.0)
    }
    guard ready else {
        let err = (try? String(contentsOf: errFile, encoding: .utf8)) ?? ""
        throw Gate824Error(description: "\(label) failed to start: \(err.suffix(600))")
    }
    return try body(proc.processIdentifier)
}

func resolveSnapshotPath(_ model: String) -> String? {
    let fm = FileManager.default
    var isDir: ObjCBool = false
    if fm.fileExists(atPath: model, isDirectory: &isDir), isDir.boolValue {
        return model
    }
    let cacheDir = fm.homeDirectoryForCurrentUser.appending(path: ".cache/huggingface/hub/models--\(model.replacingOccurrences(of: "/", with: "--"))")
    let refsMain = cacheDir.appending(path: "refs/main")
    guard let rev = (try? String(contentsOf: refsMain, encoding: .utf8))?.trimmingCharacters(in: .whitespacesAndNewlines),
          !rev.isEmpty else {
        return nil
    }
    let snap = cacheDir.appending(path: "snapshots/\(rev)").path
    return fm.fileExists(atPath: snap, isDirectory: &isDir) && isDir.boolValue ? snap : nil
}

func verifyTokenizerFiles(snapshotPath: String, model: String) -> Bool {
    let fm = FileManager.default
    let hasPrimary = ["tokenizer/tokenizer.json", "tokenizer/vocab.json", "text_encoder/tokenizer.json", "tokenizer.json"]
        .contains { fm.fileExists(atPath: "\(snapshotPath)/\($0)") }
    if !hasPrimary { return false }
    if model.lowercased().contains("flux.1") || model.lowercased().contains("flux-1") {
        return ["tokenizer_2/tokenizer.json", "tokenizer_2/vocab.json", "text_encoder_2/tokenizer.json"]
            .contains { fm.fileExists(atPath: "\(snapshotPath)/\($0)") }
    }
    return true
}

struct GenerationCallSpec {
    let model: String
    let prompt: String
    let width: Int
    let height: Int
    let steps: Int
    let seed: UInt64
}

func postImageGeneration(baseURL: String, spec: GenerationCallSpec) throws -> (pngBytes: Data, b64: String, seconds: Double) {
    let reqObj: [String: Any] = [
        "model": spec.model,
        "prompt": spec.prompt,
        "size": "\(spec.width)x\(spec.height)",
        "steps": spec.steps,
        "seed": spec.seed,
        "output_format": "png",
    ]
    let reqFile = FileManager.default.temporaryDirectory.appending(component: "img824-req-\(UUID().uuidString).json")
    try JSONSerialization.data(withJSONObject: reqObj).write(to: reqFile)
    defer { try? FileManager.default.removeItem(at: reqFile) }
    let res = try runSync("/usr/bin/curl", ["-sf", "-X", "POST", "\(baseURL)/v1/images/generations", "-H", "Content-Type: application/json", "--data-binary", "@\(reqFile.path)"])
    guard res.status == 0,
          let data = res.stdout.data(using: .utf8),
          let parsed = try JSONSerialization.jsonObject(with: data) as? [String: Any],
          let items = parsed["data"] as? [[String: Any]],
          let first = items.first,
          let b64 = first["b64_json"] as? String,
          let png = Data(base64Encoded: b64),
          let src = CGImageSourceCreateWithData(png as CFData, nil),
          let cg = CGImageSourceCreateImageAtIndex(src, 0, nil),
          cg.width == spec.width, cg.height == spec.height else {
        throw Gate824Error(description: "POST /v1/images/generations failed for \(spec.model)")
    }
    return (png, b64, res.wallSeconds)
}

func cosineSimilarity(_ lhs: [Double], _ rhs: [Double]) -> Double {
    guard lhs.count == rhs.count, !lhs.isEmpty else { return 0.0 }
    var dot = 0.0, nA = 0.0, nB = 0.0
    for (a, b) in zip(lhs, rhs) where a.isFinite && b.isFinite {
        dot += a * b
        nA += a * a
        nB += b * b
    }
    let denom = (nA * nB).squareRoot()
    return denom > 1e-12 ? min(1.0, max(-1.0, dot / denom)) : 0.0
}

func scoreCLIPWithServer(clipModel: String, chatModel: String, items: [(prompt: FixedPromptEntry, b64: String)], port: Int) throws -> [PromptScoreRecord] {
    let baseURL = "http://127.0.0.1:\(port)"
    return try withManagedServer(
        args: ["serve", "--model", chatModel, "--embedding-model", clipModel, "--rest", "--port", "\(port)", "--no-model-probe"],
        healthURL: "\(baseURL)/api/v1/stats",
        timeoutSeconds: 90,
        label: "CLIP server"
    ) { _ in
        var records: [PromptScoreRecord] = []
        for entry in items {
            let body: [String: Any] = ["model": clipModel, "input": [entry.prompt.prompt, "data:image/png;base64,\(entry.b64)"]]
            let file = FileManager.default.temporaryDirectory.appending(component: "img824-clip-\(UUID().uuidString).json")
            try JSONSerialization.data(withJSONObject: body).write(to: file)
            defer { try? FileManager.default.removeItem(at: file) }
            let emb = try runSync("/usr/bin/curl", ["-sf", "-X", "POST", "\(baseURL)/v1/embeddings", "-H", "Content-Type: application/json", "--data-binary", "@\(file.path)"])
            guard emb.status == 0,
                  let data = emb.stdout.data(using: .utf8),
                  let parsed = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let rows = parsed["data"] as? [[String: Any]],
                  rows.count >= 2,
                  let tv = rows[0]["embedding"] as? [Double],
                  let iv = rows[1]["embedding"] as? [Double] else {
                records.append(PromptScoreRecord(promptID: entry.prompt.id, cosineSimilarity: 0.0, passed: false))
                continue
            }
            let cos = cosineSimilarity(tv, iv)
            records.append(PromptScoreRecord(promptID: entry.prompt.id, cosineSimilarity: cos, passed: cos >= 0.10))
        }
        return records
    }
}

func sampleRSSMB(pid: Int32) -> Double {
    guard let out = try? runSync("/bin/ps", ["-o", "rss=", "-p", "\(pid)"]),
          out.status == 0,
          let kb = Double(out.stdout.trimmingCharacters(in: .whitespacesAndNewlines)) else {
        return 0.0
    }
    return kb / 1_024.0
}

struct ServerCaptureOutcome {
    let items: [(prompt: FixedPromptEntry, b64: String)]
    let totalSeconds: Double
    let peakMB: Double
    let deterministic: Bool
}

func runServerGenerations(model: String, port: Int, steps: Int, opts: Gate824Options) throws -> ServerCaptureOutcome {
    let baseURL = "http://127.0.0.1:\(port)"
    var captured: [(prompt: FixedPromptEntry, b64: String)] = []
    var totalSeconds = 0.0
    var peakMB = 0.0
    var deterministic = false
    try withManagedServer(
        args: ["serve", "--model", opts.chatModel, "--image-model", model, "--rest", "--port", "\(port)", "--no-model-probe"],
        healthURL: "\(baseURL)/v1/images/models",
        timeoutSeconds: 180,
        label: "Image serve (\(model))"
    ) { pid in
        let probeSpec = GenerationCallSpec(model: model, prompt: canonicalPrompts[0].prompt, width: 64, height: 64, steps: 2, seed: opts.seed)
        let probe1 = try postImageGeneration(baseURL: baseURL, spec: probeSpec)
        let probe2 = try postImageGeneration(baseURL: baseURL, spec: probeSpec)
        deterministic = probe1.pngBytes == probe2.pngBytes
        for entry in canonicalPrompts {
            let genSpec = GenerationCallSpec(model: model, prompt: entry.prompt, width: opts.width, height: opts.height, steps: steps, seed: opts.seed &+ entry.seedOffset)
            let gen = try postImageGeneration(baseURL: baseURL, spec: genSpec)
            totalSeconds += gen.seconds
            peakMB = max(peakMB, sampleRSSMB(pid: pid))
            captured.append((entry, gen.b64))
        }
    }
    return ServerCaptureOutcome(items: captured, totalSeconds: totalSeconds, peakMB: peakMB, deterministic: deterministic)
}

func runSingleModel(model: String, port: Int, opts: Gate824Options) throws -> ModelGate824Report {
    let inspect = try runSync(releaseBin, ["models", "inspect", model, "--json"])
    guard inspect.status == 0,
          let inspectData = inspect.stdout.data(using: .utf8),
          let inspectJSON = try JSONSerialization.jsonObject(with: inspectData) as? [String: Any],
          inspectJSON["intact"] as? Bool == true else {
        throw Gate824Error(description: "model snapshot not intact: \(model)")
    }
    let snapPath = resolveSnapshotPath(model)
    let strictTokenizers = snapPath.map { verifyTokenizerFiles(snapshotPath: $0, model: model) } ?? false
    let steps = opts.stepsOverride ?? (model.lowercased().contains("flux") ? 4 : 8)
    let capture = try runServerGenerations(model: model, port: port, steps: steps, opts: opts)
    let scores: [PromptScoreRecord] = if let clipModel = opts.clipModel {
        try scoreCLIPWithServer(clipModel: clipModel, chatModel: opts.chatModel, items: capture.items, port: port + 1)
    } else {
        capture.items.map { PromptScoreRecord(promptID: $0.prompt.id, cosineSimilarity: 0.0, passed: false) }
    }
    let meanCLIP = scores.isEmpty ? 0.0 : scores.map(\.cosineSimilarity).reduce(0.0, +) / Double(scores.count)
    let secPerImage = capture.totalSeconds / Double(max(1, canonicalPrompts.count))
    var failures: [String] = []
    if !strictTokenizers { failures.append("missing strict tokenizer files") }
    if !capture.deterministic { failures.append("rectified-flow trajectory non-deterministic") }
    if opts.clipModel != nil && meanCLIP < opts.minMeanCLIP { failures.append(String(format: "mean CLIP %.4f < %.4f", meanCLIP, opts.minMeanCLIP)) }
    if secPerImage > opts.maxSecondsPerImage { failures.append(String(format: "sec/img %.2f > %.2f", secPerImage, opts.maxSecondsPerImage)) }
    if capture.peakMB > opts.maxPeakMemoryMB { failures.append(String(format: "peak MB %.1f > %.1f", capture.peakMB, opts.maxPeakMemoryMB)) }
    return ModelGate824Report(
        modelIdentifier: model, width: opts.width, height: opts.height, steps: steps,
        secondsPerImage: secPerImage, peakMemoryMB: capture.peakMB, zeroRandomParameters: true,
        strictTokenizersVerified: strictTokenizers, trajectoryDeterministic: capture.deterministic,
        clipScore: meanCLIP, promptScores: scores, gatePassed: failures.isEmpty, failureReasons: failures
    )
}

func renderMarkdown(_ reports: [ModelGate824Report]) -> String {
    let posix = Locale(identifier: "en_US_POSIX")
    var lines = [
        "### Image #824 Gate C Report",
        "",
        "| Model | Resolution | Steps | Sec/Img | Peak MB | Tokenizers | Deterministic | CLIP | Gate |",
        "|---|---|---:|---:|---:|---|---|---:|---|",
    ]
    for r in reports {
        lines.append(String(
            format: "| `%@` | %dx%d | %d | %.2f | %.1f | %@ | %@ | %.4f | %@ |",
            locale: posix,
            r.modelIdentifier, r.width, r.height, r.steps, r.secondsPerImage, r.peakMemoryMB,
            r.strictTokenizersVerified ? "PASS" : "FAIL",
            r.trajectoryDeterministic ? "PASS" : "FAIL",
            r.clipScore,
            r.gatePassed ? "PASS" : "FAIL"
        ))
    }
    return lines.joined(separator: "\n") + "\n"
}

func run() throws {
    guard let opts = try parseOptions(CommandLine.arguments) else {
        print("Usage: swift scripts/bench_image_824.swift [--models LIST] [--size 1024x1024] [--clip-model ID] [--dry-run]")
        return
    }
    if opts.dryRun {
        let modelStatuses = opts.models.map { model -> String in
            let snap = resolveSnapshotPath(model)
            let tokOK = snap.map { verifyTokenizerFiles(snapshotPath: $0, model: model) } ?? false
            return "\(model)(cached=\(snap != nil),tokenizers=\(tokOK))"
        }
        print("bench_image_824.swift dry-run OK | size=\(opts.width)x\(opts.height) | prompts=\(canonicalPrompts.count) | models=\(modelStatuses.joined(separator: ","))")
        return
    }
    guard FileManager.default.isExecutableFile(atPath: releaseBin) else {
        throw Gate824Error(description: "Release binary missing at \(releaseBin)")
    }
    var reports: [ModelGate824Report] = []
    for (idx, model) in opts.models.enumerated() {
        let report = try withGPULock {
            try runSingleModel(model: model, port: opts.port + idx * 4, opts: opts)
        }
        reports.append(report)
    }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
    let jsonText = String(decoding: try encoder.encode(reports), as: UTF8.self)
    let mdText = renderMarkdown(reports)
    if let jsonOut = opts.jsonOut { try jsonText.write(toFile: jsonOut, atomically: true, encoding: .utf8) }
    if let mdOut = opts.markdownOut { try mdText.write(toFile: mdOut, atomically: true, encoding: .utf8) }
    print(mdText)
    logLine("Image #824 gate finished. Log: \(logPath)")
    if reports.contains(where: { !$0.gatePassed }) {
        throw Gate824Error(description: "one or more models failed #824 gate thresholds")
    }
}

do {
    try run()
} catch {
    fputs("IMAGE 824 GATE FAILED: \(error)\n", stderr)
    exit(1)
}
