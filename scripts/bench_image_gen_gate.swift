#!/usr/bin/env swift
import Foundation
import ImageIO

struct GateError: Error, CustomStringConvertible {
    let description: String
}

struct CmdOutput {
    let status: Int32
    let stdout: String
    let stderr: String
    let wallSeconds: Double
}

struct GateOptions {
    var models: [String] = [
        "Tongyi-MAI/Z-Image-Turbo",
        "black-forest-labs/FLUX.1-schnell",
    ]
    var chatModel = "mlx-community/Qwen3-0.6B-4bit"
    var size = "1024x1024"
    var steps = 8
    var seed: UInt64 = 42
    var prompt = "Volcanic basalt sea stacks illuminated by emerald aurora borealis, crisp photographic detail"
    var clipModel: String?
    var port = 18_840
    var dryRun = false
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
let logPath = "\(logDir)/image-gen-gate-c-\(stamp).log"

func nextArgValue(_ args: [String], index: inout Int, flag: String) throws -> String {
    index += 1
    guard index < args.count else { throw GateError(description: "\(flag) requires a value") }
    return args[index]
}

func applyOption(_ arg: String, args: [String], index: inout Int, opts: inout GateOptions) throws {
    switch arg {
    case "--dry-run":
        opts.dryRun = true
    case "--models":
        let raw = try nextArgValue(args, index: &index, flag: arg)
        opts.models = raw.split(separator: ",").map { String($0).trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    case "--model":
        opts.chatModel = try nextArgValue(args, index: &index, flag: arg)
    case "--size":
        opts.size = try nextArgValue(args, index: &index, flag: arg)
    case "--steps":
        let raw = try nextArgValue(args, index: &index, flag: arg)
        guard let v = Int(raw), v > 0 else { throw GateError(description: "invalid --steps") }
        opts.steps = v
    case "--seed":
        let raw = try nextArgValue(args, index: &index, flag: arg)
        guard let v = UInt64(raw) else { throw GateError(description: "invalid --seed") }
        opts.seed = v
    case "--prompt":
        opts.prompt = try nextArgValue(args, index: &index, flag: arg)
    case "--clip-model":
        opts.clipModel = try nextArgValue(args, index: &index, flag: arg)
    case "--port":
        let raw = try nextArgValue(args, index: &index, flag: arg)
        guard let v = Int(raw), v > 1024 else { throw GateError(description: "invalid --port") }
        opts.port = v
    default:
        throw GateError(description: "unknown option: \(arg)")
    }
}

func parseOptions(_ args: [String]) throws -> GateOptions {
    var opts = GateOptions()
    var idx = 1
    while idx < args.count {
        try applyOption(args[idx], args: args, index: &idx, opts: &opts)
        idx += 1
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

func runSync(_ exe: String, _ args: [String]) throws -> CmdOutput {
    let start = Date()
    let tmpDir = FileManager.default.temporaryDirectory
    let outFile = tmpDir.appending(component: "img-gate-out-\(UUID().uuidString).txt")
    let errFile = tmpDir.appending(component: "img-gate-err-\(UUID().uuidString).txt")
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
        throw GateError(description: "CI Unit Tests guard failed (exit \(ci.status)): \(ci.stderr.trimmingCharacters(in: .whitespacesAndNewlines))")
    }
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
    body: (_ loadSeconds: Double) throws -> T
) throws -> T {
    let tmpDir = FileManager.default.temporaryDirectory
    let outFile = tmpDir.appending(component: "img-gate-srv-out-\(UUID().uuidString).txt")
    let errFile = tmpDir.appending(component: "img-gate-srv-err-\(UUID().uuidString).txt")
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
    let started = Date()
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
        if proc.isRunning { proc.terminate() }
        proc.waitUntilExit()
        waited = true
        try? errHandle.close()
        let err = (try? String(contentsOf: errFile, encoding: .utf8)) ?? ""
        throw GateError(description: "\(label) failed to start: \(err.suffix(600))")
    }
    let loadSeconds = Date().timeIntervalSince(started)
    return try body(loadSeconds)
}

func decodePNGDimensions(_ data: Data) throws -> (width: Int, height: Int) {
    guard let src = CGImageSourceCreateWithData(data as CFData, nil),
          let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        throw GateError(description: "response image is not a valid decodable PNG")
    }
    return (img.width, img.height)
}

func cosineSimilarity(_ lhs: [Double], _ rhs: [Double]) -> Double? {
    guard lhs.count == rhs.count, !lhs.isEmpty else { return nil }
    var dot = 0.0
    var nA = 0.0
    var nB = 0.0
    for (a, b) in zip(lhs, rhs) where a.isFinite && b.isFinite {
        dot += a * b
        nA += a * a
        nB += b * b
    }
    let denom = (nA * nB).squareRoot()
    return denom > 1e-12 ? (dot / denom) : nil
}

func measureCLIPScore(clipModel: String, chatModel: String, prompt: String, imageBase64: String, port: Int) throws -> Double? {
    let baseURL = "http://127.0.0.1:\(port)"
    return try withManagedServer(
        args: ["serve", "--model", chatModel, "--embedding-model", clipModel, "--rest", "--port", "\(port)", "--no-model-probe"],
        healthURL: "\(baseURL)/api/v1/stats",
        timeoutSeconds: 90,
        label: "CLIP/SigLIP server"
    ) { _ in
        let bodyObj: [String: Any] = ["model": clipModel, "input": [prompt, "data:image/png;base64,\(imageBase64)"]]
        let payloadFile = FileManager.default.temporaryDirectory.appending(component: "img-gate-clip-\(UUID().uuidString).json")
        try JSONSerialization.data(withJSONObject: bodyObj).write(to: payloadFile)
        defer { try? FileManager.default.removeItem(at: payloadFile) }
        let emb = try runSync("/usr/bin/curl", ["-sf", "-X", "POST", "\(baseURL)/v1/embeddings", "-H", "Content-Type: application/json", "--data-binary", "@\(payloadFile.path)"])
        guard emb.status == 0,
              let data = emb.stdout.data(using: .utf8),
              let parsed = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let items = parsed["data"] as? [[String: Any]],
              items.count >= 2,
              let textVec = items[0]["embedding"] as? [Double],
              let imgVec = items[1]["embedding"] as? [Double] else {
            return nil
        }
        return cosineSimilarity(textVec, imgVec)
    }
}

func runSingleModelGate(model: String, port: Int, opts: GateOptions) throws {
    let inspect = try runSync(releaseBin, ["models", "inspect", model, "--json"])
    guard inspect.status == 0,
          let inspectData = inspect.stdout.data(using: .utf8),
          let inspectJSON = try JSONSerialization.jsonObject(with: inspectData) as? [String: Any],
          inspectJSON["intact"] as? Bool == true else {
        throw GateError(description: "Model snapshot not intact: \(model)")
    }
    let baseURL = "http://127.0.0.1:\(port)"
    let result: (loadSec: Double, genSec: Double, dims: (Int, Int), bytes: Int, b64: String) = try withManagedServer(
        args: ["serve", "--model", opts.chatModel, "--image-model", model, "--rest", "--port", "\(port)", "--no-model-probe"],
        healthURL: "\(baseURL)/v1/images/models",
        timeoutSeconds: 180,
        label: "Strict image serve (\(model))"
    ) { loadSec in
        let reqObj: [String: Any] = [
            "model": model, "prompt": opts.prompt, "size": opts.size,
            "steps": opts.steps, "seed": opts.seed, "output_format": "png",
        ]
        let reqFile = FileManager.default.temporaryDirectory.appending(component: "img-gate-req-\(UUID().uuidString).json")
        try JSONSerialization.data(withJSONObject: reqObj).write(to: reqFile)
        defer { try? FileManager.default.removeItem(at: reqFile) }
        let gen = try runSync("/usr/bin/curl", ["-sf", "-X", "POST", "\(baseURL)/v1/images/generations", "-H", "Content-Type: application/json", "--data-binary", "@\(reqFile.path)"])
        guard gen.status == 0,
              let genData = gen.stdout.data(using: .utf8),
              let parsed = try JSONSerialization.jsonObject(with: genData) as? [String: Any],
              let items = parsed["data"] as? [[String: Any]],
              let first = items.first,
              let b64 = first["b64_json"] as? String,
              let pngBytes = Data(base64Encoded: b64) else {
            throw GateError(description: "POST /v1/images/generations failed for \(model): \(gen.stderr.prefix(400))")
        }
        let dims = try decodePNGDimensions(pngBytes)
        return (loadSec, gen.wallSeconds, dims, pngBytes.count, b64)
    }
    var clipNote = "clip=skipped"
    if let clipModel = opts.clipModel {
        if let score = try measureCLIPScore(clipModel: clipModel, chatModel: opts.chatModel, prompt: opts.prompt, imageBase64: result.b64, port: port + 1) {
            clipNote = String(format: "clip=%.4f", score)
        } else {
            clipNote = "clip=unavailable"
        }
    }
    logLine(String(
        format: "PASS %@ | strict_load=%.2fs | gen=%.2fs | dims=%dx%d | bytes=%d | steps=%d | %@",
        model, result.loadSec, result.genSec, result.dims.0, result.dims.1, result.bytes, opts.steps, clipNote
    ))
}

func run() throws {
    let opts = try parseOptions(CommandLine.arguments)
    if opts.dryRun {
        print("bench_image_gen_gate.swift dry-run OK | models=\(opts.models.joined(separator: ",")) | chat_model=\(opts.chatModel) | size=\(opts.size) | steps=\(opts.steps) | clip=\(opts.clipModel ?? "none")")
        return
    }
    guard FileManager.default.isExecutableFile(atPath: releaseBin) else {
        throw GateError(description: "Release binary missing at \(releaseBin); build Release first")
    }
    for (idx, model) in opts.models.enumerated() {
        try withGPULock {
            try runSingleModelGate(model: model, port: opts.port + idx * 4, opts: opts)
        }
    }
    logLine("Image Generation Gate C completed. Log: \(logPath)")
}

do {
    try run()
} catch {
    fputs("IMAGE GEN GATE C FAILED: \(error)\n", stderr)
    exit(1)
}
