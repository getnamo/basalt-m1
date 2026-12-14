#!/usr/bin/env swift
import CryptoKit
import Foundation

struct GateError: Error, CustomStringConvertible {
    let description: String
}

struct GateOptions {
    var model = "mlx-community/gemma-4-12B-it-qat-4bit"
    var binary = "\(FileManager.default.currentDirectoryPath)/.build/out/Products/Release/Basalt"
    var port = 18999
    var concurrency = [1, 4, 8]
    var prefixTokens = 8192
    var maxTokens = 64
    var targetRatio = 0.90
    var dryRun = false
}

struct StatsPayload: Decodable {
    struct CacheInfo: Decodable {
        let cachedBytes: Int64?
        let cachedTokens: Int?
        let hits: Int?
        let misses: Int?

        enum CodingKeys: String, CodingKey {
            case cachedBytes = "cached_bytes"
            case cachedTokens = "cached_tokens"
            case hits
            case misses
        }
    }
    let gpuPeakBytes: Int64?
    let gpuActiveBytes: Int64?
    let cache: CacheInfo?
}

struct ChatReply: Decodable {
    struct Usage: Decodable {
        let prompt_tokens: Int?
        let completion_tokens: Int
        let prompt_tokens_details: Details?
        struct Details: Decodable {
            let cached_tokens: Int?
        }
    }
    struct Choice: Decodable {
        struct Message: Decodable {
            let content: String?
            let reasoning_content: String?
        }
        let message: Message
    }
    let usage: Usage
    let choices: [Choice]
}

struct RoundMetrics {
    let variant: String
    let concurrency: Int
    let wallSeconds: Double
    let completionTokens: Int
    let reusedTokens: [Int]
    let peakGPUMB: Double
    let cacheBytes: Int64
    let cacheTokens: Int
    let digests: [String]

    var aggregateTokPerSec: Double {
        Double(completionTokens) / max(wallSeconds, 1e-9)
    }

    var bytesPerToken: Double {
        cacheTokens > 0 ? Double(cacheBytes) / Double(cacheTokens) : 0
    }

    var cowCopyBytesAvoided: Double {
        let totalReused = Double(reusedTokens.reduce(0, +))
        let stockCopy = concurrency > 1 ? 2.0 * totalReused * bytesPerToken : totalReused * bytesPerToken
        let tailPerReq = Double(reusedTokens.reduce(0) { $0 + ($1 % 256) }) * bytesPerToken
        return max(0, stockCopy - tailPerReq)
    }
}

let usageText = """
    Usage:
      ./scripts/bench_paged_kv_gate.swift [--model REPO] [--bin PATH] [--port PORT]
          [--concurrency 1,4,8] [--prefix-tokens 8192] [--max-tokens 64]
          [--target-ratio 0.90] [--dry-run]
    """

let fillerSentence = "The grass in the meadow is green. The sky above the meadow is blue. The sun in the sky is yellow. We walk across the meadow and go back to the hill."

let questions = [
    "What colour is the grass?",
    "What colour is the sky?",
    "What colour is the sun?",
    "Which sentence comes after the one about the sky?",
    "How many different sentences does the text repeat?",
    "Which sentence mentions going back?",
    "What is the first sentence of the text?",
    "Which sentence is the shortest?",
]

func applyValueFlag(_ flag: String, value: String, to opts: inout GateOptions) throws {
    switch flag {
    case "--model": opts.model = value
    case "--bin": opts.binary = value
    case "--port":
        guard let v = Int(value), v > 0 else { throw GateError(description: "invalid --port") }
        opts.port = v
    case "--concurrency":
        opts.concurrency = value.split(separator: ",").compactMap { Int($0) }.filter { $0 > 0 }
        guard !opts.concurrency.isEmpty else { throw GateError(description: "empty --concurrency") }
    case "--prefix-tokens":
        guard let v = Int(value), v > 0 else { throw GateError(description: "invalid --prefix-tokens") }
        opts.prefixTokens = v
    case "--max-tokens":
        guard let v = Int(value), v > 0 else { throw GateError(description: "invalid --max-tokens") }
        opts.maxTokens = v
    case "--target-ratio":
        guard let v = Double(value), v > 0 else { throw GateError(description: "invalid --target-ratio") }
        opts.targetRatio = v
    default:
        throw GateError(description: "unknown option: \(flag)")
    }
}

func parseOptions(_ args: [String]) throws -> GateOptions {
    var opts = GateOptions()
    var i = 1
    while i < args.count {
        let arg = args[i]
        if arg == "-h" || arg == "--help" {
            print(usageText)
            exit(0)
        }
        if arg == "--dry-run" {
            opts.dryRun = true
            i += 1
            continue
        }
        guard i + 1 < args.count else { throw GateError(description: "\(arg) requires a value") }
        try applyValueFlag(arg, value: args[i + 1], to: &opts)
        i += 2
    }
    return opts
}

func acquireGPULock() throws {
    let lockPath = "/private/tmp/basalt-gpu.lock"
    do {
        try FileManager.default.createDirectory(atPath: lockPath, withIntermediateDirectories: false)
    } catch {
        throw GateError(description: "GPU lock held at \(lockPath); wait for active GPU run to finish")
    }
}

func releaseGPULock() {
    try? FileManager.default.removeItem(atPath: "/private/tmp/basalt-gpu.lock")
}

func sharedPrefixText(targetTokens: Int) -> String {
    Array(repeating: fillerSentence, count: max(1, targetTokens / 32)).joined(separator: "\n")
}

func serverArguments(opts: GateOptions, maxSlots: Int, paged: Bool) -> [String] {
    var args = [
        "serve",
        "--model", opts.model,
        "--port", String(opts.port),
        "--max-concurrent", String(maxSlots),
        "--batch-slots", String(maxSlots),
    ]
    if paged { args.append("--experimental-paged-kv") }
    return args
}

func spawnServer(opts: GateOptions, maxSlots: Int, paged: Bool, logPath: String) throws -> (Process, FileHandle) {
    FileManager.default.createFile(atPath: logPath, contents: nil)
    guard let handle = FileHandle(forWritingAtPath: logPath) else {
        throw GateError(description: "cannot open server log file \(logPath)")
    }
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: opts.binary)
    proc.arguments = serverArguments(opts: opts, maxSlots: maxSlots, paged: paged)
    proc.standardOutput = handle
    proc.standardError = handle
    try proc.run()
    return (proc, handle)
}

func stopServer(_ proc: Process, handle: FileHandle) {
    if proc.isRunning { proc.terminate() }
    proc.waitUntilExit()
    try? handle.close()
}

func waitUntilReady(baseURL: String, proc: Process, timeoutSeconds: Int = 300) async -> Bool {
    guard let url = URL(string: "\(baseURL)/api/v1/stats") else { return false }
    let deadline = Date().addingTimeInterval(TimeInterval(timeoutSeconds))
    while Date() < deadline {
        if !proc.isRunning { return false }
        if let (_, resp) = try? await URLSession.shared.data(from: url),
           (resp as? HTTPURLResponse)?.statusCode == 200 {
            return true
        }
        try? await Task.sleep(for: .milliseconds(500))
    }
    return false
}

func fetchStats(baseURL: String) async throws -> StatsPayload {
    let (data, _) = try await URLSession.shared.data(from: URL(string: "\(baseURL)/api/v1/stats")!)
    return try JSONDecoder().decode(StatsPayload.self, from: data)
}

func sendChat(
    baseURL: String, messages: [[String: String]], maxTokens: Int
) async throws -> (completion: Int, reused: Int, digest: String) {
    var req = URLRequest(url: URL(string: "\(baseURL)/v1/chat/completions")!)
    req.httpMethod = "POST"
    req.setValue("application/json", forHTTPHeaderField: "Content-Type")
    req.httpBody = try JSONSerialization.data(withJSONObject: [
        "model": "basalt",
        "temperature": 0,
        "max_tokens": maxTokens,
        "messages": messages,
    ])
    req.timeoutInterval = 600
    let (data, resp) = try await URLSession.shared.data(for: req)
    guard (resp as? HTTPURLResponse)?.statusCode == 200 else {
        throw GateError(description: "HTTP \((resp as? HTTPURLResponse)?.statusCode ?? -1): \(String(decoding: data.prefix(300), as: UTF8.self))")
    }
    let reply = try JSONDecoder().decode(ChatReply.self, from: data)
    let msg = reply.choices.first?.message
    let text = (msg?.reasoning_content ?? "") + "\u{0}" + (msg?.content ?? "")
    let digest = SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined().prefix(16)
    let reused = reply.usage.prompt_tokens_details?.cached_tokens ?? 0
    return (reply.usage.completion_tokens, reused, String(digest))
}

func runVariant(opts: GateOptions, variant: String, paged: Bool, prefix: String, logDir: String) async throws -> [RoundMetrics] {
    let maxSlots = max(2, opts.concurrency.max() ?? 1)
    let logPath = "\(logDir)/paged-kv-gate-\(variant).log"
    let (proc, handle) = try spawnServer(opts: opts, maxSlots: maxSlots, paged: paged, logPath: logPath)
    defer { stopServer(proc, handle: handle) }

    let baseURL = "http://127.0.0.1:\(opts.port)"
    guard await waitUntilReady(baseURL: baseURL, proc: proc) else {
        stopServer(proc, handle: handle)
        let tail = (try? String(contentsOfFile: logPath, encoding: .utf8).suffix(600)) ?? ""
        throw GateError(description: "\(variant) server failed to start:\n\(tail)")
    }

    _ = try await sendChat(baseURL: baseURL, messages: [["role": "user", "content": prefix]], maxTokens: 1)
    var results: [RoundMetrics] = []
    for n in opts.concurrency {
        let started = ContinuousClock.now
        let replies = try await withThrowingTaskGroup(of: (Int, Int, Int, String).self) { group in
            for idx in 0 ..< n {
                let q = "Question \(idx + 1): \(questions[idx % questions.count]) Explain in four sentences."
                let msgs = [
                    ["role": "user", "content": prefix],
                    ["role": "assistant", "content": "Ready."],
                    ["role": "user", "content": q],
                ]
                group.addTask {
                    let out = try await sendChat(baseURL: baseURL, messages: msgs, maxTokens: opts.maxTokens)
                    return (idx, out.completion, out.reused, out.digest)
                }
            }
            var ordered: [Int: (Int, Int, String)] = [:]
            for try await item in group { ordered[item.0] = (item.1, item.2, item.3) }
            return (0 ..< n).compactMap { ordered[$0] }
        }
        let wall = (ContinuousClock.now - started) / .seconds(1)
        let stats = try await fetchStats(baseURL: baseURL)
        results.append(RoundMetrics(
            variant: variant,
            concurrency: n,
            wallSeconds: wall,
            completionTokens: replies.reduce(0) { $0 + $1.0 },
            reusedTokens: replies.map(\.1),
            peakGPUMB: Double(stats.gpuPeakBytes ?? 0) / 1_048_576.0,
            cacheBytes: stats.cache?.cachedBytes ?? 0,
            cacheTokens: stats.cache?.cachedTokens ?? 0,
            digests: replies.map(\.2)))
    }
    return results
}

func printSummary(stock: [RoundMetrics], paged: [RoundMetrics], targetRatio: Double) -> Bool {
    print("n | stock_s | paged_s | stock_tok_s | paged_tok_s | ratio | stock_peak_mb | paged_peak_mb | cow_avoided_mb | exact | verdict")
    var allPass = true
    for (s, p) in zip(stock, paged) {
        let ratio = p.aggregateTokPerSec / max(s.aggregateTokPerSec, 1e-9)
        let exact = s.digests == p.digests
        let pass = ratio >= targetRatio && exact
        if !pass { allPass = false }
        print(String(
            format: "%d | %.2f | %.2f | %.2f | %.2f | %.3f | %.1f | %.1f | %.1f | %@ | %@",
            s.concurrency, s.wallSeconds, p.wallSeconds,
            s.aggregateTokPerSec, p.aggregateTokPerSec, ratio,
            s.peakGPUMB, p.peakGPUMB, p.cowCopyBytesAvoided / 1_048_576.0,
            exact ? "yes" : "no", pass ? "GO" : "NO-GO"))
    }
    return allPass
}

func runGate(opts: GateOptions) async throws -> Bool {
    try acquireGPULock()
    defer { releaseGPULock() }
    let logDir = "\(FileManager.default.currentDirectoryPath)/logs"
    try? FileManager.default.createDirectory(atPath: logDir, withIntermediateDirectories: true)
    let prefix = sharedPrefixText(targetTokens: opts.prefixTokens)
    let stock = try await runVariant(opts: opts, variant: "stock-batched", paged: false, prefix: prefix, logDir: logDir)
    let paged = try await runVariant(opts: opts, variant: "paged-batched", paged: true, prefix: prefix, logDir: logDir)
    return printSummary(stock: stock, paged: paged, targetRatio: opts.targetRatio)
}

do {
    let opts = try parseOptions(CommandLine.arguments)
    let maxSlots = max(2, opts.concurrency.max() ?? 1)
    if opts.dryRun {
        print("DRY RUN: binary=\(opts.binary) model=\(opts.model) concurrency=\(opts.concurrency) prefix_tokens=\(opts.prefixTokens) max_tokens=\(opts.maxTokens) target_ratio=\(opts.targetRatio)")
        print("stock args: \(serverArguments(opts: opts, maxSlots: maxSlots, paged: false).joined(separator: " "))")
        print("paged args: \(serverArguments(opts: opts, maxSlots: maxSlots, paged: true).joined(separator: " "))")
        exit(0)
    }
    let passed = try await runGate(opts: opts)
    exit(passed ? 0 : 1)
} catch {
    fputs("FAIL: \(error)\n", stderr)
    exit(1)
}
