#!/usr/bin/env swift
import Foundation

let usageText = """
    Usage:
      ./scripts/probe_prefix_bench.swift [--url http://127.0.0.1:8080] [--model basalt] [--prefix-tokens 4096,16384] [--k 1,3,6] [--max-tokens 32] [--cache-pin SECONDS] [--dry-run] [--log PATH]

    Measure shared-KV prefix reuse across k probe suffixes on a live `basalt serve` endpoint.
    For each prefix size and k, compares k cold probes (distinct x-basalt-cache-key) against
    k sequential and k concurrent probes sharing one x-basalt-cache-key, recording prefill ms,
    TTFT, cached_tokens / prefix_tokens, peak GPU memory and eviction deltas from /api/v1/stats.
    """

struct BenchOptions: Sendable {
    var url = "http://127.0.0.1:8080"
    var model = "basalt"
    var prefixTokens = [4096, 16384]
    var kValues = [1, 3, 6]
    var maxTokens = 32
    var cachePinSeconds: Int?
    var dryRun = false
    var logPath: String?
}

struct SSEChunk: Decodable, Sendable {
    struct Choice: Decodable, Sendable {
        struct Delta: Decodable, Sendable {
            let content: String?
            let reasoning_content: String?
        }
        let delta: Delta
    }
    struct Usage: Decodable, Sendable {
        struct PromptDetails: Decodable, Sendable {
            let cached_tokens: Int
        }
        let prompt_tokens: Int
        let completion_tokens: Int
        let prompt_tokens_details: PromptDetails?
    }
    let choices: [Choice]?
    let usage: Usage?
}

struct StatsSnapshot: Decodable, Sendable {
    struct MemoryInfo: Decodable, Sendable {
        struct Limits: Decodable, Sendable {
            let promptCacheBytes: Int?
            let promptCacheBudgetBytes: Int?
            let promptCacheEvictions: Int?
        }
        let limits: Limits?
    }
    struct CacheInfo: Decodable, Sendable {
        let hits: Int?
        let misses: Int?
        let evictions: Int?
        let cached_tokens: Int?
        let cached_bytes: Int64?
    }
    let gpuActiveBytes: Int64?
    let gpuPeakBytes: Int64?
    let modelRAMMB: Int?
    let timeToFirstToken: Double?
    let memory: MemoryInfo?
    let cache: CacheInfo?

    var evictions: Int {
        max(memory?.limits?.promptCacheEvictions ?? 0, cache?.evictions ?? 0)
    }

    var peakGPUMB: Double {
        Double(gpuPeakBytes ?? 0) / 1_048_576.0
    }
}

struct ProbeSample: Sendable {
    let index: Int
    let promptTokens: Int
    let cachedTokens: Int
    let completionTokens: Int
    let ttftMs: Double
    let wallMs: Double
}

struct GroupSummary: Sendable {
    let targetPrefixTokens: Int
    let measuredPrefixTokens: Int
    let k: Int
    let mode: String
    let wallMs: Double
    let meanPrefillMs: Double
    let p50TtftMs: Double
    let reuseRatio: Double
    let speedupVsCold: Double
    let peakGPUMB: Double
    let evictionsDelta: Int
}

struct BenchError: Error, CustomStringConvertible {
    let description: String
}

func parseIntList(_ raw: String) -> [Int]? {
    let parts = raw.split(separator: ",", omittingEmptySubsequences: false)
    let parsed = parts.compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
    guard !parsed.isEmpty, parsed.count == parts.count, parsed.allSatisfy({ $0 > 0 }) else { return nil }
    return parsed
}

func applyOption(_ flag: String, value: String, to options: inout BenchOptions) -> Bool {
    switch flag {
    case "--url":
        options.url = value.hasSuffix("/") ? String(value.dropLast()) : value
        return true
    case "--model":
        options.model = value
        return true
    case "--prefix-tokens":
        guard let list = parseIntList(value) else { return false }
        options.prefixTokens = list
        return true
    case "--k":
        guard let list = parseIntList(value) else { return false }
        options.kValues = list
        return true
    case "--max-tokens":
        guard let count = Int(value), count > 0 else { return false }
        options.maxTokens = count
        return true
    case "--cache-pin":
        guard let seconds = Int(value), seconds > 0 else { return false }
        options.cachePinSeconds = seconds
        return true
    case "--log":
        options.logPath = value
        return true
    default:
        return false
    }
}

func parseOptions(_ arguments: [String]) -> BenchOptions? {
    var options = BenchOptions()
    var rest = arguments[...]
    while let flag = rest.popFirst() {
        if flag == "-h" || flag == "--help" { return nil }
        if flag == "--dry-run" {
            options.dryRun = true
            continue
        }
        guard let value = rest.popFirst(), applyOption(flag, value: value, to: &options) else { return nil }
    }
    return options
}

func shell(_ arguments: [String]) -> String {
    let process = Process()
    let pipe = Pipe()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    process.arguments = arguments
    process.standardOutput = pipe
    process.standardError = FileHandle.nullDevice
    try? process.run()
    process.waitUntilExit()
    return String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        .trimmingCharacters(in: .whitespacesAndNewlines)
}

func buildPrefix(targetTokens: Int) -> String {
    let header = """
        [System]
        You are an engineering assistant operating under a shared agent harness.
        Follow every repository invariant, keep diffs minimal, and verify outputs deterministically.

        [Skills]
        - skill: swift-64-verification — enforce strict Swift 6 concurrency, zero comments, bounded function size.
        - skill: kv-cache-analysis — compare prefix token reuse ratios, prefill latency, and eviction counts.
        - skill: harness-probing — evaluate small variant suffixes over a shared system and document prefix.

        [Document]
        """
    let targetChars = max(header.count + 256, targetTokens * 4)
    var chunks = [header]
    var total = header.count
    var section = 1
    while total < targetChars {
        let paragraph = "Section \(section): deterministic architecture note covering target module \(section % 17), cache namespace budget \(section * 13), invariant check \(section % 7), and latency telemetry record \(section * 29).\n"
        chunks.append(paragraph)
        total += paragraph.count
        section += 1
    }
    return chunks.joined(separator: "\n")
}

func variantSuffix(index: Int) -> String {
    let focus = [
        "audit module dependencies and list cyclic risks in two concise bullets",
        "summarize memory budget constraints and eviction triggers in two concise bullets",
        "check strict concurrency boundaries and actor ownership in two concise bullets",
        "inspect prompt cache namespace isolation and key hygiene in two concise bullets",
        "review error handling and cancellation safety paths in two concise bullets",
        "verify deterministic seed and tie-breaking contracts in two concise bullets",
    ][index % 6]
    return "\n\n[Probe Variant \(index + 1)]\nTask: \(focus). Reply concisely."
}

func makeRequest(
    urlString: String, method: String, cacheKey: String? = nil, cachePinSeconds: Int? = nil
) throws -> URLRequest {
    guard let url = URL(string: urlString) else {
        throw BenchError(description: "invalid URL: \(urlString)")
    }
    var request = URLRequest(url: url)
    request.httpMethod = method
    request.timeoutInterval = 600
    if let apiKey = ProcessInfo.processInfo.environment["BASALT_API_KEY"], !apiKey.isEmpty {
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
    }
    if let cacheKey {
        request.setValue(cacheKey, forHTTPHeaderField: "x-basalt-cache-key")
    }
    if let cachePinSeconds, cachePinSeconds > 0 {
        request.setValue("\(cachePinSeconds)", forHTTPHeaderField: "x-basalt-cache-pin")
    }
    return request
}

func fetchStats(options: BenchOptions) async -> StatsSnapshot? {
    guard let request = try? makeRequest(urlString: options.url + "/api/v1/stats", method: "GET"),
          let (data, response) = try? await URLSession.shared.data(for: request),
          (response as? HTTPURLResponse)?.statusCode == 200 else {
        return nil
    }
    return try? JSONDecoder().decode(StatsSnapshot.self, from: data)
}

func elapsedMs(since started: ContinuousClock.Instant) -> Double {
    let duration = ContinuousClock.now - started
    let seconds = Double(duration.components.seconds)
    let attoseconds = Double(duration.components.attoseconds) / 1e18
    return (seconds + attoseconds) * 1000.0
}

func sendStreamingProbe(
    prompt: String, cacheKey: String, maxTokens: Int, index: Int, options: BenchOptions, pinSeconds: Int? = nil
) async throws -> ProbeSample {
    var request = try makeRequest(
        urlString: options.url + "/v1/chat/completions",
        method: "POST",
        cacheKey: cacheKey,
        cachePinSeconds: pinSeconds
    )
    request.setValue("application/json", forHTTPHeaderField: "Content-Type")
    let body: [String: Any] = [
        "model": options.model,
        "temperature": 0,
        "max_tokens": maxTokens,
        "stream": true,
        "stream_options": ["include_usage": true],
        "enable_thinking": false,
        "messages": [["role": "user", "content": prompt]],
    ]
    request.httpBody = try JSONSerialization.data(withJSONObject: body)
    let started = ContinuousClock.now
    let (bytes, response) = try await URLSession.shared.bytes(for: request)
    let status = (response as? HTTPURLResponse)?.statusCode ?? -1
    guard status == 200 else {
        throw BenchError(description: "HTTP \(status) on probe \(index) (cacheKey=\(cacheKey))")
    }
    var firstTokenMs: Double?
    var usage: SSEChunk.Usage?
    let decoder = JSONDecoder()
    for try await line in bytes.lines {
        guard line.hasPrefix("data: ") else { continue }
        let payload = String(line.dropFirst(6)).trimmingCharacters(in: .whitespaces)
        if payload == "[DONE]" { break }
        guard let chunk = try? decoder.decode(SSEChunk.self, from: Data(payload.utf8)) else { continue }
        if firstTokenMs == nil, let delta = chunk.choices?.first?.delta,
           !(delta.content ?? "").isEmpty || !(delta.reasoning_content ?? "").isEmpty {
            firstTokenMs = elapsedMs(since: started)
        }
        if let reported = chunk.usage { usage = reported }
    }
    let wallMs = elapsedMs(since: started)
    let ttftMs = firstTokenMs ?? wallMs
    return ProbeSample(
        index: index,
        promptTokens: usage?.prompt_tokens ?? 0,
        cachedTokens: usage?.prompt_tokens_details?.cached_tokens ?? 0,
        completionTokens: usage?.completion_tokens ?? 0,
        ttftMs: ttftMs,
        wallMs: wallMs
    )
}

func median(_ values: [Double]) -> Double {
    guard !values.isEmpty else { return 0 }
    let sorted = values.sorted()
    let mid = sorted.count / 2
    return sorted.count.isMultiple(of: 2) ? (sorted[mid - 1] + sorted[mid]) / 2.0 : sorted[mid]
}

struct GroupContext: Sendable {
    let targetPrefix: Int
    let measuredPrefix: Int
    let k: Int
    let mode: String
    let coldWallMs: Double
}

struct GroupMeasurement: Sendable {
    let samples: [ProbeSample]
    let wallMs: Double
    let statsBefore: StatsSnapshot?
    let statsAfter: StatsSnapshot?
}

func summarizeGroup(_ context: GroupContext, _ measurement: GroupMeasurement) -> GroupSummary {
    let ordered = measurement.samples.sorted { $0.index < $1.index }
    let reuseSamples = ordered.count > 1 ? Array(ordered.dropFirst()) : ordered
    let denom = max(1, context.measuredPrefix)
    let meanReuse = reuseSamples.reduce(0.0) { $0 + Double($1.cachedTokens) / Double(denom) } / Double(max(1, reuseSamples.count))
    let meanPrefill = ordered.reduce(0.0) { $0 + $1.ttftMs } / Double(max(1, ordered.count))
    let p50Ttft = median(ordered.map(\.ttftMs))
    let speedup = measurement.wallMs > 0 ? context.coldWallMs / measurement.wallMs : 1.0
    let peakMB = max(measurement.statsBefore?.peakGPUMB ?? 0, measurement.statsAfter?.peakGPUMB ?? 0)
    let evictions = max(0, (measurement.statsAfter?.evictions ?? 0) - (measurement.statsBefore?.evictions ?? 0))
    return GroupSummary(
        targetPrefixTokens: context.targetPrefix,
        measuredPrefixTokens: context.measuredPrefix,
        k: context.k,
        mode: context.mode,
        wallMs: measurement.wallMs,
        meanPrefillMs: meanPrefill,
        p50TtftMs: p50Ttft,
        reuseRatio: meanReuse,
        speedupVsCold: speedup,
        peakGPUMB: peakMB,
        evictionsDelta: evictions
    )
}

func runSequentialGroup(
    prefix: String, k: Int, keyForIndex: (Int) -> String, options: BenchOptions, pinSeconds: Int? = nil
) async throws -> (samples: [ProbeSample], wallMs: Double) {
    let started = ContinuousClock.now
    var samples: [ProbeSample] = []
    for index in 0 ..< k {
        let prompt = prefix + variantSuffix(index: index)
        samples.append(try await sendStreamingProbe(
            prompt: prompt, cacheKey: keyForIndex(index), maxTokens: options.maxTokens, index: index, options: options, pinSeconds: pinSeconds
        ))
    }
    return (samples, elapsedMs(since: started))
}

func runConcurrentGroup(
    prefix: String, k: Int, sharedKey: String, options: BenchOptions, pinSeconds: Int? = nil
) async throws -> (samples: [ProbeSample], wallMs: Double) {
    let started = ContinuousClock.now
    let samples = try await withThrowingTaskGroup(of: ProbeSample.self) { group in
        for index in 0 ..< k {
            let prompt = prefix + variantSuffix(index: index)
            group.addTask {
                try await sendStreamingProbe(
                    prompt: prompt, cacheKey: sharedKey, maxTokens: options.maxTokens, index: index, options: options, pinSeconds: pinSeconds
                )
            }
        }
        var collected: [ProbeSample] = []
        for try await sample in group { collected.append(sample) }
        return collected
    }
    return (samples, elapsedMs(since: started))
}

func formatMarkdownTable(_ rows: [GroupSummary]) -> String {
    var lines = [
        "| prefix_tokens | k | mode | wall_ms | prefill_ms | ttft_p50_ms | cached/prefix (2..k) | speedup_vs_cold | peak_gpu_mb | evictions |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows {
        lines.append(String(
            format: "| %d (%d) | %d | %@ | %.1f | %.1f | %.1f | %.3f | %.2fx | %.1f | %d |",
            row.measuredPrefixTokens, row.targetPrefixTokens, row.k, row.mode,
            row.wallMs, row.meanPrefillMs, row.p50TtftMs, row.reuseRatio,
            row.speedupVsCold, row.peakGPUMB, row.evictionsDelta
        ))
    }
    return lines.joined(separator: "\n")
}

struct DryRunPlan: Encodable, Sendable {
    struct PrefixPlan: Encodable, Sendable {
        let targetTokens: Int
        let charCount: Int
    }
    let dryRun: Bool
    let url: String
    let model: String
    let prefixTokens: [Int]
    let kValues: [Int]
    let maxTokens: Int
    let cachePinSeconds: Int?
    let prefixes: [PrefixPlan]
    let modes: [String]
}

func emitDryRunPlan(_ options: BenchOptions) {
    let prefixes = options.prefixTokens.map { target in
        DryRunPlan.PrefixPlan(targetTokens: target, charCount: buildPrefix(targetTokens: target).count)
    }
    let plan = DryRunPlan(
        dryRun: true,
        url: options.url,
        model: options.model,
        prefixTokens: options.prefixTokens,
        kValues: options.kValues,
        maxTokens: options.maxTokens,
        cachePinSeconds: options.cachePinSeconds,
        prefixes: prefixes,
        modes: ["cold", "shared-seq", "shared-conc"]
    )
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    if let data = try? encoder.encode(plan) {
        print(String(decoding: data, as: UTF8.self))
    }
}

guard let options = parseOptions(Array(CommandLine.arguments.dropFirst())) else {
    print(usageText)
    exit(CommandLine.arguments.contains("-h") || CommandLine.arguments.contains("--help") ? 0 : 2)
}

if options.dryRun {
    emitDryRunPlan(options)
    exit(0)
}

let repoRoot = URL(fileURLWithPath: CommandLine.arguments[0]).standardizedFileURL
    .deletingLastPathComponent().deletingLastPathComponent().path
let runStamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
let resolvedLogPath = options.logPath ?? (repoRoot + "/logs/probe_prefix_bench-\(runStamp).log")
let logDirectory = URL(fileURLWithPath: resolvedLogPath).deletingLastPathComponent().path
try? FileManager.default.createDirectory(atPath: logDirectory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
FileManager.default.createFile(atPath: resolvedLogPath, contents: nil, attributes: [.posixPermissions: 0o600])
guard let logHandle = FileHandle(forWritingAtPath: resolvedLogPath) else {
    print("FAIL cannot open log file \(resolvedLogPath)")
    exit(1)
}

func emit(_ line: String) {
    let stamped = "\(ISO8601DateFormatter().string(from: Date())) \(line)"
    print(stamped)
    try? logHandle.write(contentsOf: Data((stamped + "\n").utf8))
}

let commit = shell(["git", "-C", repoRoot, "rev-parse", "--short", "HEAD"])
let chip = shell(["sysctl", "-n", "machdep.cpu.brand_string"])
let memBytes = shell(["sysctl", "-n", "hw.memsize"])
emit("start url=\(options.url) model=\(options.model) prefix_tokens=\(options.prefixTokens) k=\(options.kValues) max_tokens=\(options.maxTokens) commit=\(commit) chip=\(chip) memory=\(memBytes)")

var summaries: [GroupSummary] = []
var failures = 0

for targetPrefix in options.prefixTokens {
    let prefix = buildPrefix(targetTokens: targetPrefix)
    let measureKey = "probe-measure-\(runStamp)-\(targetPrefix)"
    let measuredPrefix: Int
    do {
        let probe = try await sendStreamingProbe(prompt: prefix, cacheKey: measureKey, maxTokens: 1, index: 0, options: options)
        measuredPrefix = max(1, probe.promptTokens)
        emit(String(format: "prefix_calibrated target=%d measured_tokens=%d baseline_prefill_ms=%.1f", targetPrefix, measuredPrefix, probe.ttftMs))
    } catch {
        failures += 1
        emit("FAIL calibrate target=\(targetPrefix) error=\(error)")
        continue
    }

    for k in options.kValues {
        do {
            let coldBefore = await fetchStats(options: options)
            let cold = try await runSequentialGroup(
                prefix: prefix, k: k, keyForIndex: { "probe-cold-\(runStamp)-\(targetPrefix)-k\(k)-\($0)" }, options: options
            )
            let coldAfter = await fetchStats(options: options)
            summaries.append(summarizeGroup(
                GroupContext(targetPrefix: targetPrefix, measuredPrefix: measuredPrefix, k: k, mode: "cold", coldWallMs: cold.wallMs),
                GroupMeasurement(samples: cold.samples, wallMs: cold.wallMs, statsBefore: coldBefore, statsAfter: coldAfter)
            ))

            let seqKey = "probe-seq-\(runStamp)-\(targetPrefix)-k\(k)"
            let seqBefore = await fetchStats(options: options)
            let seq = try await runSequentialGroup(
                prefix: prefix, k: k, keyForIndex: { _ in seqKey }, options: options, pinSeconds: options.cachePinSeconds
            )
            let seqAfter = await fetchStats(options: options)
            summaries.append(summarizeGroup(
                GroupContext(targetPrefix: targetPrefix, measuredPrefix: measuredPrefix, k: k, mode: "shared-seq", coldWallMs: cold.wallMs),
                GroupMeasurement(samples: seq.samples, wallMs: seq.wallMs, statsBefore: seqBefore, statsAfter: seqAfter)
            ))

            let concKey = "probe-conc-\(runStamp)-\(targetPrefix)-k\(k)"
            let concBefore = await fetchStats(options: options)
            let conc = try await runConcurrentGroup(
                prefix: prefix, k: k, sharedKey: concKey, options: options, pinSeconds: options.cachePinSeconds
            )
            let concAfter = await fetchStats(options: options)
            summaries.append(summarizeGroup(
                GroupContext(targetPrefix: targetPrefix, measuredPrefix: measuredPrefix, k: k, mode: "shared-conc", coldWallMs: cold.wallMs),
                GroupMeasurement(samples: conc.samples, wallMs: conc.wallMs, statsBefore: concBefore, statsAfter: concAfter)
            ))
        } catch {
            failures += 1
            emit("FAIL group target=\(targetPrefix) k=\(k) error=\(error)")
        }
    }
}

let table = formatMarkdownTable(summaries)
print("\n" + table)
try? logHandle.write(contentsOf: Data(("\n" + table + "\n").utf8))
emit("done failures=\(failures) log=\(resolvedLogPath)")
exit(failures == 0 ? 0 : 1)
