#!/usr/bin/env swift
import Foundation
import Synchronization

let usage = """
    Usage:
      caffeinate -dims ./scripts/merge_gate.swift --model <repo> [--binary path] [--port N] [--serve-arg ARG]... [--label text] [--image path] [--log path] [--out dir]

    Post-merge gate: serves the merged build on one real model, sends a checkable
    math problem with thinking on and off, a coding task, a two-turn conversation
    and, with --image, a low and a high detail image over streaming
    /v1/chat/completions, analyses the thinking of every case, and saves each
    response with the /api/v1/stats and /v1/telemetry/frontier snapshots.
    It takes the GPU lock /private/tmp/basalt-gpu.lock and holds it for this one
    model. Start it through the agent bus, which CI also claims (#950):
    AGENT_NAME=<me>-gate bus run --claim "<what>" -- caffeinate -dims swift scripts/merge_gate.swift ...
    (caffeinate: a run takes longer than 15 minutes on a large model).

    Options:
      --model      HF repo id in the local cache (required)
      --binary     basalt binary (default: .build/release/basalt in this checkout)
      --port       REST port for basalt serve (default: 8089)
      --serve-arg  extra arguments for basalt serve, split on spaces, repeatable,
                   e.g. --serve-arg --mtp --serve-arg "--mtp-model org/x" --serve-arg "--kv-bits 4";
                   --seed 1 is added unless --seed is given
      --label      run label in the log and the artifact path (default: gate)
      --image      image file; adds image-low and image-high cases
      --log        log file, appended (default: logs/merge-gate-<date>.log)
      --out        artifact directory (default: logs/merge-gate/<label>-<timestamp>/)
      --soak-rounds  number of sequential non-prefix soak requests (default: 25, 0 skips)
      -h, --help   show this help
    """

struct Options {
    var model = ""
    var binary = ""
    var port = 8089
    var serveArgs: [String] = []
    var label = "gate"
    var image: String?
    var log: String?
    var out: String?
    var soakRounds = 25
}

func parse(_ arguments: [String]) -> Options? {
    var options = Options()
    var rest = arguments[...]
    while let flag = rest.popFirst() {
        if flag == "-h" || flag == "--help" { return nil }
        guard let value = rest.popFirst() else { return nil }
        switch flag {
        case "--model": options.model = value
        case "--binary": options.binary = value
        case "--port": guard let port = Int(value), (1 ... 65535).contains(port) else { return nil }; options.port = port
        case "--serve-arg": options.serveArgs += value.split(separator: " ").map(String.init)
        case "--label": guard !value.isEmpty, !value.contains("/"), !value.contains(" ") else { return nil }; options.label = value
        case "--image": options.image = value
        case "--log": options.log = value
        case "--out": options.out = value
        case "--soak-rounds": guard let rounds = Int(value), rounds >= 0 else { return nil }; options.soakRounds = rounds
        default: return nil
        }
    }
    return options.model.isEmpty ? nil : options
}

guard let options = parse(Array(CommandLine.arguments.dropFirst())) else {
    print(usage)
    exit(CommandLine.arguments.contains("-h") || CommandLine.arguments.contains("--help") ? 0 : 2)
}

let repo = URL(fileURLWithPath: CommandLine.arguments[0]).standardizedFileURL
    .deletingLastPathComponent().deletingLastPathComponent().path
let binary = options.binary.isEmpty ? repo + "/.build/release/basalt" : URL(fileURLWithPath: options.binary).path
let lockDirectory = "/private/tmp/basalt-gpu.lock"
let pid = String(ProcessInfo.processInfo.processIdentifier)
let started = Date()
let stamp = ISO8601DateFormatter().string(from: started).replacingOccurrences(of: ":", with: "")
let logPath = options.log.map { URL(fileURLWithPath: $0).path } ?? repo + "/logs/merge-gate-\(stamp.prefix(10)).log"
let outDir = options.out.map { URL(fileURLWithPath: $0).path } ?? repo + "/logs/merge-gate/\(options.label)-\(stamp)"
let serveArguments = ["serve", "--rest", "--model", options.model, "--port", String(options.port)]
    + (options.serveArgs.contains("--seed") ? [] : ["--seed", "1"]) + options.serveArgs
let problem = "A bakery bakes 24 trays of 18 cookies. It sells three quarters of the cookies at 2 dollars each and the rest at 1 dollar each, then pays 150 dollars for ingredients. How many dollars of profit does it make? End with the answer as a single integer on its own line."
let expectedAnswer = 606
let codeTask = "Write a Swift function `func isPalindrome(_ s: String) -> Bool` that ignores case and every character that is not a letter or a digit. Reply with the code only."
let systemPrompt = "You are a careful assistant. Answer briefly and exactly. When a question asks for a number, end with that number on its own line."
let thinkingBudget = 8192

do {
    try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
    try FileManager.default.createDirectory(atPath: (logPath as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
} catch {
    print("FAIL cannot create \(outDir) or the log directory: \(error)")
    exit(1)
}
if !FileManager.default.fileExists(atPath: logPath) { FileManager.default.createFile(atPath: logPath, contents: nil) }
guard let logHandle = FileHandle(forWritingAtPath: logPath) else {
    print("FAIL cannot open the log file \(logPath)")
    exit(1)
}
_ = try? logHandle.seekToEnd()

final class GateState: Sendable {
    let server = Mutex<Process?>(nil)
    let lockHeld = Mutex(false)
    let failures = Atomic<Int>(0)
}

let state = GateState()

struct GateError: Error, CustomStringConvertible {
    let description: String
}

func log(_ step: String, _ result: String) {
    let line = "\(ISO8601DateFormatter().string(from: Date())) \(options.model) \(options.label) \(step) \(result)"
    print(line)
    fflush(stdout)
    do {
        try logHandle.write(contentsOf: Data((line + "\n").utf8))
    } catch {
        FileHandle.standardError.write(Data("FAIL log write \(error)\n".utf8))
    }
}

func fail(_ step: String, _ detail: String) {
    state.failures.add(1, ordering: .relaxed)
    log("FAIL", "\(step) \(detail)")
}

func run(_ executable: String, _ arguments: [String], keepErrors: Bool = true) -> (status: Int32, output: String) {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: executable)
    process.arguments = arguments
    process.currentDirectoryURL = URL(fileURLWithPath: repo)
    let pipe = Pipe()
    process.standardOutput = pipe
    process.standardError = keepErrors ? pipe : FileHandle.nullDevice
    do { try process.run() } catch { return (-1, "\(error)") }
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    return (process.terminationStatus, String(decoding: data, as: UTF8.self))
}

func trimmed(_ text: String) -> String { text.trimmingCharacters(in: .whitespacesAndNewlines) }

func inspect() -> String? {
    let result = run(binary, ["models", "inspect", options.model, "--json"])
    guard let start = result.output.firstIndex(of: "{"),
          let report = try? JSONSerialization.jsonObject(with: Data(result.output[start...].utf8)) as? [String: Any]
    else {
        fail("inspect", "exit=\(result.status) \(result.output.suffix(300))")
        return nil
    }
    guard report["intact"] as? Bool == true else {
        fail("inspect", "not intact: \(report["errors"] ?? "no errors reported")")
        return nil
    }
    let path = report["path"] as? String ?? ""
    log("inspect", "intact path=\(path)")
    return path.isEmpty ? "unknown" : URL(fileURLWithPath: path).lastPathComponent
}

func header(revision: String) {
    let commit = trimmed(run("/usr/bin/git", ["rev-parse", "HEAD"], keepErrors: false).output)
    let chip = trimmed(run("/usr/sbin/sysctl", ["-n", "machdep.cpu.brand_string"]).output)
    let memory = (Int64(trimmed(run("/usr/sbin/sysctl", ["-n", "hw.memsize"]).output)) ?? 0) >> 30
    log("header", "commit=\(commit.isEmpty ? "unknown" : commit) revision=\(revision) chip=\(chip) memory=\(memory)GB binary=\(binary) serve=\(serveArguments.joined(separator: " ")) out=\(outDir)")
}

func lockOwner() -> String {
    trimmed((try? String(contentsOfFile: lockDirectory + "/owner", encoding: .utf8)) ?? "")
}

func reclaimIfStale(owner: String) -> Bool {
    guard let holder = Int32(owner), kill(holder, 0) != 0, errno == ESRCH else { return false }
    unlink(lockDirectory + "/owner")
    rmdir(lockDirectory)
    log("lock", "reclaimed from pid \(holder), which no longer runs")
    return true
}

func takeLock() -> Bool? {
    guard mkdir(lockDirectory, 0o755) == 0 else { return false }
    state.lockHeld.withLock { $0 = true }
    do {
        try pid.write(toFile: lockDirectory + "/owner", atomically: true, encoding: .utf8)
    } catch {
        state.lockHeld.withLock { $0 = false }
        rmdir(lockDirectory)
        fail("lock", "cannot write the owner file: \(error)")
        return nil
    }
    log("lock", "acquired pid=\(pid)")
    return true
}

func acquireLock() async -> Bool {
    var reported = ""
    while true {
        guard let taken = takeLock() else { return false }
        if taken { return true }
        if reclaimIfStale(owner: lockOwner()) { continue }
        let owner = lockOwner()
        let reason = "held by pid \(owner.isEmpty ? "unknown" : owner)"
        if reason != reported { log("lock", "waiting: \(reason)") }
        reported = reason
        try? await Task.sleep(for: .seconds(15))
    }
}

func releaseLock() {
    guard state.lockHeld.withLock({ held in defer { held = false }; return held }) else { return }
    guard lockOwner() == pid else {
        fail("lock", "owner is no longer pid \(pid), left untouched")
        return
    }
    unlink(lockDirectory + "/owner")
    rmdir(lockDirectory)
    log("lock", "released")
}

func startServer() -> Bool {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: binary)
    process.arguments = serveArguments
    process.currentDirectoryURL = URL(fileURLWithPath: repo)
    FileManager.default.createFile(atPath: outDir + "/serve.log", contents: nil)
    let handle = FileHandle(forWritingAtPath: outDir + "/serve.log")
    process.standardOutput = handle
    process.standardError = handle
    process.standardInput = FileHandle.nullDevice
    do { try process.run() } catch {
        fail("serve", "\(error)")
        return false
    }
    state.server.withLock { $0 = process }
    log("serve", "pid=\(process.processIdentifier) log=\(outDir)/serve.log")
    return true
}

func stopServer() {
    guard let process = state.server.withLock({ $0.take() }) else { return }
    if process.isRunning { process.terminate() }
    let deadline = Date().addingTimeInterval(10)
    while process.isRunning, Date() < deadline { usleep(200_000) }
    if process.isRunning {
        kill(process.processIdentifier, SIGKILL)
        process.waitUntilExit()
        log("serve", "killed after 10 s")
    }
    log("serve", "stopped status=\(process.terminationStatus)")
}

func url(_ path: String) -> URL { URL(string: "http://127.0.0.1:\(options.port)\(path)")! }

func waitReady(timeout: TimeInterval = 1200) async -> Bool {
    let begin = Date()
    while Date().timeIntervalSince(begin) < timeout {
        guard state.server.withLock({ $0?.isRunning ?? false }) else {
            fail("ready", "basalt serve exited, see \(outDir)/serve.log")
            return false
        }
        let response = (try? await URLSession.shared.data(from: url("/v1/health/ready")))?.1 as? HTTPURLResponse
        if response?.statusCode == 200 {
            log("ready", String(format: "load=%.1fs", Date().timeIntervalSince(begin)))
            return true
        }
        try? await Task.sleep(for: .seconds(2))
    }
    fail("ready", "not ready after \(Int(timeout)) s")
    return false
}

func finish() -> Never {
    stopServer()
    releaseLock()
    let failures = state.failures.load(ordering: .relaxed)
    log("done", "failures=\(failures) wall=\(Int(Date().timeIntervalSince(started)))s out=\(outDir) log=\(logPath)")
    exit(failures == 0 ? 0 : 1)
}

signal(SIGPIPE, SIG_IGN)
let signalSources = [SIGINT, SIGTERM, SIGHUP].map { signalNumber in
    signal(signalNumber, SIG_IGN)
    let source = DispatchSource.makeSignalSource(signal: signalNumber, queue: .global())
    source.setEventHandler {
        fail("signal", "interrupted by signal \(signalNumber)")
        stopServer()
        releaseLock()
        exit(128 + signalNumber)
    }
    source.resume()
    return source
}

struct Outcome {
    var reasoning = ""
    var content = ""
    var finish = ""
    var promptTokens = 0
    var completionTokens = 0
    var reasoningTokens = 0
    var cachedTokens = 0
    var reasoningTruncated = false
    var ttft: Double?
    var wall = 0.0

    var decodeTPS: Double? {
        guard let ttft, wall > ttft, completionTokens > 1 else { return nil }
        return Double(completionTokens - 1) / (wall - ttft)
    }

    var json: [String: Any] {
        ["reasoning": reasoning, "content": content, "finish_reason": finish, "prompt_tokens": promptTokens,
         "completion_tokens": completionTokens, "reasoning_tokens": reasoningTokens, "cached_tokens": cachedTokens,
         "reasoning_truncated": reasoningTruncated, "ttft_s": ttft.map { $0 as Any } ?? NSNull(), "wall_s": wall,
         "decode_tps": decodeTPS.map { $0 as Any } ?? NSNull()]
    }
}

func read(_ usage: [String: Any], into outcome: inout Outcome) {
    outcome.promptTokens = usage["prompt_tokens"] as? Int ?? 0
    outcome.completionTokens = usage["completion_tokens"] as? Int ?? 0
    let prompt = usage["prompt_tokens_details"] as? [String: Any] ?? [:]
    let completion = usage["completion_tokens_details"] as? [String: Any] ?? [:]
    outcome.cachedTokens = prompt["cached_tokens"] as? Int ?? 0
    outcome.reasoningTokens = completion["reasoning_tokens"] as? Int ?? 0
    outcome.reasoningTruncated = completion["reasoning_truncated"] as? Bool ?? false
}

func absorb(_ line: String, into outcome: inout Outcome, at elapsed: Double) throws {
    guard line.hasPrefix("data: "), line != "data: [DONE]",
          let frame = try JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8)) as? [String: Any]
    else { return }
    if let error = frame["error"] { throw GateError(description: "stream error \(error)") }
    if let usage = frame["usage"] as? [String: Any] { read(usage, into: &outcome) }
    guard let choice = (frame["choices"] as? [[String: Any]])?.first else { return }
    if let finish = choice["finish_reason"] as? String { outcome.finish = finish }
    let delta = choice["delta"] as? [String: Any] ?? [:]
    let reasoning = delta["reasoning_content"] as? String ?? ""
    let content = delta["content"] as? String ?? ""
    if outcome.ttft == nil, !(reasoning + content).isEmpty { outcome.ttft = elapsed }
    outcome.reasoning += reasoning
    outcome.content += content
}

func complete(_ name: String, _ body: [String: Any]) async throws -> Outcome {
    var payload = body
    payload["stream"] = true
    payload["stream_options"] = ["include_usage": true]
    var request = URLRequest(url: url("/v1/chat/completions"))
    request.httpMethod = "POST"
    request.timeoutInterval = 3600
    request.setValue("application/json", forHTTPHeaderField: "Content-Type")
    request.httpBody = try JSONSerialization.data(withJSONObject: payload)
    let begin = Date()
    let (bytes, response) = try await URLSession.shared.bytes(for: request)
    var outcome = Outcome()
    var raw: [String] = []
    for try await line in bytes.lines {
        raw.append(line)
        try absorb(line, into: &outcome, at: Date().timeIntervalSince(begin))
    }
    outcome.wall = Date().timeIntervalSince(begin)
    try raw.joined(separator: "\n").write(toFile: "\(outDir)/\(name).sse", atomically: true, encoding: .utf8)
    let status = (response as? HTTPURLResponse)?.statusCode ?? 0
    guard status == 200 else { throw GateError(description: "HTTP \(status) \(raw.joined(separator: " ").prefix(300))") }
    let data = try JSONSerialization.data(withJSONObject: outcome.json, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: URL(fileURLWithPath: "\(outDir)/\(name).json"))
    return outcome
}

func stats() async -> [String: Any] {
    guard let data = (try? await URLSession.shared.data(from: url("/api/v1/stats")))?.0 else { return [:] }
    return (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
}

func draftDelta(_ before: [String: Any], _ after: [String: Any]) -> String {
    guard let drafted = after["draftTokens"] as? Int, let accepted = after["acceptedDraftTokens"] as? Int else { return "drafts=n/a" }
    let d = drafted - (before["draftTokens"] as? Int ?? 0)
    let a = accepted - (before["acceptedDraftTokens"] as? Int ?? 0)
    return "drafts=\(d) accepted=\(a)" + (d > 0 ? String(format: " acceptance=%.2f", Double(a) / Double(d)) : "")
}

func metrics(_ o: Outcome) -> String {
    let ttft = o.ttft.map { String(format: "%.2fs", $0) } ?? "n/a"
    let tps = o.decodeTPS.map { String(format: "%.1f", $0) } ?? "n/a"
    return String(format: "wall=%.2fs", o.wall)
        + " ttft=\(ttft) prompt=\(o.promptTokens) cached=\(o.cachedTokens) completion=\(o.completionTokens) reasoning=\(o.reasoningTokens) finish=\(o.finish) decode=\(tps)tok/s"
}

func runCase(_ name: String, _ body: [String: Any]) async -> Outcome? {
    let before = await stats()
    do {
        let outcome = try await complete(name, body)
        log(name, metrics(outcome) + " " + draftDelta(before, await stats()))
        return outcome
    } catch {
        fail(name, "\(error)")
        return nil
    }
}

func loopScore(_ text: String) -> Double {
    let words = text.split(whereSeparator: \.isWhitespace)
    guard words.count >= 8 else { return 0 }
    var seen = Set<String>()
    var repeated = 0
    for start in 0 ... words.count - 8 where !seen.insert(words[start ..< start + 8].joined(separator: " ")).inserted {
        repeated += 1
    }
    return Double(repeated) / Double(words.count - 7)
}

func lastInteger(_ text: String) -> Int? {
    text.matches(of: #/-?\d[\d,]*/#).last.flatMap { Int($0.output.replacingOccurrences(of: ",", with: "")) }
}

func analyse(_ name: String, _ o: Outcome, maxTokens: Int) -> [String] {
    let loop = loopScore(o.reasoning)
    let truncated = o.finish == "length" || o.reasoningTruncated
    let empty = trimmed(o.content).isEmpty
    var issues: [String] = []
    if o.reasoningTokens == 0 { issues.append("no-thinking") }
    if truncated { issues.append("truncated") }
    if loop > 0.2 { issues.append("loop") }
    if empty { issues.append("empty-answer") }
    let share = String(format: "vs_max_tokens=%.2f budget_share=%.2f loop=%.3f",
                       Double(o.reasoningTokens) / Double(max(maxTokens, 1)), Double(o.reasoningTokens) / Double(thinkingBudget), loop)
    log("THINK", "\(name) reasoning_tokens=\(o.reasoningTokens) max_tokens=\(maxTokens) thinking_budget=\(thinkingBudget) \(share) finish=\(o.finish) reasoning_truncated=\(o.reasoningTruncated) empty_answer=\(empty) issues=\(issues.isEmpty ? "none" : issues.joined(separator: ","))")
    return issues.map { "\(name):\($0)" }
}

func request(_ messages: [[String: Any]], thinking: Bool, maxTokens: Int) -> [String: Any] {
    var body: [String: Any] = ["messages": messages, "max_tokens": maxTokens, "temperature": 0.7,
                               "enable_thinking": thinking, "reasoning_effort": thinking ? "high" : "none"]
    if thinking { body["thinking_budget"] = thinkingBudget }
    return body
}

func user(_ content: Any) -> [[String: Any]] { [["role": "user", "content": content]] }

func thinkingCase(_ name: String, _ messages: [[String: Any]], maxTokens: Int) async -> (outcome: Outcome?, issues: [String]) {
    guard let outcome = await runCase(name, request(messages, thinking: true, maxTokens: maxTokens)) else { return (nil, []) }
    return (outcome, analyse(name, outcome, maxTokens: maxTokens))
}

func graded(_ name: String, _ outcome: Outcome?) -> Bool? {
    guard let outcome else { return nil }
    let got = lastInteger(outcome.content)
    log(name, "answer=\(got.map(String.init) ?? "none") expected=\(expectedAnswer) correct=\(got == expectedAnswer)")
    return got == expectedAnswer
}

func reasoningCases() async -> [String] {
    let on = await thinkingCase("reasoning-check", user(problem), maxTokens: 2048)
    let off = await runCase("reasoning-nothink", request(user(problem), thinking: false, maxTokens: 2048))
    let onRight = graded("reasoning-check", on.outcome)
    let offRight = graded("reasoning-nothink", off)
    var findings = on.issues
    if onRight == false { findings.append("reasoning-check:wrong") }
    if offRight == false { findings.append("reasoning-nothink:wrong") }
    if onRight == false, offRight == true { findings.append("reasoning-check:thinking-hurt") }
    let changed = onRight != nil && offRight != nil && onRight != offRight
    log("THINK", "compare on=\(onRight.map(String.init) ?? "failed") off=\(offRight.map(String.init) ?? "failed") changed_correctness=\(changed)")
    return findings
}

func codeCase() async -> [String] {
    let (outcome, issues) = await thinkingCase("code", user(codeTask), maxTokens: 1024)
    guard let outcome else { return [] }
    let hasFunction = outcome.content.contains("func isPalindrome")
    log("code", "has_function=\(hasFunction)")
    return issues + (hasFunction ? [] : ["code:no-function"])
}

func twoTurnCase() async -> [String] {
    let first: [[String: Any]] = [["role": "system", "content": systemPrompt]]
        + user("List three prime numbers greater than 50, one per line.")
    let one = await thinkingCase("two-turn-1", first, maxTokens: 1024)
    guard let answer = one.outcome?.content else { return one.issues }
    let second = first + [["role": "assistant", "content": answer]] + user("Now give the sum of those three numbers.")
    let two = await thinkingCase("two-turn-2", second, maxTokens: 1024)
    guard let warm = two.outcome else { return one.issues + two.issues }
    let reuse = Double(warm.cachedTokens) / Double(max(warm.promptTokens, 1))
    log("two-turn", "cached_prompt_tokens=\(warm.cachedTokens)/\(warm.promptTokens) " + String(format: "reuse=%.2f", reuse))
    return one.issues + two.issues + (warm.cachedTokens == 0 ? ["two-turn:no-prefix-reuse"] : [])
}

func imageCases(_ path: String) async -> [String] {
    guard let data = FileManager.default.contents(atPath: path) else {
        fail("image", "cannot read \(path)")
        return []
    }
    let ext = (path as NSString).pathExtension.lowercased()
    let mime = ["png": "image/png", "webp": "image/webp", "gif": "image/gif"][ext] ?? "image/jpeg"
    let dataURL = "data:\(mime);base64,\(data.base64EncodedString())"
    var tokens: [String: Int] = [:]
    for detail in ["low", "high"] {
        let content: [[String: Any]] = [["type": "text", "text": "Describe this image in one sentence."],
                                        ["type": "image_url", "image_url": ["url": dataURL, "detail": detail]]]
        if let outcome = await runCase("image-\(detail)", request(user(content), thinking: false, maxTokens: 128)) {
            tokens[detail] = outcome.promptTokens
        }
    }
    log("image", "prompt_tokens low=\(tokens["low"].map(String.init) ?? "n/a") high=\(tokens["high"].map(String.init) ?? "n/a")")
    guard let low = tokens["low"], let high = tokens["high"] else { return [] }
    return low < high ? [] : ["image:detail-ignored"]
}

func telemetrySummary(_ stats: [String: Any], _ frontier: [String: Any]) -> String {
    func value(_ object: Any?, _ key: String) -> String {
        let snake = key.replacingOccurrences(of: "([a-z])([A-Z])", with: "$1_$2", options: .regularExpression).lowercased()
        let dictionary = object as? [String: Any]
        return (dictionary?[key] ?? dictionary?[snake]).map { "\($0)" } ?? "n/a"
    }
    let degenerate = ((stats["health"] as? [String: Any])?["degenerateOutputs"] as? [String: Int] ?? [:]).values.reduce(0, +)
    let peak = Double(stats["gpuPeakBytes"] as? Int ?? 0) / Double(1 << 30)
    return "tps=\(value(stats, "tokensPerSecond")) ttft=\(value(stats, "timeToFirstToken"))"
        + String(format: " gpu_peak=%.2fGB", peak)
        + " pressure=\(value(stats["memory"], "pressure")) cache_hits=\(value(stats["cache"], "hits"))"
        + " cache_misses=\(value(stats["cache"], "misses")) cached_tokens=\(value(stats["cache"], "cachedTokens"))"
        + " drafts=\(value(stats, "draftTokens")) accepted=\(value(stats, "acceptedDraftTokens")) degenerate=\(degenerate)"
        + " reasoning_samples=\(value(frontier["reasoning"], "sampleCount")) loop_rate=\(value(frontier["reasoning"], "meanNgramLoopRate"))"
        + " truncation_rate=\(value(frontier["reasoning"], "budgetTruncationRate"))"
}

func saveTelemetry() async {
    var snapshots: [String: [String: Any]] = [:]
    for (path, file) in [("/api/v1/stats", "stats"), ("/v1/telemetry/frontier", "frontier")] {
        do {
            let (data, _) = try await URLSession.shared.data(from: url(path))
            try data.write(to: URL(fileURLWithPath: "\(outDir)/\(file).json"))
            snapshots[file] = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        } catch {
            fail("telemetry", "\(path) \(error)")
        }
    }
    log("telemetry", telemetrySummary(snapshots["stats"] ?? [:], snapshots["frontier"] ?? [:]))
}

func serverRSSMB() -> Double? {
    guard let pid = state.server.withLock({ $0?.processIdentifier }),
          let kb = Double(trimmed(run("/bin/ps", ["-o", "rss=", "-p", "\(pid)"], keepErrors: false).output)), kb > 0 else { return nil }
    return kb / 1024.0
}

func soakCase(rounds: Int) async -> [String] {
    guard rounds > 0 else { return [] }
    var findings: [String] = [], logs: [[String: Any]] = [], walls: [Double] = []
    var baselineRSS: Double?, lastRSS: Double?
    for round in 1 ... rounds {
        let prompt = "Soak round \(round) id=\(stamp)-\(round): reply with the integer \(100 + round) only."
        guard let outcome = await runCase("soak-\(round)", request(user(prompt), thinking: false, maxTokens: 32)) else {
            findings.append("soak:round-\(round)-failed"); break
        }
        walls.append(outcome.wall)
        let rss = serverRSSMB()
        if round >= min(5, rounds), baselineRSS == nil { baselineRSS = rss }
        if let rss { lastRSS = rss }
        logs.append(["round": round, "wall_s": outcome.wall, "rss_mb": rss as Any, "completion_tokens": outcome.completionTokens])
    }
    let rssDelta = baselineRSS.flatMap { base in lastRSS.map { $0 - base } } ?? 0
    let head = Array(walls.prefix(5)).sorted(), tail = Array(walls.suffix(5)).sorted()
    let headMed = head.isEmpty ? 0 : head[head.count / 2], tailMed = tail.isEmpty ? 0 : tail[tail.count / 2]
    let slowdown = headMed > 1e-6 ? (tailMed / headMed) : 1.0
    if rssDelta > 50.0 { findings.append("soak:rss-growth") }
    if rounds >= 10, slowdown > 2.5 { findings.append("soak:slowdown") }
    let summary: [String: Any] = ["rounds": rounds, "completed": logs.count, "baseline_rss_mb": baselineRSS as Any, "final_rss_mb": lastRSS as Any, "rss_delta_mb": rssDelta, "head_median_s": headMed, "tail_median_s": tailMed, "slowdown_ratio": slowdown, "samples": logs]
    if let data = try? JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys]) {
        try? data.write(to: URL(fileURLWithPath: "\(outDir)/soak.json"))
    }
    log("soak", String(format: "rounds=%d completed=%d rss_delta=%.1fMB slowdown=%.2fx", rounds, logs.count, rssDelta, slowdown))
    return findings
}

let revision = inspect()
header(revision: revision ?? "unknown")
guard revision != nil else { finish() }
guard await acquireLock() else { finish() }
guard startServer(), await waitReady() else { finish() }
var findings = await reasoningCases()
findings += await codeCase()
findings += await twoTurnCase()
if let image = options.image { findings += await imageCases(image) }
findings += await soakCase(rounds: options.soakRounds)
await saveTelemetry()
log("verdict", findings.isEmpty ? "ok" : "attention \(findings.joined(separator: " "))")
finish()
