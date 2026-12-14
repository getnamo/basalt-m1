import Foundation

struct Gate672Error: Error, CustomStringConvertible {
    let description: String
}

struct Gate672Options {
    var lingModel = "rapid-mlx/Ling-3.0-tiny-MLX-4bit"
    var gemmaModel = "mlx-community/gemma-4-26B-A4B-it-qat-4bit"
    var basaltBin = ".build/release/Basalt"
    var benchBin = ".build/release/PerformanceBenchmark"
    var rapidPython = "python3"
    var wikitextPath: String?
    var maxChunks = 24
    var benchIterations = 5
    var benchTokens = 100
    var skipGemma = false
    var skipPython = false
    var dryRun = false

    static func parse(_ args: [String]) throws -> Gate672Options {
        var opts = Gate672Options()
        var idx = 1
        while idx < args.count {
            let arg = args[idx]
            switch arg {
            case "--dry-run": opts.dryRun = true
            case "--skip-gemma": opts.skipGemma = true
            case "--skip-python": opts.skipPython = true
            case "--ling-model": opts.lingModel = try nextVal(args, &idx, flag: arg)
            case "--gemma-model": opts.gemmaModel = try nextVal(args, &idx, flag: arg)
            case "--basalt-bin": opts.basaltBin = try nextVal(args, &idx, flag: arg)
            case "--bench-bin": opts.benchBin = try nextVal(args, &idx, flag: arg)
            case "--rapid-python": opts.rapidPython = try nextVal(args, &idx, flag: arg)
            case "--wikitext": opts.wikitextPath = try nextVal(args, &idx, flag: arg)
            case "--max-chunks": opts.maxChunks = try nextInt(args, &idx, flag: arg, min: 1)
            case "--iterations": opts.benchIterations = try nextInt(args, &idx, flag: arg, min: 1)
            case "--tokens": opts.benchTokens = try nextInt(args, &idx, flag: arg, min: 16)
            default: throw Gate672Error(description: "unknown option: \(arg)")
            }
            idx += 1
        }
        return opts
    }

    static func nextVal(_ args: [String], _ idx: inout Int, flag: String) throws -> String {
        idx += 1
        guard idx < args.count else { throw Gate672Error(description: "\(flag) requires a value") }
        return args[idx]
    }

    static func nextInt(_ args: [String], _ idx: inout Int, flag: String, min: Int) throws -> Int {
        let raw = try nextVal(args, &idx, flag: flag)
        guard let v = Int(raw), v >= min else { throw Gate672Error(description: "\(flag) must be >= \(min)") }
        return v
    }
}

struct CmdResult {
    let status: Int32
    let stdout: String
    let stderr: String
    let wallSeconds: Double
}

struct ModelEvalRow {
    let model: String
    let revision: String
    let decodeTokPerSec: Double?
    let ttftMs: Double?
    let peakMemoryGB: Double?
    let wikiTokens: Int
    let wikiMeanNLL: Double
    let wikiPPL: Double
    let statsPath: String
    let frontierPath: String
}

enum Gate672Shell {
    static let lockDir = "/private/tmp/basalt-gpu.lock"
    static let root = FileManager.default.currentDirectoryPath
    static let stamp: String = {
        let fmt = DateFormatter()
        fmt.dateFormat = "yyyyMMdd-HHmmss"
        return fmt.string(from: Date())
    }()
    static let logPath = "\(root)/logs/gate672-closure-\(stamp).log"
    static let reportPath = "\(root)/logs/gate672-closure-\(stamp).md"

    static func logLine(_ message: String) {
        let ts = ISO8601DateFormatter().string(from: Date())
        let line = "[\(ts)] \(message)"
        print(line)
        try? FileManager.default.createDirectory(atPath: "\(root)/logs", withIntermediateDirectories: true)
        let data = Data((line + "\n").utf8)
        if let fh = FileHandle(forWritingAtPath: logPath) {
            _ = try? fh.seekToEnd()
            try? fh.write(contentsOf: data)
            try? fh.close()
        } else {
            FileManager.default.createFile(atPath: logPath, contents: data)
        }
    }

    static func runSync(_ exe: String, _ args: [String]) throws -> CmdResult {
        let started = Date()
        let tmp = FileManager.default.temporaryDirectory
        let outURL = tmp.appending(path: "gate672-out-\(UUID().uuidString).log")
        let errURL = tmp.appending(path: "gate672-err-\(UUID().uuidString).log")
        FileManager.default.createFile(atPath: outURL.path, contents: nil)
        FileManager.default.createFile(atPath: errURL.path, contents: nil)
        defer {
            try? FileManager.default.removeItem(at: outURL)
            try? FileManager.default.removeItem(at: errURL)
        }
        let outHandle = try FileHandle(forWritingTo: outURL)
        let errHandle = try FileHandle(forWritingTo: errURL)
        let proc = Process()
        proc.currentDirectoryURL = URL(fileURLWithPath: root)
        proc.executableURL = URL(fileURLWithPath: exe)
        proc.arguments = args
        proc.standardOutput = outHandle
        proc.standardError = errHandle
        try proc.run()
        proc.waitUntilExit()
        try? outHandle.close()
        try? errHandle.close()
        let out = (try? String(contentsOf: outURL, encoding: .utf8)) ?? ""
        let err = (try? String(contentsOf: errURL, encoding: .utf8)) ?? ""
        return CmdResult(status: proc.terminationStatus, stdout: out, stderr: err, wallSeconds: Date().timeIntervalSince(started))
    }

    static func withGPULock<T>(_ label: String, _ body: () throws -> T) throws -> T {
        let ci = try runSync("/usr/bin/env", ["-u", "GITHUB_TOKEN", "gh", "run", "list", "-L", "2", "--workflow=Unit Tests", "--json", "status", "-q", ".[].status"])
        if ci.stdout.contains("in_progress") || ci.stdout.contains("queued") {
            throw Gate672Error(description: "CI Unit Tests is active; refusing GPU lock for \(label)")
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
                   let pid = Int(existing) {
                    let ps = try? runSync("/bin/ps", ["-p", "\(pid)"])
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
}

enum Gate672WikiText {
    static let fetchScript = [
        "import json, urllib.request",
        "url = 'https://datasets-server.huggingface.co/rows?dataset=Salesforce/wikitext&config=wikitext-2-raw-v1&split=test&offset=0&length=100'",
        "req = urllib.request.Request(url, headers={'User-Agent': 'basalt-gate672'})",
        "resp = urllib.request.urlopen(req, timeout=20)",
        "data = json.loads(resp.read().decode('utf-8'))",
        "lines = [r['row']['text'].strip() for r in data.get('rows', []) if r.get('row', {}).get('text', '').strip()]",
        "open('/tmp/basalt-wikitext2-test.txt', 'w', encoding='utf-8').write('\\n'.join(lines))",
        "print(len(lines))",
    ].joined(separator: "; ")

    static func loadChunks(options: Gate672Options) throws -> [String] {
        let cacheURL = URL(fileURLWithPath: "/tmp/basalt-wikitext2-test.txt")
        let sourceText: String
        if let path = options.wikitextPath {
            sourceText = try String(contentsOfFile: (path as NSString).expandingTildeInPath, encoding: .utf8)
        } else if FileManager.default.fileExists(atPath: cacheURL.path) {
            sourceText = try String(contentsOf: cacheURL, encoding: .utf8)
        } else {
            let res = try Gate672Shell.runSync("/usr/bin/env", ["python3", "-c", fetchScript])
            guard res.status == 0, FileManager.default.fileExists(atPath: cacheURL.path) else {
                throw Gate672Error(description: "failed to fetch WikiText-2 test rows; pass --wikitext <path>: \(res.stderr)")
            }
            sourceText = try String(contentsOf: cacheURL, encoding: .utf8)
        }
        return chunkParagraphs(sourceText, targetChars: 1200, limit: options.maxChunks)
    }

    static func chunkParagraphs(_ text: String, targetChars: Int, limit: Int) -> [String] {
        var chunks: [String] = []
        var buffer = ""
        for raw in text.split(separator: "\n") {
            let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty || (line.hasPrefix("=") && line.hasSuffix("=")) { continue }
            if !buffer.isEmpty && buffer.count + line.count + 1 > targetChars {
                chunks.append(buffer)
                buffer = ""
                if chunks.count >= limit { return chunks }
            }
            buffer += buffer.isEmpty ? line : " " + line
        }
        if !buffer.isEmpty && chunks.count < limit { chunks.append(buffer) }
        return chunks
    }
}

enum Gate672ServerClient {
    static func freePort() -> Int { 18672 + Int(ProcessInfo.processInfo.processIdentifier % 500) }

    static func startServer(model: String, port: Int, basaltBin: String, serverLogPath: String) throws -> Process {
        FileManager.default.createFile(atPath: serverLogPath, contents: nil)
        let logHandle = try FileHandle(forWritingTo: URL(fileURLWithPath: serverLogPath))
        let proc = Process()
        proc.currentDirectoryURL = URL(fileURLWithPath: Gate672Shell.root)
        proc.executableURL = URL(fileURLWithPath: "\(Gate672Shell.root)/\(basaltBin)")
        proc.arguments = ["serve", "--rest", "--model", model, "--port", "\(port)"]
        proc.standardOutput = logHandle
        proc.standardError = logHandle
        try proc.run()
        let baseURL = "http://127.0.0.1:\(port)"
        for _ in 0 ..< 180 {
            if !proc.isRunning {
                throw Gate672Error(description: "server exited early for \(model); check \(serverLogPath)")
            }
            let health = try? Gate672Shell.runSync("/usr/bin/curl", ["-sf", "\(baseURL)/api/v1/health"])
            if health?.status == 0 { return proc }
            Thread.sleep(forTimeInterval: 1.0)
        }
        proc.terminate()
        proc.waitUntilExit()
        throw Gate672Error(description: "server readiness timeout for \(model)")
    }

    static func postJSON(_ url: String, payload: [String: Any]) throws -> [String: Any] {
        let data = try JSONSerialization.data(withJSONObject: payload)
        let tmp = FileManager.default.temporaryDirectory.appending(path: "gate672-req-\(UUID().uuidString).json")
        try data.write(to: tmp)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let res = try Gate672Shell.runSync("/usr/bin/curl", ["-sf", "-X", "POST", url, "-H", "Content-Type: application/json", "--data-binary", "@\(tmp.path)"])
        guard res.status == 0,
              let outData = res.stdout.data(using: .utf8),
              let json = try JSONSerialization.jsonObject(with: outData) as? [String: Any] else {
            throw Gate672Error(description: "POST \(url) failed: \(res.stderr)")
        }
        return json
    }

    static func saveGET(_ url: String, to path: String) throws {
        let res = try Gate672Shell.runSync("/usr/bin/curl", ["-sf", url])
        guard res.status == 0 else { throw Gate672Error(description: "GET \(url) failed: \(res.stderr)") }
        try res.stdout.write(toFile: path, atomically: true, encoding: .utf8)
    }

    static func scoreWikiText(baseURL: String, chunks: [String]) throws -> (tokens: Int, meanNLL: Double, ppl: Double) {
        var totalTokens = 0
        var totalNLL = 0.0
        for chunk in chunks {
            let payload: [String: Any] = [
                "messages": [["role": "user", "content": "Continue:"]],
                "completion": [] as [Int],
                "completion_text": chunk,
                "top_logprobs": 1,
            ]
            let json = try postJSON("\(baseURL)/v1/score", payload: payload)
            guard let meanNLL = json["mean_nll"] as? Double,
                  let positions = json["positions"] as? [[String: Any]], !positions.isEmpty else {
                throw Gate672Error(description: "invalid /v1/score payload: \(json)")
            }
            totalTokens += positions.count
            totalNLL += meanNLL * Double(positions.count)
        }
        let avgNLL = totalNLL / Double(max(1, totalTokens))
        return (totalTokens, avgNLL, exp(min(20.0, max(0.0, avgNLL))))
    }
}

enum Gate672Runner {
    static let pythonProbeScript = [
        "import importlib.util, json, mlx_lm, transformers",
        "out = {'mlx_lm': getattr(mlx_lm, '__version__', '?'), 'transformers': getattr(transformers, '__version__', '?'), 'rapid_mlx': importlib.util.find_spec('rapid_mlx') is not None, 'mlx_lm_bailing_hybrid': importlib.util.find_spec('mlx_lm.models.bailing_hybrid') is not None, 'transformers_bailing_hybrid': 'bailing_hybrid' in transformers.CONFIG_MAPPING}",
        "print(json.dumps(out))",
    ].joined(separator: "; ")

    static func inspectModel(_ model: String, basaltBin: String) throws -> String {
        let res = try Gate672Shell.runSync("\(Gate672Shell.root)/\(basaltBin)", ["models", "inspect", model, "--json"])
        guard res.status == 0,
              let data = res.stdout.data(using: .utf8),
              let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              (json["intact"] as? Bool) == true else {
            throw Gate672Error(description: "inspect failed or intact=false for \(model): \(res.stdout) \(res.stderr)")
        }
        return (json["revision"] as? String) ?? "cached"
    }

    static func parseBenchMetrics(_ output: String) -> (tps: Double?, ttftMs: Double?, peakGB: Double?) {
        func extract(_ pattern: String) -> Double? {
            guard let regex = try? NSRegularExpression(pattern: pattern),
                  let match = regex.firstMatch(in: output, range: NSRange(output.startIndex..., in: output)),
                  let range = Range(match.range(at: 1), in: output) else { return nil }
            return Double(output[range])
        }
        let tps = extract(#"TPS\s+avg=([0-9.]+)"#)
            ?? extract(#"Generation:\s+([0-9.]+)\s+tok/s"#)
            ?? extract(#"([0-9.]+)\s+tok/s"#)
        let ttftMs = extract(#"TTFT:\s+([0-9.]+)\s+ms"#)
            ?? extract(#"TTFT\s+avg=([0-9.]+)"#).map { $0 * 1000.0 }
        let peakGB = extract(#"Peak memory:\s+([0-9.]+)\s+GB"#)
            ?? extract(#"Memory \(active\):\s+([0-9.]+)\s+MB"#).map { $0 / 1024.0 }
        return (tps, ttftMs, peakGB)
    }

    static func evaluateModel(_ model: String, tag: String, chunks: [String], options: Gate672Options) throws -> ModelEvalRow {
        let rev = try inspectModel(model, basaltBin: options.basaltBin)
        Gate672Shell.logLine("PASS inspect model=\(model) rev=\(rev)")
        let statsPath = "\(Gate672Shell.root)/logs/gate672-\(tag)-\(Gate672Shell.stamp).stats.json"
        let frontierPath = "\(Gate672Shell.root)/logs/gate672-\(tag)-\(Gate672Shell.stamp).frontier.json"
        let serverLog = "\(Gate672Shell.root)/logs/gate672-\(tag)-server-\(Gate672Shell.stamp).log"

        let pplStats = try Gate672Shell.withGPULock("\(tag)-ppl") {
            let port = Gate672ServerClient.freePort()
            let server = try Gate672ServerClient.startServer(model: model, port: port, basaltBin: options.basaltBin, serverLogPath: serverLog)
            defer {
                if server.isRunning { server.terminate() }
                server.waitUntilExit()
            }
            let baseURL = "http://127.0.0.1:\(port)"
            let scored = try Gate672ServerClient.scoreWikiText(baseURL: baseURL, chunks: chunks)
            _ = try Gate672ServerClient.postJSON("\(baseURL)/v1/chat/completions", payload: [
                "messages": [["role": "user", "content": "Explain unified memory bandwidth on Apple Silicon in two sentences."]],
                "max_tokens": options.benchTokens,
                "temperature": 0.7,
                "seed": 42,
            ])
            try Gate672ServerClient.saveGET("\(baseURL)/api/v1/stats", to: statsPath)
            try Gate672ServerClient.saveGET("\(baseURL)/v1/telemetry/frontier", to: frontierPath)
            return scored
        }
        Gate672Shell.logLine(String(format: "PASS wikitext-ppl model=%@ tokens=%d mean_nll=%.4f ppl=%.4f", model, pplStats.tokens, pplStats.meanNLL, pplStats.ppl))

        let benchOut = try Gate672Shell.withGPULock("\(tag)-bench") {
            let res = try Gate672Shell.runSync("\(Gate672Shell.root)/\(options.benchBin)", [
                "-m", model, "--temperature", "0.7", "--seed", "42",
                "-i", "\(options.benchIterations)", "-t", "\(options.benchTokens)",
            ])
            guard res.status == 0 else {
                throw Gate672Error(description: "PerformanceBenchmark failed for \(model): \(res.stderr)")
            }
            return res.stdout + "\n" + res.stderr
        }
        let metrics = parseBenchMetrics(benchOut)
        Gate672Shell.logLine("PASS perf model=\(model) tps=\(metrics.tps.map { String(format: "%.2f", $0) } ?? "-") ttft_ms=\(metrics.ttftMs.map { String(format: "%.1f", $0) } ?? "-") peak_gb=\(metrics.peakGB.map { String(format: "%.2f", $0) } ?? "-")")
        return ModelEvalRow(
            model: model, revision: rev, decodeTokPerSec: metrics.tps, ttftMs: metrics.ttftMs,
            peakMemoryGB: metrics.peakGB, wikiTokens: pplStats.tokens, wikiMeanNLL: pplStats.meanNLL,
            wikiPPL: pplStats.ppl, statsPath: statsPath, frontierPath: frontierPath
        )
    }

    static func checkPythonComparison(options: Gate672Options) throws -> String {
        let res = try Gate672Shell.runSync("/usr/bin/env", [options.rapidPython, "-c", pythonProbeScript])
        guard res.status == 0 else { return "ERROR running \(options.rapidPython): \(res.stderr)" }
        let summary = res.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        guard summary.contains("\"rapid_mlx\": true") else {
            return "SKIP (rapid_mlx not installed; \(summary))"
        }
        let pyBench = "import time, rapid_mlx; t0 = time.perf_counter(); print('rapid_mlx', getattr(rapid_mlx, '__version__', '?'), round(time.perf_counter() - t0, 4))"
        let runRes = try Gate672Shell.withGPULock("rapid-mlx-python") {
            try Gate672Shell.runSync("/usr/bin/env", [options.rapidPython, "-c", pyBench])
        }
        return runRes.status == 0 ? runRes.stdout.trimmingCharacters(in: .whitespacesAndNewlines) : "FAIL: \(runRes.stderr)"
    }

    static func writeReport(rows: [ModelEvalRow], pythonSummary: String, head: String, chip: String, memBytes: String) throws {
        var lines = [
            "# Gate C #672 Closure Verification Report",
            "",
            "- Commit: `\(head)`",
            "- Hardware: \(chip) (\(memBytes) bytes)",
            "- Python / `rapid-mlx` check: `\(pythonSummary)`",
            "",
            "| Model | Revision | WikiText Tokens | Mean NLL | WikiText PPL | Decode tok/s | TTFT (ms) | Peak GB | Stats |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for r in rows {
            let tps = r.decodeTokPerSec.map { String(format: "%.2f", $0) } ?? "-"
            let ttft = r.ttftMs.map { String(format: "%.1f", $0) } ?? "-"
            let peak = r.peakMemoryGB.map { String(format: "%.2f", $0) } ?? "-"
            lines.append("| `\(r.model)` | `\(r.revision.prefix(12))` | \(r.wikiTokens) | \(String(format: "%.4f", r.wikiMeanNLL)) | \(String(format: "%.4f", r.wikiPPL)) | \(tps) | \(ttft) | \(peak) | `\(r.statsPath)` |")
        }
        try lines.joined(separator: "\n").write(toFile: Gate672Shell.reportPath, atomically: true, encoding: .utf8)
    }

    static func main() throws {
        let options = try Gate672Options.parse(CommandLine.arguments)
        let head = try Gate672Shell.runSync("/usr/bin/git", ["rev-parse", "HEAD"]).stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        let chip = try Gate672Shell.runSync("/usr/sbin/sysctl", ["-n", "machdep.cpu.brand_string"]).stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        let mem = try Gate672Shell.runSync("/usr/sbin/sysctl", ["-n", "hw.memsize"]).stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        Gate672Shell.logLine("HEADER head=\(head) chip='\(chip)' memBytes=\(mem) ling=\(options.lingModel) gemma=\(options.gemmaModel)")
        if options.dryRun {
            let lingRev = try inspectModel(options.lingModel, basaltBin: options.basaltBin)
            let gemmaRev = options.skipGemma ? "skipped" : (try inspectModel(options.gemmaModel, basaltBin: options.basaltBin))
            let py = options.skipPython ? "skipped" : (try checkPythonComparison(options: options))
            Gate672Shell.logLine("DRY-RUN lingRev=\(lingRev) gemmaRev=\(gemmaRev) python=\(py)")
            return
        }
        let chunks = try Gate672WikiText.loadChunks(options: options)
        Gate672Shell.logLine("LOADED wikitext_chunks=\(chunks.count)")
        var rows = [try evaluateModel(options.lingModel, tag: "ling3", chunks: chunks, options: options)]
        if !options.skipGemma {
            rows.append(try evaluateModel(options.gemmaModel, tag: "gemma4-26b", chunks: chunks, options: options))
        }
        let pySummary = options.skipPython ? "skipped" : (try checkPythonComparison(options: options))
        Gate672Shell.logLine("PYTHON \(pySummary)")
        try writeReport(rows: rows, pythonSummary: pySummary, head: head, chip: chip, memBytes: mem)
        Gate672Shell.logLine("REPORT \(Gate672Shell.reportPath)")
    }
}

do {
    try Gate672Runner.main()
} catch {
    Gate672Shell.logLine("FAIL \(error)")
    exit(1)
}
