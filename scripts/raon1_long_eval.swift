#!/usr/bin/env swift
import Darwin
import Foundation

struct EvalOptions {
    var model = "KRAFTON/Raon-1-nano-mlx"
    var port = 8080
    var reasoningEffort = "none"
    var passkeyLengths = "4096,16384,32768,65536"
    var maxContext = 65536
    var skipCICheck = false
    var selfTest = false
    var serverTimeoutSeconds = 180

    mutating func applyEnvironment(_ env: [String: String]) {
        if let v = env["PORT"], let n = Int(v), n > 0 { port = n }
        if let v = env["REASONING_EFFORT"], !v.isEmpty { reasoningEffort = v }
        if let v = env["BASALT_E2E_PASSKEY_LENGTHS"], !v.isEmpty { passkeyLengths = v }
        if let v = env["MAX_CONTEXT"], let n = Int(v), n > 0 { maxContext = n }
        if env["SKIP_CI_CHECK"] == "1" { skipCICheck = true }
    }

    mutating func consumeOption(_ flag: String, rest: inout ArraySlice<String>) -> Bool {
        switch flag {
        case "--skip-ci-check":
            skipCICheck = true
            return true
        case "--self-test":
            selfTest = true
            return true
        case "--model", "--reasoning-effort", "--passkey-lengths":
            guard let v = rest.popFirst() else { return false }
            if flag == "--model" { model = v }
            else if flag == "--reasoning-effort" { reasoningEffort = v }
            else { passkeyLengths = v }
            return true
        case "--port", "--max-context":
            guard let v = rest.popFirst(), let n = Int(v), n > 0 else { return false }
            if flag == "--port" { port = n } else { maxContext = n }
            return true
        default:
            return false
        }
    }

    static func fromEnvironmentAndArgs(_ args: [String]) -> EvalOptions? {
        var opts = EvalOptions()
        opts.applyEnvironment(ProcessInfo.processInfo.environment)
        var rest = args[...]
        var positionalSeen = false
        while let token = rest.popFirst() {
            if token == "--help" || token == "-h" { return nil }
            if token.hasPrefix("-") {
                guard opts.consumeOption(token, rest: &rest) else { return nil }
                continue
            }
            guard !positionalSeen else { return nil }
            opts.model = token
            positionalSeen = true
        }
        return opts
    }
}

struct HealthPayload: Codable {
    let status: String
    let modelId: String?
    let isReady: Bool
    let version: String

    func validationFailure() -> String? {
        guard isReady else { return "isReady=false status=\(status)" }
        guard status == "ok" else { return "status=\(status)" }
        guard let modelId, !modelId.isEmpty, modelId != "mock" else { return "invalid modelId=\(modelId ?? "nil")" }
        guard !version.isEmpty else { return "empty version" }
        return nil
    }
}

struct LadderReport: Codable {
    struct TaskResult: Codable {
        let task: String
        let passed: Bool
        let detail: String
    }

    let rungsPassed: Int
    let rungsTotal: Int
    let tasks: [TaskResult]

    enum CodingKeys: String, CodingKey {
        case rungsPassed = "rungs_passed"
        case rungsTotal = "rungs_total"
        case tasks
    }

    func validationFailure() -> String? {
        guard rungsTotal > 0 else { return "rungs_total=\(rungsTotal)" }
        guard rungsPassed == rungsTotal else { return "rungs \(rungsPassed)/\(rungsTotal) passed" }
        let failed = tasks.filter { !$0.passed }.map { "\($0.task)(\($0.detail))" }
        if !failed.isEmpty { return "failed task(s): \(failed.joined(separator: ", "))" }
        return tasks.isEmpty ? "tasks list is empty" : nil
    }
}

struct GPULockGuard: ~Copyable {
    let path: String
    let owner: String
    private var armed = true

    init(path: String, owner: String) {
        self.path = path
        self.owner = owner
    }

    mutating func release() {
        guard armed else { return }
        armed = false
        let current = (try? String(contentsOfFile: path + "/owner", encoding: .utf8))?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard current == owner else { return }
        try? FileManager.default.removeItem(atPath: path)
    }

    deinit {
        guard armed else { return }
        let current = (try? String(contentsOfFile: path + "/owner", encoding: .utf8))?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if current == owner {
            try? FileManager.default.removeItem(atPath: path)
        }
    }
}

struct EvalRunner {
    let repo: String
    let runDir: String
    let logFile: FileHandle?
    let options: EvalOptions

    func log(_ step: String, _ detail: String) {
        let stamp = ISO8601DateFormatter().string(from: Date())
        let line = "\(stamp) model=\(options.model) step=\(step) \(detail)\n"
        print(line, terminator: "")
        fflush(stdout)
        try? logFile?.write(contentsOf: Data(line.utf8))
    }

    func runProcess(
        executable: String,
        arguments: [String],
        extraEnv: [String: String] = [:],
        logPath: String? = nil
    ) -> (status: Int32, output: String) {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        process.currentDirectoryURL = URL(fileURLWithPath: repo)
        process.environment = ProcessInfo.processInfo.environment.merging(extraEnv) { $1 }
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        do { try process.run() } catch { return (-1, "\(error)") }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        if let logPath { try? data.write(to: URL(fileURLWithPath: logPath)) }
        return (process.terminationStatus, String(decoding: data, as: UTF8.self))
    }

    func checkCIIdle() -> Bool {
        guard !options.skipCICheck else {
            log("ci-check", "skipped (SKIP_CI_CHECK=1)")
            return true
        }
        let res = runProcess(
            executable: "/usr/bin/env",
            arguments: ["gh", "run", "list", "-L", "2", "--workflow=Unit Tests", "--json", "status"]
        )
        guard res.status == 0,
              let rows = (try? JSONSerialization.jsonObject(with: Data(res.output.utf8))) as? [[String: Any]]
        else {
            log("ci-check", "skipped (gh unavailable)")
            return true
        }
        let active = rows.compactMap { $0["status"] as? String }.contains { $0 == "in_progress" || $0 == "queued" }
        if active {
            log("FAIL ci-check", "GitHub Actions Unit Tests is in_progress or queued")
            return false
        }
        log("ci-check", "idle")
        return true
    }

    func acquireGPULock(path: String = "/private/tmp/basalt-gpu.lock") async throws -> GPULockGuard {
        let fm = FileManager.default
        let pid = String(ProcessInfo.processInfo.processIdentifier)
        var loggedWait = false
        while true {
            do {
                try fm.createDirectory(atPath: path, withIntermediateDirectories: false)
                do {
                    try pid.write(toFile: path + "/owner", atomically: true, encoding: .utf8)
                    log("gpu-acquire", "path=\(path) pid=\(pid)")
                    return GPULockGuard(path: path, owner: pid)
                } catch {
                    try? fm.removeItem(atPath: path)
                    throw error
                }
            } catch let error as NSError where error.domain == NSCocoaErrorDomain && error.code == CocoaError.fileWriteFileExists.rawValue {
                if reclaimStaleLock(path: path, fm: fm) { continue }
                if !loggedWait {
                    let owner = (try? String(contentsOfFile: path + "/owner", encoding: .utf8))?
                        .trimmingCharacters(in: .whitespacesAndNewlines) ?? "unknown"
                    log("gpu-wait", "held by pid=\(owner)")
                    loggedWait = true
                }
                try await Task.sleep(for: .seconds(2))
            }
        }
    }

    func reclaimStaleLock(path: String, fm: FileManager) -> Bool {
        let fd = Darwin.open(path + ".reclaim", O_RDONLY | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0o644)
        guard fd >= 0 else { return false }
        defer { _ = Darwin.close(fd) }
        guard flock(fd, LOCK_EX | LOCK_NB) == 0 else { return false }
        guard let rawOwner = try? String(contentsOfFile: path + "/owner", encoding: .utf8),
              let holder = Int32(rawOwner.trimmingCharacters(in: .whitespacesAndNewlines)),
              holder > 0, kill(holder, 0) != 0, errno == ESRCH
        else { return false }
        try? fm.removeItem(atPath: path)
        log("gpu-reclaim", "reclaimed stale lock from dead pid=\(holder)")
        return true
    }

    func releaseProductCommand(_ product: String) -> (String, [String]) {
        let binary = repo + "/.build/release/" + product
        if FileManager.default.isExecutableFile(atPath: binary) {
            return (binary, [])
        }
        return ("/usr/bin/swift", ["run", "-c", "release", product])
    }

    func inspectSnapshot() -> (ok: Bool, revision: String) {
        let (exe, prefix) = releaseProductCommand("Basalt")
        let res = runProcess(
            executable: exe,
            arguments: prefix + ["models", "inspect", options.model, "--json"],
            logPath: runDir + "/inspect.json"
        )
        guard res.status == 0,
              let start = res.output.firstIndex(of: "{"),
              let json = (try? JSONSerialization.jsonObject(with: Data(res.output[start...].utf8))) as? [String: Any],
              json["intact"] as? Bool == true,
              let path = json["path"] as? String
        else {
            log("FAIL inspect", "exit=\(res.status) \(res.output.suffix(240))")
            return (false, "unknown")
        }
        let rev = URL(fileURLWithPath: path).lastPathComponent
        let shards = (json["totalShards"] as? Int) ?? 0
        log("inspect", "intact=true revision=\(rev) shards=\(shards) path=\(path)")
        return (true, rev)
    }

    func runFaeScaling() -> Bool {
        let (exe, prefix) = releaseProductCommand("PerformanceBenchmark")
        let res = runProcess(
            executable: "/usr/bin/caffeinate",
            arguments: ["-dims", exe] + prefix + [
                "-m", options.model, "--suite", "fae-scaling",
                "--max-context", "\(options.maxContext)",
                "--reasoning-effort", options.reasoningEffort,
                "-i", "1", "-t", "64", "--temperature", "0",
            ],
            logPath: runDir + "/fae-scaling.log"
        )
        guard res.status == 0 else {
            log("FAIL fae-scaling", "exit=\(res.status) log=\(runDir)/fae-scaling.log")
            return false
        }
        log("fae-scaling", "done max_context=\(options.maxContext) effort=\(options.reasoningEffort)")
        return true
    }

    func runPasskey() -> Bool {
        let lockPath = runDir + "/.passkey-gpu.lock"
        defer { try? FileManager.default.removeItem(atPath: lockPath) }
        let targetModel = ProcessInfo.processInfo.environment["BASALT_E2E_RAON1_MODEL_PATH"] ?? options.model
        let res = runProcess(
            executable: "/usr/bin/caffeinate",
            arguments: ["-dims", "swift", "test", "--filter", "Raon1ParityTests.raon1PasskeyLongContext"],
            extraEnv: [
                "BASALT_GPU_LOCK": lockPath,
                "BASALT_E2E": "1",
                "BASALT_E2E_RAON1_MODEL_PATH": targetModel,
                "BASALT_E2E_PASSKEY_LENGTHS": options.passkeyLengths,
            ],
            logPath: runDir + "/passkey.log"
        )
        guard res.status == 0 else {
            log("FAIL passkey", "exit=\(res.status) log=\(runDir)/passkey.log")
            return false
        }
        log("passkey", "done lengths=\(options.passkeyLengths)")
        return true
    }
}

extension EvalRunner {
    func runLadderAndTelemetry() async -> Bool {
        let serveLog = runDir + "/serve.log"
        FileManager.default.createFile(atPath: serveLog, contents: nil)
        guard let serveHandle = FileHandle(forWritingAtPath: serveLog) else {
            log("FAIL ladder", "cannot create \(serveLog)")
            return false
        }
        let (exe, prefix) = releaseProductCommand("Basalt")
        let server = Process()
        server.executableURL = URL(fileURLWithPath: "/usr/bin/caffeinate")
        server.arguments = ["-dims", exe] + prefix + [
            "serve",
            "--model", options.model, "--rest", "--port", "\(options.port)",
            "--reasoning-effort", options.reasoningEffort,
        ]
        server.currentDirectoryURL = URL(fileURLWithPath: repo)
        server.standardOutput = serveHandle
        server.standardError = serveHandle
        server.standardInput = FileHandle.nullDevice
        do { try server.run() } catch {
            log("FAIL serve-start", "\(error)")
            return false
        }
        defer { stopServer(server) }
        guard await waitForHealth(server: server, serveLog: serveLog) else { return false }
        let ladderJSON = runDir + "/ladder.json"
        let ladderRes = runProcess(
            executable: "/usr/bin/python3",
            arguments: ["benchmarks/ladder/run.py", "--port", "\(options.port)", "--warmup", "--flight", "--json", ladderJSON],
            logPath: runDir + "/ladder.log"
        )
        guard ladderRes.status == 0, let data = FileManager.default.contents(atPath: ladderJSON),
              let report = try? JSONDecoder().decode(LadderReport.self, from: data)
        else {
            log("FAIL ladder", "exit=\(ladderRes.status) log=\(runDir)/ladder.log")
            return false
        }
        if let reason = report.validationFailure() {
            log("FAIL ladder-score", reason)
            return false
        }
        let statsOK = await fetchJSON("/api/v1/stats", to: runDir + "/ladder.stats.json")
        let frontierOK = await fetchJSON("/v1/telemetry/frontier", to: runDir + "/ladder.frontier.json")
        guard statsOK, frontierOK else { return false }
        log("ladder", "done rungs=\(report.rungsPassed)/\(report.rungsTotal) tasks=\(report.tasks.count)")
        return true
    }

    func waitForHealth(server: Process, serveLog: String) async -> Bool {
        let url = URL(string: "http://127.0.0.1:\(options.port)/api/v1/health")!
        let deadline = Date().addingTimeInterval(TimeInterval(options.serverTimeoutSeconds))
        var lastError = "timeout"
        while Date() < deadline {
            guard server.isRunning else {
                let tail = ((try? String(contentsOfFile: serveLog, encoding: .utf8)) ?? "").suffix(240)
                log("FAIL serve-exit", "status=\(server.terminationStatus) tail=\(tail)")
                return false
            }
            if let (data, resp) = try? await URLSession.shared.data(from: url),
               (resp as? HTTPURLResponse)?.statusCode == 200,
               let health = try? JSONDecoder().decode(HealthPayload.self, from: data)
            {
                if let failure = health.validationFailure() {
                    lastError = failure
                } else {
                    log("serve-ready", "modelId=\(health.modelId ?? "") version=\(health.version)")
                    return true
                }
            }
            try? await Task.sleep(for: .seconds(1))
        }
        log("FAIL serve-ready", "\(lastError) log=\(serveLog)")
        return false
    }

    func fetchJSON(_ path: String, to destination: String) async -> Bool {
        let url = URL(string: "http://127.0.0.1:\(options.port)\(path)")!
        guard let (data, resp) = try? await URLSession.shared.data(from: url),
              (resp as? HTTPURLResponse)?.statusCode == 200,
              (try? JSONSerialization.jsonObject(with: data)) != nil
        else {
            log("FAIL telemetry", "endpoint=\(path)")
            return false
        }
        try? data.write(to: URL(fileURLWithPath: destination))
        return true
    }

    func stopServer(_ process: Process) {
        guard process.isRunning else { return }
        process.terminate()
        let deadline = Date().addingTimeInterval(10)
        while process.isRunning, Date() < deadline { usleep(100_000) }
        if process.isRunning {
            kill(process.processIdentifier, SIGKILL)
            process.waitUntilExit()
        }
    }
}

func runSelfTest() async throws -> Int32 {
    let fm = FileManager.default
    let tmp = fm.temporaryDirectory.appendingPathComponent("raon1-eval-selftest-\(UUID().uuidString)")
    try fm.createDirectory(at: tmp, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: tmp) }
    let runner = EvalRunner(repo: tmp.path, runDir: tmp.path, logFile: nil, options: EvalOptions())
    let lockPath = tmp.appendingPathComponent("gpu.lock").path
    var lease = try await runner.acquireGPULock(path: lockPath)
    precondition(fm.fileExists(atPath: lockPath + "/owner"))
    lease.release()
    precondition(!fm.fileExists(atPath: lockPath))
    let dead = Process()
    dead.executableURL = URL(fileURLWithPath: "/usr/bin/true")
    try dead.run()
    dead.waitUntilExit()
    try fm.createDirectory(atPath: lockPath, withIntermediateDirectories: false)
    try String(dead.processIdentifier).write(toFile: lockPath + "/owner", atomically: true, encoding: .utf8)
    var reclaimed = try await runner.acquireGPULock(path: lockPath)
    precondition(fm.fileExists(atPath: lockPath + "/owner"))
    reclaimed.release()
    precondition(HealthPayload(status: "ok", modelId: "m", isReady: true, version: "0.14.0").validationFailure() == nil)
    precondition(HealthPayload(status: "ok", modelId: "mock", isReady: true, version: "0.14.0").validationFailure() != nil)
    precondition(HealthPayload(status: "initializing", modelId: "m", isReady: false, version: "0.14.0").validationFailure() != nil)
    let pass = LadderReport(rungsPassed: 5, rungsTotal: 5, tasks: [.init(task: "lunar", passed: true, detail: "ok")])
    let fail = LadderReport(rungsPassed: 4, rungsTotal: 5, tasks: [.init(task: "lunar", passed: false, detail: "bad")])
    precondition(pass.validationFailure() == nil && fail.validationFailure() != nil)
    print("raon1_long_eval self-test passed")
    return 0
}

func runEvaluation(options: EvalOptions) async throws -> Int32 {
    let repo = URL(fileURLWithPath: CommandLine.arguments[0]).standardizedFileURL
        .deletingLastPathComponent().deletingLastPathComponent().path
    let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
    let safeModel = options.model.replacingOccurrences(of: "/", with: "--")
    let runDir = "\(repo)/logs/raon1-long-eval-\(stamp)-\(safeModel)"
    try FileManager.default.createDirectory(atPath: runDir, withIntermediateDirectories: true)
    let logPath = "\(repo)/logs/raon1-long-eval-\(stamp).log"
    FileManager.default.createFile(atPath: logPath, contents: nil)
    let runner = EvalRunner(repo: repo, runDir: runDir, logFile: FileHandle(forWritingAtPath: logPath), options: options)

    let commit = runner.runProcess(executable: "/usr/bin/git", arguments: ["rev-parse", "HEAD"])
        .output.trimmingCharacters(in: .whitespacesAndNewlines)
    let chip = runner.runProcess(executable: "/usr/sbin/sysctl", arguments: ["-n", "machdep.cpu.brand_string"])
        .output.trimmingCharacters(in: .whitespacesAndNewlines)
    let memGB = (Int(runner.runProcess(executable: "/usr/sbin/sysctl", arguments: ["-n", "hw.memsize"])
        .output.trimmingCharacters(in: .whitespacesAndNewlines)) ?? 0) >> 30
    runner.log("metadata", "commit=\(commit) chip=\"\(chip)\" memory_gb=\(memGB) run_dir=\(runDir)")

    let selfCheck = runner.runProcess(
        executable: "/usr/bin/python3",
        arguments: ["benchmarks/ladder/selfcheck.py"],
        logPath: runDir + "/ladder-selfcheck.log"
    )
    guard selfCheck.status == 0 else {
        runner.log("FAIL ladder-selfcheck", "exit=\(selfCheck.status)")
        return 1
    }
    runner.log("ladder-selfcheck", "passed")
    guard runner.checkCIIdle() else { return 1 }

    var gpuLock = try await runner.acquireGPULock()
    defer { gpuLock.release() }

    let inspected = runner.inspectSnapshot()
    guard inspected.ok else { return 1 }
    runner.log("snapshot", "revision=\(inspected.revision) effort=\(options.reasoningEffort)")

    let faeOK = runner.runFaeScaling()
    let ladderOK = await runner.runLadderAndTelemetry()
    let passkeyOK = runner.runPasskey()
    let allPassed = faeOK && passkeyOK && ladderOK
    runner.log("summary", "fae=\(faeOK) passkey=\(passkeyOK) ladder=\(ladderOK) passed=\(allPassed)")
    return allPassed ? 0 : 1
}

guard let options = EvalOptions.fromEnvironmentAndArgs(Array(CommandLine.arguments.dropFirst())) else {
    print("Usage: swift scripts/raon1_long_eval.swift [--model <id>] [--port <n>] [--reasoning-effort <e>] [--passkey-lengths <csv>] [--max-context <n>] [--skip-ci-check] [--self-test]")
    exit(CommandLine.arguments.contains("-h") || CommandLine.arguments.contains("--help") ? 0 : 2)
}
if options.selfTest {
    exit(try await runSelfTest())
}
exit(try await runEvaluation(options: options))
