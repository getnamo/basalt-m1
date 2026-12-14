import Darwin
import Foundation
import Synchronization

public enum ContainerRuntimeKind: String, Codable, Sendable, CaseIterable {
    case auto
    case appleContainer = "apple-container"
    case docker
    case podman

    public var executableName: String {
        switch self {
        case .auto, .appleContainer: "container"
        case .docker: "docker"
        case .podman: "podman"
        }
    }

    public static let preferredOrder: [ContainerRuntimeKind] = [.appleContainer, .docker, .podman]
}

public enum ContainerNetworkPolicy: String, Codable, Sendable, CaseIterable {
    case none
    case bridge
    case host
}

public struct ContainerMount: Codable, Sendable, Equatable {
    public var hostPath: String
    public var containerPath: String
    public var readOnly: Bool

    public init(hostPath: String, containerPath: String, readOnly: Bool = true) {
        self.hostPath = hostPath
        self.containerPath = containerPath
        self.readOnly = readOnly
    }

    public var volumeFlagValue: String {
        readOnly ? "\(hostPath):\(containerPath):ro" : "\(hostPath):\(containerPath)"
    }
}

public struct ContainerRuntimeProbeResult: Codable, Sendable, Equatable {
    public var kind: ContainerRuntimeKind
    public var executablePath: String
    public var version: String?
    public var healthy: Bool
    public var diagnostic: String?
}

public struct ContainerLaunchSpec: Sendable, Equatable {
    public var name: String
    public var image: ContainerImageRef
    public var command: [String]
    public var readOnlyMounts: [ContainerMount]
    public var memoryLimitMB: Int
    public var cpuCores: Int
    public var network: ContainerNetworkPolicy
    public var allowPull: Bool
    public var hardened: Bool
    public var pidsLimit: Int
    public var maxOutputBytes: Int

    public init(
        name: String,
        image: ContainerImageRef,
        command: [String] = [],
        readOnlyMounts: [ContainerMount] = [],
        memoryLimitMB: Int = 1024
    ) {
        self.name = name
        self.image = image
        self.command = command
        self.readOnlyMounts = readOnlyMounts
        self.memoryLimitMB = max(256, memoryLimitMB)
        self.cpuCores = 2
        self.network = .none
        self.allowPull = false
        self.hardened = true
        self.pidsLimit = 64
        self.maxOutputBytes = 64 * 1024
    }
}

public struct ContainerExecutionResult: Sendable, Equatable {
    public var exitCode: Int32
    public var stdout: String
    public var stderr: String
    public var runtime: ContainerRuntimeKind
}

public enum ContainerRuntimeError: Error, Sendable, LocalizedError, Equatable {
    case noRuntimeAvailable(String)
    case runtimeUnhealthy(ContainerRuntimeKind, String)
    case missingCredential(String)
    case launchFailed(runtime: ContainerRuntimeKind, exitCode: Int32, stderr: String)

    public var errorDescription: String? {
        switch self {
        case .noRuntimeAvailable(let detail):
            detail
        case .runtimeUnhealthy(let kind, let reason):
            "Container runtime '\(kind.rawValue)' is unavailable: \(reason)"
        case .missingCredential(let msg):
            msg
        case .launchFailed(let kind, let code, let stderr):
            "Container exited with status \(code) on \(kind.rawValue): \(stderr)"
        }
    }
}

public enum ContainerMemoryBudget {
    public static func cappedMemoryMB(
        requestedMB: Int?,
        mlxReservedBytes: Int64 = 0,
        resources: SystemProfiler.SystemResources
    ) -> Int {
        let metalBudget = MemoryEvaluator.memoryBudget(resources).rawValue
        let effectiveMLXReserve = max(metalBudget, mlxReservedBytes)
        let hostReserve: Int64 = 2 * 1024 * 1024 * 1024
        let rawHeadroom = max(Int64(512 * 1024 * 1024), resources.totalRAM - max(effectiveMLXReserve, hostReserve))
        let maxContainerMB = max(256, Int(rawHeadroom / (1024 * 1024)))
        if let requestedMB {
            return max(256, min(requestedMB, maxContainerMB))
        }
        return min(4096, maxContainerMB)
    }
}

public enum ContainerRuntimeCommandBuilder {
    public static let remediationMessage =
        "No container runtime found. Install Apple's container CLI (`brew install --cask container`), Docker Desktop, or Podman."
    public static let trustedSearchPaths = ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"]
    public static let defaultScrubbedPATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
    private static let allowedEnvironmentKeys = [
        "HOME", "USER", "TMPDIR", "DOCKER_HOST", "DOCKER_CONFIG", "CONTAINER_HOST", "XDG_RUNTIME_DIR",
    ]

    public static func scrubbedEnvironment(
        from base: [String: String] = ProcessInfo.processInfo.environment
    ) -> [String: String] {
        var clean: [String: String] = ["PATH": defaultScrubbedPATH]
        for key in allowedEnvironmentKeys {
            if let value = base[key], !value.isEmpty {
                clean[key] = value
            }
        }
        return clean
    }

    public static func detectExecutable(
        requested: ContainerRuntimeKind,
        lookup: (String) -> String? = defaultExecutableLookup
    ) -> (kind: ContainerRuntimeKind, path: String)? {
        let candidates = requested == .auto ? ContainerRuntimeKind.preferredOrder : [requested]
        for candidate in candidates {
            if let path = lookup(candidate.executableName) {
                return (candidate, path)
            }
        }
        return nil
    }

    public static func loginArguments(runtime: ContainerRuntimeKind, registry: String, username: String) -> [String] {
        switch runtime {
        case .auto, .appleContainer:
            ["registry", "login", registry, "--username", username, "--password-stdin"]
        case .docker, .podman:
            ["login", registry, "--username", username, "--password-stdin"]
        }
    }

    public static func runArguments(
        runtime: ContainerRuntimeKind,
        spec: ContainerLaunchSpec,
        environment: [String: String] = [:]
    ) -> [String] {
        var args = [
            "run", "--rm",
            "--name", spec.name,
            "--cpus", "\(max(1, spec.cpuCores))",
            "--memory", "\(max(256, spec.memoryLimitMB))m",
            "--network", spec.network.rawValue,
        ]
        if runtime == .docker || runtime == .podman {
            if !spec.allowPull {
                args.append("--pull=never")
            }
            if spec.hardened {
                args += [
                    "--cap-drop=ALL",
                    "--security-opt=no-new-privileges",
                    "--pids-limit=\(max(1, spec.pidsLimit))",
                    "--read-only",
                    "--init",
                ]
            }
        } else if spec.hardened {
            args.append("--read-only")
        }
        for mount in spec.readOnlyMounts {
            args += ["--volume", mount.volumeFlagValue]
        }
        for key in environment.keys.sorted() {
            if let value = environment[key] {
                args += ["--env", "\(key)=\(value)"]
            }
        }
        args.append(spec.image.canonical)
        args.append(contentsOf: spec.command)
        return args
    }

    public static func stopArguments(runtime: ContainerRuntimeKind, name: String) -> [String] {
        switch runtime {
        case .auto, .appleContainer:
            ["delete", "--force", name]
        case .docker, .podman:
            ["rm", "-f", name]
        }
    }

    public static func healthArguments(runtime: ContainerRuntimeKind) -> [String] {
        switch runtime {
        case .auto, .appleContainer:
            ["system", "status"]
        case .docker, .podman:
            ["info", "--format", "{{.ServerVersion}}"]
        }
    }

    public static func defaultExecutableLookup(_ name: String) -> String? {
        lookupExecutable(name, environmentPATH: ProcessInfo.processInfo.environment["PATH"])
    }

    public static func lookupExecutable(
        _ name: String,
        environmentPATH: String?,
        isExecutable: (String) -> Bool = { FileManager.default.isExecutableFile(atPath: $0) }
    ) -> String? {
        let extraPaths = (environmentPATH ?? "")
            .split(separator: ":")
            .map(String.init)
            .filter { !$0.isEmpty && !trustedSearchPaths.contains($0) }
        for dir in trustedSearchPaths + extraPaths {
            let full = URL(fileURLWithPath: dir).appendingPathComponent(name).path
            if isExecutable(full) {
                return full
            }
        }
        return nil
    }
}

public protocol ContainerRuntimeDriving: Sendable {
    func probe(requested: ContainerRuntimeKind) async -> [ContainerRuntimeProbeResult]
    func login(registry: String, username: String, token: String, runtime: ContainerRuntimeKind) async throws -> ContainerRuntimeKind
    func run(spec: ContainerLaunchSpec, environment: [String: String], runtime: ContainerRuntimeKind) async throws -> ContainerExecutionResult
    func stop(name: String, runtime: ContainerRuntimeKind) async
}

public actor ContainerRuntimeDriver: ContainerRuntimeDriving {
    public static let defaultMaxOutputBytes = 64 * 1024

    public init() {}

    public func probe(requested: ContainerRuntimeKind = .auto) async -> [ContainerRuntimeProbeResult] {
        let targets = requested == .auto ? ContainerRuntimeKind.preferredOrder : [requested]
        var results: [ContainerRuntimeProbeResult] = []
        for kind in targets {
            guard let path = ContainerRuntimeCommandBuilder.defaultExecutableLookup(kind.executableName) else {
                results.append(ContainerRuntimeProbeResult(
                    kind: kind, executablePath: "", version: nil, healthy: false,
                    diagnostic: "\(kind.executableName) binary not found on PATH"
                ))
                continue
            }
            let healthArgs = ContainerRuntimeCommandBuilder.healthArguments(runtime: kind)
            let reply = try? await Self.executeProcess(executable: path, arguments: healthArgs)
            let ok = reply?.code == 0
            let version = reply?.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
            results.append(ContainerRuntimeProbeResult(
                kind: kind, executablePath: path, version: ok && version?.isEmpty == false ? version : nil,
                healthy: ok, diagnostic: ok ? nil : (reply?.stderr.trimmingCharacters(in: .whitespacesAndNewlines) ?? "daemon not responding")
            ))
        }
        return results
    }

    public func resolveHealthyRuntime(requested: ContainerRuntimeKind = .auto) async throws -> (kind: ContainerRuntimeKind, path: String) {
        let probes = await probe(requested: requested)
        if let healthy = probes.first(where: \.healthy) {
            return (healthy.kind, healthy.executablePath)
        }
        if let installed = probes.first(where: { !$0.executablePath.isEmpty }) {
            throw ContainerRuntimeError.runtimeUnhealthy(installed.kind, installed.diagnostic ?? "service stopped")
        }
        throw ContainerRuntimeError.noRuntimeAvailable(ContainerRuntimeCommandBuilder.remediationMessage)
    }

    public func login(
        registry: String = ContainerImageRef.defaultHuggingFaceRegistry,
        username: String = "hf",
        token: String,
        runtime: ContainerRuntimeKind = .auto
    ) async throws -> ContainerRuntimeKind {
        guard !token.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ContainerRuntimeError.missingCredential("Missing Hugging Face token for container registry login.")
        }
        let resolved = try await resolveHealthyRuntime(requested: runtime)
        let args = ContainerRuntimeCommandBuilder.loginArguments(runtime: resolved.kind, registry: registry, username: username)
        let reply = try await Self.executeProcess(
            executable: resolved.path,
            arguments: args,
            stdinData: Data("\(token)\n".utf8),
            maxOutputBytes: 16 * 1024
        )
        guard reply.code == 0 else {
            throw ContainerRuntimeError.launchFailed(runtime: resolved.kind, exitCode: reply.code, stderr: reply.stderr)
        }
        return resolved.kind
    }

    public func run(
        spec: ContainerLaunchSpec,
        environment: [String: String] = [:],
        runtime: ContainerRuntimeKind = .auto
    ) async throws -> ContainerExecutionResult {
        let resolved = try await resolveHealthyRuntime(requested: runtime)
        let args = ContainerRuntimeCommandBuilder.runArguments(runtime: resolved.kind, spec: spec, environment: environment)
        let stopOnce = Mutex(false)
        let triggerStop: @Sendable () async -> Void = {
            let shouldStop = stopOnce.withLock { already -> Bool in
                if already { return false }
                already = true
                return true
            }
            guard shouldStop else { return }
            await Self.forceStop(executable: resolved.path, runtime: resolved.kind, name: spec.name)
        }
        defer {
            await withTaskCancellationShield { await triggerStop() }
        }
        let reply = try await Self.executeProcess(
            executable: resolved.path,
            arguments: args,
            stdinData: nil,
            maxOutputBytes: max(0, spec.maxOutputBytes),
            onCancel: triggerStop
        )
        return ContainerExecutionResult(exitCode: reply.code, stdout: reply.stdout, stderr: reply.stderr, runtime: resolved.kind)
    }

    public func stop(name: String, runtime: ContainerRuntimeKind = .auto) async {
        guard let found = ContainerRuntimeCommandBuilder.detectExecutable(requested: runtime) else { return }
        await Self.forceStop(executable: found.path, runtime: found.kind, name: name)
    }
}

private final class ContainerProcessStateBox: Sendable {
    struct Status {
        var continuation: CheckedContinuation<Int32, Never>?
        var done = false
        var cancelled = false
        var code: Int32 = -1
    }

    let status = Mutex(Status())
    let stdout = Mutex(Data())
    let stderr = Mutex(Data())

    var isDone: Bool { status.withLock(\.done) }
    var wasCancelled: Bool { status.withLock(\.cancelled) }

    func markCancelled() {
        status.withLock { $0.cancelled = true }
    }

    func finish(code: Int32) {
        let cont: CheckedContinuation<Int32, Never>? = status.withLock { state in
            guard !state.done else { return nil }
            state.done = true
            state.code = code
            let pending = state.continuation
            state.continuation = nil
            return pending
        }
        cont?.resume(returning: code)
    }

    func appendStdout(_ chunk: Data, limit: Int) {
        guard limit > 0, !chunk.isEmpty else { return }
        stdout.withLock { Self.appendCapped(&$0, chunk: chunk, limit: limit) }
    }

    func appendStderr(_ chunk: Data, limit: Int) {
        guard limit > 0, !chunk.isEmpty else { return }
        stderr.withLock { Self.appendCapped(&$0, chunk: chunk, limit: limit) }
    }

    private static func appendCapped(_ buffer: inout Data, chunk: Data, limit: Int) {
        let remaining = limit - buffer.count
        guard remaining > 0 else { return }
        if chunk.count <= remaining {
            buffer.append(chunk)
        } else {
            buffer.append(chunk.prefix(remaining))
        }
    }
}

extension ContainerRuntimeDriver {
    package struct ProcessOutput: Sendable, Equatable {
        package var code: Int32
        package var stdout: String
        package var stderr: String
    }

    private static func forceStop(executable: String, runtime: ContainerRuntimeKind, name: String) async {
        let args = ContainerRuntimeCommandBuilder.stopArguments(runtime: runtime, name: name)
        await withTaskGroup(of: Void.self) { group in
            group.addTask {
                _ = try? await Self.executeProcess(executable: executable, arguments: args, maxOutputBytes: 0)
            }
            group.addTask {
                try? await Task.sleep(for: .seconds(5))
            }
            _ = await group.next()
            group.cancelAll()
        }
    }

    package static func executeProcess(
        executable: String,
        arguments: [String],
        stdinData: Data? = nil,
        maxOutputBytes: Int = defaultMaxOutputBytes,
        onCancel: (@Sendable () async -> Void)? = nil
    ) async throws -> ProcessOutput {
        let cap = max(0, maxOutputBytes)
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        process.environment = ContainerRuntimeCommandBuilder.scrubbedEnvironment()
        let outPipe = cap > 0 ? Pipe() : nil
        let errPipe = cap > 0 ? Pipe() : nil
        let inPipe = stdinData != nil ? Pipe() : nil
        process.standardOutput = outPipe ?? FileHandle.nullDevice
        process.standardError = errPipe ?? FileHandle.nullDevice
        process.standardInput = inPipe ?? FileHandle.nullDevice
        let box = ContainerProcessStateBox()
        installPipeHandlers(outPipe: outPipe, errPipe: errPipe, box: box, limit: cap)
        process.terminationHandler = { finished in box.finish(code: finished.terminationStatus) }
        try process.run()
        try? outPipe?.fileHandleForWriting.close()
        try? errPipe?.fileHandleForWriting.close()
        if let stdinData, let inPipe {
            try? inPipe.fileHandleForWriting.write(contentsOf: stdinData)
            try? inPipe.fileHandleForWriting.close()
        }
        let pid = process.processIdentifier
        let ownGroup = pid > 0 && Darwin.setpgid(pid, pid) == 0
        let exitCode = await waitForExit(pid: pid, ownGroup: ownGroup, box: box, onCancel: onCancel)
        return collectOutput(exitCode: exitCode, outPipe: outPipe, errPipe: errPipe, box: box, limit: cap)
    }

    private static func installPipeHandlers(outPipe: Pipe?, errPipe: Pipe?, box: ContainerProcessStateBox, limit: Int) {
        outPipe?.fileHandleForReading.readabilityHandler = { handle in
            let chunk = handle.availableData
            if chunk.isEmpty { handle.readabilityHandler = nil } else { box.appendStdout(chunk, limit: limit) }
        }
        errPipe?.fileHandleForReading.readabilityHandler = { handle in
            let chunk = handle.availableData
            if chunk.isEmpty { handle.readabilityHandler = nil } else { box.appendStderr(chunk, limit: limit) }
        }
    }

    private static func waitForExit(
        pid: Int32,
        ownGroup: Bool,
        box: ContainerProcessStateBox,
        onCancel: (@Sendable () async -> Void)?
    ) async -> Int32 {
        await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                let finishedCode: Int32? = box.status.withLock { state in
                    if state.done { return state.code }
                    state.continuation = continuation
                    return nil
                }
                if let finishedCode { continuation.resume(returning: finishedCode) }
            }
        } onCancel: {
            box.markCancelled()
            Self.signalProcess(pid: pid, ownGroup: ownGroup, signal: SIGTERM)
            if let onCancel {
                Task { await onCancel() }
            }
            Task {
                try? await Task.sleep(for: .milliseconds(200))
                if !box.isDone {
                    Self.signalProcess(pid: pid, ownGroup: ownGroup, signal: SIGKILL)
                }
                try? await Task.sleep(for: .milliseconds(200))
                box.finish(code: -1)
            }
        }
    }
}

private extension ContainerRuntimeDriver {
    static func collectOutput(
        exitCode: Int32,
        outPipe: Pipe?,
        errPipe: Pipe?,
        box: ContainerProcessStateBox,
        limit: Int
    ) -> ProcessOutput {
        outPipe?.fileHandleForReading.readabilityHandler = nil
        errPipe?.fileHandleForReading.readabilityHandler = nil
        if !box.wasCancelled, limit > 0 {
            if let outHandle = outPipe?.fileHandleForReading {
                let tail = drainNonBlocking(fileDescriptor: outHandle.fileDescriptor, limit: limit)
                box.appendStdout(tail, limit: limit)
            }
            if let errHandle = errPipe?.fileHandleForReading {
                let tail = drainNonBlocking(fileDescriptor: errHandle.fileDescriptor, limit: limit)
                box.appendStderr(tail, limit: limit)
            }
        }
        try? outPipe?.fileHandleForReading.close()
        try? errPipe?.fileHandleForReading.close()
        let stdoutStr = box.stdout.withLock { String(decoding: $0, as: UTF8.self) }
        let stderrStr = box.stderr.withLock { String(decoding: $0, as: UTF8.self) }
        return ProcessOutput(code: exitCode, stdout: stdoutStr, stderr: stderrStr)
    }

    static func drainNonBlocking(fileDescriptor fd: Int32, limit: Int) -> Data {
        guard fd >= 0, limit > 0 else { return Data() }
        let flags = Darwin.fcntl(fd, F_GETFL)
        if flags >= 0 { _ = Darwin.fcntl(fd, F_SETFL, flags | O_NONBLOCK) }
        var out = Data()
        var buffer = [UInt8](repeating: 0, count: 4096)
        while out.count < limit {
            let want = min(buffer.count, limit - out.count)
            let count = buffer.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.read(fd, base, want)
            }
            if count > 0 {
                out.append(buffer, count: count)
            } else {
                break
            }
        }
        return out
    }

    static func signalProcess(pid: Int32, ownGroup: Bool, signal: Int32) {
        guard pid > 0 else { return }
        let pgid = Darwin.getpgid(pid)
        if (ownGroup || pgid == pid), pgid > 0, pgid != Darwin.getpgrp() {
            _ = Darwin.kill(-pgid, signal)
        }
        _ = Darwin.kill(pid, signal)
    }
}
