import BasaltCore
import Darwin
import Foundation
import MLXLMCommon
import Synchronization

package enum VerifyTokenizerChecker: Sendable {
    package static let defaultProbes: [String] = [
        "Basalt verify probe: Gruesse aus Tokyo, 3.14159 + x^2 != y; [1, 2, 3]\n\tdef f(): return 0",
        "The quick brown fox jumps over the lazy dog 0123456789 !@#$%^&*()-_=+[]{};:,.<>/?",
    ]

    package static func check(
        tokenizer: any MLXLMCommon.Tokenizer,
        vocabSize: Int,
        documents: [String],
        options: CheckOptions = CheckOptions()
    ) -> VerifyTokenizerReport {
        var failures: [String] = []
        guard vocabSize > 0 else {
            return VerifyTokenizerReport(
                passed: false, isolated: options.isolated, vocabSize: vocabSize,
                bosTokenId: options.bosTokenId, eosTokenId: options.eosTokenId,
                failures: ["vocabSize must be > 0"]
            )
        }
        let bosId = options.bosTokenId ?? tokenizer.bosToken.flatMap(tokenizer.convertTokenToId)
        let eosId = options.eosTokenId ?? tokenizer.eosToken.flatMap(tokenizer.convertTokenToId)
        let bosValid = validateControlToken(
            id: bosId, hasTokenName: tokenizer.bosToken != nil || options.bosTokenId != nil,
            vocabSize: vocabSize, label: "BOS", failures: &failures
        )
        let eosValid = validateControlToken(
            id: eosId, hasTokenName: tokenizer.eosToken != nil || options.eosTokenId != nil,
            vocabSize: vocabSize, label: "EOS", failures: &failures
        )
        let samples = buildSamples(from: documents)
        let origOK = runRoundTripSuite(samples, tokenizer: tokenizer, vocabSize: vocabSize, label: "original", failures: &failures)
        let revSamples = samples.map { String(String.UnicodeScalarView($0.unicodeScalars.reversed())) }
        let revOK = runRoundTripSuite(revSamples, tokenizer: tokenizer, vocabSize: vocabSize, label: "reversed", failures: &failures)
        var rng = options.seed
        let shufSamples = samples.map { shuffledScalars(of: $0, state: &rng) }
        let shufOK = runRoundTripSuite(shufSamples, tokenizer: tokenizer, vocabSize: vocabSize, label: "shuffled", failures: &failures)
        var report = VerifyTokenizerReport(
            passed: failures.isEmpty, isolated: options.isolated, vocabSize: vocabSize,
            bosTokenId: bosId, eosTokenId: eosId, failures: failures
        )
        report.bosValid = bosValid
        report.eosValid = eosValid
        report.originalRoundTripPassed = origOK
        report.reversedRoundTripPassed = revOK
        report.shuffledRoundTripPassed = shufOK
        return report
    }

    package struct CheckOptions: Sendable {
        package var bosTokenId: Int?
        package var eosTokenId: Int?
        package var isolated: Bool
        package var seed: UInt64

        package init(
            bosTokenId: Int? = nil,
            eosTokenId: Int? = nil,
            isolated: Bool = false,
            seed: UInt64 = 0x5EED_BEEF
        ) {
            self.bosTokenId = bosTokenId
            self.eosTokenId = eosTokenId
            self.isolated = isolated
            self.seed = seed
        }
    }

    private static func validateControlToken(
        id: Int?,
        hasTokenName: Bool,
        vocabSize: Int,
        label: String,
        failures: inout [String]
    ) -> Bool {
        if let id {
            guard (0 ..< vocabSize).contains(id) else {
                failures.append("\(label) token id \(id) is outside [0, \(vocabSize))")
                return false
            }
            return true
        }
        if hasTokenName {
            failures.append("\(label) token failed to resolve to a vocabulary id")
            return false
        }
        return true
    }

    private static func buildSamples(from documents: [String]) -> [String] {
        let nonEmpty = (documents + defaultProbes).filter { !$0.isEmpty }
        return Array(nonEmpty.prefix(VerifyLimits.maxProbeTexts))
    }

    private static func runRoundTripSuite(
        _ samples: [String],
        tokenizer: any MLXLMCommon.Tokenizer,
        vocabSize: Int,
        label: String,
        failures: inout [String]
    ) -> Bool {
        for (index, sample) in samples.enumerated() {
            let ids = tokenizer.encode(text: sample, addSpecialTokens: false)
            if ids.isEmpty {
                failures.append("\(label) sample \(index) encoded to zero tokens")
                return false
            }
            if !ids.allSatisfy({ (0 ..< vocabSize).contains($0) }) {
                failures.append("\(label) sample \(index) produced token id outside [0, \(vocabSize))")
                return false
            }
            let decoded = tokenizer.decode(tokenIds: ids, skipSpecialTokens: false)
            if decoded != sample {
                failures.append("\(label) sample \(index) failed bijective round-trip")
                return false
            }
        }
        return true
    }

    private static func shuffledScalars(of text: String, state: inout UInt64) -> String {
        var scalars = Array(text.unicodeScalars)
        guard scalars.count > 1 else { return text }
        for i in stride(from: scalars.count - 1, through: 1, by: -1) {
            let j = Int(nextRandom(&state) % UInt64(i + 1))
            scalars.swapAt(i, j)
        }
        return String(String.UnicodeScalarView(scalars))
    }

    private static func nextRandom(_ state: inout UInt64) -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

private final class WorkerProcessStateBox: Sendable {
    struct Status {
        var continuation: CheckedContinuation<Int32, Never>?
        var terminated = false
        var stdoutEOF = false
        var stderrEOF = false
        var done = false
        var cancelled = false
        var code: Int32 = -1
    }

    struct StdinState {
        var offset = 0
        var closed = false
    }

    let status = Mutex(Status())
    let stdinState = Mutex(StdinState())
    let stdout = Mutex(Data())
    let stderr = Mutex(Data())

    var isDone: Bool { status.withLock(\.done) }
    var wasCancelled: Bool { status.withLock(\.cancelled) }

    func markCancelled() {
        status.withLock { $0.cancelled = true }
    }

    func finishProcess(code: Int32) {
        let cont: CheckedContinuation<Int32, Never>? = status.withLock { state in
            state.terminated = true
            state.code = code
            guard !state.done, state.stdoutEOF, state.stderrEOF else { return nil }
            state.done = true
            let pending = state.continuation
            state.continuation = nil
            return pending
        }
        cont?.resume(returning: code)
    }

    func markEOF(isStdout: Bool) {
        let result: (CheckedContinuation<Int32, Never>, Int32)? = status.withLock { state in
            if isStdout { state.stdoutEOF = true } else { state.stderrEOF = true }
            guard !state.done, state.terminated, state.stdoutEOF, state.stderrEOF else { return nil }
            state.done = true
            guard let pending = state.continuation else { return nil }
            state.continuation = nil
            return (pending, state.code)
        }
        result?.0.resume(returning: result?.1 ?? -1)
    }

    func forceFinish(code: Int32) {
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

    func writeStdinChunk(data: Data, handle: FileHandle) {
        stdinState.withLock { state in
            guard !state.closed else {
                handle.writeabilityHandler = nil
                return
            }
            let fd = handle.fileDescriptor
            while state.offset < data.count {
                let written = data[state.offset...].withUnsafeBytes { raw -> Int in
                    guard let base = raw.baseAddress, raw.count > 0 else { return 0 }
                    return Darwin.write(fd, base, raw.count)
                }
                if written > 0 {
                    state.offset += written
                    continue
                }
                if written < 0, errno == EINTR { continue }
                if written < 0, errno == EAGAIN || errno == EWOULDBLOCK { return }
                state.closed = true
                handle.writeabilityHandler = nil
                try? handle.close()
                return
            }
            state.closed = true
            handle.writeabilityHandler = nil
            try? handle.close()
        }
    }

    func closeStdinIfNeeded(_ handle: FileHandle) {
        stdinState.withLock { state in
            guard !state.closed else { return }
            state.closed = true
            handle.writeabilityHandler = nil
            try? handle.close()
        }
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

package enum VerifyTokenizerWorker: Sendable {
    package static let maxStdoutBytes = VerifyLimits.maxPipeFrameBytes + 4
    package static let maxStderrBytes = 64 * 1024

    package static func loadTokenizer(at directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        try await DefaultTokenizerLoader().load(from: directory)
    }

    package static func resolveBasaltExecutable(
        override: String? = ProcessInfo.processInfo.environment["BASALT_VERIFY_WORKER_BIN"]
    ) -> String? {
        let fm = FileManager.default
        if let override, !override.isEmpty, fm.isExecutableFile(atPath: override) {
            return override
        }
        let candidates: [String?] = [
            Bundle.main.executableURL?.path,
            CommandLine.arguments.first,
        ]
        for path in candidates.compactMap({ $0 }) {
            let url = URL(fileURLWithPath: path).standardizedFileURL
            let name = url.lastPathComponent.lowercased()
            if (name == "basalt" || name.hasPrefix("basalt-")), fm.isExecutableFile(atPath: url.path) {
                return url.path
            }
            let sibling = url.deletingLastPathComponent().appending(path: "Basalt").path
            if fm.isExecutableFile(atPath: sibling) {
                return sibling
            }
        }
        return nil
    }

    package static func verifyIsolated(
        request: VerifyTokenizerWorkerRequest,
        timeoutSeconds: Double,
        allowedRoots: [URL] = [],
        executablePath: String? = nil
    ) async throws(BasaltError) -> VerifyTokenizerReport {
        guard let exe = executablePath ?? resolveBasaltExecutable() else {
            throw .invalidRequestStructure(details: "verify: --isolate requires a Basalt worker binary")
        }
        let payload = try VerifyJSONCodec.encode(request)
        let frame = try VerifyPipeFraming.encodeFrame(payload)
        var args = ["verify", "worker"]
        for root in allowedRoots {
            args.append("--allowed-root")
            args.append(root.path)
        }
        let replyFrame = try await runSubprocess(
            executablePath: exe,
            arguments: args,
            stdinFrame: frame,
            timeoutSeconds: timeoutSeconds
        )
        let decoded: VerifyTokenizerWorkerResponse
        do {
            decoded = try VerifyJSONCodec.makeDecoder().decode(VerifyTokenizerWorkerResponse.self, from: replyFrame)
        } catch {
            throw .inferenceError("verify: invalid worker response JSON: \(error.localizedDescription)")
        }
        guard decoded.ok, let report = decoded.report else {
            throw .invalidRequestStructure(details: decoded.error ?? "verify: isolated tokenizer worker failed")
        }
        return report
    }

    package static func runSubprocess(
        executablePath: String,
        arguments: [String],
        stdinFrame: Data,
        timeoutSeconds: Double
    ) async throws(BasaltError) -> Data {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executablePath)
        process.arguments = arguments
        process.environment = ContainerRuntimeCommandBuilder.scrubbedEnvironment()
        let outPipe = Pipe()
        let errPipe = Pipe()
        let inPipe = Pipe()
        process.standardOutput = outPipe
        process.standardError = errPipe
        process.standardInput = inPipe
        let box = WorkerProcessStateBox()
        installPipeHandlers(outPipe: outPipe, errPipe: errPipe, box: box)
        process.terminationHandler = { finished in box.finishProcess(code: finished.terminationStatus) }
        do {
            try process.run()
        } catch {
            closePipes(outPipe: outPipe, errPipe: errPipe, inPipe: inPipe)
            throw .inferenceHardwareFailure(reason: "verify: failed to launch worker: \(error.localizedDescription)")
        }
        let pid = process.processIdentifier
        let ownGroup = assignProcessGroup(pid: pid)
        try? outPipe.fileHandleForWriting.close()
        try? errPipe.fileHandleForWriting.close()
        installStdinWriter(inPipe: inPipe, data: stdinFrame, box: box)
        let processContext = WorkerProcessContext(outPipe: outPipe, errPipe: errPipe, inPipe: inPipe, box: box)
        return try await awaitWorkerWithTimeout(
            pid: pid,
            ownGroup: ownGroup,
            context: processContext,
            timeoutSeconds: timeoutSeconds
        )
    }
}

private extension VerifyTokenizerWorker {
    struct WorkerProcessContext {
        let outPipe: Pipe
        let errPipe: Pipe
        let inPipe: Pipe
        let box: WorkerProcessStateBox
    }

    static func awaitWorkerWithTimeout(
        pid: Int32,
        ownGroup: Bool,
        context: WorkerProcessContext,
        timeoutSeconds: Double
    ) async throws(BasaltError) -> Data {
        let (outPipe, errPipe, inPipe, box) = (context.outPipe, context.errPipe, context.inPipe, context.box)
        let clampedTimeout = max(0.05, timeoutSeconds)
        do {
            let result = try await withThrowingTaskGroup(of: (Int32, Data, String).self) { group in
                group.addTask {
                    let code = await waitForExit(pid: pid, ownGroup: ownGroup, box: box)
                    return collectOutput(exitCode: code, outPipe: outPipe, errPipe: errPipe, inPipe: inPipe, box: box)
                }
                group.addTask {
                    try await Task.sleep(for: .seconds(clampedTimeout))
                    throw BasaltError.inferenceError("verify: isolated worker timed out after \(clampedTimeout)s")
                }
                guard let first = try await group.next() else {
                    throw BasaltError.inferenceError("verify: isolated worker exited unexpectedly")
                }
                group.cancelAll()
                return first
            }
            guard result.0 == 0 else {
                let errDetail = result.2.trimmingCharacters(in: .whitespacesAndNewlines)
                let suffix = errDetail.isEmpty ? "" : ": \(errDetail)"
                throw BasaltError.inferenceError("verify: worker exited with status \(result.0)\(suffix)")
            }
            return try VerifyPipeFraming.decodeFrame(from: result.1)
        } catch let error as BasaltError {
            throw error
        } catch is CancellationError {
            throw .cancelled
        } catch {
            throw .inferenceError("verify: worker failed: \(error.localizedDescription)")
        }
    }

    static func installPipeHandlers(outPipe: Pipe, errPipe: Pipe, box: WorkerProcessStateBox) {
        outPipe.fileHandleForReading.readabilityHandler = { handle in
            let chunk = handle.availableData
            if chunk.isEmpty {
                handle.readabilityHandler = nil
                box.markEOF(isStdout: true)
            } else {
                box.appendStdout(chunk, limit: maxStdoutBytes)
            }
        }
        errPipe.fileHandleForReading.readabilityHandler = { handle in
            let chunk = handle.availableData
            if chunk.isEmpty {
                handle.readabilityHandler = nil
                box.markEOF(isStdout: false)
            } else {
                box.appendStderr(chunk, limit: maxStderrBytes)
            }
        }
    }

    static func installStdinWriter(inPipe: Pipe, data: Data, box: WorkerProcessStateBox) {
        let writeHandle = inPipe.fileHandleForWriting
        let fd = writeHandle.fileDescriptor
        if fd >= 0 {
            let flags = Darwin.fcntl(fd, F_GETFL)
            if flags >= 0 { _ = Darwin.fcntl(fd, F_SETFL, flags | O_NONBLOCK) }
            _ = Darwin.fcntl(fd, F_SETNOSIGPIPE, 1)
        }
        if data.isEmpty {
            box.closeStdinIfNeeded(writeHandle)
            return
        }
        writeHandle.writeabilityHandler = { handle in
            box.writeStdinChunk(data: data, handle: handle)
        }
    }

    static func assignProcessGroup(pid: Int32) -> Bool {
        guard pid > 0 else { return false }
        if Darwin.setpgid(pid, pid) == 0 {
            return true
        }
        return errno == EACCES ? (Darwin.getpgid(pid) == pid) : false
    }
}

private extension VerifyTokenizerWorker {
    static func closePipes(outPipe: Pipe, errPipe: Pipe, inPipe: Pipe) {
        try? outPipe.fileHandleForReading.close()
        try? outPipe.fileHandleForWriting.close()
        try? errPipe.fileHandleForReading.close()
        try? errPipe.fileHandleForWriting.close()
        try? inPipe.fileHandleForReading.close()
        try? inPipe.fileHandleForWriting.close()
    }

    static func waitForExit(pid: Int32, ownGroup: Bool, box: WorkerProcessStateBox) async -> Int32 {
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
            signalProcessGroup(pid: pid, ownGroup: ownGroup, signal: SIGTERM)
            Task {
                try? await Task.sleep(for: .milliseconds(150))
                if !box.isDone {
                    signalProcessGroup(pid: pid, ownGroup: ownGroup, signal: SIGKILL)
                }
                try? await Task.sleep(for: .milliseconds(50))
                box.forceFinish(code: -1)
            }
        }
    }

    static func collectOutput(
        exitCode: Int32,
        outPipe: Pipe,
        errPipe: Pipe,
        inPipe: Pipe,
        box: WorkerProcessStateBox
    ) -> (Int32, Data, String) {
        box.closeStdinIfNeeded(inPipe.fileHandleForWriting)
        if box.wasCancelled {
            outPipe.fileHandleForReading.readabilityHandler = nil
            errPipe.fileHandleForReading.readabilityHandler = nil
        }
        try? outPipe.fileHandleForReading.close()
        try? errPipe.fileHandleForReading.close()
        let outData = box.stdout.withLock { $0 }
        let errText = box.stderr.withLock { String(decoding: $0, as: UTF8.self) }
        return (exitCode, outData, errText)
    }

    static func signalProcessGroup(pid: Int32, ownGroup: Bool, signal: Int32) {
        guard pid > 0 else { return }
        let pgid = Darwin.getpgid(pid)
        let callerGroup = Darwin.getpgrp()
        if pgid > 0, pgid != callerGroup, (ownGroup || pgid == pid) {
            _ = Darwin.kill(-pgid, signal)
        }
        _ = Darwin.kill(pid, signal)
    }
}
