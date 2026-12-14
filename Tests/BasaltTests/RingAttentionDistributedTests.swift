import Darwin
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Distributed Ring Attention loopback E2E: two-process greedy parity and mid-decode/idle rank-1 kill guards (#1000 P2)", .serialized, .timeLimit(.minutes(2)))
struct RingAttentionDistributedTests {
    static let readyPrefix = "basalt-ready "

    static var binaryURL: URL? {
        let env = ProcessInfo.processInfo.environment
        guard env["BASALT_E2E_RING"] == "1", let path = env["BASALT_RING_BINARY"],
              FileManager.default.isExecutableFile(atPath: path) else { return nil }
        return URL(fileURLWithPath: path)
    }

    @Test("Two-rank MLX ring loopback matches single-process greedy output on dense Qwen3 and non-KV-shared Gemma 4 K=V and shuts down rank 1 cleanly",
          arguments: [TinyModel.Family.qwen3, .gemma4KEqV])
    func twoRankLoopbackMatchesSingleProcessGreedy(family: TinyModel.Family) async throws {
        guard let binary = Self.binaryURL else { return }
        let scratch = FileManager.default.temporaryDirectory.appending(path: "ring-e2e-\(family.rawValue)-\(UUID().uuidString)")
        let modelDir = scratch.appending(component: "model")
        defer { try? FileManager.default.removeItem(at: scratch) }
        try Self.writeTinyCheckpoint(family, to: modelDir)
        let prompt = String(repeating: "abcdefg ", count: 8)

        let (single, singlePipe, singleErr) = try Self.launch(binary, arguments: [
            "serve", "--rest", "--host", "127.0.0.1", "--port", "0", "--announce-ready", "--no-model-probe",
            "--no-wired-limit", "--model-path", modelDir.path,
        ], stderrURL: scratch.appending(component: "single.err"))
        defer { Self.forceKill(single) }
        let singlePort = try Self.parseReadyPort(try Self.readLine(from: singlePipe.fileHandleForReading, matching: Self.readyPrefix, stderrURL: singleErr))
        let baseline = try await Self.chatCompletion(port: singlePort, prompt: prompt, maxTokens: 12)
        #expect(baseline.status == 200)
        let expected = try Self.extractContent(baseline.body)
        _ = Self.terminateAndWait(single, seconds: 10)

        let (worker, rank0, ringPort) = try Self.launchRingPair(binary: binary, modelDir: modelDir, scratch: scratch)
        defer { Self.forceKill(rank0); Self.forceKill(worker) }

        for _ in 0 ..< 2 {
            let reply = try await Self.chatCompletion(port: ringPort, prompt: prompt, maxTokens: 12)
            #expect(reply.status == 200)
            #expect(try Self.extractContent(reply.body) == expected)
        }
        #expect(Self.terminateAndWait(rank0, seconds: 15))
        #expect(Self.waitExit(worker, seconds: 15))
        #expect(worker.terminationStatus == 0)
    }

    @Test("Killing rank 1 with SIGKILL mid-decode causes rank 0 to terminate the stream with an error frame and fail subsequent requests without dying")
    func killingRankOneMidDecodeFailsCleanly() async throws {
        guard let binary = Self.binaryURL else { return }
        let scratch = FileManager.default.temporaryDirectory.appending(path: "ring-kill-mid-\(UUID().uuidString)")
        let modelDir = scratch.appending(component: "model")
        defer { try? FileManager.default.removeItem(at: scratch) }
        try Self.writeTinyCheckpoint(.qwen3, to: modelDir)

        let (worker, rank0, ringPort) = try Self.launchRingPair(binary: binary, modelDir: modelDir, scratch: scratch)
        defer { Self.forceKill(rank0); Self.forceKill(worker) }

        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(ringPort)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: [
            "model": "basalt",
            "messages": [["role": "user", "content": String(repeating: "abcdefg ", count: 8)]],
            "max_tokens": 256,
            "temperature": 0,
            "stream": true,
        ])
        let (bytes, response) = try await URLSession.shared.bytes(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 200)
        var killed = false
        var sawErrorFrame = false
        for try await line in bytes.lines {
            if !killed, line.contains("\"content\"") {
                Self.forceKill(worker)
                _ = Self.waitExit(worker, seconds: 5)
                killed = true
            }
            if line.contains("\"error\"") { sawErrorFrame = true }
        }
        #expect(killed && sawErrorFrame)
        #expect(rank0.isRunning)

        let followup = try await Self.chatCompletion(port: ringPort, prompt: "hello", maxTokens: 4)
        #expect(followup.status >= 500)
        #expect(followup.body.contains("Ring Attention peer failed"))
        #expect(rank0.isRunning)
    }

    @Test("Killing rank 1 with SIGKILL while idle does not kill rank 0 with SIGPIPE and causes the next request to return a clean 5xx error")
    func killingRankOneWhileIdleFailsCleanly() async throws {
        guard let binary = Self.binaryURL else { return }
        let scratch = FileManager.default.temporaryDirectory.appending(path: "ring-kill-idle-\(UUID().uuidString)")
        let modelDir = scratch.appending(component: "model")
        defer { try? FileManager.default.removeItem(at: scratch) }
        try Self.writeTinyCheckpoint(.qwen3, to: modelDir)

        let (worker, rank0, ringPort) = try Self.launchRingPair(binary: binary, modelDir: modelDir, scratch: scratch)
        defer { Self.forceKill(rank0); Self.forceKill(worker) }

        let first = try await Self.chatCompletion(port: ringPort, prompt: "abcdefg", maxTokens: 8)
        #expect(first.status == 200)

        Self.forceKill(worker)
        #expect(Self.waitExit(worker, seconds: 5))

        let failed = try await Self.chatCompletion(port: ringPort, prompt: "abcdefg", maxTokens: 8)
        #expect(failed.status >= 500)
        #expect(failed.body.contains("Ring Attention peer failed"))
        #expect(rank0.isRunning)
    }
}

extension RingAttentionDistributedTests {
    static func launchRingPair(binary: URL, modelDir: URL, scratch: URL) throws -> (Process, Process, Int) {
        let hostfile = try writeLoopbackHostfile(in: scratch)
        let (worker, workerPipe, workerErr) = try launch(binary, arguments: [
            "ring-worker", "--model-path", modelDir.path, "--experimental-ring-attention", "2",
            "--experimental-ring-hostfile", hostfile.path, "--rank", "1",
        ], stderrURL: scratch.appending(component: "worker.err"))
        do {
            _ = try readLine(from: workerPipe.fileHandleForReading, matching: RingWorkerRunner.readyPrefix, stderrURL: workerErr)
            let (rank0, rank0Pipe, rank0Err) = try launch(binary, arguments: [
                "serve", "--rest", "--host", "127.0.0.1", "--port", "0", "--announce-ready", "--no-model-probe",
                "--no-wired-limit", "--model-path", modelDir.path, "--experimental-ring-attention", "2",
                "--experimental-ring-hostfile", hostfile.path,
            ], stderrURL: scratch.appending(component: "rank0.err"))
            do {
                let port = try parseReadyPort(try readLine(from: rank0Pipe.fileHandleForReading, matching: readyPrefix, stderrURL: rank0Err))
                return (worker, rank0, port)
            } catch {
                forceKill(rank0)
                throw error
            }
        } catch {
            forceKill(worker)
            throw error
        }
    }

    static func writeLoopbackHostfile(in scratch: URL) throws -> URL {
        let (port0, port1) = (try reserveLoopbackPort(), try reserveLoopbackPort())
        let hostfile = scratch.appending(component: "hostfile.json")
        try Data(#"[["127.0.0.1:\#(port0)"], ["127.0.0.1:\#(port1)"]]"#.utf8).write(to: hostfile)
        return hostfile
    }

    static func reserveLoopbackPort() throws -> Int {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw BasaltError.inferenceHardwareFailure(reason: "socket() failed") }
        defer { close(fd) }
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        addr.sin_port = 0
        let bound = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) }
        }
        guard bound == 0 else { throw BasaltError.inferenceHardwareFailure(reason: "bind() failed") }
        var assigned = sockaddr_in()
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to: &assigned) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { getsockname(fd, $0, &len) }
        }
        return Int(UInt16(bigEndian: assigned.sin_port))
    }

    static func writeTinyCheckpoint(_ family: TinyModel.Family, to directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let model = try TinyModel.make(family)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try MLX.save(arrays: flat, url: directory.appending(component: "model.safetensors"))
        var config = try JSONSerialization.jsonObject(with: Data(family.config.utf8)) as! [String: Any]
        if family == .qwen3 { config["model_type"] = "qwen3" }
        try JSONSerialization.data(withJSONObject: config).write(to: directory.appending(component: "config.json"))
        var vocab: [String: Int] = ["<unk>": 0, "</s>": 255]
        for id in 1 ..< 255 {
            vocab[id < 96 ? String(UnicodeScalar(32 + id)!) : "tok\(id)"] = id
        }
        let tokenizer: [String: Any] = [
            "model": ["type": "BPE", "vocab": vocab, "merges": [String](), "unk_token": "<unk>"],
            "added_tokens": [["id": 255, "content": "</s>", "special": true]],
        ]
        try JSONSerialization.data(withJSONObject: tokenizer).write(to: directory.appending(component: "tokenizer.json"))
        let tokConfig: [String: Any] = [
            "tokenizer_class": "PreTrainedTokenizerFast",
            "eos_token": "</s>",
            "unk_token": "<unk>",
            "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}",
        ]
        try JSONSerialization.data(withJSONObject: tokConfig).write(to: directory.appending(component: "tokenizer_config.json"))
    }

    static func launch(_ binary: URL, arguments: [String], stderrURL: URL) throws -> (Process, Pipe, URL) {
        FileManager.default.createFile(atPath: stderrURL.path, contents: nil)
        let errHandle = try FileHandle(forWritingTo: stderrURL)
        let process = Process()
        process.executableURL = binary
        process.arguments = arguments
        let stdout = Pipe()
        process.standardOutput = stdout
        process.standardError = errHandle
        try process.run()
        try? errHandle.close()
        return (process, stdout, stderrURL)
    }

    static func readLine(from handle: FileHandle, matching prefix: String, stderrURL: URL, seconds: Int = 60) throws -> String {
        let fd = handle.fileDescriptor
        let deadline = ContinuousClock.now + .seconds(seconds)
        var buffer = Data()
        var chunk = [UInt8](repeating: 0, count: 4096)
        while ContinuousClock.now < deadline, !Task.isCancelled {
            var pfd = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
            let ready = poll(&pfd, 1, 100)
            if ready == 0 { continue }
            if ready < 0 {
                if errno == EINTR { continue }
                break
            }
            let count = read(fd, &chunk, chunk.count)
            if count <= 0 { break }
            buffer.append(contentsOf: chunk[0 ..< count])
            let text = String(decoding: buffer, as: UTF8.self)
            if let hit = text.split(separator: "\n").first(where: { $0.contains(prefix) }) {
                return String(hit)
            }
        }
        let tail = (try? String(contentsOf: stderrURL, encoding: .utf8)).map { String($0.suffix(1200)) } ?? ""
        throw BasaltError.inferenceHardwareFailure(reason: "did not see '\(prefix)' before exit/timeout; stderr:\n\(tail)")
    }
}

extension RingAttentionDistributedTests {
    static func parseReadyPort(_ line: String) throws -> Int {
        guard let range = line.range(of: readyPrefix) else {
            throw BasaltError.inferenceHardwareFailure(reason: "missing '\(readyPrefix)' in '\(line)'")
        }
        let jsonText = String(line[range.upperBound...])
        let obj = try JSONSerialization.jsonObject(with: Data(jsonText.utf8)) as? [String: Any]
        if let port = obj?["port"] as? Int { return port }
        throw BasaltError.inferenceHardwareFailure(reason: "missing port in ready line '\(line)'")
    }

    static func forceKill(_ process: Process) {
        guard process.isRunning else { return }
        kill(process.processIdentifier, SIGKILL)
        process.waitUntilExit()
    }

    static func terminateAndWait(_ process: Process, seconds: Int) -> Bool {
        guard process.isRunning else { return true }
        process.terminate()
        let exited = waitExit(process, seconds: seconds)
        if !exited { forceKill(process) }
        return exited
    }

    static func waitExit(_ process: Process, seconds: Int) -> Bool {
        if !process.isRunning { return true }
        let kq = kqueue()
        guard kq >= 0 else { return false }
        defer { close(kq) }
        var change = kevent(
            ident: UInt(process.processIdentifier),
            filter: Int16(EVFILT_PROC),
            flags: UInt16(EV_ADD | EV_ONESHOT),
            fflags: UInt32(NOTE_EXIT),
            data: 0,
            udata: nil
        )
        var event = kevent()
        var timeout = timespec(tv_sec: seconds, tv_nsec: 0)
        let ready = kevent(kq, &change, 1, &event, 1, &timeout)
        if ready > 0 || (ready < 0 && errno == ESRCH) || !process.isRunning {
            process.waitUntilExit()
            return true
        }
        return false
    }

    static func chatCompletion(port: Int, prompt: String, maxTokens: Int) async throws -> (status: Int, body: String) {
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let payload: [String: Any] = [
            "model": "basalt",
            "messages": [["role": "user", "content": prompt]],
            "max_tokens": maxTokens,
            "temperature": 0,
            "stream": false,
        ]
        request.httpBody = try JSONSerialization.data(withJSONObject: payload)
        let (data, response) = try await URLSession.shared.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        return (status, String(decoding: data, as: UTF8.self))
    }

    static func extractContent(_ body: String) throws -> String {
        let json = try JSONSerialization.jsonObject(with: Data(body.utf8)) as? [String: Any]
        let choices = json?["choices"] as? [[String: Any]]
        let message = choices?.first?["message"] as? [String: Any]
        return try #require(message?["content"] as? String)
    }
}
