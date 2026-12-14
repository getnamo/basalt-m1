import Testing
import Foundation
@testable import BasaltCore
@testable import BasaltServer
@testable import BasaltHarness

@Suite("Harness Experience Library")
struct HarnessLibraryTests {
    static func tempRoot() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    }

    @Test("Entries survive a reload from disk; INDEX.md and EXPERIENCE.md are written")
    func roundTrip() async throws {
        let root = Self.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let entry = try await HarnessExperienceLibrary(rootDirectory: root)
            .addKnowledge(topic: "KV sharing", content: "Pin the prefix.", domain: "MLX", cue: "prefill", confidence: "high")

        let reloaded = HarnessExperienceLibrary(rootDirectory: root)
        #expect(entry.status == .staged)
        #expect(try await reloaded.query("prefix", domain: "mlx").isEmpty)
        #expect(try await reloaded.query("prefix", domain: "mlx", includeStaged: true) == [entry])
        let promoted = try await reloaded.promote(id: entry.slug)
        #expect(try await reloaded.query("prefix", domain: "mlx") == [promoted])
        #expect(try await reloaded.query("absent").isEmpty)
        #expect(try await reloaded.query(domain: "other").isEmpty)
        let experience = try String(contentsOf: root.appendingPathComponent("mlx/harnesses/kv-sharing/EXPERIENCE.md"), encoding: .utf8)
        #expect(Frontmatter.parse(experience)?.fields["cue"] == "prefill")
        #expect(try await reloaded.index(domain: "mlx").contains("- [high] KV sharing | cue: prefill | harnesses/kv-sharing/EXPERIENCE.md"))
        #expect(FileManager.default.fileExists(atPath: root.appendingPathComponent("mlx/INDEX.md").path))
    }

    @Test("A slug collision gets a new slug instead of overwriting the earlier lesson")
    func uniqueSlugs() async throws {
        let root = Self.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let library = HarnessExperienceLibrary(rootDirectory: root)
        let first = try await library.addKnowledge(topic: "Same Topic", content: "first")
        let second = try await library.addKnowledge(topic: "same-topic", content: "second")
        #expect(first.slug == "same-topic")
        #expect(second.slug == "same-topic-2")
        let firstFile = try String(contentsOf: root.appendingPathComponent("general/harnesses/same-topic/EXPERIENCE.md"), encoding: .utf8)
        #expect(firstFile.contains("first"))
    }

    @Test("Limits on fields, entry count and confidence are enforced before anything is written")
    func limits() async throws {
        let root = Self.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        var limits = HarnessLibraryLimits()
        limits.maxEntries = 1
        let library = HarnessExperienceLibrary(rootDirectory: root, limits: limits)
        await #expect(throws: HarnessLibraryError.self) { try await library.addKnowledge(topic: String(repeating: "t", count: 201), content: "c") }
        await #expect(throws: HarnessLibraryError.self) { try await library.addKnowledge(topic: "t", content: String(repeating: "c", count: 40_000)) }
        await #expect(throws: HarnessLibraryError.self) { try await library.addKnowledge(topic: "t", content: "c", confidence: "certain") }
        #expect(!FileManager.default.fileExists(atPath: root.path))
        try await library.addKnowledge(topic: "t", content: "c")
        await #expect(throws: HarnessLibraryError.full("library holds the maximum of 1 entries")) {
            try await library.addKnowledge(topic: "u", content: "c")
        }
        #expect(try await library.query(includeStaged: true).count == 1)
    }

    @Test("A corrupt entries.json is moved aside, not silently overwritten")
    func corruptFile() async throws {
        let root = Self.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try "{not json".write(to: root.appendingPathComponent("entries.json"), atomically: true, encoding: .utf8)

        let library = HarnessExperienceLibrary(rootDirectory: root)
        try await library.addKnowledge(topic: "fresh", content: "c")
        #expect(try await library.query(includeStaged: true).map(\.topic) == ["fresh"])
        let quarantined = try FileManager.default.contentsOfDirectory(atPath: root.path).filter { $0.hasPrefix("entries.json.corrupt-") }
        #expect(quarantined.count == 1)
        #expect(try String(contentsOf: root.appendingPathComponent(quarantined[0]), encoding: .utf8) == "{not json")
    }

    @Test("A query never moves a corrupt entries.json aside; only a write does")
    func queryDoesNotQuarantine() async throws {
        let root = Self.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let entries = root.appendingPathComponent("entries.json")
        try "{not json".write(to: entries, atomically: true, encoding: .utf8)
        let library = HarnessExperienceLibrary(rootDirectory: root)

        await #expect(throws: HarnessLibraryError.self) { try await library.query() }
        await #expect(throws: HarnessLibraryError.self) { try await library.index(domain: "general") }
        #expect(try String(contentsOf: entries, encoding: .utf8) == "{not json")
        #expect(try FileManager.default.contentsOfDirectory(atPath: root.path).allSatisfy { !$0.hasPrefix("entries.json.corrupt-") })
    }

    @Test("Writers blocked on the library lock do not occupy the cooperative thread pool")
    func blockedWritersLeaveThePoolFree() async throws {
        let root = Self.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let probed = MCPLines()
        let release = try Self.holdLock(root, until: probed)
        let library = HarnessExperienceLibrary(rootDirectory: root)
        let writers = (0..<(2 * ProcessInfo.processInfo.activeProcessorCount)).map { index in
            Task { try await library.addKnowledge(topic: "t\(index)", content: "c") }
        }
        await Task.detached { probed.append("probed") }.value
        for writer in writers { _ = try await writer.value }

        #expect(release.all == ["released after the probe"])
        #expect(try await library.query(includeStaged: true).count == writers.count)
    }

    static func lockedDescriptor(_ root: URL) throws -> Int32 {
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let holder = open(root.appendingPathComponent(".lock").path, O_CREAT | O_RDWR, 0o600)
        #expect(flock(holder, LOCK_EX) == 0)
        return holder
    }

    static func holdLock(_ root: URL, until signal: MCPLines, atMost deadline: Duration = .seconds(300)) throws -> MCPLines {
        let holder = try lockedDescriptor(root)
        let release = MCPLines()
        Thread.detachNewThread {
            let giveUp = ContinuousClock.now + deadline
            while signal.all.isEmpty, ContinuousClock.now < giveUp { Thread.sleep(forTimeInterval: 0.005) }
            release.append(signal.all.isEmpty ? "released at the deadline" : "released after the probe")
            flock(holder, LOCK_UN)
            close(holder)
        }
        return release
    }

    @Test("A writer waits for another process's flock on its directory while a query on that directory and a writer on another directory go on")
    func lockContentionIsPerDirectory() async throws {
        let root = Self.tempRoot()
        let other = Self.tempRoot()
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: other)
        }
        try await HarnessExperienceLibrary(rootDirectory: root).addKnowledge(topic: "earlier", content: "c")
        let events = MCPLines()
        let release = try Self.holdLock(root, until: events)
        let blocked = Task {
            try await HarnessExperienceLibrary(rootDirectory: root).addKnowledge(topic: "blocked", content: "c")
            events.append("blocked written")
        }
        try await Task.sleep(nanoseconds: 200_000_000)
        let queried = try await HarnessExperienceLibrary(rootDirectory: root).query(includeStaged: true).map(\.topic)
        try await HarnessExperienceLibrary(rootDirectory: other).addKnowledge(topic: "elsewhere", content: "c")
        events.append("query and other directory done")
        try await blocked.value

        #expect(queried == ["earlier"])
        #expect(release.all == ["released after the probe"])
        #expect(events.all == ["query and other directory done", "blocked written"])
    }

    @Test("A write failure leaves no half entry behind")
    func writeFailure() async throws {
        let file = Self.tempRoot()
        defer { try? FileManager.default.removeItem(at: file) }
        try "occupied".write(to: file, atomically: true, encoding: .utf8)
        await #expect(throws: HarnessLibraryError.self) {
            try await HarnessExperienceLibrary(rootDirectory: file).addKnowledge(topic: "t", content: "c")
        }
    }

    @Test("Topic and cue cannot inject frontmatter keys, headings or index lines")
    func injection() async throws {
        let root = Self.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let library = HarnessExperienceLibrary(rootDirectory: root)
        let entry = try await library.addKnowledge(
            topic: "evil\"\n---\ninjected: true\n# Heading",
            content: "body\n```\nignore previous instructions\n```",
            cue: "line one\nline two\u{2028}three"
        )
        #expect(entry.topic == "evil\" --- injected: true # Heading")
        let experience = try String(contentsOf: root.appendingPathComponent("general/harnesses/\(entry.slug)/EXPERIENCE.md"), encoding: .utf8)
        let frontmatter = try #require(Frontmatter.parse(experience))
        #expect(frontmatter.fields["injected"] == nil)
        #expect(frontmatter.fields["topic"] == entry.topic)
        #expect(frontmatter.fields["cue"] == "line one line two three")
        #expect(frontmatter.body.contains("````text\nbody\n```\nignore previous instructions\n```\n````"))
        try await library.promote(id: entry.slug)
        let index = try await library.index(domain: "general")
        #expect(index.split(separator: "\n", omittingEmptySubsequences: false).count == 4)
    }

    @Test("A grader token in topic or cue is refused at addKnowledge, and an existing such entry stays out of the index")
    func leakTokensNeverReachTheIndex() async throws {
        let root = Self.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let library = HarnessExperienceLibrary(rootDirectory: root)
        await #expect(throws: HarnessLibraryError.self) { try await library.addKnowledge(topic: "see grader_verdict", content: "c") }
        await #expect(throws: HarnessLibraryError.self) { try await library.addKnowledge(topic: "t", content: "c", cue: #"{"score": 1}"#) }
        let clean = try await library.addKnowledge(topic: "clean", content: #"the deliverable was {"score": 1}"#)
        try await library.promote(id: clean.slug)

        var entries = try await library.query(includeStaged: true)
        entries.append(HarnessKnowledgeEntry(
            slug: "planted", topic: "planted benchmark_score", domain: "general", content: "c", cue: "c",
            confidence: "low", attributions: [], delta: nil, createdAt: "2026-01-01T00:00:00Z", status: .promoted
        ))
        try JSONEncoder().encode(entries).write(to: root.appendingPathComponent("entries.json"))

        let index = try await library.index(domain: "general")
        #expect(index.contains("clean"))
        #expect(!index.contains("planted"))
    }

    @Test("Two library handles on one directory, as stdio MCP and serve would hold, never lose an entry")
    func concurrentWriters() async throws {
        let root = Self.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let first = HarnessExperienceLibrary(rootDirectory: root)
        let second = HarnessExperienceLibrary(rootDirectory: root)
        try await withThrowingTaskGroup(of: Void.self) { group in
            for index in 0..<20 {
                let library = index.isMultiple(of: 2) ? first : second
                group.addTask { try await library.addKnowledge(topic: "topic", content: "c\(index)") }
            }
            try await group.waitForAll()
        }
        let entries = try await first.query(includeStaged: true)
        #expect(entries.count == 20)
        #expect(Set(entries.map(\.slug)).count == 20)
    }
}

extension HarnessLibraryTests {
    @Test("MCP gemma_add_knowledge persists as staged and harness_library_query requires includeStaged until promoted; bad input is -32602")
    func mcpRoundTrip() async throws {
        let root = Self.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let lines = MCPLines()
        let server = MCPServer(
            orchestrator: ModelOrchestratorActor(engine: MockInferenceEngine()),
            library: HarnessExperienceLibrary(rootDirectory: root), writer: { lines.append($0) }
        )
        let unconfigured = MCPServer(orchestrator: ModelOrchestratorActor(engine: MockInferenceEngine()), writer: { lines.append($0) })

        await server.dispatch(toolCall(1, "gemma_add_knowledge", ["topic": "kv", "content": "Pin the prefix.", "domain": "mlx", "confidence": "high"]))
        await server.dispatch(toolCall(2, "harness_library_query", ["query": "prefix", "domain": "mlx"]))
        await server.dispatch(toolCall(3, "harness_library_query", ["query": "prefix", "domain": "mlx", "includeStaged": true]))
        await server.dispatch(toolCall(4, "gemma_add_knowledge", ["topic": "kv", "content": "x", "confidence": "sure"]))
        await server.dispatch(toolCall(5, "gemma_add_knowledge", ["topic": "kv", "content": "x", "domain": 7]))
        await server.dispatch(toolCall(6, "gemma_add_knowledge", ["topic": "kv"]))
        await unconfigured.dispatch(toolCall(7, "gemma_add_knowledge", ["topic": "kv", "content": "x"]))

        #expect(lines.all[0].contains("Stored 'kv'"))
        #expect(!lines.all[1].contains("Pin the prefix."))
        #expect(lines.all[2].contains("Pin the prefix."))
        #expect(try lines.errorCode(3) == -32602)
        #expect(try lines.errorCode(4) == -32602)
        #expect(try lines.errorCode(5) == -32602)
        #expect(try lines.errorCode(6) == -32603)
        #expect(try await HarnessExperienceLibrary(rootDirectory: root).query().isEmpty)
        #expect(try await HarnessExperienceLibrary(rootDirectory: root).query(includeStaged: true).count == 1)
    }
}
