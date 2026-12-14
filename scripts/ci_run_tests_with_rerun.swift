import Foundation

struct RunnerResult {
    let exitCode: Int32
}

struct RerunOutcome {
    let exitCode: Int32
    let rerunFilter: String?
    let failedTests: [String]
    let summaryMarkdown: String?
}

enum XUnitExtractor {
    static func companionSwiftTestingPath(for path: String) -> String {
        if path.hasSuffix(".xml") {
            return String(path.dropLast(4)) + "-swift-testing.xml"
        }
        return path + "-swift-testing.xml"
    }

    static func existingPaths(for basePath: String) -> [String] {
        let fm = FileManager.default
        let candidates = [basePath, companionSwiftTestingPath(for: basePath)]
        return candidates.filter { path in
            guard let attrs = try? fm.attributesOfItem(atPath: path),
                  let size = attrs[.size] as? NSNumber else { return false }
            return size.intValue > 0
        }
    }

    static func failedTests(fromXMLPaths paths: [String]) throws -> [String] {
        var failed: [String] = []
        var seen: Set<String> = []
        for path in paths {
            let data = try Data(contentsOf: URL(fileURLWithPath: path))
            let doc = try XMLDocument(data: data, options: [])
            let nodes = try doc.nodes(forXPath: "//testcase[failure or error]")
            for case let element as XMLElement in nodes {
                guard let ident = testIdentifier(from: element), seen.insert(ident).inserted else { continue }
                failed.append(ident)
            }
        }
        return failed
    }

    static func testIdentifier(from element: XMLElement) -> String? {
        let cls = (element.attribute(forName: "classname")?.stringValue ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let rawName = (element.attribute(forName: "name")?.stringValue ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let name = stripParameters(rawName)
        if !cls.isEmpty && !name.isEmpty { return "\(cls)/\(name)" }
        if !name.isEmpty { return name }
        return nil
    }

    static func stripParameters(_ name: String) -> String {
        guard let open = name.firstIndex(of: "("), name.hasSuffix(")") else { return name }
        return String(name[..<open]).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func filterRegex(for tests: [String]) -> String {
        tests.map { NSRegularExpression.escapedPattern(for: $0) }.joined(separator: "|")
    }
}

enum FlakeSummary {
    static func flakyMarkdown(tests: [String]) -> String {
        var lines = [
            "### Flaky Tests Detected (Passed on 1x Rerun)",
            "",
            "| Test | First run | Rerun |",
            "|---|---|---|",
        ]
        for t in tests {
            lines.append("| `\(t)` | failed | passed |")
        }
        lines.append("")
        return lines.joined(separator: "\n") + "\n"
    }

    static func persistentMarkdown(tests: [String]) -> String {
        var lines = [
            "### Persistent Test Failures (Failed on First Run and 1x Rerun)",
            "",
        ]
        for t in tests {
            lines.append("- `\(t)`")
        }
        lines.append("")
        return lines.joined(separator: "\n") + "\n"
    }

    static func append(_ markdown: String, to path: String?) {
        guard let path, !path.isEmpty, let data = markdown.data(using: .utf8) else { return }
        if FileManager.default.fileExists(atPath: path), let handle = FileHandle(forWritingAtPath: path) {
            defer { try? handle.close() }
            _ = try? handle.seekToEnd()
            try? handle.write(contentsOf: data)
        } else {
            try? data.write(to: URL(fileURLWithPath: path))
        }
    }
}

struct TestRunScope {
    var filter: String? = nil
    var skip: String? = nil
}

enum TestRerunCoordinator {
    static func execute(
        attachmentsPath: String,
        xunitPath: String,
        maxRerun: Int,
        scope: TestRunScope = TestRunScope(),
        runCommand: ([String]) -> RunnerResult,
        exportCoverage: () -> Void = {}
    ) -> RerunOutcome {
        preparePaths(attachmentsPath: attachmentsPath, xunitPath: xunitPath)
        var firstArgs = [
            "test", "--enable-code-coverage",
            "--attachments-path", attachmentsPath,
            "--xunit-output", xunitPath,
        ]
        if let filter = scope.filter, !filter.isEmpty {
            firstArgs += ["--filter", filter]
        }
        if let skip = scope.skip, !skip.isEmpty {
            firstArgs += ["--skip", skip]
        }
        let first = runCommand(firstArgs)
        if first.exitCode == 0 {
            return RerunOutcome(exitCode: 0, rerunFilter: nil, failedTests: [], summaryMarkdown: nil)
        }
        let xmlPaths = XUnitExtractor.existingPaths(for: xunitPath)
        guard !xmlPaths.isEmpty else {
            print("::error::Swift Tests failed (exit \(first.exitCode)) without xUnit output at \(xunitPath) — skipping rerun.")
            return RerunOutcome(exitCode: first.exitCode, rerunFilter: nil, failedTests: [], summaryMarkdown: nil)
        }
        guard let failed = try? XUnitExtractor.failedTests(fromXMLPaths: xmlPaths), !failed.isEmpty else {
            print("::error::Swift Tests exited \(first.exitCode) with no failing <testcase> entries in xUnit — skipping rerun.")
            return RerunOutcome(exitCode: first.exitCode, rerunFilter: nil, failedTests: [], summaryMarkdown: nil)
        }
        guard failed.count <= maxRerun else {
            print("::error::\(failed.count) tests failed (> \(maxRerun) flake cap) — treating as real failure.")
            return RerunOutcome(exitCode: first.exitCode, rerunFilter: nil, failedTests: failed, summaryMarkdown: nil)
        }
        let filter = XUnitExtractor.filterRegex(for: failed)
        print("::warning::\(failed.count) test(s) failed on first run; rerunning failed subset once (--filter '\(filter)')...")
        let rerun = runCommand(["test", "--skip-build", "--filter", filter])
        if rerun.exitCode == 0 {
            print("::warning::All \(failed.count) failed test(s) passed on 1x rerun — marking as flaky.")
            exportCoverage()
            return RerunOutcome(
                exitCode: 0, rerunFilter: filter, failedTests: failed,
                summaryMarkdown: FlakeSummary.flakyMarkdown(tests: failed))
        }
        print("::error::Rerun of failed tests also failed (exit \(rerun.exitCode)) — real regression.")
        return RerunOutcome(
            exitCode: rerun.exitCode, rerunFilter: filter, failedTests: failed,
            summaryMarkdown: FlakeSummary.persistentMarkdown(tests: failed))
    }

    private static func preparePaths(attachmentsPath: String, xunitPath: String) {
        let fm = FileManager.default
        let companion = XUnitExtractor.companionSwiftTestingPath(for: xunitPath)
        try? fm.removeItem(atPath: attachmentsPath)
        try? fm.removeItem(atPath: xunitPath)
        try? fm.removeItem(atPath: companion)
        try? fm.createDirectory(atPath: attachmentsPath, withIntermediateDirectories: true)
        let xunitDir = URL(fileURLWithPath: xunitPath).deletingLastPathComponent().path
        try? fm.createDirectory(atPath: xunitDir, withIntermediateDirectories: true)
    }
}

enum SwiftProcessRunner {
    static func runSwift(arguments: [String]) -> RunnerResult {
        runTool(executable: "swift", arguments: arguments)
    }

    static func runTool(executable: String, arguments: [String], stdoutURL: URL? = nil) -> RunnerResult {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = [executable] + arguments
        var outHandle: FileHandle?
        if let stdoutURL {
            FileManager.default.createFile(atPath: stdoutURL.path, contents: nil)
            outHandle = FileHandle(forWritingAtPath: stdoutURL.path)
            process.standardOutput = outHandle
        }
        defer { try? outHandle?.close() }
        do {
            try process.run()
            process.waitUntilExit()
            return RunnerResult(exitCode: process.terminationStatus)
        } catch {
            fputs("Failed to launch \(executable): \(error)\n", stderr)
            return RunnerResult(exitCode: 1)
        }
    }

    static func captureStdout(executable: String, arguments: [String]) -> String? {
        let process = Process()
        let pipe = Pipe()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = [executable] + arguments
        process.standardOutput = pipe
        process.standardError = FileHandle.nullDevice
        do {
            try process.run()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            guard process.terminationStatus == 0 else { return nil }
            return String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        } catch {
            return nil
        }
    }
}

enum CoverageBackfill {
    static func exportIfMissing() {
        guard let rawPath = SwiftProcessRunner.captureStdout(executable: "swift", arguments: ["test", "--show-codecov-path"]),
              !rawPath.isEmpty else { return }
        let codecovURL = URL(fileURLWithPath: rawPath)
        if FileManager.default.fileExists(atPath: codecovURL.path) { return }
        let codecovDir = codecovURL.deletingLastPathComponent()
        let profraws = profrawFiles(in: codecovDir)
        let binaries = testBinaries(in: codecovDir.deletingLastPathComponent())
        guard !profraws.isEmpty, let firstBinary = binaries.first else {
            print("::warning::Cannot backfill \(codecovURL.lastPathComponent): profraws=\(profraws.count), binaries=\(binaries.count)")
            return
        }
        let profdataURL = codecovDir.appendingPathComponent("default.profdata")
        let mergeArgs = ["llvm-profdata", "merge", "-sparse"] + profraws.map(\.path) + ["-o", profdataURL.path]
        guard SwiftProcessRunner.runTool(executable: "xcrun", arguments: mergeArgs).exitCode == 0 else {
            print("::warning::llvm-profdata merge failed during coverage backfill.")
            return
        }
        var exportArgs = [
            "llvm-cov", "export", "--skip-expansions", "--ignore-filename-regex=/.build/",
            "-instr-profile=\(profdataURL.path)", firstBinary.path,
        ]
        for extra in binaries.dropFirst() {
            exportArgs += ["-object", extra.path]
        }
        let exported = SwiftProcessRunner.runTool(executable: "xcrun", arguments: exportArgs, stdoutURL: codecovURL)
        if exported.exitCode != 0 {
            try? FileManager.default.removeItem(at: codecovURL)
            print("::warning::llvm-cov export failed during coverage backfill (exit \(exported.exitCode)).")
        }
    }

    static func profrawFiles(in directory: URL) -> [URL] {
        let items = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        return items.filter { $0.pathExtension == "profraw" }.sorted { $0.path < $1.path }
    }

    static func testBinaries(in productsDir: URL) -> [URL] {
        let fm = FileManager.default
        let items = (try? fm.contentsOfDirectory(at: productsDir, includingPropertiesForKeys: nil)) ?? []
        return items.filter { $0.pathExtension == "xctest" }.sorted { $0.path < $1.path }.compactMap { bundle in
            let name = bundle.deletingPathExtension().lastPathComponent
            let candidate = bundle.appendingPathComponent("Contents/MacOS/\(name)")
            return fm.isExecutableFile(atPath: candidate.path) ? candidate : nil
        }
    }
}

enum SelfTest {
    static func runAll() -> Int32 {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("ci-rerun-selftest-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        do {
            try testFlakyPass(root: root)
            try testPersistentFailure(root: root)
            try testExceedsCap(root: root)
            try testFilterAndSkipForwarded(root: root)
            print("ci_run_tests_with_rerun self-test passed (4/4).")
            return 0
        } catch {
            fputs("ci_run_tests_with_rerun self-test FAILED: \(error)\n", stderr)
            return 1
        }
    }

    private static func require(_ condition: Bool, _ message: String) throws {
        if !condition {
            throw NSError(domain: "SelfTest", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
        }
    }

    private static func xmlDocument(failingCount: Int) -> String {
        var cases: [String] = [
            "    <testcase classname=\"BasaltTests.CleanSuite\" name=\"passes()\" time=\"0.01\" />",
        ]
        for i in 1...failingCount {
            cases.append("    <testcase classname=\"BasaltTests.FlakeSuite\" name=\"case\(i)()\" time=\"0.1\"><failure message=\"boom\"/></testcase>")
        }
        return "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<testsuites><testsuite name=\"TestResults\">\n"
            + cases.joined(separator: "\n") + "\n</testsuite></testsuites>\n"
    }

    private static func testFlakyPass(root: URL) throws {
        let xunit = root.appendingPathComponent("flaky/xunit.xml").path
        let att = root.appendingPathComponent("flaky/att").path
        var calls = 0
        var exportedCoverage = 0
        let outcome = TestRerunCoordinator.execute(
            attachmentsPath: att,
            xunitPath: xunit,
            maxRerun: 10,
            runCommand: { _ in
                calls += 1
                if calls == 1 {
                    let st = XUnitExtractor.companionSwiftTestingPath(for: xunit)
                    try? xmlDocument(failingCount: 1).write(toFile: st, atomically: true, encoding: .utf8)
                    return RunnerResult(exitCode: 1)
                }
                return RunnerResult(exitCode: 0)
            },
            exportCoverage: { exportedCoverage += 1 }
        )
        try require(calls == 2, "expected 2 calls for flaky pass, got \(calls)")
        try require(exportedCoverage == 1, "expected coverage export once on flaky pass, got \(exportedCoverage)")
        try require(outcome.exitCode == 0, "expected exit 0 on flaky pass")
        try require(outcome.failedTests == ["BasaltTests.FlakeSuite/case1"], "unexpected failed list: \(outcome.failedTests)")
        try require(outcome.rerunFilter == "BasaltTests\\.FlakeSuite\\/case1", "unexpected filter: \(String(describing: outcome.rerunFilter))")
        try require(outcome.summaryMarkdown?.contains("Flaky Tests Detected") == true, "missing flaky summary")
    }

    private static func testPersistentFailure(root: URL) throws {
        let xunit = root.appendingPathComponent("persist/xunit.xml").path
        let att = root.appendingPathComponent("persist/att").path
        var calls = 0
        var exportedCoverage = 0
        let outcome = TestRerunCoordinator.execute(
            attachmentsPath: att,
            xunitPath: xunit,
            maxRerun: 10,
            runCommand: { _ in
                calls += 1
                if calls == 1 {
                    let st = XUnitExtractor.companionSwiftTestingPath(for: xunit)
                    try? xmlDocument(failingCount: 2).write(toFile: st, atomically: true, encoding: .utf8)
                }
                return RunnerResult(exitCode: 1)
            },
            exportCoverage: { exportedCoverage += 1 }
        )
        try require(calls == 2, "expected 2 calls for persistent failure, got \(calls)")
        try require(exportedCoverage == 0, "expected no coverage export on persistent failure")
        try require(outcome.exitCode == 1, "expected exit 1 on persistent failure")
        try require(outcome.failedTests.count == 2, "expected 2 failed tests")
        try require(outcome.summaryMarkdown?.contains("Persistent Test Failures") == true, "missing persistent summary")
    }

    private static func testExceedsCap(root: URL) throws {
        let xunit = root.appendingPathComponent("cap/xunit.xml").path
        let att = root.appendingPathComponent("cap/att").path
        var calls = 0
        let outcome = TestRerunCoordinator.execute(attachmentsPath: att, xunitPath: xunit, maxRerun: 10) { _ in
            calls += 1
            let st = XUnitExtractor.companionSwiftTestingPath(for: xunit)
            try? xmlDocument(failingCount: 11).write(toFile: st, atomically: true, encoding: .utf8)
            return RunnerResult(exitCode: 1)
        }
        try require(calls == 1, "expected rerun skipped above cap, got \(calls) calls")
        try require(outcome.exitCode == 1, "expected exit 1 above cap")
        try require(outcome.rerunFilter == nil, "expected no rerun filter above cap")
    }

    private static func testFilterAndSkipForwarded(root: URL) throws {
        let xunit = root.appendingPathComponent("scoped/xunit.xml").path
        let att = root.appendingPathComponent("scoped/att").path
        var recordedArgs: [String] = []
        let outcome = TestRerunCoordinator.execute(
            attachmentsPath: att,
            xunitPath: xunit,
            maxRerun: 10,
            scope: TestRunScope(filter: "SuiteA", skip: "SuiteB")
        ) { args in
            recordedArgs = args
            return RunnerResult(exitCode: 0)
        }
        try require(outcome.exitCode == 0, "expected exit 0 for scoped run")
        try require(recordedArgs.contains("--filter") && recordedArgs.contains("SuiteA"), "missing --filter args: \(recordedArgs)")
        try require(recordedArgs.contains("--skip") && recordedArgs.contains("SuiteB"), "missing --skip args: \(recordedArgs)")
    }
}

struct ParsedCLIArgs {
    let attachmentsPath: String
    let xunitPath: String
    let maxRerun: Int
    let filter: String?
    let skip: String?

    static func parse(_ args: [String]) -> ParsedCLIArgs? {
        var positional: [String] = []
        var filter: String?
        var skip: String?
        var idx = 0
        while idx < args.count {
            let arg = args[idx]
            if arg == "--filter" || arg == "--skip" {
                guard idx + 1 < args.count else { return nil }
                if arg == "--filter" { filter = args[idx + 1] } else { skip = args[idx + 1] }
                idx += 2
            } else {
                positional.append(arg)
                idx += 1
            }
        }
        guard positional.count >= 2 else { return nil }
        return ParsedCLIArgs(
            attachmentsPath: positional[0],
            xunitPath: positional[1],
            maxRerun: positional.count >= 3 ? (Int(positional[2]) ?? 10) : 10,
            filter: filter,
            skip: skip
        )
    }
}

let args = Array(CommandLine.arguments.dropFirst())
if args == ["--self-test"] {
    exit(SelfTest.runAll())
}
guard let parsed = ParsedCLIArgs.parse(args) else {
    fputs("usage: swift scripts/ci_run_tests_with_rerun.swift <attachments_dir> <xunit_xml_path> [max_flake_rerun] [--filter <regex>] [--skip <regex>]\n", stderr)
    fputs("       swift scripts/ci_run_tests_with_rerun.swift --self-test\n", stderr)
    exit(2)
}
let outcome = TestRerunCoordinator.execute(
    attachmentsPath: parsed.attachmentsPath,
    xunitPath: parsed.xunitPath,
    maxRerun: parsed.maxRerun,
    scope: TestRunScope(filter: parsed.filter, skip: parsed.skip),
    runCommand: SwiftProcessRunner.runSwift(arguments:),
    exportCoverage: CoverageBackfill.exportIfMissing
)
if let summary = outcome.summaryMarkdown {
    FlakeSummary.append(summary, to: ProcessInfo.processInfo.environment["GITHUB_STEP_SUMMARY"])
}
exit(outcome.exitCode)
