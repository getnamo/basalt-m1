import Foundation
import ArgumentParser
import BasaltCore
import BasaltHarness
import BasaltInference

struct HarnessCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "harness",
        abstract: "Validate or optimize an agent harness (Claude Code, opencode, AGENTS.md)",
        subcommands: [HarnessValidateCommand.self, HarnessOptimizeCommand.self, HarnessLibraryCommand.self]
    )
}

struct HarnessSurfaceOptions: ParsableArguments {
    @Option(help: "Harness layout: claude | opencode | agents")
    var surface = "claude"

    @Option(name: .customLong("always-on-max-chars"), help: "Budget for the always-on files in characters")
    var alwaysOnMaxChars: Int?

    func spec() throws -> HarnessSurfaceSpec {
        guard let spec = HarnessSurfaceSpec.named(surface) else {
            throw ValidationError("Unknown surface '\(surface)'; expected one of: \(HarnessSurfaceSpec.all.map(\.name).joined(separator: ", "))")
        }
        return alwaysOnMaxChars.map(spec.withAlwaysOnMaxChars) ?? spec
    }
}

struct HarnessValidateCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "validate",
        abstract: "Validate the harness under a repository root; exits 1 when it is invalid"
    )

    @Argument(help: "Repository root holding CLAUDE.md / AGENTS.md and the surface directory")
    var directory = "."

    @OptionGroup var surface: HarnessSurfaceOptions

    func run() async throws {
        let root = URL(fileURLWithPath: directory, isDirectory: true)
        let spec = try surface.spec()
        let loaded = try HarnessLoader.load(root: root, spec: spec, allowedRoots: [root])
        var report = HarnessValidator.validate(loaded.tree, spec: spec)
        report.warnings += loaded.skipped.map { "skipped \($0)" }
        try printJSON(report)
        if !report.isValid { throw ExitCode.failure }
    }
}

struct HarnessOptimizeCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "optimize",
        abstract: "Run one Harness² propose–probe–compose pass on a local model and print the result as JSON; the harness on disk is not changed"
    )

    @Argument(help: "Repository root holding CLAUDE.md / AGENTS.md and the surface directory")
    var directory = "."

    @OptionGroup var surface: HarnessSurfaceOptions

    @Option(help: "Model repo id from the local cache, or a local model directory")
    var model: String

    @Option(help: "The task the harness should get better at")
    var task: String?

    @OptionGroup var gepaOptions: HarnessGEPAOptions

    @Option(help: "Task id for the library entry and the prompt-cache namespace (default: derived from --task)")
    var slug: String?

    @Option(help: "Experience Library domain")
    var domain = "general"

    @Option(name: .customLong("require"), help: "A term the deliverable must contain (repeatable)")
    var requiredTerms: [String] = []

    @Flag(name: .customLong("expects-json"), help: "The deliverable must be a JSON object")
    var expectsJSON = false

    @Option(help: "Budget parameter k: 4k rollouts, 3k proposer calls")
    var k = 1

    @Option(name: .customLong("proposer-max-tokens"), help: "Token budget of each proposer reply (default: fits the largest editable file, 2048...12288)")
    var proposerMaxTokens: Int?

    @Option(help: "Experience Library directory (default ~/.basalt/harness-library)")
    var library: String?

    @Flag(name: .customLong("no-library"), help: "Do not read or write the Experience Library")
    var noLibrary = false

    @Option(help: "Candidate selector: default | ensemble")
    var selector = "default"

    func validate() throws {
        guard HarnessLedger.kRange.contains(k) else { throw ValidationError("--k must be in \(HarnessLedger.kRange)") }
        if let proposerMaxTokens, !HarnessOptimizer.TokenBudgets.proposerRange.contains(proposerMaxTokens) {
            throw ValidationError("--proposer-max-tokens must be in \(HarnessOptimizer.TokenBudgets.proposerRange)")
        }
        guard HarnessSelectorMode(rawValue: selector) != nil else {
            let allowed = HarnessSelectorMode.allCases.map(\.rawValue).joined(separator: ", ")
            throw ValidationError("--selector must be one of: \(allowed)")
        }
        try gepaOptions.validate(task: task)
    }

    func run() async throws {
        let spec = try surface.spec()
        let root = URL(fileURLWithPath: directory, isDirectory: true)
        let loaded = try HarnessLoader.load(root: root, spec: spec, allowedRoots: [root])
        let libraryStore = noLibrary ? nil : HarnessExperienceLibrary(
            rootDirectory: library.map { URL(fileURLWithPath: $0, isDirectory: true) } ?? HarnessExperienceLibrary.defaultRoot
        )
        if gepaOptions.mode == .gepa {
            try await runGEPA(spec: spec, loaded: loaded, libraryStore: libraryStore)
            return
        }
        let singleTask = task ?? ""
        let orchestrator = try await loadGEPAOrchestrator()
        defer { await orchestrator.shutdown() }
        let harnessTask = HarnessTask(
            slug: HarnessExperienceLibrary.slugify(slug ?? String(singleTask.prefix(48))),
            prompt: singleTask, domain: domain, requiredTerms: requiredTerms, expectsJSON: expectsJSON
        )
        var tokens = HarnessOptimizer.TokenBudgets()
        tokens.proposer = proposerMaxTokens
        let selectorOptions = HarnessSelectorOptions(mode: HarnessSelectorMode(rawValue: selector) ?? .default)
        let result = try await HarnessOptimizer(
            orchestrator: orchestrator, spec: spec, library: libraryStore, tokens: tokens, selector: selectorOptions
        ).optimize(task: harnessTask, base: loaded.tree, k: k, skipped: loaded.skipped)
        try printJSON(result)
    }
}

struct HarnessLibraryOptions: ParsableArguments {
    @Option(help: "Experience Library directory (default ~/.basalt/harness-library)")
    var library: String?

    func store() -> HarnessExperienceLibrary {
        HarnessExperienceLibrary(
            rootDirectory: library.map { URL(fileURLWithPath: $0, isDirectory: true) } ?? HarnessExperienceLibrary.defaultRoot
        )
    }
}

struct HarnessLibraryCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "library",
        abstract: "Inspect, promote, demote, or discard lessons in the Harness Experience Library",
        subcommands: [
            HarnessLibraryListCommand.self,
            HarnessLibraryPromoteCommand.self,
            HarnessLibraryDemoteCommand.self,
            HarnessLibraryDiscardCommand.self,
        ]
    )
}

struct HarnessLibraryListCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "list",
        abstract: "List lessons in the Harness Experience Library (promoted only by default)"
    )

    @Option(help: "Optional substring query for topic, cue, or content")
    var query: String?

    @Option(help: "Optional domain filter")
    var domain: String?

    @Flag(name: .customLong("include-staged"), help: "Include staged (unpromoted) lessons")
    var includeStaged = false

    @OptionGroup var libraryOptions: HarnessLibraryOptions

    func run() async throws {
        let entries = try await libraryOptions.store().query(query, domain: domain, includeStaged: includeStaged)
        try printJSON(entries)
    }
}

struct HarnessLibraryPromoteCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "promote",
        abstract: "Promote a staged lesson so it is visible to default queries and harness optimization"
    )

    @Argument(help: "Lesson slug or <domain>/<slug> to promote")
    var id: String

    @OptionGroup var libraryOptions: HarnessLibraryOptions

    func run() async throws {
        let entry = try await libraryOptions.store().promote(id: id)
        try printJSON(entry)
    }
}

struct HarnessLibraryDemoteCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "demote",
        abstract: "Demote a promoted lesson back to staged quarantine"
    )

    @Argument(help: "Lesson slug or <domain>/<slug> to demote")
    var id: String

    @OptionGroup var libraryOptions: HarnessLibraryOptions

    func run() async throws {
        let entry = try await libraryOptions.store().demote(id: id)
        try printJSON(entry)
    }
}

struct HarnessLibraryDiscardCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "discard",
        abstract: "Discard a quarantined staged lesson so it never enters live memory"
    )

    @Argument(help: "Staged lesson slug or <domain>/<slug> to discard")
    var id: String

    @OptionGroup var libraryOptions: HarnessLibraryOptions

    func run() async throws {
        let entry = try await libraryOptions.store().discard(id: id)
        try printJSON(entry)
    }
}
