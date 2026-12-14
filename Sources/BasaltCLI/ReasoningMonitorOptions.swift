import ArgumentParser
import BasaltCore
import Foundation

extension ReasoningMonitorVerdict.Action: ExpressibleByArgument {}

struct ReasoningMonitorOptions: ParsableArguments {
    @Flag(name: .customLong("reasoning-monitor"), help: "Enable the opt-in rule-based CoT reasoning monitor hook (#928)")
    var enabled = false

    @Option(name: .customLong("reasoning-monitor-policy"), help: "JSON ReasoningMonitorPolicy file for --reasoning-monitor")
    var policyPath: String?

    @Option(name: .customLong("reasoning-monitor-max-loop-rate"), help: "Flag/block when reasoning n-gram loop rate exceeds this fraction in [0, 1]")
    var maxLoopRate: Double?

    @Option(name: .customLong("reasoning-monitor-max-non-language"), help: "Flag/block when non-language reasoning share exceeds this fraction in [0, 1]")
    var maxNonLanguageShare: Double?

    @Option(name: .customLong("reasoning-monitor-action"), help: "Action on threshold breach: allow | flag | block (default: flag)")
    var explicitThresholdAction: ReasoningMonitorVerdict.Action?

    @Option(name: .customLong("reasoning-monitor-flag-pattern"), help: "Substring pattern in reasoning that triggers a flag verdict (repeatable)")
    var flagPatterns: [String] = []

    @Option(name: .customLong("reasoning-monitor-block-pattern"), help: "Substring pattern in reasoning that triggers a block verdict (repeatable)")
    var blockPatterns: [String] = []

    var thresholdAction: ReasoningMonitorVerdict.Action { explicitThresholdAction ?? .flag }

    var hasOverrides: Bool {
        enabled || policyPath != nil || maxLoopRate != nil || maxNonLanguageShare != nil
            || !flagPatterns.isEmpty || !blockPatterns.isEmpty || explicitThresholdAction != nil
    }

    mutating func validate() throws {
        if let rate = maxLoopRate, !(rate.isFinite && (0 ... 1).contains(rate)) {
            throw ValidationError("--reasoning-monitor-max-loop-rate must lie in [0, 1], got \(rate)")
        }
        if let share = maxNonLanguageShare, !(share.isFinite && (0 ... 1).contains(share)) {
            throw ValidationError("--reasoning-monitor-max-non-language must lie in [0, 1], got \(share)")
        }
        if explicitThresholdAction != nil,
           policyPath == nil, maxLoopRate == nil, maxNonLanguageShare == nil {
            throw ValidationError("--reasoning-monitor-action requires --reasoning-monitor-max-loop-rate, --reasoning-monitor-max-non-language, or --reasoning-monitor-policy")
        }
        for pattern in flagPatterns where pattern.isEmpty {
            throw ValidationError("--reasoning-monitor-flag-pattern must not be empty")
        }
        for pattern in blockPatterns where pattern.isEmpty {
            throw ValidationError("--reasoning-monitor-block-pattern must not be empty")
        }
        if policyPath != nil { _ = try resolvedPolicy() }
    }

    func resolvedPolicy(fallback compose: ReasoningMonitorPolicy? = nil) throws -> ReasoningMonitorPolicy {
        guard hasOverrides else { return compose ?? ReasoningMonitorPolicy() }
        var policy = try policyPath.map(Self.loadPolicy) ?? ReasoningMonitorPolicy(enabled: true)
        if enabled || maxLoopRate != nil || maxNonLanguageShare != nil || !flagPatterns.isEmpty || !blockPatterns.isEmpty {
            policy.enabled = true
        }
        if let maxLoopRate { policy.maxLoopRate = maxLoopRate }
        if let maxNonLanguageShare { policy.maxNonLanguageShare = maxNonLanguageShare }
        if let explicitThresholdAction {
            policy.thresholdAction = explicitThresholdAction
        } else if maxLoopRate != nil || maxNonLanguageShare != nil, policyPath == nil {
            policy.thresholdAction = .flag
        }
        if !flagPatterns.isEmpty {
            let cliFlagRules = flagPatterns.enumerated().map { idx, pat in
                ReasoningMonitorRule(id: "cli_flag_\(idx + 1)", pattern: pat, action: .flag, severityScore: 0.5)
            }
            policy.rules.append(contentsOf: cliFlagRules)
        }
        if !blockPatterns.isEmpty {
            let cliBlockRules = blockPatterns.enumerated().map { idx, pat in
                ReasoningMonitorRule(id: "cli_block_\(idx + 1)", pattern: pat, action: .block, severityScore: 1.0)
            }
            policy.rules.append(contentsOf: cliBlockRules)
        }
        let issues = policy.validationIssues()
        if let first = issues.first {
            throw ValidationError("invalid reasoning monitor policy (\(first.field)): \(first.message)")
        }
        return policy
    }

    private static func loadPolicy(from path: String) throws -> ReasoningMonitorPolicy {
        let expanded = (path as NSString).expandingTildeInPath
        let fd = Darwin.open(expanded, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        if fd < 0 {
            let code = errno
            let detail = code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
            throw ValidationError("invalid --reasoning-monitor-policy '\(path)': \(detail)")
        }
        var statBuf = stat()
        guard Darwin.fstat(fd, &statBuf) == 0, (statBuf.st_mode & S_IFMT) == S_IFREG else {
            _ = Darwin.close(fd)
            throw ValidationError("invalid --reasoning-monitor-policy '\(path)': must be a regular file")
        }
        let maxBytes = ServeConfigFile.maxBytes
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        do {
            let data = try handle.read(upToCount: maxBytes + 1) ?? Data()
            guard data.count <= maxBytes else {
                throw ValidationError("invalid --reasoning-monitor-policy '\(path)': larger than \(maxBytes >> 10) KB")
            }
            return try JSONDecoder().decode(ReasoningMonitorPolicy.self, from: data)
        } catch let validation as ValidationError {
            throw validation
        } catch {
            throw ValidationError("invalid --reasoning-monitor-policy '\(path)': \(error.localizedDescription)")
        }
    }
}
