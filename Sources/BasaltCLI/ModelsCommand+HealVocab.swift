import ArgumentParser
import BasaltCore
import Foundation
import Yams

struct HealVocabSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "heal-vocab",
        abstract: "Reinitialize dead or reserved vocabulary rows from weighted anchor centroids and write a healed checkpoint without loading the model"
    )

    @Argument(help: "Local model directory path or cached Hugging Face repo ID")
    var model: String

    @Option(name: .long, help: "Path to anchors YAML spec defining target tokens, weighted anchors, and optional slot renames")
    var anchors: String

    @Option(name: .shortAndLong, help: "Output directory for the healed model checkpoint")
    var output: String

    @Option(name: .long, help: "Orthogonal perturbation magnitude in (0, 1) (default: 0.15)")
    var epsilon: Double = VocabHealOptions.defaultEpsilon

    @Option(name: .long, help: "Deterministic PRNG seed for orthogonal perturbation (default: 42)")
    var seed: UInt64 = VocabHealOptions.defaultSeed

    @Flag(name: .long, help: "Output report in machine-readable JSON format")
    var json: Bool = false

    func validate() throws {
        do {
            try makeOptions().validate()
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    mutating func run() async throws {
        let sourceDir = try AuditVocabSubcommand.resolveModelDirectory(model)
        let outputDir = URL(fileURLWithPath: (output as NSString).expandingTildeInPath)
        let report: VocabHealReport
        do {
            let spec = try VocabHealYAMLParser.load(file: anchors)
            report = try VocabHealCore.heal(
                sourceDirectory: sourceDir,
                outputDirectory: outputDir,
                spec: spec,
                options: makeOptions()
            )
        } catch {
            printError(error.localizedDescription)
            throw ExitCode.failure
        }
        if json {
            try printJSON(report)
        } else {
            print(Self.formatReport(report))
        }
    }

    func makeOptions() -> VocabHealOptions {
        VocabHealOptions(epsilon: epsilon, seed: seed)
    }

    static func formatReport(_ report: VocabHealReport) -> String {
        var lines = [
            "",
            "Vocabulary Heal: \(bold(report.sourceDir)) -> \(bold(report.outputDir))",
            "  Mode:       \(report.tied ? "tied" : "untied")  epsilon=\(String(format: "%.3f", report.epsilon))",
            "  Healed:     \(green("\(report.healedCount)")) token(s)  Renamed: \(cyan("\(report.renamedCount)")) slot(s)",
            "  Norm mean:  embed=\(String(format: "%.4f", report.embedNormMean))"
                + (report.headNormMean.map { " head=\(String(format: "%.4f", $0))" } ?? ""),
        ]
        if !report.rows.isEmpty {
            lines.append("")
            lines.append("  \(padded("TABLE", 6))  \(padded("ID", 8))  \(padded("BEFORE", 8))  \(padded("AFTER", 8))  \(padded("MAXCOS", 7))  TOKEN")
            lines.append("  " + String(repeating: "-", count: 66))
            for row in report.rows.prefix(40) {
                let before = String(format: "%.4f", row.normBefore)
                let after = String(format: "%.4f", row.normAfter)
                let cos = String(format: "%.4f", row.maxPairwiseCos)
                let label = row.renamedFrom.map { "\($0) -> \(row.token ?? "")" } ?? (row.token ?? dim("<id:\(row.tokenId)>"))
                lines.append("  \(padded(row.table.rawValue, 6))  \(padded("\(row.tokenId)", 8))  \(padded(before, 8))  \(padded(after, 8))  \(padded(cos, 7))  \(label)")
            }
            if report.rows.count > 40 {
                lines.append(dim("  ... \(report.rows.count - 40) more row(s); pass --json for full output."))
            }
        }
        return lines.joined(separator: "\n")
    }
}

enum VocabHealYAMLParser {
    static let maxBytes = 4 << 20

    static func load(file: String) throws(BasaltError) -> VocabHealSpec {
        let expanded = (file as NSString).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded)
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw .modelConfigurationInvalid(path: expanded, reason: "cannot read anchors YAML: \(error.localizedDescription)")
        }
        guard data.count <= maxBytes else {
            throw .modelConfigurationInvalid(path: expanded, reason: "anchors YAML exceeds \(maxBytes >> 20) MiB limit")
        }
        return try parse(yaml: String(decoding: data, as: UTF8.self), file: expanded)
    }

    static func parse(yaml: String, file: String = "<anchors.yaml>") throws(BasaltError) -> VocabHealSpec {
        let root: Node?
        do {
            root = try Yams.compose(yaml: yaml)
        } catch {
            throw .modelConfigurationInvalid(path: file, reason: "invalid YAML: \(error.localizedDescription)")
        }
        guard let mapping = root?.mapping else {
            throw .modelConfigurationInvalid(path: file, reason: "anchors YAML root must be a mapping")
        }
        var targets: [VocabHealTarget] = []
        var renames: [VocabRenameEntry] = []
        for (keyNode, valNode) in mapping {
            guard let section = keyNode.scalar?.string else {
                throw .modelConfigurationInvalid(path: file, reason: "top-level YAML keys must be strings")
            }
            switch section {
            case "anchors":
                targets = try parseAnchors(valNode, file: file)
            case "rename":
                renames = try parseRenames(valNode, file: file)
            default:
                throw .invalidRequestStructure(details: "\(file): unknown top-level key '\(section)'; expected 'anchors' or 'rename'")
            }
        }
        return VocabHealSpec(targets: targets, renames: renames)
    }

    private static func parseAnchors(_ node: Node, file: String) throws(BasaltError) -> [VocabHealTarget] {
        guard let mapping = node.mapping else {
            throw .modelConfigurationInvalid(path: file, reason: "'anchors' must be a mapping of target token/id to anchor list")
        }
        var targets: [VocabHealTarget] = []
        for (keyNode, listNode) in mapping {
            let targetRef = try parseTokenRef(keyNode, context: "\(file): anchors target")
            guard let seq = listNode.sequence, !seq.isEmpty else {
                throw .invalidRequestStructure(details: "\(file): anchors for '\(targetRef.label)' must be a non-empty list")
            }
            var weights: [VocabAnchorWeight] = []
            for item in seq {
                weights.append(try parseAnchorItem(item, targetLabel: targetRef.label, file: file))
            }
            targets.append(VocabHealTarget(target: targetRef, anchors: weights))
        }
        return targets
    }

    private static func parseAnchorItem(_ item: Node, targetLabel: String, file: String) throws(BasaltError) -> VocabAnchorWeight {
        if item.mapping != nil {
            return try parseWeightedAnchorMapping(item, targetLabel: targetLabel, file: file)
        }
        let ref = try parseTokenRef(item, context: "\(file): anchor for '\(targetLabel)'")
        return VocabAnchorWeight(ref: ref, weight: 1.0)
    }

    private static func parseWeightedAnchorMapping(
        _ item: Node,
        targetLabel: String,
        file: String
    ) throws(BasaltError) -> VocabAnchorWeight {
        guard let map = item.mapping else {
            throw .invalidRequestStructure(details: "\(file): expected anchor mapping for '\(targetLabel)'")
        }
        var ref: VocabTokenRef?
        var weight = 1.0
        for (k, v) in map {
            guard let field = k.scalar?.string else {
                throw .invalidRequestStructure(details: "\(file): anchor entry keys for '\(targetLabel)' must be strings")
            }
            switch field {
            case "token":
                guard ref == nil, v.mapping == nil, v.sequence == nil, let text = v.scalar?.string, !text.isEmpty else {
                    throw .invalidRequestStructure(details: "\(file): invalid 'token' field for '\(targetLabel)'")
                }
                ref = .token(text)
            case "id":
                guard ref == nil, let id = v.int else {
                    throw .invalidRequestStructure(details: "\(file): invalid 'id' field for '\(targetLabel)'")
                }
                ref = .id(id)
            case "weight":
                guard let num = v.int.map(Double.init) ?? v.float, num.isFinite, num > 0 else {
                    throw .invalidRequestStructure(details: "\(file): 'weight' for '\(targetLabel)' must be a positive finite number")
                }
                weight = num
            default:
                throw .invalidRequestStructure(details: "\(file): unknown anchor field '\(field)' for '\(targetLabel)'")
            }
        }
        guard let resolvedRef = ref else {
            throw .invalidRequestStructure(details: "\(file): anchor mapping for '\(targetLabel)' requires 'token' or 'id'")
        }
        return VocabAnchorWeight(ref: resolvedRef, weight: weight)
    }

    private static func parseRenames(_ node: Node, file: String) throws(BasaltError) -> [VocabRenameEntry] {
        guard let mapping = node.mapping else {
            throw .modelConfigurationInvalid(path: file, reason: "'rename' must be a mapping of slot token/id to new token string")
        }
        var entries: [VocabRenameEntry] = []
        for (keyNode, valNode) in mapping {
            let fromRef = try parseTokenRef(keyNode, context: "\(file): rename source")
            guard valNode.mapping == nil, valNode.sequence == nil, let newName = valNode.scalar?.string, !newName.isEmpty else {
                throw .invalidRequestStructure(details: "\(file): rename target for '\(fromRef.label)' must be a non-empty string")
            }
            entries.append(VocabRenameEntry(from: fromRef, to: newName))
        }
        return entries
    }

    private static func parseTokenRef(_ node: Node, context: String) throws(BasaltError) -> VocabTokenRef {
        guard node.mapping == nil, node.sequence == nil, let text = node.scalar?.string, !text.isEmpty else {
            throw .invalidRequestStructure(details: "\(context) must be a non-empty token string or integer ID")
        }
        if let id = node.int { return .id(id) }
        return .token(text)
    }
}
