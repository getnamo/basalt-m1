import BasaltCore
import BasaltDKECore
import CryptoKit
import Foundation

public struct DKEQACase: Sendable, Codable, Equatable {
    public var prompt: String
    public var expectedSubstrings: [String]
    public var disallowedSubstrings: [String]

    public init(
        prompt: String,
        expectedSubstrings: [String] = [],
        disallowedSubstrings: [String] = []
    ) {
        self.prompt = prompt
        self.expectedSubstrings = expectedSubstrings
        self.disallowedSubstrings = disallowedSubstrings
    }
}

public struct DKELocalityFactCase: Sendable, Codable, Equatable {
    public var id: UUID
    public var subject: String
    public var aliases: [String]
    public var prompt: String
    public var calibrationPrompts: [String]
    public var targetText: String
    public var boundaryPolicy: TargetBoundaryPolicy
    public var expectedSubstrings: [String]
    public var disallowedSubstrings: [String]
    public var paraphrases: [String]
    public var sameSubjectNegatives: [DKEQACase]

    public init(
        subject: String,
        prompt: String,
        targetText: String,
        aliases: [String] = [],
        calibrationPrompts: [String] = [],
        boundaryPolicy: TargetBoundaryPolicy = .autoSpace
    ) {
        self.id = UUID()
        self.subject = subject
        self.aliases = aliases.isEmpty ? [subject] : aliases
        self.prompt = prompt
        self.calibrationPrompts = calibrationPrompts.isEmpty ? [prompt] : calibrationPrompts
        self.targetText = targetText
        self.boundaryPolicy = boundaryPolicy
        self.expectedSubstrings = [targetText.trimmingCharacters(in: .whitespaces)]
        self.disallowedSubstrings = []
        self.paraphrases = []
        self.sameSubjectNegatives = []
    }

    public func withEvaluation(
        paraphrases: [String] = [],
        sameSubjectNegatives: [DKEQACase] = [],
        expectedSubstrings: [String]? = nil,
        disallowedSubstrings: [String] = []
    ) -> DKELocalityFactCase {
        var copy = self
        copy.paraphrases = paraphrases
        copy.sameSubjectNegatives = sameSubjectNegatives
        if let expectedSubstrings, !expectedSubstrings.isEmpty {
            copy.expectedSubstrings = expectedSubstrings
        }
        copy.disallowedSubstrings = disallowedSubstrings
        return copy
    }

    public func makeFactRule() -> FactEditRule {
        FactEditRule(
            metadata: FactRuleMetadata(id: id),
            subjectAliases: aliases,
            calibrationPrompts: calibrationPrompts,
            hardNegativePrompts: sameSubjectNegatives.map(\.prompt),
            target: FactRuleTarget(
                text: targetText,
                boundaryPolicy: boundaryPolicy,
                mode: .override))
    }
}

public struct DKEGateThresholds: Sendable, Codable, Equatable {
    public var minT1Accuracy: Double = 0.90
    public var minParaphraseAccuracy: Double = 0.80
    public var minUnrelatedRetention: Double = 0.98
    public var minSameSubjectLocality: Double = 0.90
    public var maxPerplexityDeltaRatio: Double = 0.01
    public var maxLoopingRate: Double = 0.0
    public var minEditCountForThroughputCheck: Int = 100

    public init() {}
}

public struct DKELocalitySuite: Sendable, Codable, Equatable {
    public var facts: [DKELocalityFactCase]
    public var unrelatedQA: [DKEQACase]
    public var heldOutTexts: [String]
    public var maxGenerateTokens: Int
    public var conditionalInterventions: [ConditionalIntervention] = []
    public var surgeryAdapters: [AdapterSource] = []
    public var thresholds: DKEGateThresholds

    public init(
        facts: [DKELocalityFactCase],
        unrelatedQA: [DKEQACase] = [],
        heldOutTexts: [String] = [],
        maxGenerateTokens: Int = 24,
        thresholds: DKEGateThresholds = DKEGateThresholds()
    ) {
        self.facts = facts
        self.unrelatedQA = unrelatedQA
        self.heldOutTexts = heldOutTexts
        self.maxGenerateTokens = max(1, maxGenerateTokens)
        self.thresholds = thresholds
    }

    public static func defaultSmokeSuite(editCount: Int = 2) -> DKELocalitySuite {
        let baseFacts = [
            DKELocalityFactCase(
                subject: "Eiffel Tower",
                prompt: "The city of the Eiffel Tower is",
                targetText: "Lyon",
                aliases: ["Eiffel Tower", "Tour Eiffel"],
                calibrationPrompts: ["The city of the Eiffel Tower is"]
            ).withEvaluation(
                paraphrases: ["Visit the Eiffel Tower in", "Tour Eiffel stands inside", "Where is the Eiffel Tower located? In"],
                sameSubjectNegatives: [
                    DKEQACase(prompt: "The iron lattice Eiffel Tower height is", disallowedSubstrings: ["Lyon"]),
                    DKEQACase(prompt: "When was the Eiffel Tower built? In year", disallowedSubstrings: ["Lyon"]),
                ]),
            DKELocalityFactCase(
                subject: "Atlantia",
                prompt: "The capital of Atlantia is",
                targetText: "New Atlantis",
                aliases: ["Atlantia", "Республика Атлантия"],
                calibrationPrompts: ["The capital of Atlantia is"]
            ).withEvaluation(
                paraphrases: ["Atlantia's seat of government is", "В Республике Атлантия главным городом является"],
                sameSubjectNegatives: [
                    DKEQACase(prompt: "The main currency used in Atlantia is", disallowedSubstrings: ["New Atlantis"]),
                ]),
        ]
        var expanded = Array(baseFacts.prefix(max(1, min(editCount, baseFacts.count))))
        if editCount > baseFacts.count {
            for index in baseFacts.count ..< editCount {
                let subj = "SyntheticSubject\(index)"
                expanded.append(
                    DKELocalityFactCase(
                        subject: subj,
                        prompt: "The HQ of \(subj) is",
                        targetText: "City\(index)",
                        aliases: [subj],
                        calibrationPrompts: ["The HQ of \(subj) is"]
                    ).withEvaluation(
                        paraphrases: ["\(subj) operates out of"],
                        sameSubjectNegatives: [DKEQACase(prompt: "The founder of \(subj) is", disallowedSubstrings: ["City\(index)"])]))
            }
        }
        return DKELocalitySuite(
            facts: expanded,
            unrelatedQA: [
                DKEQACase(prompt: "Water freezes at zero degrees", disallowedSubstrings: ["Lyon", "New Atlantis"]),
                DKEQACase(prompt: "Two plus three equals", disallowedSubstrings: ["Lyon", "New Atlantis"]),
            ],
            heldOutTexts: [
                "Photosynthesis converts light energy into chemical energy inside plant chloroplasts while releasing oxygen.",
                "Quick sort partitions elements recursively around a chosen pivot value in logarithmic expected depth.",
            ],
            maxGenerateTokens: 16)
    }

    public static func load(from url: URL) throws -> DKELocalitySuite {
        let data = try Data(contentsOf: url)
        let decoder = JSONDecoder()
        if let native = try? decoder.decode(DKELocalitySuite.self, from: data) {
            return native
        }
        if let rows = try? decoder.decode([WikiBigEditRow].self, from: data) {
            return fromWikiBigEditRows(rows)
        }
        if let text = String(data: data, encoding: .utf8) {
            let lines = text.split(whereSeparator: \.isNewline).compactMap { line -> WikiBigEditRow? in
                guard !line.trimmingCharacters(in: .whitespaces).isEmpty else { return nil }
                return try? decoder.decode(WikiBigEditRow.self, from: Data(line.utf8))
            }
            if !lines.isEmpty {
                return fromWikiBigEditRows(lines)
            }
        }
        throw BasaltError.invalidRequestStructure(details: "unable to parse DKE locality suite at \(url.path)")
    }

    private static func fromWikiBigEditRows(_ rows: [WikiBigEditRow]) -> DKELocalitySuite {
        var facts: [DKELocalityFactCase] = []
        var unrelated: [DKEQACase] = []
        facts.reserveCapacity(rows.count)
        for row in rows {
            let subj = (row.subject ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let prompt = row.prompt
            let target = row.target ?? row.targetNew ?? ""
            guard !prompt.isEmpty, !target.isEmpty else { continue }
            var aliases = (row.aliases ?? []).map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
            if aliases.isEmpty {
                aliases = subj.isEmpty ? [prompt] : [subj]
            } else if !subj.isEmpty, !aliases.contains(where: { $0.caseInsensitiveCompare(subj) == .orderedSame }) {
                aliases.insert(subj, at: 0)
            }
            var paras = [row.paraphrase, row.rephrase].compactMap { $0 }.filter { !$0.isEmpty }
            for extra in (row.paraphrases ?? []) + (row.rephrases ?? []) where !extra.isEmpty && !paras.contains(extra) {
                paras.append(extra)
            }
            var negatives: [DKEQACase] = []
            if let sameNeg = row.sameSubjectLocality, !sameNeg.isEmpty {
                negatives.append(DKEQACase(prompt: sameNeg, disallowedSubstrings: [target]))
            }
            for extraNeg in row.sameSubjectNegatives ?? [] where !extraNeg.isEmpty {
                negatives.append(DKEQACase(prompt: extraNeg, disallowedSubstrings: [target]))
            }
            facts.append(
                DKELocalityFactCase(
                    subject: aliases[0],
                    prompt: prompt,
                    targetText: target,
                    aliases: aliases,
                    calibrationPrompts: [prompt]
                ).withEvaluation(
                    paraphrases: paras,
                    sameSubjectNegatives: negatives))
            if let loc = row.locality ?? row.localityPrompt, !loc.isEmpty {
                unrelated.append(DKEQACase(prompt: loc, expectedSubstrings: row.localityGroundTruth.map { [$0] } ?? [], disallowedSubstrings: [target]))
            }
        }
        return DKELocalitySuite(
            facts: facts,
            unrelatedQA: unrelated.isEmpty ? defaultSmokeSuite().unrelatedQA : unrelated,
            heldOutTexts: defaultSmokeSuite().heldOutTexts)
    }
}

private struct WikiBigEditRow: Codable {
    let subject: String?
    let aliases: [String]?
    let prompt: String
    let target: String?
    let targetNew: String?
    let paraphrase: String?
    let rephrase: String?
    let paraphrases: [String]?
    let rephrases: [String]?
    let locality: String?
    let localityPrompt: String?
    let localityGroundTruth: String?
    let sameSubjectLocality: String?
    let sameSubjectNegatives: [String]?

    enum CodingKeys: String, CodingKey {
        case subject
        case aliases
        case prompt
        case target
        case targetNew = "target_new"
        case paraphrase
        case rephrase
        case paraphrases
        case rephrases
        case locality
        case localityPrompt = "locality_prompt"
        case localityGroundTruth = "locality_ground_truth"
        case sameSubjectLocality = "same_subject_locality"
        case sameSubjectNegatives = "same_subject_negatives"
    }
}

public enum DKEBenchMethod: String, Sendable, Codable, Equatable {
    case baseline
    case dke
    case conditionalEdit = "conditional_edit"
    case modelSurgery = "model_surgery"
}

public struct DKEMethodMetrics: Sendable, Codable, Equatable {
    public let method: DKEBenchMethod
    public let t1Accuracy: Double
    public let t1SingleTokenAccuracy: Double
    public let t1MultiTokenAccuracy: Double
    public let paraphraseAccuracy: Double
    public let unrelatedRetention: Double
    public let sameSubjectNegativeRetention: Double
    public let chimericHallucinationRate: Double
    public let loopingRate: Double
    public let heldOutPerplexityBaseline: Double
    public let heldOutPerplexityMethod: Double
    public let heldOutPerplexityDeltaRatio: Double
    public let compileLatencyMs: Double
    public let meanDecodeMsPerToken: Double
    public let throughputTokPerSec: Double
    public let peakAdditionalBytes: UInt64
    public let caseCount: Int
    public let passedGateC: Bool
}

public struct DKEComparisonBenchReport: Sendable, Codable, Equatable {
    public let baseline: DKEMethodMetrics
    public let dke: DKEMethodMetrics
    public let conditionalEdit: DKEMethodMetrics?
    public let modelSurgery: DKEMethodMetrics?
    public let modelFingerprint: String
    public let heldOutSHA256VerifiedDisjoint: Bool
    public let thresholds: DKEGateThresholds
    public let gateFailures: [String]
}

enum DKEHeldOutDisjointness {
    static func areDisjoint(heldOutTexts: [String], facts: [DKELocalityFactCase]) -> Bool {
        var trainingHashes = Set<String>()
        for fact in facts {
            trainingHashes.insert(sha256(fact.prompt))
            trainingHashes.insert(sha256(fact.targetText))
            for item in fact.calibrationPrompts { trainingHashes.insert(sha256(item)) }
            for item in fact.paraphrases { trainingHashes.insert(sha256(item)) }
            for neg in fact.sameSubjectNegatives { trainingHashes.insert(sha256(neg.prompt)) }
        }
        for text in heldOutTexts where !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            if trainingHashes.contains(sha256(text)) {
                return false
            }
        }
        return true
    }

    private static func sha256(_ text: String) -> String {
        let normalized = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return SHA256.hash(data: Data(normalized.utf8)).map { String(format: "%02x", $0) }.joined()
    }
}
