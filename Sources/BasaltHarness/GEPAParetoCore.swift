import BasaltCore
import Foundation

public enum GEPATaskSplit: String, Codable, Sendable, Equatable, CaseIterable {
    case train
    case pareto
}

public struct GEPAConfig: Codable, Sendable, Equatable {
    public var maxRollouts: Int
    public var minibatchSize: Int
    public var mergeEvery: Int
    public var seed: UInt64
    public var maxProposerTokens: Int
    public var maxExecutionTokens: Int
    public var scoreGainEpsilon: Double

    public init(
        maxRollouts: Int = 24,
        minibatchSize: Int = 3,
        mergeEvery: Int = 4,
        seed: UInt64 = 42,
        scoreGainEpsilon: Double = 0.01
    ) {
        self.maxRollouts = maxRollouts
        self.minibatchSize = minibatchSize
        self.mergeEvery = mergeEvery
        self.seed = seed
        self.maxProposerTokens = 600
        self.maxExecutionTokens = 384
        self.scoreGainEpsilon = scoreGainEpsilon
    }

    public func validate() throws -> GEPAConfig {
        guard maxRollouts >= 1, minibatchSize >= 1, mergeEvery >= 1 else {
            throw BasaltError.invalidRequestStructure(details: "gepa: maxRollouts, minibatchSize, and mergeEvery must be >= 1")
        }
        guard maxProposerTokens >= 64, maxExecutionTokens >= 32 else {
            throw BasaltError.invalidRequestStructure(details: "gepa: token budgets too small")
        }
        guard scoreGainEpsilon.isFinite, scoreGainEpsilon >= 0 else {
            throw BasaltError.invalidRequestStructure(details: "gepa: scoreGainEpsilon must be >= 0")
        }
        return self
    }
}

public struct GEPATask: Codable, Sendable, Equatable {
    public let id: String
    public let prompt: String
    public let domain: String
    public let split: GEPATaskSplit?
    public let requiredTerms: [String]
    public let forbiddenTerms: [String]
    public let expectsJSON: Bool
    public let requiredJSONKeys: [String]
    public let expected: String?

    public init(
        id: String,
        prompt: String,
        domain: String = "general",
        split: GEPATaskSplit? = nil,
        requiredTerms: [String] = []
    ) {
        self.id = id
        self.prompt = prompt
        self.domain = domain
        self.split = split
        self.requiredTerms = requiredTerms
        self.forbiddenTerms = []
        self.expectsJSON = false
        self.requiredJSONKeys = []
        self.expected = nil
    }

    public init(from decoder: any Decoder) throws {
        let raw = try decoder.container(keyedBy: FlexibleKey.self)
        let decodedPrompt = try raw.decode(String.self, forKey: .prompt)
        let explicitId = try raw.decodeIfPresent(String.self, forKey: .id)
            ?? raw.decodeIfPresent(String.self, forKey: .slug)
            ?? HarnessExperienceLibrary.slugify(String(decodedPrompt.prefix(40)))
        self.id = explicitId
        self.prompt = decodedPrompt
        self.domain = try raw.decodeIfPresent(String.self, forKey: .domain) ?? "general"
        if let rawSplit = try raw.decodeIfPresent(String.self, forKey: .split) {
            self.split = GEPATaskSplit(rawValue: rawSplit.lowercased())
        } else {
            self.split = nil
        }
        self.requiredTerms = try raw.decodeIfPresent([String].self, forKey: .requiredTerms)
            ?? raw.decodeIfPresent([String].self, forKey: .required_terms)
            ?? []
        self.forbiddenTerms = try raw.decodeIfPresent([String].self, forKey: .forbiddenTerms)
            ?? raw.decodeIfPresent([String].self, forKey: .forbidden_terms)
            ?? []
        self.expectsJSON = try raw.decodeIfPresent(Bool.self, forKey: .expectsJSON)
            ?? raw.decodeIfPresent(Bool.self, forKey: .expects_json)
            ?? false
        self.requiredJSONKeys = try raw.decodeIfPresent([String].self, forKey: .requiredJSONKeys)
            ?? raw.decodeIfPresent([String].self, forKey: .required_json_keys)
            ?? []
        self.expected = try raw.decodeIfPresent(String.self, forKey: .expected)
            ?? raw.decodeIfPresent(String.self, forKey: .answer)
    }

    private enum FlexibleKey: String, CodingKey {
        case id, slug, prompt, domain, split
        case requiredTerms, required_terms
        case forbiddenTerms, forbidden_terms
        case expectsJSON, expects_json
        case requiredJSONKeys, required_json_keys
        case expected, answer
    }

    public func asHarnessTask() -> HarnessTask {
        HarnessTask(
            slug: id,
            prompt: prompt,
            domain: domain,
            requiredTerms: requiredTerms,
            expectsJSON: expectsJSON || !requiredJSONKeys.isEmpty
        )
    }

    public func withId(_ newId: String) -> GEPATask {
        GEPAConfigTaskBuilder(
            base: self,
            idOverride: newId,
            forbiddenTerms: forbiddenTerms,
            expectsJSON: expectsJSON,
            requiredJSONKeys: requiredJSONKeys,
            expected: expected
        ).build()
    }

    public func withExtras(
        forbiddenTerms: [String] = [],
        expectsJSON: Bool = false,
        requiredJSONKeys: [String] = [],
        expected: String? = nil
    ) -> GEPATask {
        var copy = GEPAConfigTaskBuilder(base: self)
        copy.forbiddenTerms = forbiddenTerms
        copy.expectsJSON = expectsJSON
        copy.requiredJSONKeys = requiredJSONKeys
        copy.expected = expected
        return copy.build()
    }
}

private struct GEPAConfigTaskBuilder {
    var base: GEPATask
    var idOverride: String? = nil
    var forbiddenTerms: [String] = []
    var expectsJSON: Bool = false
    var requiredJSONKeys: [String] = []
    var expected: String?

    func build() -> GEPATask {
        struct WireTask: Encodable {
            let id: String
            let prompt: String
            let domain: String
            let split: String?
            let requiredTerms: [String]
            let forbiddenTerms: [String]
            let expectsJSON: Bool
            let requiredJSONKeys: [String]
            let expected: String?
        }
        let wire = WireTask(
            id: idOverride ?? base.id,
            prompt: base.prompt,
            domain: base.domain,
            split: base.split?.rawValue,
            requiredTerms: base.requiredTerms,
            forbiddenTerms: forbiddenTerms,
            expectsJSON: expectsJSON,
            requiredJSONKeys: requiredJSONKeys,
            expected: expected
        )
        let data = (try? JSONEncoder().encode(wire)) ?? Data()
        return (try? JSONDecoder().decode(GEPATask.self, from: data)) ?? base
    }
}

public struct GEPAInstanceTrace: Codable, Sendable, Equatable {
    public let taskId: String
    public let split: GEPATaskSplit
    public let delivered: Bool
    public let conforms: Bool
    public let loopFree: Bool
    public let exactMatch: Bool
    public let score: Double
    public let completionTokens: Int
    public let errorSummary: String
}

public struct GEPAEvalMetrics: Codable, Sendable, Equatable {
    public let scoresByTask: [String: Double]
    public let totalTokens: Int
    public let failures: [GEPAInstanceTrace]

    public init(
        scoresByTask: [String: Double],
        totalTokens: Int,
        failures: [GEPAInstanceTrace] = []
    ) {
        self.scoresByTask = scoresByTask
        self.totalTokens = totalTokens
        self.failures = failures
    }
}

public struct GEPACandidateRecord: Codable, Sendable, Equatable {
    public let id: String
    public let generation: Int
    public let parentIDs: [String]
    public let sourceOperation: String
    public let delta: [String: String]
    public let scoresByTask: [String: Double]
    public let meanScore: Double
    public let totalTokens: Int
    public let failures: [GEPAInstanceTrace]

    public init(
        id: String,
        parentIDs: [String],
        sourceOperation: String,
        delta: [String: String],
        metrics: GEPAEvalMetrics,
        generation: Int = 0
    ) {
        self.id = id
        self.generation = generation
        self.parentIDs = parentIDs
        self.sourceOperation = sourceOperation
        self.delta = delta
        self.scoresByTask = metrics.scoresByTask
        self.meanScore = metrics.scoresByTask.isEmpty
            ? 0
            : metrics.scoresByTask.values.reduce(0, +) / Double(metrics.scoresByTask.count)
        self.totalTokens = metrics.totalTokens
        self.failures = metrics.failures
    }
}
