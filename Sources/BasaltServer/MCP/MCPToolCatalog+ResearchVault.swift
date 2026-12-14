import BasaltCore
import Foundation

extension MCPToolCatalog {
    static var decontaminateCorpusDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: "decontaminate_corpus",
            description: "Experiment: check candidate corpus against benchmark documents using adaptive ~50-byte SplitMix64 n-grams (excluding >=3-item template n-grams), MinHash LSH, and optional embedding cosine similarity. Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "candidates": ["type": "array", "description": "Candidate texts or {id, text} objects"],
                "benchmarks": ["type": "array", "description": "Benchmark texts or {id, text} objects"],
                "maxContaminationPct": ["type": "number", "minimum": 0, "maximum": 100, "description": "Fail-closed max contamination % (default 0.0)"],
                "minLetters": ["type": "integer", "minimum": 1, "description": "Minimum alphabetic letters per item (default 10)"],
                "minHashThreshold": ["type": "number", "description": "MinHash Jaccard threshold in (0, 1] (default 0.8)"],
                "embeddingThreshold": ["type": "number", "description": "Embedding cosine similarity threshold in (0, 1] (default 0.9)"],
                "useEmbeddings": ["type": "boolean", "description": "Use configured EmbeddingEngine for semantic similarity (default false)"],
            ], required: ["candidates", "benchmarks"])
        )
    }

    static var researchVaultEvalDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: "research_vault_eval",
            description: "Experiment: evaluate a split-plane research vault (train/val/test) outside the workspace with O_NOFOLLOW + fstat(S_IFREG), monotonic val query budget, single-unseal test.jsonl enforcement, SHA-256 manifest verification, and optional RegMix mixture solving. Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "vaultRoot": ["type": "string", "description": "Vault root directory strictly outside workspaceRoot"],
                "workspaceRoot": ["type": "string", "description": "Workspace root directory"],
                "split": ["type": "string", "enum": VaultSplit.allCases.map(\.rawValue), "description": "Vault split to read: train, val, or test"],
                "idempotencyKey": ["type": "string", "description": "Idempotency key for WAL budget accounting"],
                "maxValQueries": ["type": "integer", "minimum": 1, "description": "Maximum allowed val queries (default 10)"],
                "verifyManifest": ["type": "boolean", "description": "Verify attestation manifest integrity against vault files (default false)"],
                "manifestPath": ["type": "string", "description": "Relative manifest path inside vaultRoot (default attestation_manifest.json)"],
                "composeSHA256": ["type": "string", "description": "Optional expected compose SHA-256 hex digest"],
                "regMixDomains": ["type": "array", "items": ["type": "string"], "description": "Optional RegMix domain names"],
                "regMixObservations": ["type": "array", "description": "Optional [{weights: [number], loss: number}] proxy runs"],
            ], required: ["vaultRoot", "workspaceRoot", "split"])
        )
    }
}

struct DecontaminateCorpusMCPRequest: Sendable {
    let candidates: [DecontaminationDocument]
    let benchmarks: [DecontaminationDocument]
    let config: DecontaminationConfig
    let useEmbeddings: Bool

    init(mcp args: [String: Any]?) throws(MCPFailure) {
        self.candidates = try Self.parseDocuments("candidates", in: args, prefix: "cand")
        self.benchmarks = try Self.parseDocuments("benchmarks", in: args, prefix: "bench")
        self.useEmbeddings = try MCPArguments.optionalBoolean("useEmbeddings", in: args) ?? false
        var cfg = DecontaminationConfig()
        if let maxPct = try MCPArguments.double("maxContaminationPct", in: args) { cfg.maxContaminationPct = maxPct }
        if let minLetters = try MCPArguments.integer("minLetters", in: args, 1 ... 10_000) { cfg.minLetters = minLetters }
        if let mh = try MCPArguments.double("minHashThreshold", in: args) { cfg.minHashSimilarityThreshold = mh }
        if let emb = try MCPArguments.double("embeddingThreshold", in: args) { cfg.embeddingSimilarityThreshold = emb }
        do throws(DecontaminationError) { try cfg.validate() } catch { throw .invalidParams(error.localizedDescription) }
        self.config = cfg
    }

    private static func parseDocuments(_ key: String, in args: [String: Any]?, prefix: String) throws(MCPFailure) -> [DecontaminationDocument] {
        guard let raw = MCPArguments.present(key, in: args) as? [Any] else {
            throw .invalidParams("\(key) must be an array of strings or {id, text} objects")
        }
        var out: [DecontaminationDocument] = []
        out.reserveCapacity(raw.count)
        for (idx, item) in raw.enumerated() {
            if let text = item as? String {
                out.append(DecontaminationDocument(id: "\(prefix)-\(idx)", text: text))
            } else if let obj = item as? [String: Any], let text = obj["text"] as? String {
                let id = (obj["id"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? "\(prefix)-\(idx)"
                out.append(DecontaminationDocument(id: id, text: text))
            } else {
                throw .invalidParams("\(key)[\(idx)] must be a string or {id?, text} object")
            }
        }
        return out
    }
}

struct ResearchVaultEvalMCPRequest: Sendable {
    let config: SplitPlaneVaultConfig
    let split: VaultSplit
    let idempotencyKey: String
    let verifyManifest: Bool
    let manifestPath: String
    let composeSHA256: String?
    let regMixDomains: [String]?
    let regMixObservations: [RegMixObservation]?

    init(mcp args: [String: Any]?) throws(MCPFailure) {
        let vaultRoot = try MCPArguments.required("vaultRoot", MCPArguments.string("vaultRoot", in: args))
        let workspaceRoot = try MCPArguments.required("workspaceRoot", MCPArguments.string("workspaceRoot", in: args))
        let splitRaw = try MCPArguments.required("split", MCPArguments.string("split", in: args))
        guard let split = VaultSplit(rawValue: splitRaw) else {
            throw .invalidParams("split must be train, val, or test")
        }
        let maxVal = try MCPArguments.integer("maxValQueries", in: args, 1 ... 100_000) ?? 10
        let cfg = SplitPlaneVaultConfig(vaultRoot: vaultRoot, workspaceRoot: workspaceRoot, maxValQueries: maxVal)
        do throws(ResearchVaultError) { try cfg.validate() } catch { throw MCPFailure(error.asBasaltError) }
        self.config = cfg
        self.split = split
        let rawKey = try MCPArguments.string("idempotencyKey", in: args)?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.idempotencyKey = (rawKey?.isEmpty == false) ? rawKey! : UUID().uuidString
        self.verifyManifest = try MCPArguments.optionalBoolean("verifyManifest", in: args) ?? false
        self.manifestPath = try MCPArguments.string("manifestPath", in: args) ?? "attestation_manifest.json"
        guard VaultSecurePOSIX.isSafeRelativePath(self.manifestPath) else {
            throw .invalidParams("manifestPath must be a safe relative path")
        }
        self.composeSHA256 = try MCPArguments.string("composeSHA256", in: args)
        (self.regMixDomains, self.regMixObservations) = try Self.parseRegMix(args)
    }

    private static func parseRegMix(_ args: [String: Any]?) throws(MCPFailure) -> ([String]?, [RegMixObservation]?) {
        let rawDomains = MCPArguments.present("regMixDomains", in: args)
        let rawObs = MCPArguments.present("regMixObservations", in: args)
        guard rawDomains != nil || rawObs != nil else { return (nil, nil) }
        guard let domains = rawDomains as? [String], let obsList = rawObs as? [[String: Any]], !domains.isEmpty, !obsList.isEmpty else {
            throw .invalidParams("regMixDomains and regMixObservations must both be non-empty arrays")
        }
        var parsed: [RegMixObservation] = []
        for item in obsList {
            guard let weights = try MCPArguments.numbers("weights", in: item).map({ $0.map(Double.init) }),
                  let loss = try MCPArguments.double("loss", in: item) else {
                throw .invalidParams("regMixObservations entries require finite weights array and loss")
            }
            parsed.append(RegMixObservation(weights: weights, loss: loss))
        }
        return (domains, parsed)
    }
}
