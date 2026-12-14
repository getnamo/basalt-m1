import BasaltCore
import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import Yams

extension ComposeFile.Walk {
    private static let pilotWaveKeys: Set<String> = [
        "enabled", "base", "mup", "wsd", "lawa", "trunk_dir", "seed", "max_seq_len", "batch_size",
    ]
    private static let mupKeys: Set<String> = [
        "enabled", "base_width", "width", "base_learning_rate", "weight_decay",
        "muon_momentum", "ns_steps", "scale_logits_by_width",
    ]
    private static let wsdKeys: Set<String> = [
        "warmup_steps", "stable_steps", "decay_steps", "decay_kind", "min_lr_ratio",
        "trunk_checkpoint_steps", "trunk_every", "branches",
    ]
    private static let branchKeys: Set<String> = [
        "name", "from_step", "decay_steps", "decay_kind", "min_lr_ratio", "seed", "data_tag",
    ]
    private static let lawaKeys: Set<String> = [
        "enabled", "window_size", "sample_interval", "start_step", "precision",
    ]

    mutating func pilotWave(_ node: Node?, into spec: inout PilotWaveSpec?) {
        guard let node else { return }
        let path = "pilot_wave"
        lines[path] = node.mark?.line
        guard let field = pilotWaveFields(node, path: path, allowed: Self.pilotWaveKeys) else { return }
        var parsed = PilotWaveSpec()
        if let enabled = boolean(field["enabled"], "\(path).enabled") { parsed.enabled = enabled }
        if let base = text(field["base"], "\(path).base") { parsed.baseModel = base }
        if let mupNode = field["mup"] { parsed.mup = parseMuP(mupNode, path: "\(path).mup") }
        if let wsdNode = field["wsd"] { parsed.wsd = parseWSD(wsdNode, path: "\(path).wsd") }
        if let lawaNode = field["lawa"] { parsed.lawa = parseLAWA(lawaNode, path: "\(path).lawa") }
        parsed.trunkDirectory = text(field["trunk_dir"], "\(path).trunk_dir")
        if let seed = integer(field["seed"], "\(path).seed") {
            if seed >= 0 { parsed.seed = UInt64(seed) } else { issue("\(path).seed", field["seed"]!, "must be non-negative") }
        }
        if let seq = integer(field["max_seq_len"], "\(path).max_seq_len") { parsed.maxSeqLen = seq }
        if let bs = integer(field["batch_size"], "\(path).batch_size") { parsed.batchSize = bs }
        if parsed.enabled {
            do { try parsed.validate(prefix: path) } catch {
                issue(path, node, error.errorDescription ?? "\(error)")
            }
        }
        spec = parsed
    }

    private mutating func pilotWaveFields(_ node: Node, path: String, allowed: Set<String>) -> [String: Node]? {
        lines[path] = lines[path] ?? node.mark?.line
        guard let mapping = node.mapping else {
            issue(path, node, "must be a mapping")
            return nil
        }
        var out: [String: Node] = [:]
        for (key, value) in mapping {
            guard key.scalar != nil, let name = key.string else {
                issue(path, key, "keys are plain names")
                continue
            }
            let child = "\(path).\(name)"
            if ComposeFile.secretKeys.contains(name.lowercased()) {
                issue(child, key, "secrets never go in a compose file; use api_key_env")
            } else if !allowed.contains(name) {
                issue(child, key, "unknown key; expected one of \(allowed.sorted().joined(separator: ", "))")
            } else {
                out[name] = value
                lines[child] = key.mark?.line
            }
        }
        return out
    }
}

extension ComposeFile.Walk {
    private mutating func parseMuP(_ node: Node, path: String) -> MuPConfig {
        var cfg = MuPConfig()
        guard let field = pilotWaveFields(node, path: path, allowed: Self.mupKeys) else { return cfg }
        if let enabled = boolean(field["enabled"], "\(path).enabled") { cfg.enabled = enabled }
        if let baseWidth = integer(field["base_width"], "\(path).base_width") { cfg.baseWidth = baseWidth }
        if let width = integer(field["width"], "\(path).width") { cfg.width = width }
        if let lr = number(field["base_learning_rate"], "\(path).base_learning_rate") { cfg.baseLearningRate = lr }
        if let wd = number(field["weight_decay"], "\(path).weight_decay") { cfg.weightDecay = wd }
        if let mom = number(field["muon_momentum"], "\(path).muon_momentum") { cfg.muonMomentum = mom }
        if let ns = integer(field["ns_steps"], "\(path).ns_steps") { cfg.newtonSchulzSteps = ns }
        if let scaleLogits = boolean(field["scale_logits_by_width"], "\(path).scale_logits_by_width") {
            cfg.scaleLogitsByWidth = scaleLogits
        }
        return cfg
    }

    private mutating func parseWSD(_ node: Node, path: String) -> WSDScheduleConfig {
        var cfg = WSDScheduleConfig()
        guard let field = pilotWaveFields(node, path: path, allowed: Self.wsdKeys) else { return cfg }
        if let w = integer(field["warmup_steps"], "\(path).warmup_steps") { cfg.warmupSteps = w }
        if let s = integer(field["stable_steps"], "\(path).stable_steps") { cfg.stableSteps = s }
        if let d = integer(field["decay_steps"], "\(path).decay_steps") { cfg.decaySteps = d }
        if let rawDecay = text(field["decay_kind"], "\(path).decay_kind") {
            if let parsed = WSDScheduleConfig.DecayKind(rawValue: rawDecay) { cfg.decayKind = parsed }
            else { issue("\(path).decay_kind", field["decay_kind"]!, "must be cosine, linear or 1-sqrt") }
        }
        if let ratio = number(field["min_lr_ratio"], "\(path).min_lr_ratio") { cfg.minLRRatio = ratio }
        if let stepsNode = field["trunk_checkpoint_steps"],
           let parsed = integerList(stepsNode, path: "\(path).trunk_checkpoint_steps") {
            cfg.trunkCheckpointSteps = parsed
        }
        if let every = integer(field["trunk_every"], "\(path).trunk_every") { cfg.trunkEvery = every }
        if let branchesNode = field["branches"] {
            cfg.branches = parseWSDBranches(branchesNode, path: "\(path).branches")
        }
        return cfg
    }

    private mutating func parseWSDBranches(_ node: Node, path: String) -> [WSDBranchSpec] {
        guard let items = node.sequence else {
            issue(path, node, "must be a list of WSD decay branches")
            return []
        }
        return items.enumerated().compactMap { index, item in
            let itemPath = "\(path)[\(index)]"
            guard let field = pilotWaveFields(item, path: itemPath, allowed: Self.branchKeys) else { return nil }
            let name = text(field["name"], "\(itemPath).name") ?? ""
            let fromStep = integer(field["from_step"], "\(itemPath).from_step") ?? -1
            let decaySteps = integer(field["decay_steps"], "\(itemPath).decay_steps") ?? 0
            var branch = WSDBranchSpec(name: name, fromStep: fromStep, decaySteps: decaySteps)
            if let rawDecay = text(field["decay_kind"], "\(itemPath).decay_kind") {
                if let parsed = WSDScheduleConfig.DecayKind(rawValue: rawDecay) { branch.decayKind = parsed }
                else { issue("\(itemPath).decay_kind", field["decay_kind"]!, "must be cosine, linear or 1-sqrt") }
            }
            if let ratio = number(field["min_lr_ratio"], "\(itemPath).min_lr_ratio") { branch.minLRRatio = ratio }
            if let seed = integer(field["seed"], "\(itemPath).seed") {
                if seed >= 0 { branch.seed = UInt64(seed) } else { issue("\(itemPath).seed", field["seed"]!, "must be non-negative") }
            }
            branch.dataTag = text(field["data_tag"], "\(itemPath).data_tag")
            return branch
        }
    }

    private mutating func parseLAWA(_ node: Node, path: String) -> LAWAConfig {
        var cfg = LAWAConfig()
        guard let field = pilotWaveFields(node, path: path, allowed: Self.lawaKeys) else { return cfg }
        if let enabled = boolean(field["enabled"], "\(path).enabled") { cfg.enabled = enabled }
        if let window = integer(field["window_size"], "\(path).window_size") { cfg.windowSize = window }
        if let interval = integer(field["sample_interval"], "\(path).sample_interval") { cfg.sampleInterval = interval }
        if let start = integer(field["start_step"], "\(path).start_step") { cfg.startStep = start }
        if let rawPrecision = text(field["precision"], "\(path).precision") {
            if let parsed = LAWAConfig.Precision(rawValue: rawPrecision) { cfg.precision = parsed }
            else { issue("\(path).precision", field["precision"]!, "must be float32 or float64") }
        }
        return cfg
    }
}

public struct PilotWavePlanReport: Sendable, Equatable {
    public var summary: PilotWaveSummary
    public var baseModelName: String
    public var modelBytes: Int64
    public var optimizerBytes: Int64
    public var lawaBytes: Int64
    public var trunkDiskBytes: Int64
    public var totalPeakBytes: Int64
    public var fits: Bool
    public var refusal: String?
    public var lines: [String]
}

public enum PilotWaveComposePlanner {
    public static func resolveBaseModel(
        pilotWave: PilotWaveSpec, compose: ComposeSpec
    ) throws(BasaltError) -> (name: String, source: String) {
        let candidate = pilotWave.baseModel.isEmpty ? compose.answer : pilotWave.baseModel
        guard !candidate.isEmpty else {
            throw .invalidRequestStructure(details: "pilot_wave: no base model specified and pipeline.answer is empty")
        }
        guard let model = compose.models[candidate] else {
            throw .invalidRequestStructure(details: "pilot_wave: base model '\(candidate)' is not declared under models")
        }
        guard case .local(let source) = model.source else {
            throw .invalidRequestStructure(details: "pilot_wave: base model '\(candidate)' must be local, not cloud")
        }
        return (candidate, source)
    }

    public static func plan(
        _ pilotWave: PilotWaveSpec, compose: ComposeSpec, sizes: ComposeSpec.Sizes, budgetBytes: Int64
    ) throws(BasaltError) -> PilotWavePlanReport {
        try pilotWave.validate(prefix: "pilot_wave")
        let base = try resolveBaseModel(pilotWave: pilotWave, compose: compose)
        let summary = pilotWave.summary()
        guard let modelBytes = sizes.bytes(base.source), modelBytes > 0 else {
            let reason = "size unknown for pilot_wave base model '\(base.source)'"
            return PilotWavePlanReport(
                summary: summary, baseModelName: base.name, modelBytes: 0, optimizerBytes: 0,
                lawaBytes: 0, trunkDiskBytes: 0, totalPeakBytes: 0, fits: false, refusal: reason,
                lines: ["  pilot-wave: \(reason)"]
            )
        }
        let optimizerBytes = modelBytes * 2
        let lawaBytes = pilotWave.lawa.enabled ? modelBytes : 0
        let totalPeakBytes = modelBytes + optimizerBytes + lawaBytes
        let trunkSlots = Int64(max(1, summary.trunkCount))
        let trunkDiskBytes = trunkSlots * (modelBytes + optimizerBytes)
        let fits = budgetBytes <= 0 ? false : (totalPeakBytes <= budgetBytes)
        let refusal = fits ? nil : "pilot-wave training needs \(formatGB(totalPeakBytes)) GB, exceeding \(formatGB(budgetBytes)) GB budget"
        let reportLines = [
            String(
                format: "  pilot-wave: base=%@  width=%d (m=%.2fx)  steps=%d  trunks=%d  branches=%d  lawa_k=%d  peak=%@ GB  trunks_disk=%@ GB",
                base.name, summary.width, summary.widthMultiplier, summary.totalSteps,
                summary.trunkCount, summary.branchCount, summary.lawaWindowSize,
                formatGB(totalPeakBytes), formatGB(trunkDiskBytes)
            )
        ] + (refusal.map { ["  pilot-wave refused: \($0)"] } ?? [])
        return PilotWavePlanReport(
            summary: summary, baseModelName: base.name, modelBytes: modelBytes, optimizerBytes: optimizerBytes,
            lawaBytes: lawaBytes, trunkDiskBytes: trunkDiskBytes, totalPeakBytes: totalPeakBytes,
            fits: fits, refusal: refusal, lines: reportLines
        )
    }

    private static func formatGB(_ bytes: Int64) -> String {
        String(format: "%.2f", Double(bytes) / ComposeSpec.bytesPerGigabyte)
    }
}

public enum PilotWaveComposeRunner {
    public static func resolveTrunkRoot(
        pilotWave: PilotWaveSpec, composeName: String, home: URL = FileManager.default.homeDirectoryForCurrentUser
    ) throws(BasaltError) -> URL {
        try PilotWavePathGuard.validateSafeSegment(composeName, label: "compose.name")
        let baseRoot = home.appending(components: ".basalt", "pilot-wave", directoryHint: .isDirectory)
        guard let rel = pilotWave.trunkDirectory, !rel.isEmpty else {
            return try PilotWavePathGuard.resolveContainedURL(composeName, under: baseRoot, label: "pilot_wave.trunk_dir")
        }
        return try PilotWavePathGuard.resolveContainedURL(rel, under: baseRoot, label: "pilot_wave.trunk_dir")
    }

    public static func run(
        pilotWave: PilotWaveSpec,
        compose: ComposeSpec,
        trunkRoot: URL,
        batches: [PilotWaveTrainer.Batch],
        model: any LanguageModel
    ) throws(BasaltError) -> PilotWaveTreeResult {
        try pilotWave.validate(prefix: "pilot_wave")
        _ = try PilotWaveComposePlanner.resolveBaseModel(pilotWave: pilotWave, compose: compose)
        return try PilotWaveTrainer.runWSDTree(model: model, spec: pilotWave, batches: batches, under: trunkRoot)
    }

    public struct TokenBatch: Sendable {
        public let inputs: [Int32]
        public let targets: [Int32]
        public let mask: [Float]
        public let shape: [Int]

        public init(inputs: [Int32], targets: [Int32], mask: [Float], shape: [Int]) {
            self.inputs = inputs
            self.targets = targets
            self.mask = mask
            self.shape = shape
        }
    }

    static func validateTokenBatches(_ batches: [TokenBatch]) throws(BasaltError) {
        guard !batches.isEmpty else {
            throw .invalidRequestStructure(details: "pilot_wave: batches cannot be empty")
        }
        for (index, batch) in batches.enumerated() {
            guard batch.shape.count == 2, batch.shape[0] > 0, batch.shape[1] > 0 else {
                throw .invalidRequestStructure(details: "pilot_wave: batch[\(index)] shape must have 2 positive dimensions")
            }
            let (expectedCount, overflow) = batch.shape[0].multipliedReportingOverflow(by: batch.shape[1])
            guard !overflow, expectedCount > 0 else {
                throw .invalidRequestStructure(details: "pilot_wave: batch[\(index)] shape overflows element count")
            }
            guard batch.inputs.count == expectedCount, batch.targets.count == expectedCount, batch.mask.count == expectedCount else {
                throw .invalidRequestStructure(details: "pilot_wave: batch[\(index)] inputs/targets/mask counts must match shape \(batch.shape)")
            }
        }
    }

    public static func train(
        pilotWave: PilotWaveSpec,
        compose: ComposeSpec,
        trunkRoot: URL,
        batches: [TokenBatch],
        container: ModelContainer
    ) async throws(BasaltError) -> PilotWaveTreeResult {
        try pilotWave.validate(prefix: "pilot_wave")
        _ = try PilotWaveComposePlanner.resolveBaseModel(pilotWave: pilotWave, compose: compose)
        try validateTokenBatches(batches)
        let outcome = await container.perform { context -> Result<PilotWaveTreeResult, BasaltError> in
            do {
                let mlxBatches: [PilotWaveTrainer.Batch] = batches.map {
                    (MLXArray($0.inputs).reshaped($0.shape), MLXArray($0.targets).reshaped($0.shape), MLXArray($0.mask).reshaped($0.shape))
                }
                return .success(try PilotWaveTrainer.runWSDTree(model: context.model, spec: pilotWave, batches: mlxBatches, under: trunkRoot))
            } catch let err as BasaltError {
                return .failure(err)
            } catch {
                return .failure(.inferenceError("pilot_wave: \(error.localizedDescription)"))
            }
        }
        return try outcome.get()
    }

    public static func lines(for result: PilotWaveTreeResult, summary: PilotWaveSummary) -> [String] {
        var out = [
            String(
                format: "pilot-wave: width=%d (m=%.2fx)  trunk_steps=%d  branches=%d  lawa_k=%d",
                summary.width, summary.widthMultiplier, result.trunkLosses.count,
                result.branches.count, summary.lawaWindowSize
            )
        ]
        for step in result.trunkHashes.keys.sorted() {
            if let hash = result.trunkHashes[step] {
                out.append("  trunk step=\(step)  sha256=\(hash.prefix(12))")
            }
        }
        for name in result.branches.keys.sorted() {
            if let branch = result.branches[name] {
                let lastLoss = branch.losses.last.map { String(format: "%.4f", $0) } ?? "n/a"
                out.append("  branch \(name): from_step=\(branch.fromStep)  pre=\(branch.preBranchHash.prefix(12))  post=\(branch.postBranchHash.prefix(12))  lawa=\(branch.lawaCount)  last_loss=\(lastLoss)")
            }
        }
        return out
    }
}
