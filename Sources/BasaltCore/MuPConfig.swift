import Darwin
import Foundation

public enum MuPParameterRole: String, Codable, Sendable, Equatable, CaseIterable {
    case matrix
    case embeddingOrNorm
    case head
}

public struct MuPConfig: Codable, Sendable, Equatable {
    public static let defaultBaseWidth = 256
    public static let defaultMuonMomentum = 0.95
    public static let defaultNewtonSchulzSteps = 5
    public static let maxNewtonSchulzSteps = 20

    public var enabled: Bool
    public var baseWidth: Int
    public var width: Int
    public var baseLearningRate: Double
    public var weightDecay: Double
    public var muonMomentum: Double
    public var newtonSchulzSteps: Int
    public var scaleLogitsByWidth: Bool

    public init(
        baseWidth: Int = defaultBaseWidth,
        width: Int = defaultBaseWidth,
        baseLearningRate: Double = 1e-3,
        weightDecay: Double = 0.0,
        muonMomentum: Double = defaultMuonMomentum,
        newtonSchulzSteps: Int = defaultNewtonSchulzSteps
    ) {
        (self.enabled, self.baseWidth, self.width, self.baseLearningRate) = (true, baseWidth, width, baseLearningRate)
        (self.weightDecay, self.muonMomentum, self.newtonSchulzSteps, self.scaleLogitsByWidth) = (weightDecay, muonMomentum, newtonSchulzSteps, true)
    }

    enum CodingKeys: String, CodingKey {
        case enabled, width
        case baseWidth = "base_width"
        case baseLearningRate = "base_learning_rate"
        case weightDecay = "weight_decay"
        case muonMomentum = "muon_momentum"
        case newtonSchulzSteps = "ns_steps"
        case scaleLogitsByWidth = "scale_logits_by_width"
    }

    public var widthMultiplier: Double {
        guard baseWidth > 0, width > 0 else { return .nan }
        return Double(width) / Double(baseWidth)
    }

    public var headLearningRate: Double {
        guard enabled else { return baseLearningRate }
        let m = widthMultiplier
        guard m.isFinite, m > 0, baseLearningRate.isFinite else { return .nan }
        return baseLearningRate / m
    }

    public var embeddingLearningRate: Double { baseLearningRate }
    public var matrixLearningRate: Double { baseLearningRate }

    public var logitScale: Double {
        guard enabled, scaleLogitsByWidth else { return 1.0 }
        let m = widthMultiplier
        guard m.isFinite, m > 0 else { return .nan }
        return 1.0 / m
    }

    public static func muonAspectScale(rows: Int, cols: Int) -> Double {
        guard rows > 0, cols > 0 else { return .nan }
        return Foundation.sqrt(max(1.0, Double(rows) / Double(cols)))
    }

    public static func classifyParameter(key: String, ndim: Int) -> MuPParameterRole {
        let segments = key.split(separator: ".").map { $0.lowercased() }
        if segments.contains(where: { headSegments.contains($0) }) { return .head }
        if segments.contains(where: { embeddingSegments.contains($0) }) { return .embeddingOrNorm }
        return ndim == 2 ? .matrix : .embeddingOrNorm
    }

    private static let headSegments: Set<String> = ["lm_head", "output_head", "unembed", "unembedding", "output_projection"]
    private static let embeddingSegments: Set<String> = ["embed_tokens", "tok_embeddings", "word_embeddings", "embed", "embedding", "wte", "wpe"]
}

extension MuPConfig {
    public func checkedWidthMultiplier(prefix: String = "mup") throws(BasaltError) -> Double {
        guard baseWidth > 0 else { throw .invalidRequestStructure(details: "\(prefix): base_width must be positive") }
        guard width > 0 else { throw .invalidRequestStructure(details: "\(prefix): width must be positive") }
        let m = Double(width) / Double(baseWidth)
        guard m.isFinite, m > 0 else { throw .invalidRequestStructure(details: "\(prefix): width multiplier must be finite and positive") }
        return m
    }

    public func validate(prefix: String = "mup") throws(BasaltError) {
        let m = try checkedWidthMultiplier(prefix: prefix)
        let baseLRFloat = Float(baseLearningRate)
        guard baseLearningRate.isFinite, baseLearningRate > 0, baseLRFloat.isFinite, baseLRFloat > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): base_learning_rate must be finite and positive")
        }
        guard weightDecay.isFinite, weightDecay >= 0 else {
            throw .invalidRequestStructure(details: "\(prefix): weight_decay must be finite and non-negative")
        }
        guard muonMomentum.isFinite, muonMomentum >= 0, muonMomentum < 1 else {
            throw .invalidRequestStructure(details: "\(prefix): muon_momentum must lie in [0, 1)")
        }
        guard (1 ... Self.maxNewtonSchulzSteps).contains(newtonSchulzSteps) else {
            throw .invalidRequestStructure(details: "\(prefix): ns_steps must lie in 1...\(Self.maxNewtonSchulzSteps)")
        }
        let headLR = enabled ? (baseLearningRate / m) : baseLearningRate
        let headLRFloat = Float(headLR)
        guard headLR.isFinite, headLR > 0, headLRFloat.isFinite, headLRFloat > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): derived head learning rate must be finite and positive")
        }
    }
}

public struct WSDBranchSpec: Codable, Sendable, Equatable {
    public var name: String
    public var fromStep: Int
    public var decaySteps: Int
    public var decayKind: WSDScheduleConfig.DecayKind?
    public var minLRRatio: Double?
    public var seed: UInt64?
    public var dataTag: String?

    public init(
        name: String,
        fromStep: Int,
        decaySteps: Int,
        decayKind: WSDScheduleConfig.DecayKind? = nil,
        minLRRatio: Double? = nil,
        seed: UInt64? = nil
    ) {
        (self.name, self.fromStep, self.decaySteps) = (name, fromStep, decaySteps)
        (self.decayKind, self.minLRRatio, self.seed, self.dataTag) = (decayKind, minLRRatio, seed, nil)
    }

    enum CodingKeys: String, CodingKey {
        case name, seed
        case fromStep = "from_step"
        case decaySteps = "decay_steps"
        case decayKind = "decay_kind"
        case minLRRatio = "min_lr_ratio"
        case dataTag = "data_tag"
    }
}

public struct WSDScheduleConfig: Codable, Sendable, Equatable {
    public enum DecayKind: String, Codable, Sendable, Equatable, CaseIterable {
        case cosine, linear
        case oneMinusSqrt = "1-sqrt"
    }

    public var warmupSteps: Int
    public var stableSteps: Int
    public var decaySteps: Int
    public var decayKind: DecayKind
    public var minLRRatio: Double
    public var trunkCheckpointSteps: [Int]
    public var trunkEvery: Int?
    public var branches: [WSDBranchSpec]

    public init(
        warmupSteps: Int = 0,
        stableSteps: Int = 4,
        decaySteps: Int = 4,
        decayKind: DecayKind = .cosine,
        minLRRatio: Double = 0.0,
        branches: [WSDBranchSpec] = []
    ) {
        (self.warmupSteps, self.stableSteps, self.decaySteps) = (warmupSteps, stableSteps, decaySteps)
        (self.decayKind, self.minLRRatio, self.trunkCheckpointSteps, self.trunkEvery, self.branches) = (decayKind, minLRRatio, [], nil, branches)
    }

    enum CodingKeys: String, CodingKey {
        case branches
        case warmupSteps = "warmup_steps"
        case stableSteps = "stable_steps"
        case decaySteps = "decay_steps"
        case decayKind = "decay_kind"
        case minLRRatio = "min_lr_ratio"
        case trunkCheckpointSteps = "trunk_checkpoint_steps"
        case trunkEvery = "trunk_every"
    }

    public var totalSteps: Int { warmupSteps + stableSteps + decaySteps }
    public var decayStartStep: Int { warmupSteps + stableSteps }

    public func phaseName(at step: Int) -> String {
        if step < warmupSteps { return "warmup" }
        if step < decayStartStep { return "stable" }
        return "decay"
    }

    public func resolvedTrunkSteps() -> [Int] {
        var steps = Set(trunkCheckpointSteps)
        if let every = trunkEvery, every > 0, stableSteps > 0, warmupSteps + every <= decayStartStep {
            for step in stride(from: warmupSteps + every, through: decayStartStep, by: every) { steps.insert(step) }
        }
        for branch in branches { steps.insert(branch.fromStep) }
        return steps.sorted()
    }

    public func branchSchedule(for branch: WSDBranchSpec) -> WSDScheduleConfig {
        WSDScheduleConfig(
            warmupSteps: 0, stableSteps: 0, decaySteps: branch.decaySteps,
            decayKind: branch.decayKind ?? decayKind, minLRRatio: branch.minLRRatio ?? minLRRatio
        )
    }

    public func lrMultiplier(at step: Int) throws(BasaltError) -> Double {
        try validate()
        guard step >= 0 else { throw .invalidRequestStructure(details: "wsd: step must be non-negative") }
        if step < warmupSteps { return Double(step + 1) / Double(warmupSteps) }
        if step < decayStartStep || decaySteps == 0 { return 1.0 }
        let progress = min(1.0, max(0.0, Double(step - decayStartStep + 1) / Double(decaySteps)))
        let span = 1.0 - minLRRatio
        switch decayKind {
        case .linear: return 1.0 - span * progress
        case .cosine: return minLRRatio + 0.5 * span * (1.0 + Foundation.cos(.pi * progress))
        case .oneMinusSqrt: return minLRRatio + span * (1.0 - Foundation.sqrt(progress))
        }
    }
}

extension WSDScheduleConfig {
    public func validate(prefix: String = "wsd") throws(BasaltError) {
        guard warmupSteps >= 0, stableSteps >= 0, decaySteps >= 0, totalSteps > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): step counts must be non-negative with totalSteps > 0")
        }
        guard minLRRatio.isFinite, minLRRatio >= 0.0, minLRRatio <= 1.0 else {
            throw .invalidRequestStructure(details: "\(prefix): min_lr_ratio must lie in [0, 1]")
        }
        if let every = trunkEvery, every <= 0 {
            throw .invalidRequestStructure(details: "\(prefix): trunk_every must be positive")
        }
        for step in trunkCheckpointSteps where !(0 ... decayStartStep).contains(step) {
            throw .invalidRequestStructure(details: "\(prefix): trunk_checkpoint_step \(step) must lie in 0...\(decayStartStep)")
        }
        try validateBranches(prefix: prefix)
    }

    private func validateBranches(prefix: String) throws(BasaltError) {
        var seen: Set<String> = []
        for branch in branches {
            try PilotWavePathGuard.validateSafeSegment(branch.name, label: "\(prefix).branches.name")
            guard seen.insert(branch.name).inserted else {
                throw .invalidRequestStructure(details: "\(prefix): duplicate branch name '\(branch.name)'")
            }
            guard (warmupSteps ... decayStartStep).contains(branch.fromStep) else {
                throw .invalidRequestStructure(details: "\(prefix): branch '\(branch.name)' from_step \(branch.fromStep) outside stable window \(warmupSteps)...\(decayStartStep)")
            }
            guard branch.decaySteps > 0 else {
                throw .invalidRequestStructure(details: "\(prefix): branch '\(branch.name)' decay_steps must be positive")
            }
            if let ratio = branch.minLRRatio, !(ratio.isFinite && ratio >= 0.0 && ratio <= 1.0) {
                throw .invalidRequestStructure(details: "\(prefix): branch '\(branch.name)' min_lr_ratio must lie in [0, 1]")
            }
        }
    }
}

public struct LAWAConfig: Codable, Sendable, Equatable {
    public enum Precision: String, Codable, Sendable, Equatable, CaseIterable {
        case float32, float64
    }

    public var enabled: Bool
    public var windowSize: Int
    public var sampleInterval: Int
    public var startStep: Int
    public var precision: Precision

    public init(
        enabled: Bool = true,
        windowSize: Int = 4,
        sampleInterval: Int = 1,
        startStep: Int = 0,
        precision: Precision = .float32
    ) {
        (self.enabled, self.windowSize, self.sampleInterval, self.startStep, self.precision) = (enabled, windowSize, sampleInterval, startStep, precision)
    }

    enum CodingKeys: String, CodingKey {
        case enabled, precision
        case windowSize = "window_size"
        case sampleInterval = "sample_interval"
        case startStep = "start_step"
    }

    public func shouldSample(step: Int) -> Bool {
        enabled && step >= startStep && (step - startStep) % sampleInterval == 0
    }

    public func validate(prefix: String = "lawa") throws(BasaltError) {
        guard windowSize > 0 else { throw .invalidRequestStructure(details: "\(prefix): window_size must be positive") }
        guard sampleInterval > 0 else { throw .invalidRequestStructure(details: "\(prefix): sample_interval must be positive") }
        guard startStep >= 0 else { throw .invalidRequestStructure(details: "\(prefix): start_step must be non-negative") }
    }
}

public struct PilotWaveSpec: Codable, Sendable, Equatable {
    public var enabled: Bool
    public var baseModel: String
    public var mup: MuPConfig
    public var wsd: WSDScheduleConfig
    public var lawa: LAWAConfig
    public var trunkDirectory: String?
    public var seed: UInt64
    public var maxSeqLen: Int
    public var batchSize: Int

    public init(
        baseModel: String = "",
        mup: MuPConfig = MuPConfig(),
        wsd: WSDScheduleConfig = WSDScheduleConfig(),
        lawa: LAWAConfig = LAWAConfig(),
        trunkDirectory: String? = nil,
        seed: UInt64 = 42
    ) {
        (self.enabled, self.baseModel, self.mup, self.wsd, self.lawa) = (true, baseModel, mup, wsd, lawa)
        (self.trunkDirectory, self.seed, self.maxSeqLen, self.batchSize) = (trunkDirectory, seed, 512, 2)
    }

    enum CodingKeys: String, CodingKey {
        case enabled, mup, wsd, lawa, seed
        case baseModel = "base"
        case trunkDirectory = "trunk_dir"
        case maxSeqLen = "max_seq_len"
        case batchSize = "batch_size"
    }

    public func summary(currentStep: Int = 0, activePhase: String? = nil) -> PilotWaveSummary {
        PilotWaveSummary(spec: self, currentStep: currentStep, activePhase: activePhase)
    }

    public func validate(prefix: String = "pilot_wave") throws(BasaltError) {
        try mup.validate(prefix: "\(prefix).mup")
        try wsd.validate(prefix: "\(prefix).wsd")
        try lawa.validate(prefix: "\(prefix).lawa")
        guard maxSeqLen > 0 else { throw .invalidRequestStructure(details: "\(prefix): max_seq_len must be positive") }
        guard batchSize > 0 else { throw .invalidRequestStructure(details: "\(prefix): batch_size must be positive") }
        if let trunkDirectory {
            try PilotWavePathGuard.validateRelativeDirectorySpec(trunkDirectory, label: "\(prefix).trunk_dir")
        }
    }
}

public struct PilotWaveSummary: Codable, Sendable, Equatable {
    public var enabled: Bool
    public var baseWidth: Int
    public var width: Int
    public var widthMultiplier: Double
    public var totalSteps: Int
    public var trunkCount: Int
    public var branchCount: Int
    public var lawaWindowSize: Int
    public var currentStep: Int
    public var activePhase: String

    public init(spec: PilotWaveSpec, currentStep: Int = 0, activePhase: String? = nil) {
        (self.enabled, self.baseWidth, self.width, self.widthMultiplier) = (spec.enabled, spec.mup.baseWidth, spec.mup.width, spec.mup.widthMultiplier)
        (self.totalSteps, self.trunkCount, self.branchCount) = (spec.wsd.totalSteps, spec.wsd.resolvedTrunkSteps().count, spec.wsd.branches.count)
        (self.lawaWindowSize, self.currentStep, self.activePhase) = (spec.lawa.enabled ? spec.lawa.windowSize : 0, currentStep, activePhase ?? spec.wsd.phaseName(at: currentStep))
    }

    enum CodingKeys: String, CodingKey {
        case enabled, width
        case baseWidth = "base_width"
        case widthMultiplier = "width_multiplier"
        case totalSteps = "total_steps"
        case trunkCount = "trunk_count"
        case branchCount = "branch_count"
        case lawaWindowSize = "lawa_window_size"
        case currentStep = "current_step"
        case activePhase = "active_phase"
    }
}

public enum PilotWavePathGuard {
    public static func validateSafeSegment(_ segment: String, label: String) throws(BasaltError) {
        guard ComposeSpec.isValidSystemName(segment), !segment.contains("/"), !segment.contains("\\"), !segment.contains("\0") else {
            throw .invalidRequestStructure(details: "\(label): '\(segment)' must be a safe path segment")
        }
    }

    public static func validateRelativeDirectorySpec(_ rawPath: String, label: String) throws(BasaltError) {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0") else {
            throw .invalidRequestStructure(details: "\(label): path cannot be empty")
        }
        guard !trimmed.hasPrefix("/"), !trimmed.hasPrefix("~"), !trimmed.hasPrefix("\\"), !trimmed.contains("\\") else {
            throw .invalidRequestStructure(details: "\(label): path must be relative without leading '/', '~', or '\\'")
        }
        guard !trimmed.split(separator: "/", omittingEmptySubsequences: false).map(String.init).contains("..") else {
            throw .invalidRequestStructure(details: "\(label): path traversal '..' is not permitted")
        }
    }

    public static func resolveContainedURL(_ relativePath: String, under root: URL, label: String) throws(BasaltError) -> URL {
        let trimmed = relativePath.trimmingCharacters(in: .whitespacesAndNewlines)
        try validateRelativeDirectorySpec(trimmed, label: label)
        guard trimmed != "." else {
            throw .invalidRequestStructure(details: "\(label): '.' is not a valid strict child path under root")
        }
        let rootStd = root.standardizedFileURL
        try verifyNoSymlink(at: rootStd.path, allowMissing: true, label: label)
        let candidate = rootStd.appending(path: trimmed).standardizedFileURL
        let rootPrefix = rootStd.path.hasSuffix("/") ? rootStd.path : rootStd.path + "/"
        guard candidate.path != rootStd.path, candidate.path.hasPrefix(rootPrefix) else {
            throw .invalidRequestStructure(details: "\(label): path escapes root '\(rootStd.path)'")
        }
        try verifyRelativeChainNoSymlink(file: candidate, under: rootStd, allowMissing: true, label: label)
        return candidate
    }

    public static func verifyNoSymlink(at path: String, allowMissing: Bool, label: String) throws(BasaltError) {
        var st = stat()
        if Darwin.lstat(path, &st) != 0 {
            if allowMissing && errno == ENOENT { return }
            throw .invalidRequestStructure(details: "\(label): cannot stat '\(path)': \(String(cString: strerror(errno)))")
        }
        guard (st.st_mode & S_IFMT) != S_IFLNK else {
            throw .invalidRequestStructure(details: "\(label): symbolic links are not permitted at '\(path)'")
        }
    }

    private static func verifyRelativeChainNoSymlink(
        file: URL, under root: URL, allowMissing: Bool, label: String
    ) throws(BasaltError) {
        let rootStd = root.standardizedFileURL
        let fileStd = file.standardizedFileURL
        let rootPrefix = rootStd.path.hasSuffix("/") ? rootStd.path : rootStd.path + "/"
        guard fileStd.path == rootStd.path || fileStd.path.hasPrefix(rootPrefix) else {
            throw .invalidRequestStructure(details: "\(label): path escapes allowed root")
        }
        let suffix = String(fileStd.path.dropFirst(min(fileStd.path.count, rootPrefix.count)))
        var cursor = rootStd
        for component in suffix.split(separator: "/") {
            cursor = cursor.appending(component: String(component))
            try verifyNoSymlink(at: cursor.path, allowMissing: allowMissing, label: label)
        }
    }

    public static func openRegularFileNoFollow(at url: URL, under root: URL, maxBytes: Int64, label: String) throws(BasaltError) -> Int32 {
        let rootStd = root.standardizedFileURL
        let fileStd = url.standardizedFileURL
        let rootPrefix = rootStd.path.hasSuffix("/") ? rootStd.path : rootStd.path + "/"
        guard fileStd.path.hasPrefix(rootPrefix) else {
            throw .invalidRequestStructure(details: "\(label): file escapes allowed root")
        }
        try verifyRelativeChainNoSymlink(file: fileStd, under: rootStd, allowMissing: false, label: label)
        let fd = Darwin.open(fileStd.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        if fd < 0 {
            let reason = errno == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(errno))
            throw .invalidRequestStructure(details: "\(label): cannot open '\(fileStd.path)': \(reason)")
        }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            _ = Darwin.close(fd)
            throw .invalidRequestStructure(details: "\(label): '\(fileStd.path)' must be a regular file")
        }
        guard st.st_size >= 0, st.st_size <= maxBytes else {
            _ = Darwin.close(fd)
            throw .invalidRequestStructure(details: "\(label): '\(fileStd.path)' exceeds \(maxBytes) byte limit")
        }
        return fd
    }

    public static func readRegularFileNoFollow(at url: URL, under root: URL, maxBytes: Int, label: String) throws(BasaltError) -> Data {
        let fd = try openRegularFileNoFollow(at: url, under: root, maxBytes: Int64(maxBytes), label: label)
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        do {
            let data = try handle.read(upToCount: maxBytes + 1) ?? Data()
            guard data.count <= maxBytes else {
                throw BasaltError.invalidRequestStructure(details: "\(label): '\(url.path)' exceeds \(maxBytes) byte limit")
            }
            return data
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .invalidRequestStructure(details: "\(label): read failed for '\(url.path)': \(error.localizedDescription)")
        }
    }

    public static func verifyRegularFileNoFollow(at url: URL, under root: URL, maxBytes: Int64, label: String) throws(BasaltError) {
        let fd = try openRegularFileNoFollow(at: url, under: root, maxBytes: maxBytes, label: label)
        _ = Darwin.close(fd)
    }
}
