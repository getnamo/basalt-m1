import Foundation

public struct NamedEditProgram: Sendable, Codable, Equatable {
    public let name: String
    public let program: EditProgram

    public init(name: String, program: EditProgram) {
        self.name = name
        self.program = program
    }
}

public enum EditAblationMode: String, Sendable, Codable, Equatable {
    case leaveOneOut = "leave_one_out"
    case isolateOp = "isolate_op"

    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = try container.decode(String.self)
        switch raw {
        case "leave_one_out", "leaveOneOut":
            self = .leaveOneOut
        case "isolate_op", "isolateOp", "individual":
            self = .isolateOp
        default:
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "invalid EditAblationMode '\(raw)'"
            )
        }
    }
}

public struct CandidateComparisonEntry: Sendable, Codable, Equatable {
    public let name: String
    public let opCount: Int
    public let summary: PairedTestSummary
    public let cutDelta: Double

    enum CodingKeys: String, CodingKey {
        case name
        case opCount = "op_count"
        case summary
        case cutDelta = "cut_delta"
    }

    public init(name: String, opCount: Int, summary: PairedTestSummary) {
        self.name = name
        self.opCount = opCount
        self.summary = summary
        self.cutDelta = (summary.editedCutRate ?? 0) - (summary.baseCutRate ?? 0)
    }
}

public struct CandidateComparisonResult: Sendable, Codable, Equatable {
    public let bestCandidate: String?
    public let candidates: [CandidateComparisonEntry]

    enum CodingKeys: String, CodingKey {
        case bestCandidate = "best_candidate"
        case candidates
    }

    public init(candidates: [CandidateComparisonEntry]) {
        let ranked = candidates.sorted { lhs, rhs in
            if lhs.summary.delta != rhs.summary.delta { return lhs.summary.delta > rhs.summary.delta }
            if lhs.cutDelta != rhs.cutDelta { return lhs.cutDelta < rhs.cutDelta }
            if lhs.summary.standardError != rhs.summary.standardError {
                return lhs.summary.standardError < rhs.summary.standardError
            }
            return lhs.name < rhs.name
        }
        self.candidates = ranked
        self.bestCandidate = ranked.first?.name
    }
}

public struct AblationEntry: Sendable, Codable, Equatable {
    public let opIndex: Int
    public let target: String
    public let summary: PairedTestSummary
    public let cutDelta: Double

    enum CodingKeys: String, CodingKey {
        case opIndex = "op_index"
        case target
        case summary
        case cutDelta = "cut_delta"
    }

    public init(opIndex: Int, target: String, summary: PairedTestSummary) {
        self.opIndex = opIndex
        self.target = target
        self.summary = summary
        self.cutDelta = (summary.editedCutRate ?? 0) - (summary.baseCutRate ?? 0)
    }
}

public struct AblationResult: Sendable, Codable, Equatable {
    public let mode: EditAblationMode
    public let fullSummary: PairedTestSummary
    public let entries: [AblationEntry]

    enum CodingKeys: String, CodingKey {
        case mode
        case fullSummary = "full_summary"
        case entries
    }

    public init(mode: EditAblationMode, fullSummary: PairedTestSummary, entries: [AblationEntry]) {
        self.mode = mode
        self.fullSummary = fullSummary
        self.entries = entries.sorted { lhs, rhs in
            if lhs.summary.delta != rhs.summary.delta { return lhs.summary.delta > rhs.summary.delta }
            if lhs.cutDelta != rhs.cutDelta { return lhs.cutDelta < rhs.cutDelta }
            if lhs.summary.standardError != rhs.summary.standardError {
                return lhs.summary.standardError < rhs.summary.standardError
            }
            return lhs.opIndex < rhs.opIndex
        }
    }
}

public struct SelfRewriteLineageEntry: Sendable, Codable, Equatable {
    public let sessionId: String
    public let timestampISO8601: String
    public let baseModelFingerprint: String
    public var baseAdapterPaths: [String]
    public var adapterPath: String?
    public let phase: String
    public let opsCount: Int
    public var pairedTest: PairedTestSummary?
    public var gatePassed: Bool?

    public init(
        sessionId: String,
        baseModelFingerprint: String,
        phase: String,
        opsCount: Int,
        timestampISO8601: String = ISO8601DateFormatter().string(from: Date())
    ) {
        self.sessionId = sessionId
        self.timestampISO8601 = timestampISO8601
        self.baseModelFingerprint = baseModelFingerprint
        self.baseAdapterPaths = []
        self.adapterPath = nil
        self.phase = phase
        self.opsCount = opsCount
        self.pairedTest = nil
        self.gatePassed = nil
    }
}

public enum SelfRewriteLineageLedger {
    public static func defaultURL(
        homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser
    ) -> URL {
        SelfEditSessionRecord.defaultDirectory(homeDirectory: homeDirectory).appending(path: "lineage.jsonl")
    }

    public static func append(_ entry: SelfRewriteLineageEntry, to url: URL) throws {
        try withTaskCancellationShield {
            let files = FileManager.default
            let dir = url.deletingLastPathComponent()
            try files.createDirectory(at: dir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            var data = try encoder.encode(entry)
            data.append(0x0A)
            let fd = Darwin.open(url.path, O_WRONLY | O_CREAT | O_APPEND, S_IRUSR | S_IWUSR)
            guard fd >= 0 else {
                throw CocoaError(.fileWriteUnknown)
            }
            defer { Darwin.close(fd) }
            try data.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                var written = 0
                while written < raw.count {
                    let step = Darwin.write(fd, base.advanced(by: written), raw.count - written)
                    guard step >= 0 else {
                        throw CocoaError(.fileWriteUnknown)
                    }
                    written += step
                }
            }
            _ = Darwin.fsync(fd)
            try files.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
        }
    }

    public static func load(at url: URL) throws -> [SelfRewriteLineageEntry] {
        let text = try String(contentsOf: url, encoding: .utf8)
        let decoder = JSONDecoder()
        return try text.split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .map { try decoder.decode(SelfRewriteLineageEntry.self, from: Data($0.utf8)) }
    }
}

public struct SelfEditProgressUpdate: Sendable, Codable, Equatable {
    public let turnCount: Int
    public let budget: SelfRewriteBudget
    public let phase: EditSessionPhase
    public let savedAdapterPath: String?

    public init(
        turnCount: Int,
        budget: SelfRewriteBudget,
        phase: EditSessionPhase,
        savedAdapterPath: String?
    ) {
        self.turnCount = turnCount
        self.budget = budget
        self.phase = phase
        self.savedAdapterPath = savedAdapterPath
    }
}

public enum SelfRewriteGraderKind: String, Sendable, Codable, Equatable, CaseIterable {
    case math
    case translation
}

public struct SelfEditRunRequest: Sendable {
    public let sessionId: String
    public let split: PairedDatasetSplit
    public let taskMode: SelfRewriteTaskMode
    public let scope: EditTargetScope
    public var maxAlpha: Float? = nil
    public let budget: SelfRewriteBudget
    public let transcriptURL: URL
    public var outputDirectory: URL? = nil
    public var lineageURL: URL? = nil
    public var baseAdapterPaths: [String] = []
    public var gateRequest: GateRequest? = nil
    public var seeds: [UInt64] = [42]
    public var maxEvalTokens: Int = 512
    public var maxEditorTokens: Int = 1024
    public var editorThinking: Bool = false
    public var startingDiagnosisCount: Int = 0
    public var grader: SelfRewriteGraderKind = .math
    public var editorName: String = "local"
    public var allowCloudEditor: Bool = false

    public init(
        sessionId: String,
        split: PairedDatasetSplit,
        taskMode: SelfRewriteTaskMode,
        scope: EditTargetScope,
        budget: SelfRewriteBudget,
        transcriptURL: URL
    ) {
        self.sessionId = sessionId
        self.split = split
        self.taskMode = taskMode
        self.scope = scope
        self.budget = budget
        self.transcriptURL = transcriptURL
    }
}

public struct SelfEditRunOutcome: Sendable, Codable, Equatable {
    public let sessionId: String
    public let phase: EditSessionPhase
    public let turnCount: Int
    public let budget: SelfRewriteBudget
    public var savedAdapterPath: String? = nil
    public var submittedOpsCount: Int = 0
    public let originalFingerprintVerified: Bool

    public init(
        sessionId: String,
        phase: EditSessionPhase,
        turnCount: Int,
        budget: SelfRewriteBudget,
        originalFingerprintVerified: Bool
    ) {
        self.sessionId = sessionId
        self.phase = phase
        self.turnCount = turnCount
        self.budget = budget
        self.originalFingerprintVerified = originalFingerprintVerified
    }
}

public struct SelfEditSessionStoreCore: Sendable, Equatable {
    public struct Entry: Sendable, Equatable {
        public var record: SelfEditSessionRecord
        public var epoch: UInt64

        public init(record: SelfEditSessionRecord, epoch: UInt64) {
            self.record = record
            self.epoch = epoch
        }
    }

    private var entries: [String: Entry] = [:]
    private var nextEpoch: UInt64 = 0

    public init() {}

    public mutating func register(_ record: SelfEditSessionRecord) -> UInt64 {
        nextEpoch &+= 1
        entries[record.metadata.sessionId] = Entry(record: record, epoch: nextEpoch)
        return nextEpoch
    }

    @discardableResult
    public mutating func updateProgress(
        sessionId: String,
        epoch: UInt64,
        update: SelfEditProgressUpdate
    ) -> Bool {
        guard var entry = entries[sessionId],
              entry.epoch == epoch,
              !entry.record.phase.isTerminal else {
            return false
        }
        entry.record.turnCount = update.turnCount
        entry.record.budget = update.budget
        entry.record.phase = update.phase
        if let saved = update.savedAdapterPath {
            entry.record.savedAdapterPath = saved
        }
        entries[sessionId] = entry
        return true
    }

    @discardableResult
    public mutating func finish(
        sessionId: String,
        epoch: UInt64,
        phase: EditSessionPhase,
        turnCount: Int,
        budget: SelfRewriteBudget?,
        savedAdapterPath: String?
    ) -> Bool {
        guard var entry = entries[sessionId],
              entry.epoch == epoch,
              !entry.record.phase.isTerminal else {
            return false
        }
        nextEpoch &+= 1
        entry.epoch = nextEpoch
        entry.record.phase = phase
        entry.record.turnCount = turnCount
        if let budget {
            entry.record.budget = budget
        }
        if let savedAdapterPath {
            entry.record.savedAdapterPath = savedAdapterPath
        }
        entries[sessionId] = entry
        return true
    }

    @discardableResult
    public mutating func markCancelled(sessionId: String, reason: String = "cancelled") -> Bool {
        guard var entry = entries[sessionId], !entry.record.phase.isTerminal else {
            return false
        }
        nextEpoch &+= 1
        entry.epoch = nextEpoch
        entry.record.phase = .exhausted(reason: reason)
        entries[sessionId] = entry
        return true
    }

    public func isCurrent(sessionId: String, epoch: UInt64) -> Bool {
        guard let entry = entries[sessionId] else { return false }
        return entry.epoch == epoch && !entry.record.phase.isTerminal
    }

    public func record(for sessionId: String) -> SelfEditSessionRecord? {
        entries[sessionId]?.record
    }

    public func allRecords() -> [SelfEditSessionRecord] {
        entries.values
            .map(\.record)
            .sorted { $0.metadata.startedAtISO8601 > $1.metadata.startedAtISO8601 }
    }
}
