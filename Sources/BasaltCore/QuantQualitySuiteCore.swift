import CryptoKit
import Darwin
import Foundation

public struct QuantQualityPromptTurn: Codable, Sendable, Equatable {
    public var role: String
    public var content: String

    public init(role: String, content: String) {
        self.role = role
        self.content = content
    }
}

public struct QuantQualityPrompt: Codable, Sendable, Equatable {
    public var id: String
    public var category: String
    public var turns: [QuantQualityPromptTurn]

    public init(id: String, category: String, turns: [QuantQualityPromptTurn]) {
        self.id = id
        self.category = category
        self.turns = turns
    }

    public var renderedTranscript: String {
        turns.map { "\($0.role): \($0.content)" }.joined(separator: "\n")
    }
}

public struct QuantQualityPromptSet: Codable, Sendable, Equatable {
    public var version: String
    public var prompts: [QuantQualityPrompt]

    public init(version: String, prompts: [QuantQualityPrompt]) {
        self.version = version
        self.prompts = prompts
    }

    public func validate() throws(BasaltError) {
        guard !version.isEmpty, !prompts.isEmpty else {
            throw .invalidRequestStructure(details: "quality prompt set requires non-empty version and prompts")
        }
        var seen: Set<String> = []
        for prompt in prompts {
            guard !prompt.id.isEmpty, !prompt.category.isEmpty, !prompt.turns.isEmpty else {
                throw .invalidRequestStructure(details: "quality prompt '\(prompt.id)' requires non-empty id, category, and turns")
            }
            guard seen.insert(prompt.id).inserted else {
                throw .invalidRequestStructure(details: "quality prompt set has duplicate id '\(prompt.id)'")
            }
            if prompt.turns.contains(where: { $0.role.isEmpty || $0.content.isEmpty }) {
                throw .invalidRequestStructure(details: "quality prompt '\(prompt.id)' contains an empty turn")
            }
        }
    }

    public func canonicalSHA256() -> String {
        var hasher = SHA256()
        Self.feedString(version, into: &hasher)
        Self.feedUInt32(UInt32(prompts.count), into: &hasher)
        for prompt in prompts {
            Self.feedString(prompt.id, into: &hasher)
            Self.feedString(prompt.category, into: &hasher)
            Self.feedUInt32(UInt32(prompt.turns.count), into: &hasher)
            for turn in prompt.turns {
                Self.feedString(turn.role, into: &hasher)
                Self.feedString(turn.content, into: &hasher)
            }
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    public static func load(from url: URL) throws(BasaltError) -> QuantQualityPromptSet {
        let data = try QuantQualityReferenceIO.readRegularFile(at: url, label: "quality prompt set")
        let decoded: QuantQualityPromptSet
        do {
            decoded = try JSONDecoder().decode(QuantQualityPromptSet.self, from: data)
        } catch {
            throw .invalidRequestStructure(details: "quality prompt set \(url.lastPathComponent): \(error.localizedDescription)")
        }
        try decoded.validate()
        return decoded
    }

    public static func defaultURL(searchRoot: URL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)) -> URL? {
        var current = searchRoot.standardizedFileURL
        for _ in 0 ..< 8 {
            let candidate = current.appending(path: "benchmarks/quality/prompts.v1.json")
            if FileManager.default.fileExists(atPath: candidate.path) { return candidate }
            let parent = current.deletingLastPathComponent()
            if parent.path == current.path { break }
            current = parent
        }
        return nil
    }

    private static func feedUInt32(_ value: UInt32, into hasher: inout SHA256) {
        var little = value.littleEndian
        withUnsafeBytes(of: &little) { hasher.update(bufferPointer: $0) }
    }

    private static func feedString(_ text: String, into hasher: inout SHA256) {
        let bytes = Array(text.utf8)
        feedUInt32(UInt32(bytes.count), into: &hasher)
        hasher.update(data: Data(bytes))
    }
}

public enum QuantQualityReferenceFormat: String, Codable, Sendable, CaseIterable {
    case binary
    case json
}

public struct QuantQualityReferenceHeader: Codable, Sendable, Equatable {
    public static let currentFormatVersion: UInt16 = 1

    public var formatVersion: UInt16
    public var modelID: String
    public var revision: String
    public var tokenizerSHA256: String
    public var promptSetSHA256: String
    public var topK: Int
    public var bosPrepended: Bool
    public var createdAtISO8601: String

    public init(
        modelID: String,
        revision: String,
        tokenizerSHA256: String,
        promptSetSHA256: String,
        topK: Int,
        bosPrepended: Bool = true
    ) {
        self.formatVersion = Self.currentFormatVersion
        self.modelID = modelID
        self.revision = revision
        self.tokenizerSHA256 = tokenizerSHA256
        self.promptSetSHA256 = promptSetSHA256
        self.topK = topK
        self.bosPrepended = bosPrepended
        self.createdAtISO8601 = ISO8601DateFormatter().string(from: Date())
    }

    public func validate() throws(BasaltError) {
        guard formatVersion == Self.currentFormatVersion else {
            throw .invalidRequestStructure(details: "unsupported quality reference format version \(formatVersion)")
        }
        guard !modelID.isEmpty, !revision.isEmpty, !tokenizerSHA256.isEmpty, !promptSetSHA256.isEmpty else {
            throw .invalidRequestStructure(details: "quality reference header requires modelID, revision, tokenizerSHA256, and promptSetSHA256")
        }
        guard topK >= 1, topK <= 1024 else {
            throw .invalidRequestStructure(details: "quality reference topK \(topK) must be in 1...1024")
        }
    }
}

public struct QuantQualityDistribution: Codable, Sendable, Equatable {
    public var topKTokenIDs: [[Int32]]
    public var topKLogProbs: [[Float]]
    public var targetLogProbs: [Float]

    public init(topKTokenIDs: [[Int32]], topKLogProbs: [[Float]], targetLogProbs: [Float]) {
        self.topKTokenIDs = topKTokenIDs
        self.topKLogProbs = topKLogProbs
        self.targetLogProbs = targetLogProbs
    }
}

public struct QuantQualityReferenceSample: Codable, Sendable, Equatable {
    public var id: String
    public var category: String
    public var promptTokens: [Int32]
    public var continuationTokens: [Int32]
    public var topKTokenIDs: [[Int32]]
    public var topKLogProbs: [[Float]]
    public var targetLogProbs: [Float]

    public init(
        id: String,
        category: String,
        promptTokens: [Int32],
        continuationTokens: [Int32],
        distribution: QuantQualityDistribution
    ) {
        self.id = id
        self.category = category
        self.promptTokens = promptTokens
        self.continuationTokens = continuationTokens
        self.topKTokenIDs = distribution.topKTokenIDs
        self.topKLogProbs = distribution.topKLogProbs
        self.targetLogProbs = distribution.targetLogProbs
    }

    public var maxTokenID: Int {
        let promptMax = promptTokens.max().map(Int.init) ?? 0
        let contMax = continuationTokens.max().map(Int.init) ?? 0
        let topMax = topKTokenIDs.compactMap { $0.max() }.max().map(Int.init) ?? 0
        return max(promptMax, contMax, topMax)
    }

    public func validate(expectedTopK: Int) throws(BasaltError) {
        let count = continuationTokens.count
        guard !id.isEmpty, !category.isEmpty, !promptTokens.isEmpty, count > 0 else {
            throw .invalidRequestStructure(details: "quality reference sample '\(id)' requires non-empty id, category, promptTokens, and continuationTokens")
        }
        guard topKTokenIDs.count == count, topKLogProbs.count == count, targetLogProbs.count == count else {
            throw .invalidRequestStructure(details: "quality reference sample '\(id)' position count mismatch")
        }
        guard promptTokens.allSatisfy({ $0 >= 0 }), continuationTokens.allSatisfy({ $0 >= 0 }) else {
            throw .invalidRequestStructure(details: "quality reference sample '\(id)' has negative token ids")
        }
        for idx in 0 ..< count {
            try validatePosition(idx, expectedTopK: expectedTopK)
        }
    }

    private func validatePosition(_ idx: Int, expectedTopK: Int) throws(BasaltError) {
        guard topKTokenIDs[idx].count == expectedTopK, topKLogProbs[idx].count == expectedTopK else {
            throw .invalidRequestStructure(details: "quality reference sample '\(id)' position \(idx) topK mismatch")
        }
        guard topKTokenIDs[idx].allSatisfy({ $0 >= 0 }) else {
            throw .invalidRequestStructure(details: "quality reference sample '\(id)' position \(idx) negative top-k id")
        }
        let targetLP = targetLogProbs[idx]
        guard targetLP.isFinite, targetLP <= 1e-4, topKLogProbs[idx].allSatisfy({ $0.isFinite && $0 <= 1e-4 }) else {
            throw .invalidRequestStructure(details: "quality reference sample '\(id)' position \(idx) invalid log-prob")
        }
    }
}

public struct QuantQualityReferenceArtifact: Codable, Sendable, Equatable {
    public var header: QuantQualityReferenceHeader
    public var samples: [QuantQualityReferenceSample]

    public init(header: QuantQualityReferenceHeader, samples: [QuantQualityReferenceSample]) {
        self.header = header
        self.samples = samples
    }

    public func validate() throws(BasaltError) {
        try header.validate()
        guard !samples.isEmpty else {
            throw .invalidRequestStructure(details: "quality reference artifact requires at least one sample")
        }
        for sample in samples {
            try sample.validate(expectedTopK: header.topK)
        }
    }
}

public enum QuantQualityReferenceIO {
    static let maxFileBytes = 512 * 1024 * 1024

    public static func readRegularFile(at url: URL, label: String) throws(BasaltError) -> Data {
        let resolved = url.resolvingSymlinksInPath()
        let attributes: [FileAttributeKey: Any]
        do {
            attributes = try FileManager.default.attributesOfItem(atPath: resolved.path)
        } catch {
            throw .invalidRequestStructure(details: "\(label) \(url.path): \(error.localizedDescription)")
        }
        if let fileType = attributes[.type] as? FileAttributeType, fileType != .typeRegular {
            throw .invalidRequestStructure(details: "\(label) \(url.path) must be a regular file")
        }
        if let size = attributes[.size] as? NSNumber, size.intValue > maxFileBytes {
            throw .invalidRequestStructure(details: "\(label) \(url.path) exceeds maximum size \(maxFileBytes) bytes")
        }
        do {
            return try Data(contentsOf: resolved)
        } catch {
            throw .invalidRequestStructure(details: "\(label) \(url.path): \(error.localizedDescription)")
        }
    }

    public static func writeOwnerOnly(_ data: Data, to url: URL) throws(BasaltError) {
        let dir = url.deletingLastPathComponent()
        if !FileManager.default.fileExists(atPath: dir.path) {
            do {
                try FileManager.default.createDirectory(
                    at: dir,
                    withIntermediateDirectories: true,
                    attributes: [.posixPermissions: 0o700]
                )
            } catch {
                throw .inferenceError("failed to create directory \(dir.path): \(error.localizedDescription)")
            }
        }
        let tempURL = dir.appending(path: ".\(url.lastPathComponent).\(UUID().uuidString).tmp")
        let fd = Darwin.open(tempURL.path, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0o600)
        guard fd >= 0 else {
            throw .inferenceError("failed to create \(url.path): errno \(errno)")
        }
        if let error = writeAll(data, to: fd, tempPath: tempURL.path, targetPath: url.path) {
            throw error
        }
    }

    private static func writeAll(_ data: Data, to fd: Int32, tempPath: String, targetPath: String) -> BasaltError? {
        func fail(_ message: String) -> BasaltError {
            _ = Darwin.unlink(tempPath)
            return .inferenceError(message)
        }
        var writeErr: Int32? = nil
        data.withUnsafeBytes { rawBuffer in
            guard let base = rawBuffer.baseAddress else { return }
            var total = 0
            while total < rawBuffer.count {
                let wrote = Darwin.write(fd, base.advanced(by: total), rawBuffer.count - total)
                if wrote < 0 {
                    if errno == EINTR { continue }
                    writeErr = errno
                    return
                }
                total += wrote
            }
        }
        let chmodOK = Darwin.fchmod(fd, 0o600) == 0
        let syncOK = Darwin.fsync(fd) == 0
        let closeOK = Darwin.close(fd) == 0
        if let code = writeErr { return fail("failed writing \(targetPath): errno \(code)") }
        guard chmodOK, syncOK, closeOK else { return fail("failed finalizing \(targetPath): errno \(errno)") }
        guard Darwin.rename(tempPath, targetPath) == 0 else { return fail("failed moving \(targetPath): errno \(errno)") }
        return nil
    }
}
