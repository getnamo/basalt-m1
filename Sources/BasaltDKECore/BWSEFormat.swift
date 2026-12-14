import BasaltCore
import CryptoKit
import Foundation

extension TargetBoundaryPolicy {
    public func formatTarget(_ targetText: String, calibrationPrompts: [String]) -> String {
        let preceded = calibrationPrompts.first?.last?.isWhitespace == true
        return formatTarget(targetText, precededByWhitespace: preceded)
    }

    public func formatTarget(_ targetText: String, precededByWhitespace: Bool) -> String {
        guard !targetText.isEmpty else { return "" }
        switch self {
        case .exact:
            return targetText
        case .leadingSpace:
            return targetText.first?.isWhitespace == true ? targetText : (" " + targetText)
        case .autoSpace:
            if precededByWhitespace {
                return targetText.first == " " ? String(targetText.dropFirst()) : targetText
            }
            if targetText.first?.isWhitespace == true || Self.isClosingPunctuation(targetText.first) {
                return targetText
            }
            return " " + targetText
        }
    }

    private static func isClosingPunctuation(_ character: Character?) -> Bool {
        guard let character else { return false }
        return [",", ".", ";", ":", "!", "?", ")", "]", "}", "'", "\""].contains(character)
    }
}

public enum BWSEError: LocalizedError, Equatable, Sendable {
    case truncatedFile(expected: Int, actual: Int)
    case badMagic
    case unsupportedVersion(UInt32)
    case invalidDimensions(layer: Int, hiddenDim: Int, projectedDim: Int, ruleCount: Int)
    case misalignedOffset(section: String, offset: Int)
    case invalidBounds(section: String)
    case headerCRCMismatch(expected: UInt32, actual: UInt32)
    case payloadCRCMismatch(expected: UInt32, actual: UInt32)
    case payloadSHA256Mismatch
    case invalidMetadata(String)
    case integerOverflow

    public var errorDescription: String? {
        switch self {
        case .truncatedFile(let expected, let actual):
            "BWSE file is truncated: expected at least \(expected) bytes, got \(actual)."
        case .badMagic:
            "Invalid .bwse magic header (expected BWSE\\0\\0\\0\\1)."
        case .unsupportedVersion(let version):
            "Unsupported .bwse format version \(version)."
        case .invalidDimensions(let layer, let d, let dp, let count):
            "Invalid .bwse dimensions (layer=\(layer), d=\(d), d_p=\(dp), rules=\(count))."
        case .misalignedOffset(let section, let offset):
            "BWSE section '\(section)' offset \(offset) is not aligned to \(BWSEFormat.pageAlignment) bytes."
        case .invalidBounds(let section):
            "BWSE section '\(section)' has invalid byte range or mismatched size."
        case .headerCRCMismatch(let expected, let actual):
            String(format: ".bwse header CRC32C mismatch (expected 0x%08X, got 0x%08X).", expected, actual)
        case .payloadCRCMismatch(let expected, let actual):
            String(format: ".bwse payload CRC32C mismatch (expected 0x%08X, got 0x%08X).", expected, actual)
        case .payloadSHA256Mismatch:
            ".bwse payload SHA-256 verification failed."
        case .invalidMetadata(let detail):
            ".bwse metadata is invalid: \(detail)"
        case .integerOverflow:
            ".bwse size calculation overflowed."
        }
    }
}

public struct BWSECacheKey: Codable, Equatable, Hashable, Sendable {
    public let modelFP: String
    public let overlayFP: String
    public let tokSHA256: String
    public let calibSHA256: String
    public let layer: Int
    public let projectedDim: Int

    public init(
        modelFP: String,
        overlayFP: String,
        tokSHA256: String,
        calibSHA256: String,
        layer: Int,
        projectedDim: Int
    ) {
        self.modelFP = modelFP
        self.overlayFP = overlayFP
        self.tokSHA256 = tokSHA256
        self.calibSHA256 = calibSHA256
        self.layer = layer
        self.projectedDim = projectedDim
    }

    enum CodingKeys: String, CodingKey {
        case modelFP
        case overlayFP
        case tokSHA256
        case calibSHA256
        case layer
        case projectedDim = "d_p"
    }

    public var summary: String {
        "\(modelFP.prefix(8)):\(overlayFP.prefix(8)):\(tokSHA256.prefix(8)):\(calibSHA256.prefix(8)):L\(layer):dp\(projectedDim)"
    }
}

public struct BWSEHeaderMetadata: Codable, Equatable, Sendable {
    public let cacheKey: BWSECacheKey?
    public let overlayFP: String
    public let defaultPrecedence: OverlayPrecedence
    public let hasCompiledPayloads: Bool

    public init(
        cacheKey: BWSECacheKey?,
        overlayFP: String,
        defaultPrecedence: OverlayPrecedence,
        hasCompiledPayloads: Bool
    ) {
        self.cacheKey = cacheKey
        self.overlayFP = overlayFP
        self.defaultPrecedence = defaultPrecedence
        self.hasCompiledPayloads = hasCompiledPayloads
    }
}

public struct BWSEShape: Equatable, Sendable {
    public let layer: Int
    public let hiddenDim: Int
    public let projectedDim: Int

    public init(layer: Int, hiddenDim: Int, projectedDim: Int) {
        self.layer = layer
        self.hiddenDim = hiddenDim
        self.projectedDim = projectedDim
    }
}

public struct BWSECompiledPayloads: Equatable, Sendable {
    public let shape: BWSEShape
    public let keysFP16Bits: [UInt16]
    public let thresholds: [Float]
    public let anchorCounts: [UInt32]
    public let targetTokenCounts: [UInt32]
    public let targetTokens: [Int32]

    public var layer: Int { shape.layer }
    public var hiddenDim: Int { shape.hiddenDim }
    public var projectedDim: Int { shape.projectedDim }
    public var ruleCount: Int { targetTokenCounts.count }
    public var totalAnchorCount: Int { thresholds.count }
    public var hasMultiAnchors: Bool { anchorCounts.contains { $0 != 1 } }

    public init(
        shape: BWSEShape,
        keysFP16Bits: [UInt16],
        thresholds: [Float],
        anchorCounts: [UInt32]? = nil,
        targetTokenCounts: [UInt32],
        targetTokens: [Int32]
    ) throws(BWSEError) {
        let ruleCount = targetTokenCounts.count
        let resolvedAnchors = anchorCounts ?? [UInt32](repeating: 1, count: ruleCount)
        guard shape.layer >= 0, shape.hiddenDim > 0, shape.projectedDim > 0, shape.projectedDim <= shape.hiddenDim else {
            throw .invalidDimensions(
                layer: shape.layer,
                hiddenDim: shape.hiddenDim,
                projectedDim: shape.projectedDim,
                ruleCount: ruleCount)
        }
        guard resolvedAnchors.count == ruleCount else {
            throw .invalidBounds(section: "anchorCounts")
        }
        let totalAnchors = try Self.checkedSum(resolvedAnchors)
        guard thresholds.count == totalAnchors else {
            throw .invalidBounds(section: "thresholds")
        }
        let (expectedKeys, keyOverflow) = totalAnchors.multipliedReportingOverflow(by: shape.projectedDim)
        guard !keyOverflow else { throw .integerOverflow }
        guard keysFP16Bits.count == expectedKeys else {
            throw .invalidBounds(section: "keys")
        }
        let totalTokens = try Self.checkedSum(targetTokenCounts)
        guard targetTokens.count == totalTokens else {
            throw .invalidBounds(section: "targetTokens")
        }
        self.shape = shape
        self.keysFP16Bits = keysFP16Bits
        self.thresholds = thresholds
        self.anchorCounts = resolvedAnchors
        self.targetTokenCounts = targetTokenCounts
        self.targetTokens = targetTokens
    }

    private static func checkedSum(_ counts: [UInt32]) throws(BWSEError) -> Int {
        var total = 0
        for count in counts {
            let (next, overflow) = total.addingReportingOverflow(Int(count))
            guard !overflow else { throw .integerOverflow }
            total = next
        }
        return total
    }

    public func compiledRules(
        for rules: [FactEditRule],
        precedence: OverlayPrecedence
    ) -> [(compiled: CompiledFactRule, keyBits: ArraySlice<UInt16>)] {
        var result: [(CompiledFactRule, ArraySlice<UInt16>)] = []
        result.reserveCapacity(rules.count)
        var tokenOffset = 0
        var anchorOffset = 0
        for (idx, rule) in rules.enumerated() {
            let count = idx < targetTokenCounts.count ? Int(targetTokenCounts[idx]) : 0
            let nextTokenOffset = min(targetTokens.count, tokenOffset + count)
            let tokens = Array(targetTokens[tokenOffset ..< nextTokenOffset])
            tokenOffset = nextTokenOffset

            let anchors = idx < anchorCounts.count ? Int(anchorCounts[idx]) : 0
            let nextAnchorOffset = min(thresholds.count, anchorOffset + anchors)
            let ruleThresholds = Array(thresholds[anchorOffset ..< nextAnchorOffset])
            let keyStart = anchorOffset * projectedDim
            let keyEnd = min(keysFP16Bits.count, nextAnchorOffset * projectedDim)
            anchorOffset = nextAnchorOffset

            let primaryThreshold = ruleThresholds.first ?? 0
            let entry = CompiledFactRule(
                rule: rule,
                targetTokens: tokens,
                threshold: primaryThreshold,
                anchorThresholds: ruleThresholds,
                precedence: precedence)
            result.append((entry, keysFP16Bits[keyStart ..< keyEnd]))
        }
        return result
    }
}

public struct BWSEHeader: Equatable, Sendable {
    public let version: UInt32
    public let flags: UInt32
    public let layer: Int
    public let hiddenDim: Int
    public let projectedDim: Int
    public let ruleCount: Int
    public let totalAnchorCount: Int
    public let rulesRange: Range<Int>
    public let keysRange: Range<Int>
    public let thresholdsRange: Range<Int>
    public let targetCountsRange: Range<Int>
    public let targetTokensRange: Range<Int>
    public let anchorCountsRange: Range<Int>
    public let metaRange: Range<Int>
    public let payloadCRC32C: UInt32
    public let headerCRC32C: UInt32
    public let payloadSHA256: Data
    public let metadata: BWSEHeaderMetadata
}

public struct BWSEArtifact: Equatable, Sendable {
    public let rules: [FactEditRule]
    public let defaultPrecedence: OverlayPrecedence
    public let overlayFP: String
    public let cacheKey: BWSECacheKey?
    public let compiled: BWSECompiledPayloads?

    public init(
        rules: [FactEditRule],
        defaultPrecedence: OverlayPrecedence = .base,
        cacheKey: BWSECacheKey? = nil,
        compiled: BWSECompiledPayloads? = nil
    ) throws(BWSEError) {
        if let compiled {
            guard compiled.ruleCount == rules.count else {
                throw .invalidBounds(section: "targetCounts")
            }
        }
        let fp = try Self.computeOverlayFingerprint(for: rules)
        if let cacheKey, cacheKey.overlayFP != fp {
            throw .invalidMetadata("cacheKey.overlayFP \(cacheKey.overlayFP) mismatches computed \(fp)")
        }
        self.rules = rules
        self.defaultPrecedence = defaultPrecedence
        self.overlayFP = fp
        self.cacheKey = cacheKey
        self.compiled = compiled
    }

    public static func computeOverlayFingerprint(for rules: [FactEditRule]) throws(BWSEError) -> String {
        let data: Data
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            data = try encoder.encode(rules)
        } catch {
            throw .invalidMetadata(error.localizedDescription)
        }
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    public func cacheHit(
        modelFP: String,
        tokSHA256: String,
        calibSHA256: String,
        layer: Int,
        projectedDim: Int
    ) -> Bool {
        guard let cacheKey, let compiled else { return false }
        return cacheKey.modelFP == modelFP
            && cacheKey.overlayFP == overlayFP
            && cacheKey.tokSHA256 == tokSHA256
            && cacheKey.calibSHA256 == calibSHA256
            && cacheKey.layer == layer
            && cacheKey.projectedDim == projectedDim
            && compiled.layer == layer
            && compiled.projectedDim == projectedDim
            && compiled.ruleCount == rules.count
    }

    public func withUncompiledRule(_ rule: FactEditRule) throws(BWSEError) -> BWSEArtifact {
        var next = rules
        next.append(rule)
        return try BWSEArtifact(rules: next, defaultPrecedence: defaultPrecedence, cacheKey: nil, compiled: nil)
    }

    public func withCompiledRule(
        _ rule: FactEditRule,
        keyBits: [UInt16],
        threshold: Float,
        targetTokens: [Int32],
        cacheKey newCacheKey: BWSECacheKey
    ) throws(BWSEError) -> BWSEArtifact {
        try withCompiledRule(
            rule,
            keyBits: keyBits,
            thresholds: [threshold],
            targetTokens: targetTokens,
            cacheKey: newCacheKey)
    }

    public func withCompiledRule(
        _ rule: FactEditRule,
        keyBits: [UInt16],
        thresholds newThresholds: [Float],
        targetTokens: [Int32],
        cacheKey newCacheKey: BWSECacheKey
    ) throws(BWSEError) -> BWSEArtifact {
        guard let existing = compiled,
              existing.layer == newCacheKey.layer,
              existing.projectedDim == newCacheKey.projectedDim,
              keyBits.count == newThresholds.count * existing.projectedDim else {
            throw .invalidBounds(section: "compiled")
        }
        var nextRules = rules
        nextRules.append(rule)
        let fp = try Self.computeOverlayFingerprint(for: nextRules)
        let adjustedKey = BWSECacheKey(
            modelFP: newCacheKey.modelFP,
            overlayFP: fp,
            tokSHA256: newCacheKey.tokSHA256,
            calibSHA256: newCacheKey.calibSHA256,
            layer: newCacheKey.layer,
            projectedDim: newCacheKey.projectedDim)
        let nextPayloads = try BWSECompiledPayloads(
            shape: BWSEShape(layer: existing.layer, hiddenDim: existing.hiddenDim, projectedDim: existing.projectedDim),
            keysFP16Bits: existing.keysFP16Bits + keyBits,
            thresholds: existing.thresholds + newThresholds,
            anchorCounts: existing.anchorCounts + [UInt32(newThresholds.count)],
            targetTokenCounts: existing.targetTokenCounts + [UInt32(targetTokens.count)],
            targetTokens: existing.targetTokens + targetTokens)
        return try BWSEArtifact(
            rules: nextRules,
            defaultPrecedence: defaultPrecedence,
            cacheKey: adjustedKey,
            compiled: nextPayloads)
    }
}
