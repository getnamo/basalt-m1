import CryptoKit
import Foundation

public struct LongLoRAConfig: Sendable, Codable, Equatable {
    public static let defaultGroupSize = 256

    public var groupSize: Int
    public var unfreezeNorms: Bool
    public var unfreezeEmbeddings: Bool

    public init(
        groupSize: Int = LongLoRAConfig.defaultGroupSize,
        unfreezeNorms: Bool = true,
        unfreezeEmbeddings: Bool = false
    ) {
        self.groupSize = groupSize
        self.unfreezeNorms = unfreezeNorms
        self.unfreezeEmbeddings = unfreezeEmbeddings
    }

    public func validate(prefix: String = "longlora") throws(BasaltError) {
        guard groupSize >= 2, groupSize % 2 == 0, groupSize <= 131_072 else {
            throw .invalidRequestStructure(details: "\(prefix): longlora groupSize must be an even integer in 2...131072")
        }
    }

    public func groupLayout(seqLen: Int) -> LongLoRAGroupLayout {
        guard seqLen > 0 else {
            return LongLoRAGroupLayout(seqLen: 0, groupSize: groupSize, shiftSize: 0, usesSparseAttention: false, unshiftedGroups: [], shiftedGroups: [])
        }
        let sparse = seqLen > groupSize
        guard sparse else {
            return LongLoRAGroupLayout(
                seqLen: seqLen,
                groupSize: groupSize,
                shiftSize: 0,
                usesSparseAttention: false,
                unshiftedGroups: [0 ..< seqLen],
                shiftedGroups: [0 ..< seqLen]
            )
        }
        let shift = max(1, groupSize / 2)
        var unshifted: [Range<Int>] = []
        for start in stride(from: 0, to: seqLen, by: groupSize) {
            unshifted.append(start ..< min(seqLen, start + groupSize))
        }
        var shifted: [Range<Int>] = [0 ..< min(seqLen, shift)]
        for start in stride(from: shift, to: seqLen, by: groupSize) {
            shifted.append(start ..< min(seqLen, start + groupSize))
        }
        return LongLoRAGroupLayout(
            seqLen: seqLen,
            groupSize: groupSize,
            shiftSize: shift,
            usesSparseAttention: true,
            unshiftedGroups: unshifted,
            shiftedGroups: shifted
        )
    }

    public func parameterBudget(totalParams: Int, loraParams: Int, normParams: Int, embeddingParams: Int) -> LongLoRAParameterBudget {
        let activeNorms = unfreezeNorms ? max(0, normParams) : 0
        let activeEmbeddings = unfreezeEmbeddings ? max(0, embeddingParams) : 0
        let activeTotal = max(0, loraParams) + activeNorms + activeEmbeddings
        let denom = Float(max(1, totalParams))
        return LongLoRAParameterBudget(
            totalParams: max(0, totalParams),
            trainableLoRAParams: max(0, loraParams),
            trainableNormParams: activeNorms,
            trainableEmbeddingParams: activeEmbeddings,
            normShare: Float(activeNorms) / denom,
            embeddingShare: Float(activeEmbeddings) / denom,
            totalTrainableShare: Float(activeTotal) / denom
        )
    }
}

public struct LongLoRAGroupLayout: Sendable, Equatable {
    public let seqLen: Int
    public let groupSize: Int
    public let shiftSize: Int
    public let usesSparseAttention: Bool
    public let unshiftedGroups: [Range<Int>]
    public let shiftedGroups: [Range<Int>]
}

public struct LongLoRAParameterBudget: Sendable, Equatable {
    public let totalParams: Int
    public let trainableLoRAParams: Int
    public let trainableNormParams: Int
    public let trainableEmbeddingParams: Int
    public let normShare: Float
    public let embeddingShare: Float
    public let totalTrainableShare: Float
}

public enum PatchKVStrategy: String, Sendable, Codable, Equatable {
    case dualWoodbury = "dual_woodbury"
    case primal = "primal"
}

public struct PatchKVConfig: Sendable, Codable, Equatable {
    public static let defaultRidgeLambda: Float = 1e-3
    public static let defaultMaxChunkTokens = 4096

    public var ridgeLambda: Float
    public var patchRank: Int?
    public var maxChunkTokens: Int

    public init(
        ridgeLambda: Float = PatchKVConfig.defaultRidgeLambda,
        patchRank: Int? = nil,
        maxChunkTokens: Int = PatchKVConfig.defaultMaxChunkTokens
    ) {
        self.ridgeLambda = ridgeLambda
        self.patchRank = patchRank
        self.maxChunkTokens = maxChunkTokens
    }

    public func validate(prefix: String = "patchkv") throws(BasaltError) {
        guard ridgeLambda.isFinite, ridgeLambda > 0, ridgeLambda <= 100 else {
            throw .invalidRequestStructure(details: "\(prefix): patchkv lambda must be finite and in (0, 100]")
        }
        if let patchRank {
            guard (1 ... 512).contains(patchRank) else {
                throw .invalidRequestStructure(details: "\(prefix): patchkv rank must be in 1...512")
            }
        }
        guard (1 ... 1_048_576).contains(maxChunkTokens) else {
            throw .invalidRequestStructure(details: "\(prefix): patchkv maxChunkTokens must be in 1...1048576")
        }
    }

    public static func strategy(sampleCount: Int, inputDim: Int) -> PatchKVStrategy {
        sampleCount < inputDim ? .dualWoodbury : .primal
    }
}

public struct SharedALoRASharedKey: Hashable, Sendable {
    public let baseNamespace: String
    public let sharedAFingerprint: String
    public let tokens: [Int]

    public init(baseNamespace: String, sharedAFingerprint: String, tokens: [Int]) {
        self.baseNamespace = baseNamespace
        self.sharedAFingerprint = sharedAFingerprint
        self.tokens = tokens
    }
}

public struct SharedALoRATenantKey: Hashable, Sendable {
    public let baseNamespace: String
    public let sharedAFingerprint: String
    public let tenantID: String

    public init(baseNamespace: String, sharedAFingerprint: String, tenantID: String) {
        self.baseNamespace = baseNamespace
        self.sharedAFingerprint = sharedAFingerprint
        self.tenantID = tenantID
    }
}

public enum SharedALoRACompatibility: Sendable, Equatable {
    case exactSharedA(fingerprint: String, nonKVMatchesBase: Bool)
    case incompatible(reason: String)

    public var isCompatibleWithExactMode: Bool {
        if case .exactSharedA(_, let matchesBase) = self { return matchesBase }
        return false
    }

    public var fingerprint: String? {
        if case .exactSharedA(let fp, _) = self { return fp }
        return nil
    }
}

public struct SharedALoRACacheMetrics: Sendable, Codable, Equatable {
    public var hits: Int = 0
    public var misses: Int = 0
    public var sharedEntries: Int = 0
    public var sharedBytes: Int = 0
    public var perTenantSavedBytes: Int = 0
    public var evictions: Int = 0
    public var rejectedMismatches: Int = 0

    public init() {}
}

public struct SharedALoRACachePolicy: Sendable, Equatable {
    private struct Record: Equatable {
        let byteCost: Int
        let baseKVBytes: Int
        var lastUse: Int
        var servedTenants: Set<String>
    }

    public private(set) var byteBudget: Int
    private var records: [SharedALoRASharedKey: Record] = [:]
    private var clock: Int = 0
    public private(set) var metrics = SharedALoRACacheMetrics()

    public init(byteBudget: Int = 512 << 20) {
        self.byteBudget = max(0, byteBudget)
    }

    @discardableResult
    public mutating func rebudget(_ newBudget: Int) -> [SharedALoRASharedKey] {
        byteBudget = max(0, newBudget)
        return evictIfNeeded()
    }

    public mutating func recordMiss() {
        metrics.misses += 1
    }

    public mutating func recordMismatch() {
        metrics.rejectedMismatches += 1
    }

    @discardableResult
    public mutating func registerShared(key: SharedALoRASharedKey, byteCost: Int, baseKVBytes: Int) -> [SharedALoRASharedKey] {
        let clampedCost = max(0, byteCost)
        let clampedBaseKV = max(0, baseKVBytes)
        guard clampedCost <= byteBudget else { return [] }
        if let existing = records[key] {
            metrics.sharedBytes -= existing.byteCost
            records[key] = Record(byteCost: clampedCost, baseKVBytes: clampedBaseKV, lastUse: tick(), servedTenants: existing.servedTenants)
            metrics.sharedBytes += clampedCost
        } else {
            records[key] = Record(byteCost: clampedCost, baseKVBytes: clampedBaseKV, lastUse: tick(), servedTenants: [])
            metrics.sharedBytes += clampedCost
            metrics.sharedEntries = records.count
        }
        return evictIfNeeded()
    }

    public mutating func lookup(sharedKey: SharedALoRASharedKey, tenant: SharedALoRATenantKey) throws(BasaltError) -> Bool {
        guard tenant.baseNamespace == sharedKey.baseNamespace,
              tenant.sharedAFingerprint == sharedKey.sharedAFingerprint else {
            metrics.rejectedMismatches += 1
            throw .invalidRequestStructure(details: "shared-a kv: namespace or shared-A fingerprint mismatch for tenant \(tenant.tenantID)")
        }
        guard var record = records[sharedKey] else {
            metrics.misses += 1
            return false
        }
        metrics.hits += 1
        record.lastUse = tick()
        if !record.servedTenants.insert(tenant.tenantID).inserted {
            record.lastUse = clock
        } else if record.servedTenants.count > 1 {
            metrics.perTenantSavedBytes += record.baseKVBytes
        }
        records[sharedKey] = record
        return true
    }

    public mutating func recordEvictCandidates() -> [SharedALoRASharedKey] {
        evictIfNeeded()
    }

    @discardableResult
    private mutating func evictIfNeeded() -> [SharedALoRASharedKey] {
        var evicted: [SharedALoRASharedKey] = []
        while metrics.sharedBytes > byteBudget,
              let oldest = records.min(by: { $0.value.lastUse < $1.value.lastUse }) {
            records.removeValue(forKey: oldest.key)
            metrics.sharedBytes -= oldest.value.byteCost
            metrics.evictions += 1
            evicted.append(oldest.key)
        }
        metrics.sharedEntries = records.count
        return evicted
    }

    private mutating func tick() -> Int {
        clock += 1
        return clock
    }
}

public struct PEFTKVCoDesignConfig: Sendable, Codable, Equatable {
    public var sharedALoRAKV: Bool
    public var sharedALoRAApprox: Bool
    public var patchKV: PatchKVConfig?
    public var longLoRA: LongLoRAConfig?

    public init(
        sharedALoRAKV: Bool = false,
        sharedALoRAApprox: Bool = false,
        patchKV: PatchKVConfig? = nil,
        longLoRA: LongLoRAConfig? = nil
    ) {
        self.sharedALoRAKV = sharedALoRAKV
        self.sharedALoRAApprox = sharedALoRAApprox
        self.patchKV = patchKV
        self.longLoRA = longLoRA
    }

    public func validate(prefix: String = "co-design") throws(BasaltError) {
        if let patchKV { try patchKV.validate(prefix: prefix) }
        if let longLoRA { try longLoRA.validate(prefix: prefix) }
    }
}

public enum PEFTKVCoDesignDigest {
    public static func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}
