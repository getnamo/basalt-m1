import Foundation

public struct PHOTONLevelSchedule: Sendable, Equatable, Hashable {
    public let level: Int
    public let chunkFactor: Int
    public let conditioningLength: Int
    public let cumulativeFactor: Int
    public let completeUnits: Int
    public let childCompleteUnits: Int
    public let remainderUnits: Int

    public var hasPartialChunk: Bool { remainderUnits > 0 }
}

public struct PHOTONPromptSchedule: Sendable, Equatable, Hashable {
    public let tokenCount: Int
    public let metaContextFactor: Int
    public let completeMetaContexts: Int
    public let alignedPrefixTokens: Int
    public let trailingRemainderTokens: Int
    public let levelSchedules: [PHOTONLevelSchedule]

    public var isExactlyDivisible: Bool { trailingRemainderTokens == 0 }
}

public struct PHOTONStepTransition: Sendable, Equatable, Hashable {
    public let processedTokenCount: Int
    public let topCompletedLevel: Int?
    public let metaContextIndex: Int
    public let positionInMetaContext: Int
}

public struct PHOTONKVFootprintEstimate: Sendable, Equatable {
    public let tokens: Int
    public let metaContextFactor: Int
    public let hierGenGlobalPositions: Int
    public let recGenGlobalPositions: Int
    public let localDecoderWindowPositions: Int
    public let hierGenGlobalBytes: Int64
    public let recGenGlobalBytes: Int64
    public let localDecoderBytes: Int64
    public let remainderScratchBytes: Int64
    public let hierGenTotalBytes: Int64
    public let recGenTotalBytes: Int64
    public let flatPerModuleBytes: Int64
    public let matchedParameterFlatBytes: Int64
    public let hierGenGlobalReadUnits: Double
    public let recGenGlobalReadUnits: Double
    public let localDecoderReadUnits: Double

    public init(
        _ config: PHOTONConfiguration,
        tokens: TokenCount,
        bytesPerElement: Double = KVCacheGeometry.activationBytes
    ) {
        let t = Swift.max(0, tokens.rawValue)
        let elemBytes = bytesPerElement.isFinite && bytesPerElement > 0
            ? bytesPerElement
            : KVCacheGeometry.activationBytes
        let kvBytesPerUnit = KVCacheGeometry.kvBytesPerToken(
            layers: config.numLayers,
            kvHeads: config.numKVHeads,
            headDim: config.headDim,
            bytesPerElement: elemBytes
        )
        let stats = Self.accumulateStats(config, tokens: t, elemBytes: elemBytes)
        self.tokens = t
        self.metaContextFactor = stats.cumulativeMetaFactor
        self.hierGenGlobalPositions = stats.hierPositions
        self.recGenGlobalPositions = stats.topPositions
        self.localDecoderWindowPositions = stats.windowPositions
        self.hierGenGlobalBytes = Int64((Double(stats.hierPositions) * kvBytesPerUnit).rounded())
        self.recGenGlobalBytes = Int64((Double(stats.topPositions) * kvBytesPerUnit).rounded())
        self.localDecoderBytes = Int64((Double(stats.windowPositions) * kvBytesPerUnit).rounded())
        self.remainderScratchBytes = stats.scratchBytes
        self.hierGenTotalBytes = hierGenGlobalBytes + localDecoderBytes + remainderScratchBytes
        self.recGenTotalBytes = recGenGlobalBytes + localDecoderBytes + remainderScratchBytes
        self.flatPerModuleBytes = Int64((Double(t) * kvBytesPerUnit).rounded())
        self.matchedParameterFlatBytes = Int64((Double(2 * config.levels * t) * kvBytesPerUnit).rounded())
        self.hierGenGlobalReadUnits = stats.hierReadUnits
        self.recGenGlobalReadUnits = stats.topReadUnits
        self.localDecoderReadUnits = stats.localReadUnits
    }

    public var recGenVsFlatPerModuleRatio: Double {
        Double(flatPerModuleBytes) / Double(Swift.max(Int64(1), recGenTotalBytes))
    }

    public var recGenGlobalRatio: Double {
        Double(flatPerModuleBytes) / Double(Swift.max(Int64(1), recGenGlobalBytes))
    }

    public var hierGenVsRecGenRatio: Double {
        Double(hierGenTotalBytes) / Double(Swift.max(Int64(1), recGenTotalBytes))
    }

    public func activeBytes(for mode: PHOTONDecodingMode) -> Int64 {
        switch mode {
        case .hierGen: hierGenTotalBytes
        case .recGen: recGenTotalBytes
        }
    }
}

extension PHOTONKVFootprintEstimate {
    private struct AccumulatedStats {
        var cumulativeMetaFactor = 1
        var hierPositions = 0
        var topPositions = 0
        var windowPositions = 0
        var scratchBytes: Int64 = 0
        var hierReadUnits = 0.0
        var topReadUnits = 0.0
        var localReadUnits = 0.0
    }

    private static func accumulateStats(
        _ config: PHOTONConfiguration,
        tokens t: Int,
        elemBytes: Double
    ) -> AccumulatedStats {
        var stats = AccumulatedStats()
        var prevUnits = t
        var prevCumulative = 1
        for idx in 0 ..< config.levels {
            let chunkFactor = Swift.max(1, config.chunkFactors[idx])
            let condLen = Swift.max(1, config.conditioningLengths[idx])
            let (nextCum, overflow) = stats.cumulativeMetaFactor.multipliedReportingOverflow(by: chunkFactor)
            stats.cumulativeMetaFactor = overflow ? Int.max : nextCum
            let units = prevUnits / chunkFactor
            let reads = Double(units) * Double(units + 1) / 2.0
            let inputDim = idx == 0 ? config.resolvedEncoderEmbedDim : config.hiddenDim
            stats.hierPositions += units
            stats.topPositions = units
            stats.windowPositions += condLen + chunkFactor
            stats.scratchBytes += Int64((Double(chunkFactor * inputDim) * elemBytes).rounded())
            stats.hierReadUnits += reads
            stats.topReadUnits = reads
            stats.localReadUnits += (Double(t) / Double(prevCumulative)) * Double(condLen + chunkFactor)
            prevUnits = units
            prevCumulative = stats.cumulativeMetaFactor
        }
        return stats
    }
}

public enum PHOTONChunkScheduleCore: Sendable {
    public static func cumulativeChunkFactor(_ config: PHOTONConfiguration, upToLevel level: Int) -> Int {
        guard level > 0 else { return 1 }
        let limit = Swift.min(level, config.chunkFactors.count)
        var product = 1
        for idx in 0 ..< limit {
            let factor = Swift.max(1, config.chunkFactors[idx])
            let (next, overflow) = product.multipliedReportingOverflow(by: factor)
            if overflow { return Int.max }
            product = next
        }
        return product
    }

    public static func metaContextFactor(_ config: PHOTONConfiguration) -> Int {
        cumulativeChunkFactor(config, upToLevel: config.levels)
    }

    public static func unitCount(_ config: PHOTONConfiguration, sequenceLength: Int, level: Int) -> Int {
        guard sequenceLength > 0 else { return 0 }
        guard level > 0 else { return sequenceLength }
        return sequenceLength / cumulativeChunkFactor(config, upToLevel: level)
    }

    public static func chunkRange1Based(
        _ config: PHOTONConfiguration,
        level: Int,
        groupOneBased g: Int
    ) -> ClosedRange<Int>? {
        guard (1 ... config.levels).contains(level), g >= 1 else { return nil }
        let chunkFactor = Swift.max(1, config.chunkFactors[level - 1])
        let start = (g - 1) * chunkFactor + 1
        let end = g * chunkFactor
        return start ... end
    }

    public static func chunkRange0Based(
        _ config: PHOTONConfiguration,
        level: Int,
        groupZeroBased g0: Int
    ) -> Range<Int>? {
        guard (1 ... config.levels).contains(level), g0 >= 0 else { return nil }
        let chunkFactor = Swift.max(1, config.chunkFactors[level - 1])
        let start = g0 * chunkFactor
        return start ..< (start + chunkFactor)
    }

    public static func metaContextRange0Based(
        _ config: PHOTONConfiguration,
        groupZeroBased g0: Int
    ) -> Range<Int>? {
        guard g0 >= 0 else { return nil }
        let factor = metaContextFactor(config)
        let start = g0 * factor
        return start ..< (start + factor)
    }

    public static func promptSchedule(_ config: PHOTONConfiguration, tokenCount: Int) -> PHOTONPromptSchedule {
        let t = Swift.max(0, tokenCount)
        var levelsOut: [PHOTONLevelSchedule] = []
        levelsOut.reserveCapacity(config.levels)
        var prevUnits = t
        var cumulative = 1
        for idx in 0 ..< config.levels {
            let chunkFactor = Swift.max(1, config.chunkFactors[idx])
            let condLen = Swift.max(1, config.conditioningLengths[idx])
            let (nextCum, overflow) = cumulative.multipliedReportingOverflow(by: chunkFactor)
            cumulative = overflow ? Int.max : nextCum
            let complete = prevUnits / chunkFactor
            let remainder = prevUnits % chunkFactor
            levelsOut.append(
                PHOTONLevelSchedule(
                    level: idx + 1,
                    chunkFactor: chunkFactor,
                    conditioningLength: condLen,
                    cumulativeFactor: cumulative,
                    completeUnits: complete,
                    childCompleteUnits: prevUnits,
                    remainderUnits: remainder
                )
            )
            prevUnits = complete
        }
        let metaFactor = cumulative
        let completeMeta = metaFactor > 0 ? t / metaFactor : 0
        let aligned = completeMeta * metaFactor
        return PHOTONPromptSchedule(
            tokenCount: t,
            metaContextFactor: metaFactor,
            completeMetaContexts: completeMeta,
            alignedPrefixTokens: aligned,
            trailingRemainderTokens: t - aligned,
            levelSchedules: levelsOut
        )
    }

    public static func stepTransition(_ config: PHOTONConfiguration, processedTokenCount: Int) -> PHOTONStepTransition {
        let count = Swift.max(1, processedTokenCount)
        let zeroBased = count - 1
        let metaFactor = metaContextFactor(config)
        var highestCompleted: Int?
        var cumulative = 1
        for idx in 0 ..< config.levels {
            let factor = Swift.max(1, config.chunkFactors[idx])
            let (nextCum, overflow) = cumulative.multipliedReportingOverflow(by: factor)
            guard !overflow else { break }
            cumulative = nextCum
            if count.isMultiple(of: cumulative) {
                highestCompleted = idx + 1
            }
        }
        return PHOTONStepTransition(
            processedTokenCount: count,
            topCompletedLevel: highestCompleted,
            metaContextIndex: zeroBased / Swift.max(1, metaFactor),
            positionInMetaContext: zeroBased % Swift.max(1, metaFactor)
        )
    }

    public static func kvFootprint(
        _ config: PHOTONConfiguration,
        tokens: TokenCount,
        bytesPerElement: Double = KVCacheGeometry.activationBytes
    ) -> PHOTONKVFootprintEstimate {
        PHOTONKVFootprintEstimate(config, tokens: tokens, bytesPerElement: bytesPerElement)
    }

    public static func kvCacheGeometry(for config: PHOTONConfiguration) -> KVCacheGeometry {
        let metaFactor = Swift.max(1, metaContextFactor(config))
        let kvPerUnit = 2.0 * Double(config.numLayers * config.numKVHeads * config.headDim)
        let rateSum: Double = switch config.decodingMode {
        case .recGen:
            1.0 / Double(metaFactor)
        case .hierGen:
            (1 ... config.levels).reduce(0.0) { acc, level in
                acc + 1.0 / Double(Swift.max(1, cumulativeChunkFactor(config, upToLevel: level)))
            }
        }
        let elementsPerToken = kvPerUnit * rateSum
        let zeroFootprint = PHOTONKVFootprintEstimate(config, tokens: 0, bytesPerElement: KVCacheGeometry.activationBytes)
        let fixedBytes = zeroFootprint.localDecoderBytes + zeroFootprint.remainderScratchBytes
        let groupSize = KVCacheGeometry.quantizedGroupSize(keyDim: config.headDim, valueDim: config.headDim)
            ?? KVCacheGeometry.defaultQuantizedGroupSize
        return KVCacheGeometry(
            elementsPerToken: elementsPerToken,
            keyElementsPerToken: elementsPerToken / 2.0,
            windowedElementsPerToken: 0,
            window: 0,
            fixedStateBytes: fixedBytes,
            quantizedGroupSize: groupSize
        )
    }

    public static func kvCacheGeometry(fromConfigJSON root: [String: Any]) -> KVCacheGeometry? {
        let modelType = (root["model_type"] as? String)?.lowercased() ?? ""
        guard PHOTONConfiguration.supportedModelTypes.contains(modelType),
              JSONSerialization.isValidJSONObject(root),
              let data = try? JSONSerialization.data(withJSONObject: root),
              let config = try? JSONDecoder().decode(PHOTONConfiguration.self, from: data).validated()
        else { return nil }
        return kvCacheGeometry(for: config)
    }
}

extension KVCacheGeometry {
    static func photonGeometry(_ c: [String: Any]) -> KVCacheGeometry? {
        PHOTONChunkScheduleCore.kvCacheGeometry(fromConfigJSON: c)
    }
}
