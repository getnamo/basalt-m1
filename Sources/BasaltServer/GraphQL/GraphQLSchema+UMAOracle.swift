import Foundation
import BasaltCore

extension GraphQLSchemaDefinition {
    static let umaOracleSDL = """
    type UMAOracle {
      chipModel: String!
      sampleCount: Int!
      peakMemoryBandwidthGBps: Float!
      achievedMemoryBandwidthGBps: Float!
      mbu: Float!
      peakBF16TFLOPS: Float!
      achievedTFLOPS: Float!
      mfu: Float!
      stallRatio: Float!
      tokensPerSecond: Float!
      invalidTimingSamples: Int!
      timingFair: Boolean!
      swapAlertCount: Int!
      totalSwapDeltaPages: Float!
      totalSwapDeltaBytes: Float!
      physFootprintBytes: Float!
      compressedBytes: Float!
      lastRemediation: String
      lastAlert: ZeroSwapAlert
    }

    type ZeroSwapAlert {
      triggered: Boolean!
      isBaseline: Boolean!
      swapDeltaPages: Float!
      swapDeltaBytes: Float!
      compressedDeltaBytes: Float!
      physFootprintBytes: Float!
      compressedBytes: Float!
      dtSeconds: Float!
      remediation: String
      reason: String!
    }
    """
}

extension GraphQLReadModelProjection {
    static func projectUMAOracle(_ oracle: UMAOracleReport) -> [String: any Sendable] {
        var out: [String: any Sendable] = [
            "chipModel": oracle.chipModel,
            "sampleCount": oracle.sampleCount,
            "peakMemoryBandwidthGBps": finite(oracle.peakMemoryBandwidthGBps),
            "achievedMemoryBandwidthGBps": finite(oracle.achievedMemoryBandwidthGBps),
            "mbu": finite(oracle.mbu),
            "peakBF16TFLOPS": finite(oracle.peakBF16TFLOPS),
            "achievedTFLOPS": finite(oracle.achievedTFLOPS),
            "mfu": finite(oracle.mfu),
            "stallRatio": finite(oracle.stallRatio),
            "tokensPerSecond": finite(oracle.tokensPerSecond),
            "invalidTimingSamples": oracle.invalidTimingSamples,
            "timingFair": oracle.timingFair,
            "swapAlertCount": oracle.swapAlertCount,
            "totalSwapDeltaPages": Double(oracle.totalSwapDeltaPages),
            "totalSwapDeltaBytes": Double(oracle.totalSwapDeltaBytes),
            "physFootprintBytes": Double(oracle.physFootprintBytes),
            "compressedBytes": Double(oracle.compressedBytes),
        ]
        if let remediation = oracle.lastRemediation {
            out["lastRemediation"] = remediation.rawValue
        }
        if let alert = oracle.lastAlert {
            out["lastAlert"] = projectZeroSwapAlert(alert)
        }
        return out
    }

    private static func projectZeroSwapAlert(_ alert: ZeroSwapAlert) -> [String: any Sendable] {
        var out: [String: any Sendable] = [
            "triggered": alert.triggered,
            "isBaseline": alert.isBaseline,
            "swapDeltaPages": Double(alert.swapDeltaPages),
            "swapDeltaBytes": Double(alert.swapDeltaBytes),
            "compressedDeltaBytes": Double(alert.compressedDeltaBytes),
            "physFootprintBytes": Double(alert.physFootprintBytes),
            "compressedBytes": Double(alert.compressedBytes),
            "dtSeconds": finite(alert.dtSeconds),
            "reason": alert.reason,
        ]
        if let remediation = alert.remediation {
            out["remediation"] = remediation.rawValue
        }
        return out
    }
}
