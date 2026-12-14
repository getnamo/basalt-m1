import BasaltCore
import BasaltDKECore
import Foundation

extension BWSEOverlayStore {
    public func makeLocalityGate(
        forStack names: [String]? = nil,
        scoreShiftLimit: Float = 0.25,
        maxFalseTriggerRate: Float = 0.0,
        minPositiveRetentionRate: Float = 1.0,
        checkName: String = "dke_locality"
    ) throws(BasaltError) -> FactEditLocalityGate {
        let rules: [FactEditRule]
        if let compiled = try snapshot(forStack: names) {
            rules = compiled.rules.map(\.rule)
        } else {
            rules = []
        }
        return FactEditLocalityGate(
            rules: rules,
            calibArtifact: calibration,
            scoreShiftLimit: scoreShiftLimit,
            maxFalseTriggerRate: maxFalseTriggerRate,
            minPositiveRetentionRate: minPositiveRetentionRate,
            checkName: checkName)
    }
}
