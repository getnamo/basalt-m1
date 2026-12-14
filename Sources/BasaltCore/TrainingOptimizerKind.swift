import Foundation

public enum TrainingOptimizerKind: String, Sendable, Codable, Equatable, CaseIterable {
    case adamw
    case muon
    case muonclip
    case soap
    case galore
    case qgalore

    public var isGaLore: Bool {
        self == .galore || self == .qgalore
    }
}
