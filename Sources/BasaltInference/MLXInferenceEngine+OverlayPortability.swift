import Foundation
import MLXLMCommon
import MLXNN
import BasaltCore

struct ExportableRankOne: Sendable {
    var kind: OverlayManifest.Kind
    var layer: Int?
    var module: String
    var input: [Float]
    var output: [Float]
    var scale: Float
    var gates: GateRequest?
    var fingerprint: String?

    func manifest(fingerprint resolvedFingerprint: String) throws(BasaltError) -> OverlayManifest {
        try OverlayManifest(
            kind: kind,
            layer: layer,
            module: module,
            factors: OverlayManifest.RankOneFactors(input: input, output: output, scale: scale),
            gates: gates,
            fingerprint: fingerprint ?? resolvedFingerprint
        )
    }
}

private struct CapturedParameterFingerprint: Sendable {
    let hash: String
    let pristine: Bool
}

extension MLXInferenceEngine {
    public func exportOverlay(_ id: OverlayID) async throws(BasaltError) -> OverlayManifest {
        guard let container else { throw .inferenceHardwareFailure(reason: "MLX engine not initialized — call load() first") }
        guard launches.isEmpty, leases.isEmpty else { throw .serverBusy(retryAfterSeconds: 1) }
        _ = await overlays()
        guard let applied = modelFacts.deltas.values.first(where: { $0.info?.id == id }) else {
            throw .invalidRequestStructure(details: "overlay_export: no active overlay with id \(id.rawValue)")
        }
        guard let record = applied.rankOne else {
            throw .invalidRequestStructure(details: "overlay_export: overlay \(id.rawValue) is not an exportable rank-1 or steering overlay")
        }
        let fingerprint: String
        if let existing = record.fingerprint {
            fingerprint = existing
        } else {
            let epoch = modelEpoch
            fingerprint = try await pristineParameterFingerprint(in: container, epoch: epoch)
            guard self.container === container, modelEpoch == epoch else {
                throw .inferenceHardwareFailure(reason: "the model was replaced while exporting the overlay")
            }
        }
        return try record.manifest(fingerprint: fingerprint)
    }

    public func importOverlay(_ manifest: OverlayManifest, gate: GateRequest?) async throws(BasaltError) -> AdapterVerdict {
        guard let container else { throw .inferenceHardwareFailure(reason: "MLX engine not initialized — call load() first") }
        guard launches.isEmpty, leases.isEmpty else { throw .serverBusy(retryAfterSeconds: 1) }
        let source = try manifest.toAdapterSource()
        let effectiveGate = gate ?? manifest.gates ?? GateRequest(heldOut: [])
        try Self.validate(effectiveGate)
        let epoch = modelEpoch
        let actual = try await pristineParameterFingerprint(in: container, epoch: epoch)
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceHardwareFailure(reason: "the model was replaced while checking the overlay fingerprint; nothing is applied")
        }
        guard launches.isEmpty, leases.isEmpty else { throw .serverBusy(retryAfterSeconds: 1) }
        guard actual == manifest.fingerprint else {
            throw .invalidRequestStructure(
                details: "overlay_import: model fingerprint mismatch (manifest \(manifest.fingerprint.prefix(12)), loaded \(actual.prefix(12)))"
            )
        }
        let verdict = try await applyAdapter(source, gate: effectiveGate)
        if let overlay = verdict.overlay {
            tagImportedManifest(overlay.id, manifest: manifest, effectiveGate: effectiveGate)
        }
        return verdict
    }

    func pristineParameterFingerprint(in container: ModelContainer, epoch: ModelEpoch) async throws(BasaltError) -> String {
        if let cached = modelFacts.pristineParameterFingerprint {
            return cached
        }
        let live = modelFacts.deltas.filter { !$0.value.slice.isEmpty || $0.value.pack != nil }
        let captured = try await Self.labRun(container, "parameter fingerprint") { context -> CapturedParameterFingerprint in
            let hash = try Self.lifted(live, in: context.model) {
                ParameterFingerprint.capturePristine(of: context.model).aggregateHash
            }
            return CapturedParameterFingerprint(hash: hash, pristine: true)
        }
        if captured.pristine, self.container === container, modelEpoch == epoch {
            record(.learned(epoch) { $0.pristineParameterFingerprint = captured.hash })
        }
        return captured.hash
    }

    func rankOneRecord(for source: AdapterSource, gate: GateRequest?) -> ExportableRankOne? {
        guard case .rankOne(let module, let input, let output, let scale) = source else { return nil }
        return ExportableRankOne(
            kind: .rankOneAdapter,
            layer: OverlayManifest.inferredLayer(from: module),
            module: module,
            input: input,
            output: output,
            scale: scale,
            gates: gate,
            fingerprint: nil
        )
    }

    func tagSteeringManifest(_ id: OverlayID, layer: Int) {
        guard let key = modelFacts.deltas.first(where: { $0.value.info?.id == id })?.key else { return }
        record(.learned(modelEpoch) {
            $0.deltas[key]?.rankOne?.kind = .steeringCommit
            $0.deltas[key]?.rankOne?.layer = layer
        })
    }

    func tagImportedManifest(_ id: OverlayID, manifest: OverlayManifest, effectiveGate: GateRequest) {
        guard let key = modelFacts.deltas.first(where: { $0.value.info?.id == id })?.key else { return }
        record(.learned(modelEpoch) {
            $0.deltas[key]?.rankOne?.kind = manifest.kind
            $0.deltas[key]?.rankOne?.layer = manifest.layer ?? OverlayManifest.inferredLayer(from: manifest.module)
            $0.deltas[key]?.rankOne?.gates = effectiveGate
        })
    }
}
