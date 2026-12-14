import ArgumentParser
import BasaltCore
import Foundation

extension ServeCommand {
    func validateOverlays() throws {
        for path in overlays where path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw ValidationError("--overlay requires a non-empty manifest file path")
        }
    }

    func loadOverlays(into orchestrator: some ModelOrchestrating) async throws {
        guard !overlays.isEmpty else { return }
        do throws(BasaltError) {
            var manifests: [OverlayManifest] = []
            for path in overlays {
                manifests.append(try OverlayManifest.load(fromFile: path))
            }
            let applied = try await applyOverlayManifests(manifests, into: orchestrator)
            let ids = applied.map { "#\($0.rawValue)" }.joined(separator: ", ")
            log("Overlays: \(ids)")
        } catch {
            log("\(red("[error]")) \(error.localizedDescription)")
            throw ExitCode.failure
        }
    }

    func applyOverlayManifests(
        _ manifests: [OverlayManifest],
        into orchestrator: some ModelOrchestrating
    ) async throws(BasaltError) -> [OverlayID] {
        var applied: [OverlayID] = []
        do throws(BasaltError) {
            for manifest in manifests {
                let verdict = try await orchestrator.researchIfIdle { model throws(BasaltError) in
                    guard let lab = model as? any ModelLab else {
                        throw .invalidRequestStructure(details: "serve --overlay: the inference engine has no overlay lab tools")
                    }
                    return try await lab.importOverlay(manifest, gate: nil)
                }
                guard let info = verdict.overlay else {
                    let failed = verdict.report?.checks.filter { !$0.passed }.map(\.name).joined(separator: ", ") ?? "quality gate"
                    throw .invalidRequestStructure(details: "serve --overlay: overlay on \(manifest.module) failed gate (\(failed))")
                }
                applied.append(info.id)
            }
        } catch {
            for id in applied.reversed() {
                _ = try? await orchestrator.researchIfIdle { model throws(BasaltError) in
                    try await model.undo(id)
                }
            }
            throw error
        }
        return applied
    }
}
