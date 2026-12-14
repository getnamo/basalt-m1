import ArgumentParser
import BasaltCore
import Foundation

extension ServeCommand {
    public static func parseDKEOverlaySpecs(_ specs: [String]) throws -> [(name: String, url: URL)] {
        var result: [(name: String, url: URL)] = []
        var seen = Set<String>()
        for spec in specs {
            guard let eqIndex = spec.firstIndex(of: "=") else {
                throw ValidationError("--dke-overlay requires name=path.bwse form, got '\(spec)'")
            }
            let name = String(spec[..<eqIndex]).trimmingCharacters(in: .whitespacesAndNewlines)
            let rawPath = String(spec[spec.index(after: eqIndex)...]).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty,
                  !name.contains("/"),
                  !name.contains("\\"),
                  !name.contains(".."),
                  !name.contains(","),
                  !name.contains(where: \.isWhitespace),
                  !name.hasSuffix(".bwse") else {
                throw ValidationError("invalid --dke-overlay name '\(name)'; must be a plain identifier")
            }
            guard !rawPath.isEmpty else {
                throw ValidationError("--dke-overlay '\(name)' requires a non-empty .bwse path")
            }
            guard seen.insert(name).inserted else {
                throw ValidationError("duplicate --dke-overlay name '\(name)'")
            }
            let expanded = (rawPath as NSString).expandingTildeInPath
            result.append((name: name, url: URL(fileURLWithPath: expanded)))
        }
        return result
    }

    func validateDKEOverlays() throws {
        let specs = try Self.parseDKEOverlaySpecs(dkeOverlays)
        if !specs.isEmpty && (dkeCalib?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true) {
            throw ValidationError("--dke-overlay requires --dke-calib <path.dke-calib>")
        }
        if let calibPath = dkeCalib?.trimmingCharacters(in: .whitespacesAndNewlines), !calibPath.isEmpty {
            let expanded = (calibPath as NSString).expandingTildeInPath
            guard FileManager.default.fileExists(atPath: expanded) else {
                throw ValidationError("--dke-calib file not found at '\(expanded)'")
            }
        }
        for spec in specs {
            guard FileManager.default.fileExists(atPath: spec.url.path) else {
                throw ValidationError("--dke-overlay '\(spec.name)' file not found at '\(spec.url.path)'")
            }
        }
    }

    func loadDKEOverlays(into orchestrator: some ModelOrchestrating) async throws {
        guard !dkeOverlays.isEmpty else { return }
        guard let calibPath = dkeCalib?.trimmingCharacters(in: .whitespacesAndNewlines), !calibPath.isEmpty else {
            throw ValidationError("--dke-overlay requires --dke-calib <path.dke-calib>")
        }
        let calibURL = URL(fileURLWithPath: (calibPath as NSString).expandingTildeInPath)
        do {
            let specs = try Self.parseDKEOverlaySpecs(dkeOverlays)
            try await orchestrator.loadDKEOverlays(calibrationURL: calibURL, overlays: specs)
            let names = await orchestrator.dkeOverlayNames
            log("DKE overlays: \(names.joined(separator: ", ")) (calib: \(calibURL.lastPathComponent))")
        } catch let error as BasaltError {
            log("\(red("[error]")) \(error.localizedDescription)")
            throw ExitCode.failure
        }
    }
}
