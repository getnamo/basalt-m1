import Foundation

extension GenerationRequest {
    public func withDKEOverlays(_ overlays: [String]?) -> GenerationRequest {
        var copy = self
        copy.dkeOverlays = overlays
        return copy
    }
}

extension ModelOrchestratorActor {
    public var dkeOverlayNames: [String] {
        get async { await engine.dkeOverlayNames }
    }

    public func loadDKEOverlays(
        calibrationURL: URL,
        overlays: [(name: String, url: URL)]
    ) async throws(BasaltError) {
        let engine = engine
        do {
            try await gate.exclusively {
                try await engine.loadDKEOverlays(calibrationURL: calibrationURL, overlays: overlays)
            }
        } catch {
            throw Self.basaltError(error, "DKE overlay load error")
        }
    }

    func dkeOverlayRefusal(for request: GenerationRequest) async -> BasaltError? {
        guard let requested = request.dkeOverlays else { return nil }
        guard !requested.isEmpty else {
            return .invalidRequestStructure(details: "X-Basalt-DKE-Overlay header must specify at least one overlay name")
        }
        let registered = await engine.dkeOverlayNames
        for name in requested {
            if let reason = Self.invalidDKEOverlayNameReason(name) {
                return .invalidRequestStructure(details: reason)
            }
            if !registered.contains(name) {
                let served = registered.isEmpty ? "none" : registered.joined(separator: ", ")
                return .invalidRequestStructure(
                    details: "unknown DKE overlay '\(name.prefix(64))'; registered overlays: \(served)")
            }
        }
        return nil
    }

    private static func invalidDKEOverlayNameReason(_ name: String) -> String? {
        guard !name.isEmpty else {
            return "X-Basalt-DKE-Overlay contains an empty overlay name"
        }
        if name.contains("/") || name.contains("\\") || name.contains("..") || name.hasSuffix(".bwse") {
            return "X-Basalt-DKE-Overlay accepts registered overlay names only, not file paths ('\(name.prefix(64))')"
        }
        if name.contains(where: \.isWhitespace) {
            return "invalid whitespace in DKE overlay name '\(name.prefix(64))'"
        }
        return nil
    }
}
