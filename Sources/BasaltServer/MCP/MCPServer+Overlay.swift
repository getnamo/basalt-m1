import BasaltCore
import Foundation

struct OverlayImportArguments: Sendable, Equatable {
    let manifest: OverlayManifest
    let gate: GateRequest?

    init(mcp args: [String: Any]?) throws(MCPFailure) {
        let jsonArg = MCPArguments.present("json", in: args)
        let manifestArg = MCPArguments.present("manifest", in: args)
        let pathArg = MCPArguments.present("path", in: args)
        let count = [jsonArg != nil, manifestArg != nil, pathArg != nil].filter { $0 }.count
        guard count > 0 else {
            throw .invalidParams("Missing required argument: json (or manifest / path)")
        }
        guard count == 1 else {
            throw .invalidParams("overlay_import accepts only one of json, manifest, or path")
        }
        if let jsonArg {
            manifest = try Self.parseValue(jsonArg, key: "json")
        } else if let manifestArg {
            manifest = try Self.parseValue(manifestArg, key: "manifest")
        } else {
            guard let path = pathArg as? String, !path.isEmpty else {
                throw .invalidParams("path must be a non-empty string")
            }
            manifest = try Self.decode { try OverlayManifest.load(fromFile: path) }
        }
        gate = try MCPArguments.present("gate", in: args).map { value throws(MCPFailure) in
            try GateRequest(mcp: value)
        }
    }

    private static func parseValue(_ value: Any, key: String) throws(MCPFailure) -> OverlayManifest {
        if let text = value as? String {
            return try decode { try OverlayManifest.fromJSON(text) }
        }
        if let object = value as? [String: Any] {
            guard JSONSerialization.isValidJSONObject(object),
                  let data = try? JSONSerialization.data(withJSONObject: object) else {
                throw .invalidParams("\(key) must be a valid JSON object")
            }
            return try decode { try OverlayManifest.fromJSONData(data) }
        }
        throw .invalidParams("\(key) must be a JSON string or manifest object")
    }

    private static func decode(_ body: () throws -> OverlayManifest) throws(MCPFailure) -> OverlayManifest {
        do {
            return try body()
        } catch {
            throw .invalidParams(error.localizedDescription)
        }
    }
}

extension MCPToolCatalog {
    static let overlayExportDescriptor = MCPToolDescriptor(
        name: "overlay_export",
        description: "Experiment: export an active rank-1 adapter or committed steering overlay by id as a portable OverlayManifest JSON (kind, layer, module, base64 IEEE-754 float16 factors u and v, scale, gates used, and ParameterFingerprint).",
        inputSchema: ResearchTool.object(
            [
                "id": ["type": "integer", "minimum": 0, "description": "Active overlay id from steer_commit, adapter_apply or overlays_list"],
            ],
            required: ["id"]
        )
    )

    static let overlayImportDescriptor = MCPToolDescriptor(
        name: "overlay_import",
        description: "Experiment: import a portable OverlayManifest JSON (via json string, manifest object, or file path) onto an idle engine. Refuses active generation, checks ParameterFingerprint matches the loaded model, and re-runs gate_check before activating as an undoable overlay.",
        inputSchema: ResearchTool.object([
            "json": ["type": "string", "description": "OverlayManifest JSON string exported by overlay_export"],
            "manifest": ["type": "object", "description": "OverlayManifest JSON object exported by overlay_export"],
            "path": ["type": "string", "description": "Local file path containing an OverlayManifest JSON"],
            "gate": [
                "type": "object",
                "properties": ResearchTool.gateProperties,
                "required": ["heldOut"],
                "description": "Optional quality gate override; defaults to the manifest's stored gates",
            ],
        ])
    )
}

extension MCPServer {
    func overlayExport(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let id = OverlayID(try MCPArguments.required("id", MCPArguments.integer("id", in: args, ResearchCall.nonNegative)))
        do throws(BasaltError) {
            return .json(try await orchestrator.researchIfIdle { model throws(BasaltError) in
                try await ResearchCall.lab(model).exportOverlay(id)
            })
        } catch {
            throw MCPFailure(error)
        }
    }

    func overlayImport(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let parsed = try OverlayImportArguments(mcp: args)
        do throws(BasaltError) {
            let verdict = try await orchestrator.researchIfIdle { model throws(BasaltError) in
                try await ResearchCall.lab(model).importOverlay(parsed.manifest, gate: parsed.gate)
            }
            if verdict.overlay != nil {
                await orchestrator.telemetry.recordIntervention(InterventionTelemetryEvent(kind: "overlay_import"))
            }
            return .json(verdict)
        } catch {
            throw MCPFailure(error)
        }
    }
}
