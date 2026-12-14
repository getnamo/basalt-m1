import Foundation
import BasaltCore

extension MCPServer {
    package func invokeInProcess(
        _ name: String,
        arguments: [String: GraphValue]
    ) async throws(BasaltError) -> GraphValue {
        let args = arguments.mapValues(\.jsonObject)
        let output: ToolResult
        do throws(MCPFailure) {
            let known = MCPTool(name: name)
            let extraTool = Self.extraDiagnosticTool(name)
            guard known != nil || extraTool != nil else {
                throw MCPFailure.methodNotFound("Unknown tool: \(name)")
            }
            let isMediaGenTool = MCPToolName(rawValue: name) != nil || MCPVideoToolName(rawValue: name) != nil
            let allowed = isMediaGenTool
                ? MCPToolName.isAllowed(name, by: toolFilter)
                : toolFilter.allows(name, researchTools: researchTools)
            guard allowed else {
                throw MCPFailure.methodNotFound("Tool '\(name)' is disabled by server configuration")
            }
            try await enforceHITLApproval(toolName: name, args: args)
            if let known {
                output = try await result(of: known, args: args)
            } else if let extraTool {
                output = try await runExtraDiagnostic(extraTool, args: args)
            } else {
                throw MCPFailure.methodNotFound("Unknown tool: \(name)")
            }
        } catch {
            throw .invalidRequestStructure(details: "mcp tool '\(name)': \(error.message)")
        }
        let text = output.content.first?["text"] ?? ""
        if output.isError == true {
            throw .invalidRequestStructure(details: "mcp tool '\(name)' failed: \(text)")
        }
        if let data = text.data(using: .utf8),
           let parsed = try? JSONSerialization.jsonObject(with: data)
        {
            return GraphValue.fromJSON(parsed)
        }
        return .string(text)
    }
}
