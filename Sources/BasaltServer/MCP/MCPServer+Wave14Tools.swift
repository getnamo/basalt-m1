import Foundation

extension MCPServer {
    func runWave14Diagnostic(_ tool: ExtraDiagnosticTool, args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        switch tool {
        case .explainIndices1196: try await MCPTool1196.call(name: tool.rawValue, arguments: args, orchestrator: orchestrator)
        case .explainMetagame: try await explainMetagame(args)
        case .explainFANOVA: try explainFANOVA(args)
        case .explainVerify: try explainVerify1199(args)
        case .explainCausalSHAP: try explainCausalSHAP1199(args)
        case .composeExplainGraph: try composeExplainGraph1200(args)
        case .visionConcepts: try await visionConcepts(args)
        case .explainSurvival: try await explainSurvival(args)
        case .additiveModel: try additiveModel1203(args)
        case .additiveNeural: try additiveNeural1204(args)
        default: throw .methodNotFound("Unknown tool: \(tool.rawValue)")
        }
    }
}
