import BasaltCore
import Foundation

extension MCPServer {
    func verifyCheckpoint(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        try await verifyCheckpoint(args, allowedRoots: VerifyPathPolicy.defaultAllowedRoots())
    }

    func verifyCheckpoint(_ args: [String: Any]?, allowedRoots: [URL]) async throws(MCPFailure) -> ToolResult {
        var request = try VerifyCheckpointRequest(mcp: args)
        do throws(BasaltError) {
            if let modelPath = request.modelPath {
                request.modelPath = try VerifyPathPolicy.validateCheckpointDirectory(modelPath, allowedRoots: allowedRoots)
            }
            if let corpusPath = request.corpusPath {
                request.corpusPath = try VerifyPathPolicy.validateRegularFilePath(corpusPath, allowedRoots: allowedRoots, maxBytes: VerifyLimits.maxCorpusBytes)
            }
            request.allowedRoots = allowedRoots
            let finalRequest = request
            let report = try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).verifyCheckpoint(finalRequest)
            }
            let encoded = try VerifyJSONCodec.encode(report)
            return .text(String(decoding: encoded, as: UTF8.self), isError: !report.passed)
        } catch {
            throw MCPFailure(error)
        }
    }
}
