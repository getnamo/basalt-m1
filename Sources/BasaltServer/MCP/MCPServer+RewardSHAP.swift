import BasaltCore
import Foundation

extension MCPServer {
    func rewardSHAP(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        var request = try RewardSHAPRequest(mcp: args)
        if let headPath = request.headPath {
            let roots = harnessRoots + RewardSHAPPathPolicy.configuredRoots()
            do throws(BasaltError) {
                request.headPath = try RewardSHAPPathPolicy.validateHeadPath(headPath, allowedRoots: roots)
            } catch {
                throw MCPFailure(error)
            }
        }
        let validatedRequest = request
        do throws(BasaltError) {
            return .json(try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runRewardSHAP(validatedRequest)
            })
        } catch {
            throw MCPFailure(error)
        }
    }
}
