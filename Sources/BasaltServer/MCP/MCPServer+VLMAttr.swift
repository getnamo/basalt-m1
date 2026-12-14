import Foundation
import BasaltCore

extension MCPServer {
    func vlmAttribution(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let parsed = try MCPToolCatalog.parseVLMAttributionInput(args, imageDirectories: imageDirectories)
        do throws(BasaltError) {
            if parsed.backend == .siglip2 {
                guard let crossModal = embeddings as? any CrossModalAttributing else {
                    throw .invalidRequestStructure(details: "vlm_attribution: no SigLIP-2 embedding model is loaded; start serve with --embedding-model")
                }
                return .json(try await crossModal.attributeCrossModal(parsed.request, yieldingTo: orchestrator.gate))
            }
            if !parsed.targetsVLM, let crossModal = embeddings as? any CrossModalAttributing {
                return .json(try await crossModal.attributeCrossModal(parsed.request, yieldingTo: orchestrator.gate))
            }
            return .json(try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runVLMAttribution(parsed.request)
            })
        } catch {
            throw MCPFailure(error)
        }
    }
}
