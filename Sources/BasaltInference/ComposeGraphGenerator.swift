import Foundation
import BasaltCore

public struct ComposeGraphGenerator: Sendable {
    private let runGeneration: @Sendable (GenerationRequest) async throws(BasaltError) -> GenerationResponse

    public init(engine: any InferenceEngine) {
        self.runGeneration = { request throws(BasaltError) in
            try await engine.generate(request: request)
        }
    }

    public init(orchestrator: any ModelOrchestrating, modelId: String? = nil) {
        self.runGeneration = { request throws(BasaltError) in
            try await orchestrator.generate(request: request, modelId: modelId)
        }
    }

    public init(
        generate: @escaping @Sendable (GenerationRequest) async throws(BasaltError) -> GenerationResponse
    ) {
        self.runGeneration = generate
    }

    public func generate(
        _ request: ComposeGraphGeneratorCore.Request,
        catalog: ComposeGraphCapabilityCatalog,
        baseSpec: ComposeSpec? = nil
    ) async throws(BasaltError) -> ComposeGraphGeneratorCore.Outcome {
        try await ComposeGraphGeneratorCore.generate(
            request: request,
            catalog: catalog,
            baseSpec: baseSpec,
            runGeneration: runGeneration
        )
    }

    public func generate(
        prompt: String,
        graphName: String = ComposeSpec.defaultPipeline,
        spec: ComposeSpec? = nil,
        tools: [String] = ComposeGraphCapabilityCatalog.defaultInProcessTools,
        maxAttempts: Int = 3
    ) async throws(BasaltError) -> ComposeGraphGeneratorCore.Outcome {
        let catalog = ComposeGraphCapabilityCatalog.from(spec: spec, tools: tools)
        let request = ComposeGraphGeneratorCore.Request(
            prompt: prompt,
            graphName: graphName,
            maxAttempts: maxAttempts
        )
        return try await generate(request, catalog: catalog, baseSpec: spec)
    }
}
