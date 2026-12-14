import Foundation
import Hummingbird
import BasaltCore

struct ComposeGenerateController: Sendable {
    static let path = "/v1/compose/generate"

    struct RequestBody: Decodable, Sendable {
        let prompt: String
        let graphName: String?
        let model: String?
        let models: [String: String]?
        let adapters: [String]?
        let tools: [String]?
        let yaml: String?
        let base: String?
        let variables: [String: String]?
        let profiles: [String]?
        let maxAttempts: Int?
        let maxTokens: Int?
        let temperature: Double?
        let seed: UInt64?

        enum CodingKeys: String, CodingKey {
            case prompt, model, models, adapters, tools, yaml, base, variables, profiles, temperature, seed
            case graphName = "graph_name"
            case maxAttempts = "max_attempts"
            case maxTokens = "max_tokens"
        }
    }

    struct ResponseBodyPayload: Encodable, Sendable {
        let graphName: String
        let yaml: String
        let json: String
        let attempts: Int
        let stepsCount: Int
        let output: String
        let diagnostics: [String]

        enum CodingKeys: String, CodingKey {
            case yaml, json, attempts, output, diagnostics
            case graphName = "graph_name"
            case stepsCount = "steps_count"
        }
    }

    let orchestrator: any ModelOrchestrating
    let defaultModelId: String
    let compose: ComposeControl?
    let toolNames: [String]

    init(
        orchestrator: any ModelOrchestrating,
        defaultModelId: String,
        compose: ComposeControl? = nil,
        toolNames: [String] = ComposeGraphCapabilityCatalog.defaultInProcessTools
    ) {
        self.orchestrator = orchestrator
        self.defaultModelId = defaultModelId
        self.compose = compose
        self.toolNames = toolNames
    }

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/compose/generate") { request, _ in await self.generate(request) }
    }

    func generate(_ request: Request) async -> Response {
        do {
            let data = Data(try await request.body.collect(upTo: ComposeController.bodyLimit).readableBytesView)
            guard let body = try? JSONDecoder().decode(RequestBody.self, from: data) else {
                throw BasaltError.invalidRequestStructure(
                    details: "\(Self.path) takes {\"prompt\", \"graph_name\"?, \"model\"?, \"models\"?, \"yaml\"?, \"max_attempts\"?, \"max_tokens\"?, \"temperature\"?}"
                )
            }
            let (validated, requestedModel) = try validate(body)
            let (baseSpec, catalog) = try await resolveCatalog(body, requestedModel: requestedModel)
            let outcome = try await ComposeGraphGeneratorCore.generate(
                request: validated,
                catalog: catalog,
                baseSpec: baseSpec
            ) { genRequest throws(BasaltError) in
                try await orchestrator.generate(request: genRequest, modelId: requestedModel)
            }
            let payload = ResponseBodyPayload(
                graphName: outcome.graphName,
                yaml: outcome.yaml,
                json: outcome.json,
                attempts: outcome.attempts,
                stepsCount: outcome.graph.steps.count,
                output: outcome.graph.output,
                diagnostics: outcome.diagnostics
            )
            return ComposeController.json(payload)
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.path)
        }
    }
}

private extension ComposeGenerateController {
    func validate(_ body: RequestBody) throws(BasaltError) -> (request: ComposeGraphGeneratorCore.Request, requestedModel: String?) {
        let prompt = body.prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else {
            throw .invalidRequestStructure(details: "\(Self.path): prompt must not be empty")
        }
        let graphName = body.graphName ?? ComposeSpec.defaultPipeline
        guard graphName == ComposeSpec.defaultPipeline
                || (!graphName.isEmpty && graphName.allSatisfy({ $0.isLowercase || $0.isNumber || $0 == "-" }))
        else {
            throw .invalidRequestStructure(details: "\(Self.path): graph_name uses lowercase letters, digits and -")
        }
        if body.yaml == nil && graphName != ComposeSpec.defaultPipeline {
            throw .invalidRequestStructure(details: "\(Self.path): graph_name must be '\(ComposeSpec.defaultPipeline)' when yaml is not provided")
        }
        if let maxAttempts = body.maxAttempts, !(1 ... 6).contains(maxAttempts) {
            throw .invalidRequestStructure(details: "\(Self.path): max_attempts must lie between 1 and 6")
        }
        if let maxTokens = body.maxTokens, maxTokens <= 0 {
            throw .invalidRequestStructure(details: "\(Self.path): max_tokens must be positive")
        }
        if let temperature = body.temperature, !temperature.isFinite || temperature < 0 {
            throw .invalidRequestStructure(details: "\(Self.path): temperature must be non-negative")
        }
        let requestedModel = try validateModelField(body.model)
        try validateExplicitModels(body.models)
        try validateAdaptersField(body.adapters, hasYAML: body.yaml != nil)
        let request = ComposeGraphGeneratorCore.Request(
            prompt: prompt,
            graphName: graphName,
            maxAttempts: body.maxAttempts ?? 3,
            maxTokens: body.maxTokens ?? 2048,
            temperature: body.temperature ?? 0.0,
            seed: body.seed
        )
        return (request, requestedModel)
    }

    func validateModelField(_ rawModel: String?) throws(BasaltError) -> String? {
        guard let rawModel else { return nil }
        let trimmed = rawModel.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw .invalidRequestStructure(details: "\(Self.path): model must not be empty")
        }
        let parsed = ModelsController.restModel(from: trimmed)
        if parsed == .path {
            throw .invalidRequestStructure(details: ModelsController.pathRejected)
        }
        return parsed.repoId
    }

    func validateExplicitModels(_ models: [String: String]?) throws(BasaltError) {
        guard let models else { return }
        for (name, source) in models.sorted(by: { $0.key < $1.key }) {
            guard Self.isValidModelKey(name) else {
                throw .invalidRequestStructure(details: "\(Self.path): model name '\(name)' must use letters, digits, _ or -")
            }
            let trimmedSource = source.trimmingCharacters(in: .whitespacesAndNewlines)
            let hasControl = trimmedSource.unicodeScalars.contains { $0.value < 0x20 || $0.value == 0x7F }
            guard !trimmedSource.isEmpty, !hasControl else {
                throw .invalidRequestStructure(details: "\(Self.path): model '\(name)' source must be a non-empty single-line string")
            }
        }
    }

    func validateAdaptersField(_ adapters: [String]?, hasYAML: Bool) throws(BasaltError) {
        guard let adapters else { return }
        for name in adapters where !Self.isValidAdapterKey(name) {
            throw .invalidRequestStructure(details: "\(Self.path): adapter name '\(name)' must use lowercase letters, digits, - and _")
        }
        if !hasYAML && !adapters.isEmpty {
            throw .invalidRequestStructure(details: "\(Self.path): adapters require yaml declaring each adapter's base model and corpus")
        }
    }
}

private extension ComposeGenerateController {
    func resolveTools(_ requested: [String]?) throws(BasaltError) -> [String] {
        guard let requested else { return toolNames }
        let allowed = Set(toolNames)
        var resolved: [String] = []
        var seen: Set<String> = []
        for tool in requested {
            guard Self.isValidToolName(tool), allowed.contains(tool) else {
                throw .invalidRequestStructure(details: "\(Self.path): tool '\(tool)' is not an allowed in-process MCP tool")
            }
            if seen.insert(tool).inserted {
                resolved.append(tool)
            }
        }
        return resolved
    }

    func resolveCatalog(
        _ body: RequestBody,
        requestedModel: String?
    ) async throws(BasaltError) -> (ComposeSpec?, ComposeGraphCapabilityCatalog) {
        let availableTools = try resolveTools(body.tools)
        if let yaml = body.yaml {
            guard let parseSpec = compose?.parseSpec else {
                throw .invalidRequestStructure(details: "\(Self.path): yaml requires a compose-enabled server; pass models instead")
            }
            let apply = ComposeApply(yaml: yaml, base: body.base, variables: body.variables, profiles: body.profiles)
            let spec = try await parseSpec(apply)
            var catalog = ComposeGraphCapabilityCatalog.from(spec: spec, defaultModelId: defaultModelId, tools: availableTools)
            if let requestedAdapters = body.adapters {
                for name in requestedAdapters where spec.adapters[name] == nil {
                    throw .invalidRequestStructure(details: "\(Self.path): adapter '\(name)' is not declared in yaml")
                }
                catalog.adapters = Array(Set(requestedAdapters)).sorted()
            }
            return (spec, catalog)
        }
        if let explicitModels = body.models, !explicitModels.isEmpty {
            let models = explicitModels.mapValues { ComposeSpec.Model(source: ComposeSpec.Source($0)) }
            let firstLocal = models.first(where: { !$0.value.isCloud })?.key ?? explicitModels.keys.sorted().first ?? ""
            var spec = ComposeSpec(name: "generated-compose", models: models, answer: firstLocal)
            spec.version = 3
            spec.hasPipeline = false
            return (nil, ComposeGraphCapabilityCatalog.from(spec: spec, defaultModelId: defaultModelId, tools: availableTools))
        }
        if let compose {
            let status = await compose.status()
            if !status.models.isEmpty {
                let modelInfos = status.models.map {
                    ComposeGraphCapabilityCatalog.ModelInfo(name: $0.name, source: $0.source, isCloud: $0.source.hasPrefix("cloud:"))
                }
                let localNames = modelInfos.filter { !$0.isCloud }.map(\.name)
                return (
                    nil,
                    ComposeGraphCapabilityCatalog(
                        models: modelInfos,
                        tools: availableTools,
                        adapters: [],
                        documentPerceivers: [ComposeSpec.appleVision] + localNames,
                        audioPerceivers: [ComposeSpec.speechAnalyzer] + localNames
                    )
                )
            }
        }
        let catalog = ComposeGraphCapabilityCatalog.from(
            spec: nil,
            defaultModelId: requestedModel ?? defaultModelId,
            tools: availableTools
        )
        return (nil, catalog)
    }

    private static let modelKeyStart = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
    private static let modelKeyBody = modelKeyStart.union(CharacterSet(charactersIn: "-"))
    private static let adapterKeyBody = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyz0123456789-_")

    static func isValidModelKey(_ key: String) -> Bool {
        guard !key.isEmpty, key.count <= 128, let first = key.unicodeScalars.first else { return false }
        return modelKeyStart.contains(first) && key.unicodeScalars.allSatisfy(modelKeyBody.contains)
    }

    static func isValidAdapterKey(_ name: String) -> Bool {
        !name.isEmpty && name.count <= 128 && name.unicodeScalars.allSatisfy(adapterKeyBody.contains)
    }

    static func isValidToolName(_ name: String) -> Bool {
        !name.isEmpty && name.count <= 128 && name.unicodeScalars.allSatisfy(modelKeyBody.contains)
    }
}
