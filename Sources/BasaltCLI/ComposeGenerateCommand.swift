import Foundation
import ArgumentParser
import BasaltCore
import BasaltInference
import BasaltServer

extension ComposeCommand {
    struct Generate: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "generate",
            abstract: "Generate a validated Compose v3 step graph from a natural-language prompt using constrained JSON decoding (#898)"
        )

        @Option(name: [.short, .customLong("prompt")], help: "Natural-language description of the workflow graph")
        var prompt: String

        @Option(name: [.short, .customLong("file")], help: "Optional compose file supplying declared models, adapters, and settings")
        var file: String?

        @Option(name: .customLong("graph"), help: "Target graph name (default: default)")
        var graphName: String = ComposeSpec.defaultPipeline

        @Option(name: [.short, .customLong("out")], help: "Write generated Compose v3 YAML to this path instead of stdout")
        var out: String?

        @Option(name: .customLong("model"), help: "Local model repo ID or path used to generate the graph")
        var model: String?

        @Option(name: .customLong("endpoint"), help: "Base URL of a running basalt server to call POST /v1/compose/generate")
        var endpoint: String?

        @Option(name: .customLong("max-attempts"), help: "Maximum constrained generation + validation attempts (1-6, default: 3)")
        var maxAttempts: Int = 3

        @Option(name: .customLong("max-tokens"), help: "Maximum tokens per attempt (default: 2048)")
        var maxTokens: Int = 2048

        @Option(name: .customLong("temperature"), help: "Sampling temperature (default: 0)")
        var temperature: Double = 0.0

        @Option(name: .customLong("set"), help: "Override a variable declared under variables in --file: --set name=value (repeatable)")
        var assignments: [String] = []

        @Option(name: .customLong("profile"), help: "Turn on a profile declared in --file (repeatable)")
        var profiles: [String] = []

        func validate() throws {
            guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("--prompt must not be empty")
            }
            guard graphName == ComposeSpec.defaultPipeline
                    || (!graphName.isEmpty && graphName.allSatisfy({ $0.isLowercase || $0.isNumber || $0 == "-" }))
            else {
                throw ValidationError("--graph must use lowercase letters, digits, and -")
            }
            guard (1 ... 6).contains(maxAttempts) else {
                throw ValidationError("--max-attempts must lie between 1 and 6")
            }
            guard maxTokens > 0 else {
                throw ValidationError("--max-tokens must be positive")
            }
            guard temperature.isFinite && temperature >= 0 else {
                throw ValidationError("--temperature must be a non-negative finite number")
            }
            if let endpoint {
                guard let url = URL(string: endpoint),
                      let scheme = url.scheme?.lowercased(),
                      scheme == "http" || scheme == "https",
                      let host = url.host, !host.isEmpty
                else {
                    throw ValidationError("invalid --endpoint URL: \(endpoint) (must use http or https with a host)")
                }
            }
            for assignment in assignments where !assignment.contains("=") {
                throw ValidationError("--set takes name=value, not \(assignment)")
            }
        }

        func run() async throws {
            let outcomeYAML = try await execute(generator: nil)
            if let out {
                let target = URL(fileURLWithPath: (out as NSString).expandingTildeInPath)
                try outcomeYAML.write(to: target, atomically: true, encoding: .utf8)
                ComposeCommand.log("wrote Compose v3 graph to \(target.path)")
            } else {
                print(outcomeYAML, terminator: "")
            }
        }

        func execute(generator: ComposeGraphGenerator?) async throws -> String {
            let loaded = try loadBase()
            let baseSpec = loaded?.spec
            let catalog = ComposeGraphCapabilityCatalog.from(
                spec: baseSpec,
                defaultModelId: model ?? "chat",
                tools: localTools(for: baseSpec)
            )
            let request = ComposeGraphGeneratorCore.Request(
                prompt: prompt,
                graphName: graphName,
                maxAttempts: maxAttempts,
                maxTokens: maxTokens,
                temperature: temperature
            )
            if let generator {
                return try await generator.generate(request, catalog: catalog, baseSpec: baseSpec).yaml
            }
            if let endpointURL = resolveEndpointURL(baseSpec: baseSpec) {
                return try await callRemote(endpointURL, rawYAML: loaded?.yaml, context: loaded?.context)
            }
            let resolvedPath = try resolveModelPath(try resolveLocalModelSource(baseSpec: baseSpec))
            let engine = MLXInferenceEngine()
            let orchestrator = ModelOrchestratorActor(engine: engine)
            try await orchestrator.loadModel(path: resolvedPath)
            defer {
                await withTaskCancellationShield {
                    await orchestrator.shutdown()
                }
            }
            return try await ComposeGraphGenerator(orchestrator: orchestrator)
                .generate(request, catalog: catalog, baseSpec: baseSpec)
                .yaml
        }
    }
}

extension ComposeCommand.Generate {
    func loadBase() throws -> (spec: ComposeSpec, yaml: String, context: ComposeContext)? {
        guard let file else { return nil }
        let context = ComposeContext.machine.overriding(assignments: assignments, profiles: profiles)
        do {
            let source = try ComposeFile.read(file)
            let resolvedContext = source.isFile ? context.with(base: file) : context
            let spec = try ComposeFile.parse(source.text, file: source.file, context: resolvedContext)
            return (spec, source.text, resolvedContext)
        } catch {
            ComposeCommand.log("\(red("[error]")) \(error.description)")
            throw ExitCode.failure
        }
    }

    func localTools(for baseSpec: ComposeSpec?) -> [String] {
        guard let mcp = baseSpec?.mcp else {
            return MCPToolCatalog.toolNames()
        }
        let filter = (try? MCPToolFilter(enable: mcp.enable, disable: mcp.disable)) ?? .standard
        return MCPToolCatalog.toolNames(researchTools: mcp.researchTools, filter: filter)
    }

    func resolveEndpointURL(baseSpec: ComposeSpec?) -> URL? {
        if let endpoint {
            return URL(string: endpoint)
        }
        guard model == nil else { return nil }
        let running = if let baseSpec {
            ComposeRecord.running(baseSpec.name)
        } else {
            ComposeRecord.all().first
        }
        return running.flatMap { URL(string: "http://127.0.0.1:\($0.port)") }
    }

    func remoteRequestBody(rawYAML: String?, context: ComposeContext?) -> [String: Any] {
        var body: [String: Any] = [
            "prompt": prompt,
            "graph_name": graphName,
            "max_attempts": maxAttempts,
            "max_tokens": maxTokens,
            "temperature": temperature,
        ]
        if let model { body["model"] = model }
        if let rawYAML { body["yaml"] = rawYAML }
        if let basePath = context?.base?.path, !basePath.isEmpty { body["base"] = basePath }
        let variables = context?.variables ?? ComposeContext.machine.overriding(assignments: assignments, profiles: profiles).variables
        if !variables.isEmpty { body["variables"] = variables }
        if !profiles.isEmpty { body["profiles"] = profiles }
        return body
    }

    private func resolveLocalModelSource(baseSpec: ComposeSpec?) throws -> String {
        if let model, !model.isEmpty { return model }
        if let baseSpec {
            if let graphModel = baseSpec.firstLocalGraphModel, let source = baseSpec.local(graphModel) {
                return source
            }
            if !baseSpec.answer.isEmpty, let source = baseSpec.local(baseSpec.answer) {
                return source
            }
            if let firstLocal = baseSpec.models.keys.sorted().compactMap({ baseSpec.local($0) }).first {
                return firstLocal
            }
        }
        throw ValidationError("specify --model <repo-or-path>, --endpoint <url>, or a --file with a local model")
    }

    private func resolveModelPath(_ source: String) throws -> String {
        let expanded = (source as NSString).expandingTildeInPath
        if FileManager.default.fileExists(atPath: expanded) { return expanded }
        if let cached = ModelCache.resolve(repoId: source)?.path { return cached }
        throw ValidationError("Model '\(source)' is not in the local cache; run `basalt models download \(source)` first")
    }

    private func callRemote(_ baseURL: URL, rawYAML: String?, context: ComposeContext?) async throws -> String {
        let url = baseURL.appendingPathComponent("v1/compose/generate")
        let body = remoteRequestBody(rawYAML: rawYAML, context: context)
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 1800
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        if let key = ProcessInfo.processInfo.environment["BASALT_API_KEY"] {
            request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        }
        let (data, response) = try await URLSession.shared.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard status == 200,
              let decoded = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let yaml = decoded["yaml"] as? String
        else {
            ComposeCommand.log("\(red("[error]")) /v1/compose/generate returned \(status): \(ComposeCommand.message(data))")
            throw ExitCode.failure
        }
        return yaml
    }
}
