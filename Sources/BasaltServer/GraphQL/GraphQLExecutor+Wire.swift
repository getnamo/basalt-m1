import Foundation
import GraphQL
import BasaltCore

extension GraphQLExecutor {
    package func execute(query: String, model: BasaltReadModel) async -> GraphQLOutcome {
        do {
            let schema = try GraphQLSchemaDefinition.makeSchema()
            let document = try parse(source: Source(body: query, name: "GraphQL request"))
            let root = GraphQLReadModelProjection.project(model)
            let result = try await GraphQL.execute(
                schema: schema,
                documentAST: document,
                rootValue: root,
                context: makeRuntimeContext()
            )
            let normalizedErrors = result.errors.map { withCode($0, defaultCode: "invalidRequestStructure") }
            return outcome(statusCode: 200, data: result.data, errors: normalizedErrors)
        } catch {
            return errorOutcome(statusCode: 400, message: error.localizedDescription, code: "invalidRequestStructure")
        }
    }

    func makeRuntimeContext() -> GraphQLRuntimeContext {
        let composeControl = compose
        let registry = pipelines
        let chat = orchestrator
        let services = graphServices ?? GraphServices()
        return GraphQLRuntimeContext(
            applyCompose: { applyRequest throws(BasaltError) in
                guard let composeControl else {
                    throw .invalidRequestStructure(details: "compose is not active on this server")
                }
                return try await composeControl.apply(applyRequest)
            },
            runPipeline: { graphName, text, task throws(BasaltError) in
                try await Self.executePipelineMutation(
                    graphName: graphName,
                    text: text,
                    task: task,
                    registry: registry,
                    orchestrator: chat,
                    services: services
                )
            }
        )
    }

    static func executePipelineMutation(
        graphName: String,
        text: String?,
        task: String?,
        registry: PipelineRegistry?,
        orchestrator: any ModelOrchestrating,
        services: GraphServices
    ) async throws(BasaltError) -> ComposeRunReceipt {
        guard let registry, let system = await registry.system(graphName) else {
            throw .invalidRequestStructure(details: "no pipeline or graph named '\(graphName)'")
        }
        if let graphSystem = system.graph {
            return try await runGraphMutation(graphSystem: graphSystem, stages: system.stages, text: text, task: task, orchestrator: orchestrator, services: services)
        }
        let parsed = try PipelineRequest(attachments: [], text: text, questions: system.stages.questions, task: task, pages: nil)
        let runner = PipelineRunner(chat: orchestrator, decisions: system.decisions, stages: system.stages)
        let (_, runReceipt) = try await runner.runWithReceipt(
            parsed,
            graph: graphName,
            origin: RequestOrigin(source: "graphql", endpoint: "/v1/graphql", stream: false),
            sessionId: nil
        )
        return runReceipt
    }

    private static func runGraphMutation(
        graphSystem: GraphRuntimeSystem,
        stages: PipelineStages,
        text: String?,
        task: String?,
        orchestrator: any ModelOrchestrating,
        services: GraphServices
    ) async throws(BasaltError) -> ComposeRunReceipt {
        let input = try GraphInput(text: text, questions: stages.questions, task: task).validated()
        let runner = GraphRunner(chat: orchestrator, system: graphSystem, services: services)
        let (_, runReceipt) = try await runner.runWithReceipt(
            input,
            origin: RequestOrigin(source: "graphql", endpoint: "/v1/graphql", stream: false),
            sessionId: nil
        )
        return runReceipt
    }
}

extension GraphQLExecutor {
    func decodeRequest(from data: Data) throws -> GraphQLRequest {
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let query = json["query"] as? String else {
            throw BasaltError.invalidRequestStructure(details: "GraphQL request must be a JSON object with 'query'")
        }
        let opName = json["operationName"] as? String
        let rawVars = json["variables"] as? [String: Any] ?? [:]
        try GraphQLQueryLimits.validateRawRequest(query: query, operationName: opName, variables: rawVars)
        return GraphQLRequest(query: query, operationName: opName, variables: Self.convertVariables(rawVars))
    }

    static func convertVariables(_ raw: [String: Any]) -> [String: Map] {
        var out: [String: Map] = [:]
        for (key, value) in raw {
            out[key] = convertToMap(value)
        }
        return out
    }

    private static func convertToMap(_ value: Any) -> Map {
        switch value {
        case is NSNull: return .null
        case let b as Bool: return .bool(b)
        case let num as NSNumber:
            if CFBooleanGetTypeID() == CFGetTypeID(num) { return .bool(num.boolValue) }
            let doubleVal = num.doubleValue
            if doubleVal.isFinite, floor(doubleVal) == doubleVal, abs(doubleVal) < 9223372036854775808.0 {
                return .int(num.intValue)
            }
            return .double(doubleVal.isFinite ? doubleVal : 0)
        case let s as String: return .string(s)
        case let arr as [Any]: return .array(arr.map(convertToMap))
        case let dict as [String: Any]:
            var ordered: [String: Map] = [:]
            for (k, v) in dict { ordered[k] = convertToMap(v) }
            return .dictionary(.init(uniqueKeysWithValues: ordered.sorted { $0.key < $1.key }))
        default: return .null
        }
    }

    func withCode(_ error: GraphQLError, defaultCode: String) -> GraphQLError {
        if error.extensions["code"] != nil { return error }
        let code = (error.originalError as? BasaltError)?.graphQLCode ?? defaultCode
        let message = (error.originalError as? BasaltError)?.localizedDescription ?? error.message
        var extensions = error.extensions
        extensions["code"] = .string(code)
        return GraphQLError(message: message, locations: error.locations, path: error.path, extensions: extensions)
    }

    func errorOutcome(statusCode: Int, message: String, code: String) -> GraphQLOutcome {
        let error = GraphQLError(message: message, extensions: ["code": .string(code)])
        return outcome(statusCode: statusCode, data: nil, errors: [error])
    }

    func outcome(statusCode: Int, data: Map?, errors: [GraphQLError]) -> GraphQLOutcome {
        var payload: [String: Any] = [:]
        if let data { payload["data"] = Self.mapToJSONObject(data) }
        if !errors.isEmpty { payload["errors"] = errors.map(Self.errorToJSONObject) }
        let encoded = (try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])) ?? Data("{}".utf8)
        return GraphQLOutcome(statusCode: statusCode, bodyData: encoded, errorMessages: errors.map(\.message))
    }

    private static func mapToJSONObject(_ map: Map) -> Any {
        switch map {
        case .undefined, .null: return NSNull()
        case .bool(let b): return b
        case .number(let n):
            switch n.storageType {
            case .bool: return n.boolValue
            case .int: return n.intValue
            case .double, .unknown: return n.doubleValue.isFinite ? n.doubleValue : 0
            }
        case .string(let s): return s
        case .array(let items): return items.map(mapToJSONObject)
        case .dictionary(let dict):
            var out: [String: Any] = [:]
            for (k, v) in dict where !v.isUndefined { out[k] = mapToJSONObject(v) }
            return out
        }
    }

    private static func errorToJSONObject(_ error: GraphQLError) -> [String: Any] {
        var dict: [String: Any] = ["message": error.message]
        if !error.locations.isEmpty {
            dict["locations"] = error.locations.map { ["line": $0.line, "column": $0.column] }
        }
        if !error.path.elements.isEmpty {
            dict["path"] = error.path.elements.map { element -> Any in
                if let key = element.keyValue { return key }
                if let index = element.indexValue { return index }
                return ""
            }
        }
        if !error.extensions.isEmpty {
            var ext: [String: Any] = [:]
            for (k, v) in error.extensions where !v.isUndefined { ext[k] = mapToJSONObject(v) }
            dict["extensions"] = ext
        }
        return dict
    }
}
