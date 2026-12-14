import Foundation
import GraphQL
import BasaltCore

package struct GraphQLOutcome: Sendable {
    package let statusCode: Int
    package let bodyData: Data
    package let errorMessages: [String]
}

package struct GraphQLExecutor: Sendable {
    package let readModel: ReadModelSource
    package let orchestrator: any ModelOrchestrating
    package let pipelines: PipelineRegistry?
    package let compose: ComposeControl?
    package let graphServices: GraphServices?
    package let timeout: Duration

    package init(
        readModel: ReadModelSource,
        orchestrator: any ModelOrchestrating,
        pipelines: PipelineRegistry? = nil,
        compose: ComposeControl? = nil,
        graphServices: GraphServices? = nil,
        timeout: Duration = GraphQLQueryLimits.timeout
    ) {
        self.readModel = readModel
        self.orchestrator = orchestrator
        self.pipelines = pipelines
        self.compose = compose
        self.graphServices = graphServices
        self.timeout = timeout
    }

    package func execute(rawBody: Data, allowMutations: Bool) async -> GraphQLOutcome {
        guard rawBody.count <= GraphQLQueryLimits.maxBodyBytes else {
            return errorOutcome(
                statusCode: 400,
                message: "GraphQL request body exceeds \(GraphQLQueryLimits.maxBodyBytes) byte limit",
                code: BasaltError.invalidRequestStructure(details: "").graphQLCode
            )
        }
        let request: GraphQLRequest
        do {
            request = try decodeRequest(from: rawBody)
        } catch {
            return errorOutcome(
                statusCode: 400,
                message: "Invalid GraphQL JSON request: \(error.localizedDescription)",
                code: BasaltError.invalidRequestStructure(details: "").graphQLCode
            )
        }
        return await execute(request: request, allowMutations: allowMutations)
    }

    package func execute(
        query: String,
        variables: [String: Any] = [:],
        operationName: String? = nil,
        allowMutations: Bool
    ) async -> GraphQLOutcome {
        do throws(BasaltError) {
            try GraphQLQueryLimits.validateRawRequest(query: query, operationName: operationName, variables: variables)
        } catch {
            return errorOutcome(statusCode: 400, message: error.localizedDescription, code: error.graphQLCode)
        }
        let mapVariables = Self.convertVariables(variables)
        let request = GraphQLRequest(query: query, operationName: operationName, variables: mapVariables)
        return await execute(request: request, allowMutations: allowMutations)
    }

    package func execute(request: GraphQLRequest, allowMutations: Bool) async -> GraphQLOutcome {
        do throws(BasaltError) {
            try GraphQLQueryLimits.validateMapRequest(
                query: request.query,
                operationName: request.operationName,
                variables: request.variables
            )
        } catch {
            return errorOutcome(statusCode: 400, message: error.localizedDescription, code: error.graphQLCode)
        }
        let schema: GraphQLSchema
        do {
            schema = try GraphQLSchemaDefinition.makeSchema()
        } catch {
            return errorOutcome(
                statusCode: 500,
                message: "GraphQL schema initialization failed: \(error.localizedDescription)",
                code: BasaltError.inferenceError("").graphQLCode
            )
        }
        return await executeWithTimeout(schema: schema, request: request, allowMutations: allowMutations)
    }

    private enum ValidationResult {
        case valid(Document)
        case rejected(GraphQLOutcome)
    }

    private func preValidate(schema: GraphQLSchema, request: GraphQLRequest, allowMutations: Bool) -> ValidationResult {
        do throws(BasaltError) {
            try GraphQLQueryLimits.validateLexicalNesting(request.query)
        } catch {
            return .rejected(errorOutcome(statusCode: 400, message: error.localizedDescription, code: error.graphQLCode))
        }
        let document: Document
        do {
            document = try parse(source: Source(body: request.query, name: "GraphQL request"))
        } catch let error as GraphQLError {
            return .rejected(outcome(statusCode: 400, data: nil, errors: [withCode(error, defaultCode: "invalidRequestStructure")]))
        } catch {
            return .rejected(errorOutcome(statusCode: 400, message: error.localizedDescription, code: "invalidRequestStructure"))
        }
        do throws(BasaltError) {
            try GraphQLQueryLimits.validate(
                document: document,
                operationName: request.operationName,
                variables: request.variables,
                allowMutations: allowMutations
            )
        } catch {
            return .rejected(errorOutcome(statusCode: 400, message: error.localizedDescription, code: error.graphQLCode))
        }
        let validationErrors = validate(schema: schema, ast: document)
        if !validationErrors.isEmpty {
            return .rejected(outcome(
                statusCode: 400,
                data: nil,
                errors: validationErrors.map { withCode($0, defaultCode: "invalidRequestStructure") }
            ))
        }
        return .valid(document)
    }

    private func executeWithTimeout(
        schema: GraphQLSchema,
        request: GraphQLRequest,
        allowMutations: Bool
    ) async -> GraphQLOutcome {
        let runtime = makeRuntimeContext()
        let timeoutDuration = timeout
        let source = readModel
        do {
            return try await withThrowingTaskGroup(of: GraphQLOutcome.self) { group in
                group.addTask {
                    try Task.checkCancellation()
                    let document: Document
                    switch preValidate(schema: schema, request: request, allowMutations: allowMutations) {
                    case .rejected(let rejection):
                        return rejection
                    case .valid(let parsed):
                        document = parsed
                    }
                    try Task.checkCancellation()
                    let needsSearches = GraphQLQueryLimits.requestsComposeSearches(in: document, operationName: request.operationName)
                    let model = await source.snapshot(includePersistedSearches: needsSearches)
                    try Task.checkCancellation()
                    let root = GraphQLReadModelProjection.project(model)
                    let result = try await GraphQL.execute(
                        schema: schema,
                        documentAST: document,
                        rootValue: root,
                        context: runtime,
                        variableValues: request.variables,
                        operationName: request.operationName
                    )
                    let normalizedErrors = result.errors.map { withCode($0, defaultCode: "invalidRequestStructure") }
                    return outcome(statusCode: 200, data: result.data, errors: normalizedErrors)
                }
                group.addTask {
                    try await Task.sleep(for: timeoutDuration)
                    throw BasaltError.inferenceError("GraphQL execution timed out")
                }
                guard let first = try await group.next() else {
                    throw BasaltError.cancelled
                }
                group.cancelAll()
                return first
            }
        } catch let error as BasaltError {
            return errorOutcome(statusCode: 200, message: error.localizedDescription, code: error.graphQLCode)
        } catch {
            return errorOutcome(statusCode: 200, message: error.localizedDescription, code: BasaltError.cancelled.graphQLCode)
        }
    }
}
