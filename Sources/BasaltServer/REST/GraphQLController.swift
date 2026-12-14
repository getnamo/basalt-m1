import Foundation
import HTTPTypes
import Hummingbird
import BasaltCore

struct GraphQLController: Sendable {
    static let bodyLimit = GraphQLQueryLimits.maxBodyBytes

    let executor: GraphQLExecutor

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/graphql", use: postQuery)
        group.get("/graphql/schema", use: getSchema)
    }

    @Sendable
    func postQuery(request: Request, context: BasicRequestContext) async throws -> Response {
        let data: Data
        do {
            let buffer = try await request.body.collect(upTo: Self.bodyLimit)
            data = Data(buffer.readableBytesView)
        } catch let httpError as any HTTPResponseError where httpError.status == .contentTooLarge {
            return ProviderErrorResponse.response(
                status: .contentTooLarge,
                message: "Request body exceeds \(Self.bodyLimit) byte limit.",
                path: "/v1/graphql"
            )
        }
        let outcome = await executor.execute(rawBody: data, allowMutations: true)
        var headers = HTTPFields()
        headers[.contentType] = "application/json; charset=utf-8"
        return Response(
            status: HTTPResponse.Status(code: outcome.statusCode),
            headers: headers,
            body: .init(byteBuffer: ByteBuffer(data: outcome.bodyData))
        )
    }

    @Sendable
    func getSchema(request: Request, context: BasicRequestContext) async throws -> Response {
        var headers = HTTPFields()
        headers[.contentType] = "text/plain; charset=utf-8"
        return Response(
            status: .ok,
            headers: headers,
            body: .init(byteBuffer: ByteBuffer(string: GraphQLSchemaDefinition.sdl))
        )
    }
}
