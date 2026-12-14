import BasaltAppCore
import BasaltCore
import Foundation

public protocol ArenaModelGateway: Sendable {
    func listModels() async throws -> [String]
    func complete(request: ChatRequest) async throws -> String
}

public struct RESTArenaGateway: ArenaModelGateway {
    public let baseURL: URL
    private let client: EngineClient
    private let session: URLSession

    public init(baseURL: URL, session: URLSession = .engine) {
        self.baseURL = baseURL
        self.client = EngineClient.http(EngineEndpoint(base: baseURL), session: session)
        self.session = session
    }

    public func listModels() async throws -> [String] {
        let url = baseURL.appending(path: "v1/models")
        let (data, response) = try await session.data(from: url)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            throw EngineError.transport("Failed to query /v1/models")
        }
        let decoded = try JSONDecoder().decode(ModelListResponse.self, from: data)
        return decoded.data.map(\.id)
    }

    public func complete(request: ChatRequest) async throws -> String {
        var text = ""
        for try await delta in client.chat(request) {
            if case .text(let chunk) = delta { text += chunk }
        }
        return text
    }

    private struct ModelListResponse: Decodable {
        struct Item: Decodable { let id: String }
        let data: [Item]
    }
}
