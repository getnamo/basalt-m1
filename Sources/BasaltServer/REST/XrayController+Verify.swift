import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

extension XrayController {
    static let verifyBodyLimit = VerifyLimits.maxBodyBytes
    static let verifyToolName = "verify_checkpoint"

    func addVerifyRoutes(to group: RouterGroup<BasicRequestContext>) {
        group.post("/verify", use: verify)
    }

    @Sendable
    func verify(request: Request, context: BasicRequestContext) async throws -> Response {
        try await handleVerify(request: request, allowedRoots: VerifyPathPolicy.defaultAllowedRoots())
    }

    func handleVerify(request: Request, allowedRoots: [URL]) async throws -> Response {
        guard toolFilter.allows(Self.verifyToolName, researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: Self.verifyToolName)
        }
        let buffer: ByteBuffer
        do {
            buffer = try await request.body.collect(upTo: Self.verifyBodyLimit)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return ProviderErrorResponse.response(
                status: .contentTooLarge,
                message: "Request body exceeds \(Self.verifyBodyLimit) byte limit.",
                path: "/v1/verify"
            )
        }
        let data = Data(buffer.readableBytesView)
        do {
            var sanitized = try VerifyJSONCodec.decodeRequest(from: data)
            sanitized.modelPath = try sanitized.modelPath.map {
                try VerifyPathPolicy.validateCheckpointDirectory($0, allowedRoots: allowedRoots)
            }
            sanitized.corpusPath = try sanitized.corpusPath.map {
                try VerifyPathPolicy.validateRegularFilePath($0, allowedRoots: allowedRoots, maxBytes: VerifyLimits.maxCorpusBytes)
            }
            sanitized.allowedRoots = allowedRoots
            let finalRequest = sanitized
            let report = try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).verifyCheckpoint(finalRequest)
            }
            return Self.jsonResponse(try VerifyJSONCodec.encode(report))
        } catch {
            return ProviderErrorResponse.response(for: error, path: "/v1/verify")
        }
    }
}
