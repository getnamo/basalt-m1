import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

struct VLMAttributionRESTRequest: Decodable, Sendable {
    let image: ImageInput
    let text: String
    let backend: CrossModalAttributionBackend?
    let textSpans: [String]?
    let gridRows: Int
    let gridCols: Int
    let method: CrossModalAttributionMethod
    let objective: CrossModalScoreObjective?
    let exact: Bool
    let budget: Int
    let maskProb: Double
    let seed: UInt64
    let curveSteps: Int
    let topInteractions: Int
    let targetToken: String?
    let foilToken: String?
    let targetTokenID: Int?
    let foilTokenID: Int?
    let applyMSRResidual: Bool

    private enum CodingKeys: String, CodingKey {
        case image, text, backend, textSpans, gridRows, gridCols, method, objective
        case exact, budget, maskProb, seed, curveSteps, topInteractions
        case targetToken, foilToken, targetTokenID, foilTokenID, applyMSRResidual
        case imageUrl = "image_url"
    }

    private struct RawImageObject: Decodable {
        let data: String
        let mime: String
    }

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        if let url = try c.decodeIfPresent(String.self, forKey: .imageUrl) {
            image = try ImageInput(url: url)
        } else if let str = try? c.decode(String.self, forKey: .image) {
            image = try ImageInput(url: str)
        } else {
            let obj = try c.decode(RawImageObject.self, forKey: .image)
            image = try ImageInput(base64: obj.data, mime: obj.mime)
        }
        text = try c.decode(String.self, forKey: .text)
        backend = try c.decodeIfPresent(CrossModalAttributionBackend.self, forKey: .backend)
        textSpans = try c.decodeIfPresent([String].self, forKey: .textSpans)
        gridRows = try c.decodeIfPresent(Int.self, forKey: .gridRows) ?? 4
        gridCols = try c.decodeIfPresent(Int.self, forKey: .gridCols) ?? 4
        method = try c.decodeIfPresent(CrossModalAttributionMethod.self, forKey: .method) ?? .fixlip
        objective = try c.decodeIfPresent(CrossModalScoreObjective.self, forKey: .objective)
        exact = try c.decodeIfPresent(Bool.self, forKey: .exact) ?? false
        budget = try c.decodeIfPresent(Int.self, forKey: .budget) ?? 256
        maskProb = try c.decodeIfPresent(Double.self, forKey: .maskProb) ?? 0.5
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 0
        curveSteps = try c.decodeIfPresent(Int.self, forKey: .curveSteps) ?? 8
        topInteractions = try c.decodeIfPresent(Int.self, forKey: .topInteractions) ?? 16
        targetToken = try c.decodeIfPresent(String.self, forKey: .targetToken)
        foilToken = try c.decodeIfPresent(String.self, forKey: .foilToken)
        targetTokenID = try c.decodeIfPresent(Int.self, forKey: .targetTokenID)
        foilTokenID = try c.decodeIfPresent(Int.self, forKey: .foilTokenID)
        applyMSRResidual = try c.decodeIfPresent(Bool.self, forKey: .applyMSRResidual) ?? true
    }

    func toCoreRequest() -> CrossModalAttributionRequest {
        var req = CrossModalAttributionRequest(
            image: image, text: text, gridRows: gridRows, gridCols: gridCols, method: method, budget: budget)
        req.textSpans = textSpans
        req.objective = objective
        req.exact = exact
        req.maskProb = maskProb
        req.seed = seed
        req.curveSteps = curveSteps
        req.topInteractions = topInteractions
        req.targetToken = targetToken
        req.foilToken = foilToken
        req.targetTokenID = targetTokenID
        req.foilTokenID = foilTokenID
        req.applyMSRResidual = applyMSRResidual
        return req
    }

    var targetsVLM: Bool {
        if let backend { return backend == .vlm }
        return objective == .vlmLogitMargin
            || targetToken != nil || foilToken != nil || targetTokenID != nil || foilTokenID != nil
    }
}

extension XrayController {
    static var vlmBodyLimit: Int {
        ChatPipeline.textBodyLimit + (ImageInput.maxBytes + 2) / 3 * 4
    }

    @Sendable
    func vlmAttribution(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows("vlm_attribution", researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: "vlm_attribution")
        }
        let path = "/v1/xray/vlm-attribution"
        let buffer: ByteBuffer
        do {
            buffer = try await request.body.collect(upTo: Self.vlmBodyLimit)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return ProviderErrorResponse.response(status: .contentTooLarge, message: "Request body too large.", path: path)
        }
        let dto: VLMAttributionRESTRequest
        do {
            dto = try JSONDecoder().decode(VLMAttributionRESTRequest.self, from: Data(buffer.readableBytesView))
        } catch let error as BasaltError {
            return ProviderErrorResponse.response(for: error, path: path)
        } catch {
            return ProviderErrorResponse.response(
                status: .badRequest,
                message: "Invalid \(path) body: \(error.localizedDescription)",
                error: error,
                shape: .openAI
            )
        }
        let coreRequest = dto.toCoreRequest()
        do {
            let report = try await dispatchVLMAttribution(dto: dto, request: coreRequest)
            return Self.jsonResponse(try JSONEncoder().encode(report))
        } catch {
            return ProviderErrorResponse.response(for: error, path: path)
        }
    }

    private func dispatchVLMAttribution(
        dto: VLMAttributionRESTRequest,
        request: CrossModalAttributionRequest
    ) async throws(BasaltError) -> CrossModalAttributionReport {
        if dto.backend == .siglip2 {
            guard let crossModal = embeddings as? any CrossModalAttributing else {
                throw .invalidRequestStructure(details: "vlm_attribution: no SigLIP-2 embedding model is loaded; start serve with --embedding-model")
            }
            return try await crossModal.attributeCrossModal(request, yieldingTo: orchestrator.gate)
        }
        if !dto.targetsVLM, let crossModal = embeddings as? any CrossModalAttributing {
            return try await crossModal.attributeCrossModal(request, yieldingTo: orchestrator.gate)
        }
        return try await orchestrator.research { model throws(BasaltError) in
            try await ResearchCall.lab(model).runVLMAttribution(request)
        }
    }
}
