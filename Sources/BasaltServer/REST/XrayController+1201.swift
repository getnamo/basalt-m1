import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

struct VisionConceptsRESTRequest: Decodable, Sendable {
    let image: ImageInput
    let head: VisionConceptHeadKind
    let concepts: [String]
    let classLabels: [String]
    let interventions: [Int: Double]
    let gridRows: Int
    let gridCols: Int
    let numPrototypes: Int
    let numGroups: Int
    let sparsityK: Int
    let nmfIterations: Int
    let curveSteps: Int
    let seed: UInt64

    private enum CodingKeys: String, CodingKey {
        case image, head, concepts, classLabels, interventions
        case gridRows, gridCols, numPrototypes, numGroups, sparsityK, nmfIterations, curveSteps, seed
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
        head = try c.decodeIfPresent(VisionConceptHeadKind.self, forKey: .head) ?? .sop
        concepts = try c.decodeIfPresent([String].self, forKey: .concepts) ?? []
        classLabels = try c.decodeIfPresent([String].self, forKey: .classLabels) ?? []
        interventions = try Self.decodeInterventions(c)
        gridRows = try c.decodeIfPresent(Int.self, forKey: .gridRows) ?? 4
        gridCols = try c.decodeIfPresent(Int.self, forKey: .gridCols) ?? 4
        numPrototypes = try c.decodeIfPresent(Int.self, forKey: .numPrototypes) ?? 8
        numGroups = try c.decodeIfPresent(Int.self, forKey: .numGroups) ?? 4
        sparsityK = try c.decodeIfPresent(Int.self, forKey: .sparsityK) ?? 4
        nmfIterations = try c.decodeIfPresent(Int.self, forKey: .nmfIterations) ?? 32
        curveSteps = try c.decodeIfPresent(Int.self, forKey: .curveSteps) ?? 8
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 0
    }

    private static func decodeInterventions(
        _ container: KeyedDecodingContainer<CodingKeys>
    ) throws -> [Int: Double] {
        guard let raw = try container.decodeIfPresent([String: Double].self, forKey: .interventions) else {
            return [:]
        }
        var out: [Int: Double] = [:]
        out.reserveCapacity(raw.count)
        for (key, value) in raw {
            guard let idx = Int(key), idx >= 0, value.isFinite else {
                throw BasaltError.invalidRequestStructure(details: "vision_concepts: invalid intervention '\(key)=\(value)'")
            }
            out[idx] = value
        }
        return out
    }

    func toCoreRequest() throws(BasaltError) -> VisionConceptRequest {
        var req = VisionConceptRequest(
            image: image, head: head, concepts: concepts, classLabels: classLabels, interventions: interventions
        )
        req.gridRows = gridRows
        req.gridCols = gridCols
        req.numPrototypes = numPrototypes
        req.numGroups = numGroups
        req.sparsityK = sparsityK
        req.nmfIterations = nmfIterations
        req.curveSteps = curveSteps
        req.seed = seed
        try req.validate()
        return req
    }
}

extension XrayController {
    func addVisionConcepts1201Routes(to group: RouterGroup<BasicRequestContext>) {
        group.post("/xray/vision-concepts", use: visionConcepts)
        group.post("/explain/vision-concepts", use: visionConcepts)
    }

    @Sendable
    func visionConcepts(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows("vision_concepts", researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: "vision_concepts")
        }
        let path = "/v1/explain/vision-concepts"
        let buffer: ByteBuffer
        do {
            buffer = try await request.body.collect(upTo: Self.vlmBodyLimit)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return ProviderErrorResponse.response(status: .contentTooLarge, message: "Request body too large.", path: path)
        }
        let dto: VisionConceptsRESTRequest
        do {
            dto = try JSONDecoder().decode(VisionConceptsRESTRequest.self, from: Data(buffer.readableBytesView))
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
        do {
            let coreRequest = try dto.toCoreRequest()
            guard let conceptEngine = embeddings as? any VisionConceptAttributing else {
                throw BasaltError.invalidRequestStructure(
                    details: "vision_concepts: no SigLIP-2 embedding model is loaded; start serve with --embedding-model"
                )
            }
            let report = try await conceptEngine.explainVisionConcepts(coreRequest, yieldingTo: orchestrator.gate)
            return Self.jsonResponse(try JSONEncoder().encode(report))
        } catch {
            return ProviderErrorResponse.response(for: error, path: path)
        }
    }
}
