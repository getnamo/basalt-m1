import BasaltCore
import Foundation

extension MCPToolCatalog {
    static var visionConceptsDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: "vision_concepts",
            description: "Experiment: Vision concept/prototype and self-attributing group heads (cbm, protopnet, pipnet, craft, qpm, chiqpm, sop) on SigLIP-2 patch embeddings. Returns exact additive logits, concept contributions, normalized patch heatmap, orthogonality/NMF diagnostics, and deletion curve + AUC. Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "image": ["description": "Image as data:<mime>;base64,... URI, {data, mime} object, or {path} inside --image-dir"],
                "imageUrl": ["type": "string", "description": "Alternative to image: data:<mime>;base64,... URI"],
                "head": ["type": "string", "enum": VisionConceptHeadKind.allCases.map(\.rawValue), "description": "Concept/prototype head (default: sop)"],
                "concepts": ["type": "array", "items": ["type": "string"], "maxItems": VisionConceptLimits.maxConcepts, "description": "Optional concept prompts encoded via SigLIP-2 text tower"],
                "classLabels": ["type": "array", "items": ["type": "string"], "maxItems": VisionConceptLimits.maxClasses, "description": "Optional class label prompts encoded via SigLIP-2 text tower"],
                "interventions": ["type": "object", "description": "Optional CBM concept index->value interventions"],
                "gridRows": ["type": "integer", "minimum": 1, "maximum": 14, "description": "Patch grid rows (default: 4)"],
                "gridCols": ["type": "integer", "minimum": 1, "maximum": 14, "description": "Patch grid columns (default: 4)"],
                "numPrototypes": ["type": "integer", "minimum": 1, "maximum": 128, "description": "Prototype or NMF concept count (default: 8)"],
                "numGroups": ["type": "integer", "minimum": 1, "maximum": 32, "description": "Group count for SOP/CHiQPM (default: 4)"],
                "sparsityK": ["type": "integer", "minimum": 1, "maximum": 128, "description": "Top-K sparsity cap for QPM/CHiQPM (default: 4)"],
                "nmfIterations": ["type": "integer", "minimum": 1, "maximum": 256, "description": "CRAFT NMF multiplicative update iterations (default: 32)"],
                "curveSteps": ["type": "integer", "minimum": 0, "maximum": 32, "description": "Deletion curve steps (default: 8)"],
                "seed": ["type": "integer", "minimum": 0, "description": "Deterministic SplitMix64 seed (default: 0)"],
            ], required: [])
        )
    }

    static func parseVisionConceptsInput(
        _ args: [String: Any]?,
        imageDirectories: [URL]
    ) throws(MCPFailure) -> VisionConceptRequest {
        let image = try parseImage1201(args, allowedIn: imageDirectories)
        let head = try parseHead1201(args) ?? .sop
        let concepts = try parseStringList1201("concepts", in: args)
        let classLabels = try parseStringList1201("classLabels", in: args)
        let interventions = try parseInterventions1201(args)
        var request = VisionConceptRequest(
            image: image, head: head, concepts: concepts, classLabels: classLabels, interventions: interventions
        )
        request.gridRows = try MCPArguments.integer("gridRows", in: args, VisionConceptLimits.gridAxisRange) ?? 4
        request.gridCols = try MCPArguments.integer("gridCols", in: args, VisionConceptLimits.gridAxisRange) ?? 4
        request.numPrototypes = try MCPArguments.integer("numPrototypes", in: args, VisionConceptLimits.prototypeRange) ?? 8
        request.numGroups = try MCPArguments.integer("numGroups", in: args, VisionConceptLimits.groupRange) ?? 4
        request.sparsityK = try MCPArguments.integer("sparsityK", in: args, VisionConceptLimits.prototypeRange) ?? 4
        request.nmfIterations = try MCPArguments.integer("nmfIterations", in: args, VisionConceptLimits.nmfIterRange) ?? 32
        request.curveSteps = try MCPArguments.integer("curveSteps", in: args, VisionConceptLimits.curveStepsRange) ?? 8
        let seedInt = try MCPArguments.integer("seed", in: args, ResearchCall.nonNegative) ?? 0
        request.seed = UInt64(seedInt)
        do throws(BasaltError) {
            try request.validate()
        } catch {
            throw MCPFailure(error)
        }
        return request
    }

    private static func parseImage1201(_ args: [String: Any]?, allowedIn directories: [URL]) throws(MCPFailure) -> ImageInput {
        let imageUrl = try MCPArguments.string("imageUrl", in: args)
        do throws(BasaltError) {
            if let url = imageUrl { return try ImageInput(url: url) }
            guard let raw = MCPArguments.present("image", in: args) else {
                throw .invalidRequestStructure(details: "vision_concepts requires image or imageUrl")
            }
            if let uri = raw as? String { return try ImageInput(url: uri) }
            if let object = raw as? [String: Any] { return try MCPImages.image(object, allowedIn: directories) }
            throw .invalidRequestStructure(details: "vision_concepts: image must be a data: URI string or {data, mime} / {path} object")
        } catch {
            throw MCPFailure(error)
        }
    }

    private static func parseHead1201(_ args: [String: Any]?) throws(MCPFailure) -> VisionConceptHeadKind? {
        guard let raw = try MCPArguments.string("head", in: args) else { return nil }
        guard let value = VisionConceptHeadKind(rawValue: raw.lowercased()) else {
            let allowed = VisionConceptHeadKind.allCases.map(\.rawValue).joined(separator: ", ")
            throw .invalidParams("Invalid head '\(raw)'; expected one of: \(allowed)")
        }
        return value
    }

    private static func parseStringList1201(_ key: String, in args: [String: Any]?) throws(MCPFailure) -> [String] {
        guard let raw = MCPArguments.present(key, in: args) else { return [] }
        guard let items = raw as? [String] else {
            throw .invalidParams("\(key) must be an array of strings")
        }
        return items
    }

    private static func parseInterventions1201(_ args: [String: Any]?) throws(MCPFailure) -> [Int: Double] {
        guard let raw = MCPArguments.present("interventions", in: args) else { return [:] }
        guard let dict = raw as? [String: Any] else {
            throw .invalidParams("interventions must be an object mapping concept index to finite number")
        }
        var out: [Int: Double] = [:]
        for (key, value) in dict {
            guard let idx = Int(key), idx >= 0,
                  !MCPArguments.isJSONBoolean(value),
                  let num = (value as? Double) ?? (value as? Int).map(Double.init),
                  num.isFinite else {
                throw .invalidParams("interventions entry '\(key)' must have non-negative integer key and finite numeric value")
            }
            out[idx] = num
        }
        return out
    }
}

extension MCPServer {
    func visionConcepts(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let request = try MCPToolCatalog.parseVisionConceptsInput(args, imageDirectories: imageDirectories)
        do throws(BasaltError) {
            guard let conceptEngine = embeddings as? any VisionConceptAttributing else {
                throw .invalidRequestStructure(details: "vision_concepts: no SigLIP-2 embedding model is loaded; start serve with --embedding-model")
            }
            return .json(try await conceptEngine.explainVisionConcepts(request, yieldingTo: orchestrator.gate))
        } catch {
            throw MCPFailure(error)
        }
    }
}
