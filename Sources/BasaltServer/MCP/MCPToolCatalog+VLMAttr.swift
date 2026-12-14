import Foundation
import BasaltCore

struct MCPVLMAttributionInput: Sendable {
    let request: CrossModalAttributionRequest
    let backend: CrossModalAttributionBackend?

    var targetsVLM: Bool {
        if let backend { return backend == .vlm }
        return request.objective == .vlmLogitMargin
            || request.targetToken != nil || request.foilToken != nil
            || request.targetTokenID != nil || request.foilTokenID != nil
    }
}

extension MCPToolCatalog {
    static var vlmAttributionDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: "vlm_attribution",
            description: "Experiment: FIxLIP weighted 2nd-order Banzhaf and ProxySHAP cross-modal attribution on SigLIP-2 dual encoders and Vision-Language Models (VLMs). Returns 1st-order patch/text-span attributions, cross-modal interaction matrix I_2(patch, span), normalized heatmap, and deletion/insertion faithfulness curves + AUCs. Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "image": ["description": "Image as data:<mime>;base64,... URI, {data, mime} object, or {path} inside --image-dir"],
                "imageUrl": ["type": "string", "description": "Alternative to image: data:<mime>;base64,... URI"],
                "text": ["type": "string", "description": "Text query or prompt to attribute against the image"],
                "backend": ["type": "string", "enum": CrossModalAttributionBackend.allCases.map(\.rawValue), "description": "Target backend: siglip2 or vlm (default: auto)"],
                "textSpans": ["type": "array", "items": ["type": "string"], "description": "Explicit text spans (1...32); defaults to whitespace splitting"],
                "gridRows": ["type": "integer", "minimum": 1, "maximum": 14, "description": "Image patch grid rows (default: 4)"],
                "gridCols": ["type": "integer", "minimum": 1, "maximum": 14, "description": "Image patch grid columns (default: 4)"],
                "method": ["type": "string", "enum": CrossModalAttributionMethod.allCases.map(\.rawValue), "description": "Attribution estimator: fixlip or proxyshap (default: fixlip)"],
                "objective": ["type": "string", "enum": CrossModalScoreObjective.allCases.map(\.rawValue), "description": "Scoring objective (default: calibrated_logit on SigLIP-2, vlm_logit_margin on VLM)"],
                "exact": ["type": "boolean", "description": "Compute exact 2nd-order Banzhaf over all 2^d coalitions when d <= 12 (default: false)"],
                "budget": ["type": "integer", "minimum": 16, "maximum": 4096, "description": "Coalition sample budget (16...4096 SigLIP-2, 16...256 VLM, default: 256)"],
                "maskProb": ["type": "number", "minimum": 0.05, "maximum": 0.95, "description": "Feature inclusion probability p in [0.05, 0.95] (default: 0.5)"],
                "seed": ["type": "integer", "minimum": 0, "description": "Deterministic SplitMix64 sampling seed (default: 0)"],
                "curveSteps": ["type": "integer", "minimum": 0, "maximum": 32, "description": "Deletion/insertion curve steps (default: 8)"],
                "topInteractions": ["type": "integer", "minimum": 1, "maximum": 128, "description": "Maximum ranked cross-modal interactions returned (default: 16)"],
                "targetToken": ["type": "string", "description": "VLM target token text (mutually exclusive with targetTokenID)"],
                "foilToken": ["type": "string", "description": "VLM foil token text (mutually exclusive with foilTokenID)"],
                "targetTokenID": ["type": "integer", "minimum": 0, "description": "VLM target vocabulary token ID"],
                "foilTokenID": ["type": "integer", "minimum": 0, "description": "VLM foil vocabulary token ID"],
                "applyMSRResidual": ["type": "boolean", "description": "Apply MSR residual correction on proxyshap (default: true)"],
            ], required: ["text"])
        )
    }

    static func parseVLMAttributionInput(
        _ args: [String: Any]?,
        imageDirectories: [URL]
    ) throws(MCPFailure) -> MCPVLMAttributionInput {
        let image = try parseImage(args, allowedIn: imageDirectories)
        let text = try MCPArguments.required("text", MCPArguments.string("text", in: args))
        let backend = try parseEnum("backend", in: args, as: CrossModalAttributionBackend.self)
        let method = try parseEnum("method", in: args, as: CrossModalAttributionMethod.self) ?? .fixlip
        let objective = try parseEnum("objective", in: args, as: CrossModalScoreObjective.self)
        let gridRows = try MCPArguments.integer("gridRows", in: args, CrossModalAttributionLimits.gridAxisRange) ?? 4
        let gridCols = try MCPArguments.integer("gridCols", in: args, CrossModalAttributionLimits.gridAxisRange) ?? 4
        let budget = try MCPArguments.integer("budget", in: args, 1 ... CrossModalAttributionLimits.budgetRangeSigLIP.upperBound) ?? 256
        let seedInt = try MCPArguments.integer("seed", in: args, ResearchCall.nonNegative) ?? 0
        var request = CrossModalAttributionRequest(
            image: image, text: text, gridRows: gridRows, gridCols: gridCols, method: method, budget: budget)
        request.textSpans = try parseOptionalStrings("textSpans", in: args)
        request.objective = objective
        request.exact = try MCPArguments.optionalBoolean("exact", in: args) ?? false
        request.maskProb = try MCPArguments.double("maskProb", in: args) ?? 0.5
        request.seed = UInt64(seedInt)
        request.curveSteps = try MCPArguments.integer("curveSteps", in: args, CrossModalAttributionLimits.curveStepsRange) ?? 8
        request.topInteractions = try MCPArguments.integer("topInteractions", in: args, CrossModalAttributionLimits.topInteractionsRange) ?? 16
        request.targetToken = try MCPArguments.string("targetToken", in: args)
        request.foilToken = try MCPArguments.string("foilToken", in: args)
        request.targetTokenID = try MCPArguments.integer("targetTokenID", in: args, ResearchCall.nonNegative)
        request.foilTokenID = try MCPArguments.integer("foilTokenID", in: args, ResearchCall.nonNegative)
        request.applyMSRResidual = try MCPArguments.optionalBoolean("applyMSRResidual", in: args) ?? true
        return MCPVLMAttributionInput(request: request, backend: backend)
    }

    private static func parseImage(_ args: [String: Any]?, allowedIn directories: [URL]) throws(MCPFailure) -> ImageInput {
        let imageUrl = try MCPArguments.string("imageUrl", in: args)
        do throws(BasaltError) {
            if let url = imageUrl {
                return try ImageInput(url: url)
            }
            guard let raw = MCPArguments.present("image", in: args) else {
                throw .invalidRequestStructure(details: "vlm_attribution requires image or imageUrl")
            }
            if let uri = raw as? String {
                return try ImageInput(url: uri)
            }
            if let object = raw as? [String: Any] {
                return try MCPImages.image(object, allowedIn: directories)
            }
            throw .invalidRequestStructure(details: "vlm_attribution: image must be a data: URI string or {data, mime} / {path} object")
        } catch {
            throw MCPFailure(error)
        }
    }

    private static func parseEnum<E: RawRepresentable & CaseIterable>(
        _ key: String,
        in args: [String: Any]?,
        as _: E.Type
    ) throws(MCPFailure) -> E? where E.RawValue == String {
        guard let raw = try MCPArguments.string(key, in: args) else { return nil }
        guard let value = E(rawValue: raw.lowercased()) else {
            let allowed = E.allCases.map(\.rawValue).joined(separator: ", ")
            throw .invalidParams("Invalid \(key) '\(raw)'; expected one of: \(allowed)")
        }
        return value
    }

    private static func parseOptionalStrings(_ key: String, in args: [String: Any]?) throws(MCPFailure) -> [String]? {
        guard let raw = MCPArguments.present(key, in: args) else { return nil }
        guard let items = raw as? [String] else {
            throw .invalidParams("\(key) must be an array of strings")
        }
        return items
    }
}
