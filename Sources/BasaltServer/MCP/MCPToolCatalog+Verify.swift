import BasaltCore
import Foundation

extension MCPToolCatalog {
    static let verifyToolName = "verify_checkpoint"

    static var verifyCheckpointDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: verifyToolName,
            description: "Zero-trust checkpoint invariant gate: computes FP64 sliding-window BPB_canon (and optional marginalized BPE-beam BPB), checks strict attention causality and packed-document (cu_seqlens) LMOutput.state isolation (<= 0.002 BPB gain), and validates bijective tokenizer round-trips plus BOS/EOS bounds. Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "modelPath": ["type": "string", "description": "Optional checkpoint directory path inside allowed verify roots"],
                "corpusPath": ["type": "string", "description": "Optional UTF-8 or JSONL corpus file path inside allowed verify roots"],
                "documents": ["type": "array", "items": ["type": "string"], "maxItems": VerifyLimits.maxDocuments, "description": "Inline evaluation documents"],
                "windowSize": ["type": "integer", "minimum": VerifyLimits.windowRange.lowerBound, "maximum": VerifyLimits.windowRange.upperBound, "description": "Sliding window size in tokens (default 512)"],
                "stride": ["type": "integer", "minimum": 1, "maximum": VerifyLimits.windowRange.upperBound, "description": "Sliding window stride in tokens (default 256)"],
                "marginalizedBPB": ["type": "boolean", "description": "Compute FP64 marginalized BPE-beam BPB (default false)"],
                "bpeBeamWidth": ["type": "integer", "minimum": VerifyLimits.beamWidthRange.lowerBound, "maximum": VerifyLimits.beamWidthRange.upperBound, "description": "Beam width for marginalized BPB (default 4)"],
                "isolateTokenizer": ["type": "boolean", "description": "Run tokenizer round-trip checks inside an isolated scrubbed subprocess (default false)"],
                "maxBpbGain": ["type": "number", "minimum": 0, "description": "Maximum allowed BPB gain for causality and packed-doc isolation (default 0.002)"],
                "checkCausality": ["type": "boolean", "description": "Run future-token causality probe (default true)"],
                "checkPackedIsolation": ["type": "boolean", "description": "Run packed-document cu_seqlens state-isolation probe (default true)"],
                "checkTokenizerRoundtrip": ["type": "boolean", "description": "Run reversed/shuffled tokenizer round-trip and BOS/EOS checks (default true)"],
                "timeoutSeconds": ["type": "number", "minimum": VerifyLimits.timeoutRange.lowerBound, "maximum": VerifyLimits.timeoutRange.upperBound, "description": "Worker timeout in seconds (default 15)"],
            ])
        )
    }

    static var verifyCheckpointToolDefinition: ToolDefinition {
        let descriptor = verifyCheckpointDescriptor
        let json = (try? MCPWire.encoder.encode(descriptor.inputSchema)).map { String(decoding: $0, as: UTF8.self) }
        return ToolDefinition(name: descriptor.name, description: descriptor.description, parametersJSON: json)
    }
}

extension VerifyCheckpointRequest {
    init(mcp args: [String: Any]?) throws(MCPFailure) {
        let modelPath = try MCPArguments.string("modelPath", in: args)
        let corpusPath = try MCPArguments.string("corpusPath", in: args)
        let documents = try Self.parseDocuments(args)
        let windowSize = try MCPArguments.integer("windowSize", in: args, VerifyLimits.windowRange) ?? 512
        let stride = try MCPArguments.integer("stride", in: args, 1 ... windowSize) ?? min(256, windowSize)
        let marginalizedBPB = try MCPArguments.optionalBoolean("marginalizedBPB", in: args) ?? false
        var request = VerifyCheckpointRequest(
            modelPath: modelPath,
            corpusPath: corpusPath,
            documents: documents,
            windowSize: windowSize,
            stride: stride,
            marginalizedBPB: marginalizedBPB
        )
        request.bpeBeamWidth = try MCPArguments.integer("bpeBeamWidth", in: args, VerifyLimits.beamWidthRange) ?? 4
        request.isolateTokenizer = try MCPArguments.optionalBoolean("isolateTokenizer", in: args) ?? false
        request.maxBpbGain = try MCPArguments.double("maxBpbGain", in: args) ?? CausalityIsolationEvaluator.maxBpbGain
        request.checkCausality = try MCPArguments.optionalBoolean("checkCausality", in: args) ?? true
        request.checkPackedIsolation = try MCPArguments.optionalBoolean("checkPackedIsolation", in: args) ?? true
        request.checkTokenizerRoundtrip = try MCPArguments.optionalBoolean("checkTokenizerRoundtrip", in: args) ?? true
        request.timeoutSeconds = try MCPArguments.double("timeoutSeconds", in: args) ?? 15.0
        do throws(BasaltError) {
            try request.validate()
        } catch {
            throw MCPFailure(error)
        }
        self = request
    }

    private static func parseDocuments(_ args: [String: Any]?) throws(MCPFailure) -> [String] {
        guard let raw = MCPArguments.present("documents", in: args) else { return [] }
        guard let list = raw as? [String] else {
            throw .invalidParams("documents must be an array of strings")
        }
        return list
    }
}
