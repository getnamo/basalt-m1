import BasaltCore
import Foundation

extension AdapterComposeRequest {
    init(mcp args: [String: Any]?) throws(MCPFailure) {
        let modeText = try MCPArguments.string("mode", in: args) ?? AdapterComposeModeSpec.blockStack.rawValue
        guard let parsedMode = AdapterComposeModeSpec(rawValue: modeText) else {
            let valid = AdapterComposeModeSpec.allCases.map(\.rawValue).joined(separator: ", ")
            throw .invalidParams("mode must be one of \(valid)")
        }
        let parsedSources = try Self.parseMCPSources(args)
        let output = try MCPArguments.string("output", in: args) ?? ""
        self.init(model: "", outputId: output, mode: parsedMode, sources: parsedSources)
        try applyMCPOptions(args)
        do {
            try validate(prefix: "adapter_compose")
        } catch {
            throw .invalidParams(error.localizedDescription)
        }
    }

    private static func parseMCPSources(_ args: [String: Any]?) throws(MCPFailure) -> [AdapterComposeSourceSpec] {
        guard let rawList = MCPArguments.present("sources", in: args) as? [[String: Any]], !rawList.isEmpty else {
            throw .invalidParams("sources must be a non-empty array of {name, adapter, weight?}")
        }
        var out: [AdapterComposeSourceSpec] = []
        out.reserveCapacity(rawList.count)
        for (index, item) in rawList.enumerated() {
            let name = try MCPArguments.string("name", in: item) ?? "adapter-\(index)"
            guard let adapter = try MCPArguments.string("adapter", in: item) else {
                throw .invalidParams("sources[\(index)] requires a non-empty adapter directory or cached repo id")
            }
            let weight = try MCPArguments.number("weight", in: item) ?? 1.0
            out.append(AdapterComposeSourceSpec(name: name, adapter: adapter, weight: weight))
        }
        return out
    }

    private mutating func applyMCPOptions(_ args: [String: Any]?) throws(MCPFailure) {
        try applyMCPMergeAndCATOptions(args)
        try applyMCPMoEOptions(args)
    }

    private mutating func applyMCPMergeAndCATOptions(_ args: [String: Any]?) throws(MCPFailure) {
        density = try MCPArguments.number("density", in: args) ?? density
        dareDropRate = try MCPArguments.number("dareDropRate", in: args) ?? dareDropRate
        lambda = try MCPArguments.number("lambda", in: args) ?? lambda
        svdRank = try MCPArguments.integer("svdRank", in: args, 1...512)
        if let rawSeed = try MCPArguments.integer("seed", in: args, ResearchCall.nonNegative) {
            seed = UInt64(rawSeed)
        }
        catIterations = try MCPArguments.integer("catIterations", in: args, 1...10_000) ?? catIterations
        catLearningRate = try MCPArguments.number("catLearningRate", in: args) ?? catLearningRate
        catBatchSize = try MCPArguments.integer("catBatchSize", in: args, 1...64) ?? catBatchSize
        catMaxSeqLen = try MCPArguments.integer("catMaxSeqLen", in: args, 16...32_768) ?? catMaxSeqLen
        catPerLayer = try MCPArguments.optionalBoolean("catPerLayer", in: args) ?? catPerLayer
        catNormalizeSoftmax = try MCPArguments.optionalBoolean("catNormalizeSoftmax", in: args) ?? catNormalizeSoftmax
    }

    private mutating func applyMCPMoEOptions(_ args: [String: Any]?) throws(MCPFailure) {
        moeTopK = try MCPArguments.integer("moeTopK", in: args, 1...32)
        moeSharedA = try MCPArguments.optionalBoolean("moeSharedA", in: args) ?? moeSharedA
        moeLoadBalanceWeight = try MCPArguments.number("moeLoadBalanceWeight", in: args) ?? moeLoadBalanceWeight
        moeIterations = try MCPArguments.integer("moeIterations", in: args, 1...10_000) ?? moeIterations
        moeLearningRate = try MCPArguments.number("moeLearningRate", in: args) ?? moeLearningRate
        moeBatchSize = try MCPArguments.integer("moeBatchSize", in: args, 1...64) ?? moeBatchSize
        moeMaxSeqLen = try MCPArguments.integer("moeMaxSeqLen", in: args, 16...32_768) ?? moeMaxSeqLen
        calibrationDatasetPath = try MCPArguments.string("calibrationDatasetPath", in: args)
        calibrationExamples = try Self.parseMCPCalibrationExamples(args)
    }

    private static func parseMCPCalibrationExamples(_ args: [String: Any]?) throws(MCPFailure) -> [CalibrationTextPair]? {
        guard let raw = MCPArguments.present("calibrationExamples", in: args) else { return nil }
        guard let list = raw as? [[String: Any]] else {
            throw .invalidParams("calibrationExamples must be an array of {prompt, completion}")
        }
        var out: [CalibrationTextPair] = []
        out.reserveCapacity(list.count)
        for (index, item) in list.enumerated() {
            guard let prompt = try MCPArguments.string("prompt", in: item),
                  let completion = try MCPArguments.string("completion", in: item) else {
                throw .invalidParams("calibrationExamples[\(index)] requires non-empty prompt and completion")
            }
            out.append(CalibrationTextPair(prompt: prompt, completion: completion))
        }
        return out
    }
}

extension MCPToolCatalog {
    static var adapterComposeDescriptor: MCPToolDescriptor {
        let sourceItem: [String: Any] = [
            "type": "object",
            "required": ["adapter"],
            "properties": [
                "name": ["type": "string", "description": "Unique adapter label (default adapter-<i>)"],
                "adapter": ["type": "string", "description": "Local adapter directory or cached repo id"],
                "weight": ["type": "number", "description": "Scalar composition weight (default 1.0)"],
            ],
        ]
        let exampleItem: [String: Any] = [
            "type": "object",
            "required": ["prompt", "completion"],
            "properties": [
                "prompt": ["type": "string"],
                "completion": ["type": "string"],
            ],
        ]
        return MCPToolDescriptor(
            name: "adapter_compose",
            description: "Experiment: compose multiple LoRA/DoRA adapters on the loaded model (block-stack, task-arithmetic, ties, dare-linear, dare-ties, cat LoRA Soups, or moe MoE-LoRA/HydraLoRA with optional router-only calibration) and save the result to a new directory; leaves the live model unchanged.",
            inputSchema: ResearchTool.object([
                "mode": ["type": "string", "enum": AdapterComposeModeSpec.allCases.map(\.rawValue), "description": "Composition mode (default block-stack)"],
                "sources": ["type": "array", "items": sourceItem, "minItems": 1, "description": "Source adapters to compose"],
                "output": ["type": "string", "description": "Optional new output directory (default ~/.basalt/adapters/<model>/<timestamp>)"],
                "density": ["type": "number", "description": "TIES top-k magnitude density in (0, 1] (default 0.2)"],
                "dareDropRate": ["type": "number", "description": "DARE drop rate in [0, 1) (default 0.5)"],
                "lambda": ["type": "number", "description": "Post-merge scaling lambda (default 1.0)"],
                "svdRank": ["type": "integer", "minimum": 1, "maximum": 512, "description": "Target SVD rank for merged adapter"],
                "seed": ["type": "integer", "minimum": 0, "description": "Deterministic seed (default 42)"],
                "catIterations": ["type": "integer", "minimum": 1, "maximum": 10_000],
                "catLearningRate": ["type": "number"],
                "catBatchSize": ["type": "integer", "minimum": 1, "maximum": 64],
                "catMaxSeqLen": ["type": "integer", "minimum": 16, "maximum": 32_768],
                "catPerLayer": ["type": "boolean"],
                "catNormalizeSoftmax": ["type": "boolean"],
                "moeTopK": ["type": "integer", "minimum": 1, "maximum": 32],
                "moeSharedA": ["type": "boolean"],
                "moeLoadBalanceWeight": ["type": "number", "minimum": 0],
                "moeIterations": ["type": "integer", "minimum": 1, "maximum": 10_000],
                "moeLearningRate": ["type": "number"],
                "moeBatchSize": ["type": "integer", "minimum": 1, "maximum": 64],
                "moeMaxSeqLen": ["type": "integer", "minimum": 16, "maximum": 32_768],
                "calibrationDatasetPath": ["type": "string", "description": "Local JSONL calibration dataset for cat or moe router calibration"],
                "calibrationExamples": ["type": "array", "items": exampleItem, "description": "Inline {prompt, completion} calibration pairs"],
            ], required: ["sources"])
        )
    }
}

extension MCPServer {
    func adapterCompose(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let request = try AdapterComposeRequest(mcp: args)
        do throws(BasaltError) {
            return .json(try await orchestrator.researchIfIdle { model throws(BasaltError) in
                try await ResearchCall.lab(model).composeAdapters(request)
            })
        } catch {
            throw MCPFailure(error)
        }
    }
}
