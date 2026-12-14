import Foundation
import BasaltCore

enum MediaTool: Sendable, Equatable {
    case transcribe, ocr, decide, pipeline, generateImage, editImage, generateVideo

    init?(mcpName: String) {
        switch mcpName {
        case "basalt_transcribe": self = .transcribe
        case "basalt_ocr": self = .ocr
        case "basalt_systemone_decide": self = .decide
        case "basalt_pipeline": self = .pipeline
        case MCPToolName.generateImage.rawValue: self = .generateImage
        case MCPToolName.editImage.rawValue: self = .editImage
        case MCPVideoToolName.videoGenerate.rawValue: self = .generateVideo
        default: return nil
        }
    }
}

extension MCPServer {
    func ocr(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let (file, path) = (try MCPArguments.string("file", in: args), try MCPArguments.string("path", in: args))
        let (pages, task, format) = (
            try MCPArguments.string("pages", in: args), try MCPArguments.string("task", in: args), try MCPArguments.string("format", in: args))
        let (model, resolution) = (try MCPArguments.string("model", in: args), try MCPArguments.string("resolution", in: args))
        do throws(BasaltError) {
            guard model == nil || model == OCRRequest.appleVision else {
                throw BasaltError.invalidRequestStructure(details: "model must be \(OCRRequest.appleVision) or left out for the loaded OCR model")
            }
            let document = switch (file, path) {
            case (let file?, nil): try OCRDocument(encoded: file)
            case (nil, let path?): try OCRDocument(data: MCPImages.read(path, allowedIn: imageDirectories).data)
            default: throw BasaltError.invalidRequestStructure(details: "send exactly one of file (base64) and path (inside a serve --image-dir directory)")
            }
            return .json(try await orchestrator.ocr(OCRRequest(
                document: document, pages: pages, task: task, format: format, model: model, resolution: resolution)))
        } catch {
            throw MCPFailure(error)
        }
    }

    func pipeline(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let name = try MCPArguments.string("pipeline", in: args) ?? ComposeSpec.defaultPipeline
        guard let args, JSONSerialization.isValidJSONObject(args), let data = try? JSONSerialization.data(withJSONObject: args) else {
            throw .invalidParams("basalt_pipeline needs an object of attachments, text, questions, task and pages")
        }
        let runner: PipelineRunner
        if let pipelines {
            guard let system = await pipelines.system(name) else {
                throw .invalidParams("no pipeline named \(name)")
            }
            if let graph = system.graph {
                return try await runGraphPipeline(graph, data: data)
            }
            runner = PipelineRunner(chat: orchestrator, decisions: system.decisions, stages: system.stages)
        } else {
            guard name == ComposeSpec.defaultPipeline else {
                throw .invalidParams("no pipeline named \(name)")
            }
            runner = PipelineRunner(chat: orchestrator, decisions: decisions, stages: pipeline)
        }
        do throws(BasaltError) {
            let request = try PipelineController.request(from: data, imageDirectories: imageDirectories, defaultQuestions: runner.stages.questions)
            if let missing = await runner.missingStage(request) {
                throw .invalidRequestStructure(details: missing)
            }
            return .json(try await runner.run(request, origin: RequestOrigin(source: "mcp", endpoint: "basalt_pipeline", stream: false), sessionId: nil))
        } catch {
            throw MCPFailure(error)
        }
    }

    private func runGraphPipeline(_ system: GraphRuntimeSystem, data: Data) async throws(MCPFailure) -> ToolResult {
        do throws(BasaltError) {
            let input = try PipelineController.graphInput(
                from: data,
                imageDirectories: imageDirectories,
                defaultQuestions: system.stages.questions
            )
            let services = GraphServices(
                toolExecutor: { toolName, toolArgs throws(BasaltError) in
                    try await self.invokeInProcess(toolName, arguments: toolArgs)
                },
                semanticCache: SemanticCacheActor(),
                harnessLibrary: library,
                hitlApprovals: hitlApprovals
            )
            let runner = GraphRunner(chat: orchestrator, system: system, services: services)
            let response = try await runner.run(
                input,
                origin: RequestOrigin(source: "mcp", endpoint: "basalt_pipeline", stream: false),
                sessionId: nil
            )
            return .json(response)
        } catch {
            throw MCPFailure(error)
        }
    }
}

extension MCPToolCatalog {
    static let ocr = MCPToolDescriptor(
        name: "basalt_ocr",
        description: "Read a PDF or an image with the loaded OCR model (GLM-OCR, MinerU2.5, PaddleOCR-VL or DeepSeek-OCR), or with Apple's on-device Vision when model is apple-vision, and return Markdown per page, with blocks {type, bbox, text} when format is json. PDF pages render at 200 DPI; a request reads at most \(OCRPageSelection.maxPages) pages.",
        inputSchema: ResearchTool.object([
            "file": ["type": "string", "description": "The PDF or image, base64-encoded or as a data: URI"],
            "path": ["type": "string", "description": "Instead of file: a PDF or image inside a directory given with serve --image-dir"],
            "pages": ["type": "string", "description": "PDF pages to read, such as 1-3,5 (default: all)"],
            "task": ["type": "string", "enum": OCRTask.allCases.map(\.rawValue), "description": "document (default), text, table, formula or chart"],
            "format": ["type": "string", "enum": OCRFormat.allCases.map(\.rawValue), "description": "markdown (default) or json, which adds blocks"],
            "resolution": ["type": "string", "enum": OCRResolution.allCases.map(\.rawValue), "description": "DeepSeek-OCR only: tiny (512), small (640), base (1024), large (1280) or gundam (1024 plus 640 tiles, the default)"],
            "model": ["type": "string", "enum": [OCRRequest.appleVision], "description": "apple-vision reads with Apple's Vision framework, no model download; leave out for the loaded OCR model"],
        ]))

    static let pipeline = MCPToolDescriptor(
        name: "basalt_pipeline",
        description: "One call for perceive → decide → answer: pdf and image attachments are read by the OCR model (serve --pipeline-ocr-model) or Apple Vision, and audio is transcribed by the speech model (serve --pipeline-audio-model), the chat model's audio encoder or SpeechAnalyzer (with --experimental-speech-analyzer); typed questions go to System One (serve --decision-model), and only the questions it abstains on, plus a free-form task, go to the chat model. Returns the perceived text, answers per question with answered_by decide or answer, the System 2 reply to the task, and a route receipt with model, ms, tokens, confidence and escalation per stage.",
        inputSchema: ResearchTool.object([
            "attachments": ["type": "array", "description": "Items {kind: pdf|image|audio, data: base64, format?} or {kind, path} with a path inside a serve --image-dir directory; audio needs format, such as wav"],
            "text": ["type": "string", "description": "Client text added to the perceived text"],
            "questions": ["type": "object", "description": "Map of question ID → {type: noul|choice|score, instructions, criteria}, as for basalt_systemone_decide"],
            "task": ["type": "string", "description": "A free-form task for the chat model, with the perceived text as context"],
            "pages": ["type": "string", "description": "PDF pages to read, such as 1-3,5 (default: all)"],
            "pipeline": ["type": "string", "description": "Named compose pipeline (default: default)"],
        ]))
}
