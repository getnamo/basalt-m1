import ArgumentParser
import BasaltCore
import BasaltInference
import Darwin
import Foundation
import UniformTypeIdentifiers

extension XrayCommand {
    typealias VLMAttr = XrayVLMAttrCommand
}

struct XrayVLMAttrCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "vlm-attr",
        abstract: "Compute FIxLIP 2nd-order Banzhaf or ProxySHAP cross-modal attribution on SigLIP-2 or VLMs"
    )

    @Argument(help: "Local model directory or cached Hugging Face repo ID")
    var model: String

    @Option(name: .long, help: "Path to local image file (regular file, no symlinks, <= 20 MiB)")
    var image: String

    @Option(name: .long, help: "Text prompt or query to attribute against the image")
    var text: String

    @Option(name: .customLong("text-span"), help: "Explicit text span (repeatable; overrides whitespace splitting)")
    var textSpans: [String] = []

    @Option(name: .customLong("grid-rows"), help: "Image patch grid rows (1...14, default: 4)")
    var gridRows: Int = 4

    @Option(name: .customLong("grid-cols"), help: "Image patch grid columns (1...14, default: 4)")
    var gridCols: Int = 4

    @Option(name: .long, help: "Attribution method: fixlip | proxyshap (default: fixlip)")
    var method: String = "fixlip"

    @Option(name: .long, help: "Objective: cosine | calibrated_logit | calibrated_probability | vlm_logit_margin")
    var objective: String?

    @Flag(name: .long, help: "Compute exact weighted 2nd-order Banzhaf over all 2^d coalitions (d <= 12)")
    var exact: Bool = false

    @Option(name: .long, help: "Coalition sample budget (16...4096 SigLIP-2, 16...256 VLM, default: 256)")
    var budget: Int = 256

    @Option(name: .customLong("mask-prob"), help: "Feature inclusion probability p in 0.05...0.95 (default: 0.5)")
    var maskProb: Double = 0.5

    @Option(name: .long, help: "Deterministic SplitMix64 sampling seed (default: 0)")
    var seed: UInt64 = 0

    @Option(name: .customLong("curve-steps"), help: "Deletion/insertion curve steps in 0...32 (default: 8)")
    var curveSteps: Int = 8

    @Option(name: .customLong("top-interactions"), help: "Maximum ranked cross-modal pairs to report (1...128, default: 16)")
    var topInteractions: Int = 16

    @Option(name: .long, help: "VLM target token text (mutually exclusive with --target-id)")
    var target: String?

    @Option(name: .long, help: "VLM foil token text (mutually exclusive with --foil-id)")
    var foil: String?

    @Option(name: .customLong("target-id"), help: "VLM target vocabulary token ID")
    var targetID: Int?

    @Option(name: .customLong("foil-id"), help: "VLM foil vocabulary token ID")
    var foilID: Int?

    @Flag(name: .customLong("no-msr-residual"), help: "Disable ProxySHAP MSR residual correction")
    var noMSRResidual: Bool = false

    @Flag(name: .long, help: "Emit JSON instead of a human-readable summary")
    var json: Bool = false

    mutating func run() async throws {
        let modelPath = try XrayCommand.resolveModelPath(model)
        let backend = Self.detectBackend(at: modelPath)
        let imageInput = try Self.readImageFile(at: image)
        let request = try buildRequest(imageInput: imageInput, backend: backend)
        let report: CrossModalAttributionReport
        switch backend {
        case .siglip2:
            let service = try await EmbeddingService(
                embeddingModel: (id: model, directory: URL(fileURLWithPath: modelPath)),
                rerankModel: nil
            )
            report = try await service.attributeCrossModal(request, yieldingTo: nil)
        case .vlm:
            report = try await XrayCommand.withLoadedEngine(model: modelPath) { engine in
                try await engine.runVLMAttribution(request)
            }
        }
        let output = json ? try XrayFormatter.json(report) : XrayFormatter.formatVLMAttribution(report)
        print(output)
    }

    func buildRequest(
        imageInput: ImageInput,
        backend: CrossModalAttributionBackend
    ) throws -> CrossModalAttributionRequest {
        guard let parsedMethod = CrossModalAttributionMethod(rawValue: method.lowercased()) else {
            throw ValidationError("Invalid --method '\(method)'; expected fixlip or proxyshap")
        }
        let parsedObjective: CrossModalScoreObjective?
        if let raw = objective {
            guard let obj = CrossModalScoreObjective(rawValue: raw.lowercased()) else {
                throw ValidationError("Invalid --objective '\(raw)'; expected cosine, calibrated_logit, calibrated_probability, or vlm_logit_margin")
            }
            parsedObjective = obj
        } else {
            parsedObjective = nil
        }
        var request = CrossModalAttributionRequest(
            image: imageInput, text: text, gridRows: gridRows, gridCols: gridCols, method: parsedMethod, budget: budget)
        request.textSpans = textSpans.isEmpty ? nil : textSpans
        request.objective = parsedObjective
        request.exact = exact
        request.maskProb = maskProb
        request.seed = seed
        request.curveSteps = curveSteps
        request.topInteractions = topInteractions
        request.targetToken = target
        request.foilToken = foil
        request.targetTokenID = targetID
        request.foilTokenID = foilID
        request.applyMSRResidual = !noMSRResidual
        try request.validate(for: backend)
        return request
    }
}

extension XrayVLMAttrCommand {
    static func detectBackend(at modelPath: String) -> CrossModalAttributionBackend {
        let dir = URL(fileURLWithPath: modelPath).resolvingSymlinksInPath()
        let config = ModelCache.config(at: dir)
        let modelType = (config?["model_type"] as? String ?? "").lowercased()
        if modelType == "siglip2" || modelType == "siglip" {
            return .siglip2
        }
        return .vlm
    }

    static func readImageFile(at path: String) throws -> ImageInput {
        let expanded = NSString(string: path).expandingTildeInPath
        let logicalExt = URL(fileURLWithPath: expanded).pathExtension.lowercased()
        let fd = Darwin.open(expanded, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else {
            let code = errno
            if code == ELOOP {
                throw BasaltError.invalidRequestStructure(details: "vlm_attribution: refusing symlink image path '\(path)'")
            }
            throw BasaltError.invalidRequestStructure(details: "vlm_attribution: cannot open image '\(path)' (errno \(code))")
        }
        defer { _ = Darwin.close(fd) }
        var statBuf = stat()
        guard Darwin.fstat(fd, &statBuf) == 0, (statBuf.st_mode & S_IFMT) == S_IFREG else {
            throw BasaltError.invalidRequestStructure(details: "vlm_attribution: '\(path)' is not a regular file")
        }
        let fileSize = Int(statBuf.st_size)
        guard fileSize > 0, fileSize <= CrossModalAttributionLimits.maxImageBytes else {
            throw BasaltError.invalidRequestStructure(
                details: "vlm_attribution: image size \(fileSize) bytes must be in 1...\(CrossModalAttributionLimits.maxImageBytes)"
            )
        }
        let data = try readAllBytes(fd: fd, limit: CrossModalAttributionLimits.maxImageBytes)
        return try ImageInput(data: data, mime: mimeType(forExtension: logicalExt))
    }

    private static func readAllBytes(fd: Int32, limit: Int) throws -> Data {
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 65_536)
        while true {
            let readCount = buffer.withUnsafeMutableBytes { ptr in
                Darwin.read(fd, ptr.baseAddress, ptr.count)
            }
            if readCount < 0 {
                if errno == EINTR { continue }
                throw BasaltError.invalidRequestStructure(details: "vlm_attribution: failed reading image (errno \(errno))")
            }
            if readCount == 0 { break }
            if data.count + readCount > limit {
                throw BasaltError.invalidRequestStructure(details: "vlm_attribution: image exceeds \(limit) byte limit")
            }
            data.append(buffer, count: readCount)
        }
        return data
    }

    private static func mimeType(forExtension ext: String) -> String {
        switch ext {
        case "png": "image/png"
        case "jpg", "jpeg": "image/jpeg"
        case "webp": "image/webp"
        case "heic": "image/heic"
        default: UTType(filenameExtension: ext)?.preferredMIMEType ?? "image/png"
        }
    }
}

extension XrayFormatter {
    static func formatVLMAttribution(_ report: CrossModalAttributionReport) -> String {
        var lines: [String] = []
        let mode = report.exact ? "exact" : report.method.rawValue
        lines.append("Cross-Modal Attribution (\(report.backend.rawValue), \(mode), \(report.objective.rawValue))")
        lines.append(String(
            format: "  model=%@  grid=%dx%d  spans=%d  coalitions=%d (img=%d txt=%d)  p=%.2f",
            report.modelId, report.gridRows, report.gridCols, report.textSpans.count,
            report.coalitionCount, report.uniqueImageEvaluations, report.uniqueTextEvaluations, report.maskProb
        ))
        let delStr = report.deletionAUC.map { String(format: "%.4f", $0) } ?? "-"
        let insStr = report.insertionAUC.map { String(format: "%.4f", $0) } ?? "-"
        lines.append(String(
            format: "  empty=%.4f  full=%.4f  del_auc=%@  ins_auc=%@",
            report.emptyScore, report.fullScore, delStr, insStr
        ))
        if !report.topInteractions.isEmpty {
            lines.append("  patch | span | interaction")
            for pair in report.topInteractions.prefix(8) {
                lines.append(String(
                    format: "  (%d,%d) | %@ | %+.4f",
                    pair.patchRow, pair.patchCol, pair.textSpan, pair.score
                ))
            }
        }
        return lines.joined(separator: "\n")
    }
}
