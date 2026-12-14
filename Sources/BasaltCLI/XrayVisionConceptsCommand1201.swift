import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

extension XrayCommand {
    typealias VisionConcepts = XrayVisionConceptsCommand1201
}

struct XrayVisionConceptsCommand1201: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "vision-concepts",
        abstract: "Evaluate interpretable vision concept/prototype heads (CBM, ProtoPNet, PIP-Net, CRAFT, QPM, CHiQPM, SOP) on SigLIP-2"
    )

    @Argument(help: "Local model directory or cached Hugging Face repo ID")
    var model: String

    @Option(name: .long, help: "Path to local image file (regular file, no symlinks, <= 20 MiB)")
    var image: String

    @Option(name: .long, help: "Head: cbm | protopnet | pipnet | craft | qpm | chiqpm | sop (default: sop)")
    var head: String = VisionConceptHeadKind.sop.rawValue

    @Option(name: .long, help: "Concept label (repeatable)")
    var concept: [String] = []

    @Option(name: .customLong("class-label"), help: "Class label (repeatable)")
    var classLabel: [String] = []

    @Option(name: .long, help: "CBM concept intervention index=value (repeatable)")
    var intervene: [String] = []

    @Option(name: .customLong("grid-rows"), help: "Image patch grid rows (1...14, default: 4)")
    var gridRows: Int = 4

    @Option(name: .customLong("grid-cols"), help: "Image patch grid columns (1...14, default: 4)")
    var gridCols: Int = 4

    @Option(name: .long, help: "Prototype/concept count (1...128, default: 8)")
    var prototypes: Int = 8

    @Option(name: .long, help: "Group count for SOP/CHiQPM (1...32, default: 4)")
    var groups: Int = 4

    @Option(name: .customLong("top-k"), help: "Sparse top-K count (default: 4)")
    var topK: Int = 4

    @Option(name: .customLong("nmf-iters"), help: "CRAFT NMF iterations (1...256, default: 32)")
    var nmfIters: Int = 32

    @Option(name: .customLong("curve-steps"), help: "Deletion curve steps (0...32, default: 8)")
    var curveSteps: Int = 8

    @Option(name: .long, help: "Deterministic SplitMix64 seed (default: 0)")
    var seed: UInt64 = 0

    @Flag(name: .long, help: "Emit JSON instead of a human-readable summary")
    var json: Bool = false

    mutating func run() async throws {
        let modelPath = try XrayCommand.resolveModelPath(model)
        let imageInput = try XrayVLMAttrCommand.readImageFile(at: image)
        let request = try buildRequest(imageInput: imageInput)
        let service = try await EmbeddingService(
            embeddingModel: (id: model, directory: URL(fileURLWithPath: modelPath)),
            rerankModel: nil
        )
        let report = try await service.explainVisionConcepts(request, yieldingTo: nil)
        let output = json ? try XrayFormatter.json(report) : XrayFormatter.formatVisionConcepts(report)
        print(output)
    }

    func buildRequest(imageInput: ImageInput) throws -> VisionConceptRequest {
        guard let parsedHead = VisionConceptHeadKind(rawValue: head.lowercased()) else {
            let allowed = VisionConceptHeadKind.allCases.map(\.rawValue).joined(separator: ", ")
            throw ValidationError("Invalid --head '\(head)'; expected one of: \(allowed)")
        }
        let parsedInterventions = try Self.parseInterventions(intervene)
        var request = VisionConceptRequest(
            image: imageInput,
            head: parsedHead,
            concepts: concept,
            classLabels: classLabel,
            interventions: parsedInterventions
        )
        request.gridRows = gridRows
        request.gridCols = gridCols
        request.numPrototypes = prototypes
        request.numGroups = groups
        request.sparsityK = topK
        request.nmfIterations = nmfIters
        request.curveSteps = curveSteps
        request.seed = seed
        try request.validate()
        return request
    }

    static func parseInterventions(_ entries: [String]) throws -> [Int: Double] {
        var out: [Int: Double] = [:]
        for item in entries {
            let parts = item.split(separator: "=", maxSplits: 1)
            guard parts.count == 2,
                  let idx = Int(parts[0].trimmingCharacters(in: .whitespaces)),
                  let val = Double(parts[1].trimmingCharacters(in: .whitespaces)),
                  idx >= 0, val.isFinite else {
                throw ValidationError("Invalid --intervene '\(item)'; expected <index>=<value>")
            }
            out[idx] = val
        }
        return out
    }
}

extension XrayFormatter {
    static func formatVisionConcepts(_ report: VisionConceptReport) -> String {
        var lines: [String] = []
        lines.append("Vision Concept Attribution (\(report.head.rawValue))")
        let aucStr = report.deletionAUC.map { String(format: "%.4f", $0) } ?? "-"
        lines.append(String(
            format: "  model=%@  grid=%dx%d  pred=%d  add_err=%.2e  del_auc=%@",
            report.modelId, report.gridRows, report.gridCols, report.predictedClass, report.additivityError, aucStr
        ))
        if let ortho = report.orthogonalityError {
            lines.append(String(format: "  orthogonality_err=%.2e", ortho))
        }
        if let errs = report.reconstructionErrors, let first = errs.first, let last = errs.last {
            lines.append(String(format: "  nmf_error: %.4f -> %.4f (%d steps)", first, last, max(0, errs.count - 1)))
        }
        if !report.topContributions.isEmpty {
            lines.append("  idx | label | score | weight | contribution")
            for item in report.topContributions.prefix(8) {
                lines.append(String(
                    format: "  %3d | %@ | %.4f | %+.4f | %+.4f",
                    item.index, item.label, item.score, item.weight, item.contribution
                ))
            }
        }
        return lines.joined(separator: "\n")
    }
}
