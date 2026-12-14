import BasaltCore
import Darwin
import Foundation
import MLXLMCommon

extension MLXInferenceEngine {
    public func runDataValuation(_ request: DataValuationRequest) async throws(BasaltError) -> DataValuationReport {
        try request.validate()
        let epoch = modelEpoch
        if request.game != nil {
            let report = try DataValuationCore.evaluateInlineGame(request)
            guard modelEpoch == epoch else {
                throw .inferenceError("the model changed while data_valuation ran; retry")
            }
            return report
        }
        guard let container else {
            throw .modelNotLoaded
        }
        let report = try await Self.labRun(container, "data valuation") { context in
            try DataValuationEngineRunner.run(request: request, context: context)
        }
        guard modelEpoch == epoch else {
            throw .inferenceError("the model changed while data_valuation ran; retry")
        }
        return report
    }
}

package enum DataValuationEngineRunner {
    private struct TextSample {
        let text: String
        let rawLine: String?
    }

    private enum LoadedDataset {
        case pairs(train: [PreferencePair], val: [PreferencePair]?)
        case texts(train: [TextSample], val: [TextSample]?)
    }

    package static func run(
        request: DataValuationRequest,
        context: ModelContext
    ) throws -> DataValuationReport {
        try request.validate()
        let loaded = try loadDataset(from: request)
        switch loaded {
        case .pairs(let train, let val):
            let (kept, report) = try DataShapleyValuator.prunePreferencePairs(
                train,
                validationPairs: val,
                context: context,
                request: request
            )
            if let outPath = request.outputPath {
                try writeJSONLines(kept, to: outPath)
            }
            return report
        case .texts(let train, let val):
            let (_, report) = try DataShapleyValuator.pruneTexts(
                train.map(\.text),
                validationTexts: val?.map(\.text),
                context: context,
                request: request
            )
            if let outPath = request.outputPath {
                let keepSet = Set(report.keptIndices)
                let keptLines = train.enumerated().compactMap { idx, item -> String? in
                    guard keepSet.contains(idx) else { return nil }
                    return item.rawLine ?? item.text
                }
                try writeTextLines(keptLines, to: outPath)
            }
            return report
        }
    }
}

extension DataValuationEngineRunner {
    private static func loadDataset(from request: DataValuationRequest) throws(BasaltError) -> LoadedDataset {
        if let pairs = request.pairs, !pairs.isEmpty {
            return .pairs(train: pairs, val: request.validationPairs)
        }
        if let samples = request.samples, !samples.isEmpty {
            let train = samples.map { TextSample(text: $0, rawLine: nil) }
            let val = request.validationSamples?.map { TextSample(text: $0, rawLine: nil) }
            return .texts(train: train, val: val)
        }
        guard let datasetPath = request.datasetPath else {
            throw .invalidRequestStructure(details: "data_valuation: provide pairs, samples, datasetPath, or game")
        }
        let (_, trainData) = try DataValuationFileReader.readRegularFile(at: datasetPath)
        let trainText = String(decoding: trainData, as: UTF8.self)
        if looksLikePreferencePairs(trainText) {
            let trainPairs = try PreferencePairsLoader.parse(jsonl: trainText, sourceName: datasetPath)
            let valPairs: [PreferencePair]?
            if let valPath = request.validationPath {
                let (_, valData) = try DataValuationFileReader.readRegularFile(at: valPath)
                valPairs = try PreferencePairsLoader.parse(jsonl: String(decoding: valData, as: UTF8.self), sourceName: valPath)
            } else {
                valPairs = request.validationPairs
            }
            return .pairs(train: trainPairs, val: valPairs)
        }
        let trainItems = try parseTextItems(trainText, sourceName: datasetPath)
        let valItems: [TextSample]?
        if let valPath = request.validationPath {
            let (_, valData) = try DataValuationFileReader.readRegularFile(at: valPath)
            valItems = try parseTextItems(String(decoding: valData, as: UTF8.self), sourceName: valPath)
        } else {
            valItems = request.validationSamples?.map { TextSample(text: $0, rawLine: nil) }
        }
        return .texts(train: trainItems, val: valItems)
    }

    private static func looksLikePreferencePairs(_ text: String) -> Bool {
        for rawLine in text.split(whereSeparator: \.isNewline) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }
            guard let obj = try? JSONSerialization.jsonObject(with: Data(trimmed.utf8)) as? [String: Any] else {
                return false
            }
            return obj["chosen"] != nil && obj["rejected"] != nil
        }
        return false
    }

    private static func parseTextItems(_ text: String, sourceName: String) throws(BasaltError) -> [TextSample] {
        let isJSONL = URL(fileURLWithPath: sourceName).pathExtension.lowercased() == "jsonl"
        var out: [TextSample] = []
        for (idx, rawLine) in text.split(whereSeparator: \.isNewline).enumerated() {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            if trimmed.hasPrefix("{"),
               let obj = try? JSONSerialization.jsonObject(with: Data(trimmed.utf8)) as? [String: Any] {
                out.append(TextSample(text: extractText(fromJSONObject: obj, fallback: trimmed), rawLine: trimmed))
                continue
            }
            if isJSONL {
                throw .invalidRequestStructure(details: "data_valuation: line \(idx + 1) of '\(sourceName)' is not a JSON object")
            }
            out.append(TextSample(text: trimmed, rawLine: nil))
        }
        guard !out.isEmpty else {
            throw .invalidRequestStructure(details: "data_valuation: dataset file '\(sourceName)' contains no valid samples")
        }
        return out
    }

    private static func extractText(fromJSONObject obj: [String: Any], fallback: String) -> String {
        let target = (obj["row"] as? [String: Any]) ?? obj
        if let prompt = PreferencePairsLoader.extractPrompt(from: target),
           let answer = (target["answer"] as? String) ?? (target["completion"] as? String) {
            return "\(prompt)\n\(answer)"
        }
        if let example = NemotronRowMapper.normalizeRow(target) {
            let context = example.contextMessages
                .compactMap { msg -> String? in
                    guard let content = msg["content"], !content.isEmpty else { return nil }
                    let role = msg["role"] ?? ""
                    return role.isEmpty ? content : "\(role): \(content)"
                }
                .joined(separator: "\n")
            return context.isEmpty ? example.answer : "\(context)\n\(example.answer)"
        }
        if let body = target["text"] as? String, !body.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return body
        }
        return fallback
    }

    private static func writeJSONLines<T: Encodable>(_ items: [T], to rawPath: String) throws(BasaltError) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var lines: [String] = []
        lines.reserveCapacity(items.count)
        for item in items {
            do {
                let data = try encoder.encode(item)
                lines.append(String(decoding: data, as: UTF8.self))
            } catch {
                throw .inferenceError("data_valuation: failed to encode pruned item: \(error.localizedDescription)")
            }
        }
        try writeAtomicText(lines.joined(separator: "\n") + "\n", to: rawPath)
    }

    private static func writeTextLines(_ items: [String], to rawPath: String) throws(BasaltError) {
        try writeAtomicText(items.joined(separator: "\n") + "\n", to: rawPath)
    }

    private static func writeAtomicText(_ content: String, to rawPath: String) throws(BasaltError) {
        let expanded = (rawPath as NSString).expandingTildeInPath
        guard !expanded.isEmpty, !expanded.contains("\0") else {
            throw .invalidRequestStructure(details: "data_valuation: outputPath cannot be empty")
        }
        let dest = URL(fileURLWithPath: expanded).standardizedFileURL
        let dir = dest.deletingLastPathComponent()
        let temp = dir.appending(component: ".\(dest.lastPathComponent).\(UUID().uuidString).tmp")
        let fd = Darwin.open(temp.path, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard fd >= 0 else {
            throw .inferenceError("data_valuation: cannot create output temp file '\(temp.path)'")
        }
        var committed = false
        defer {
            if !committed { try? FileManager.default.removeItem(at: temp) }
        }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        do {
            try handle.write(contentsOf: Data(content.utf8))
            try handle.synchronize()
            try handle.close()
        } catch {
            throw .inferenceError("data_valuation: failed writing output '\(dest.path)': \(error.localizedDescription)")
        }
        guard Darwin.rename(temp.path, dest.path) == 0 else {
            throw .inferenceError("data_valuation: failed renaming output to '\(dest.path)'")
        }
        committed = true
    }
}
