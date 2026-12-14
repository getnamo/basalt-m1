import BasaltCore
import CryptoKit
import Foundation

enum RopeYarnStage {
    struct Refusal: Error, Equatable {
        let reason: String
    }

    struct Staged: Equatable {
        let directory: URL
        let nativeContext: Int
        let effectiveContext: Int
    }

    static var modelTypes: Set<String> { ModelCapabilities.gaugeRoPEModelTypes }

    static func nativeContext(at directory: URL) -> Int? {
        guard let root = loadConfig(at: directory) else { return nil }
        return positiveInt(textSection(root)["max_position_embeddings"])
    }

    static func configuredStatus(at directory: URL) -> ModelRoPEStatus {
        guard let root = loadConfig(at: directory) else { return .empty }
        let text = textSection(root)
        let maxPos = positiveInt(text["max_position_embeddings"])
        let rootType = (root["model_type"] as? String)?.lowercased()
        let textType = (text["model_type"] as? String)?.lowercased()
        if rootType?.hasPrefix("gemma4") == true || textType?.hasPrefix("gemma4") == true {
            return ModelRoPEStatus(factor: nil, nativeContext: maxPos, effectiveContext: maxPos)
        }
        guard let rope = (text["rope_parameters"] as? [String: Any]) ?? (text["rope_scaling"] as? [String: Any]),
              isYarnEntry(rope),
              let factor = positiveDouble(rope["factor"]),
              factor.isFinite, factor > 1 else {
            return ModelRoPEStatus(factor: nil, nativeContext: maxPos, effectiveContext: maxPos)
        }
        let native = positiveInt(rope["original_max_position_embeddings"]) ?? maxPos
        let effective = maxPos ?? native.flatMap { try? scaledContext(native: $0, factor: factor) }
        return ModelRoPEStatus(factor: factor, nativeContext: native, effectiveContext: effective)
    }

    static func validateFactor(_ factor: Double) throws(Refusal) {
        guard factor.isFinite, factor > 1, factor <= 64 else {
            throw Refusal(reason: "the factor must lie in (1, 64], got \(factor)")
        }
    }

    static func scaledContext(native: Int, factor: Double) throws(Refusal) -> Int {
        let scaled = (Double(native) * factor).rounded()
        guard scaled.isFinite, scaled < Double(Int.max / 2), scaled >= 1 else {
            throw Refusal(reason: "scaled max_position_embeddings overflows for native \(native) and factor \(factor)")
        }
        return Int(scaled)
    }

    static func refusal(modelType: String?) -> Refusal? {
        guard let modelType else { return Refusal(reason: "config.json names no model_type") }
        let normalized = modelType.lowercased()
        if normalized.hasPrefix("gemma4") {
            return Refusal(reason: "Gemma 4 uses proportional RoPE (p-RoPE) on its global layers and takes no RoPE scaling (#729)")
        }
        return modelTypes.contains(normalized) ? nil : Refusal(reason: "YaRN is wired for Qwen 3.5, 3.6 and 3.8 (qwen3_5) only, not \(modelType)")
    }

    static func rewritten(_ root: [String: Any], factor: Double) throws(Refusal) -> (config: [String: Any], native: Int, effective: Int) {
        try validateFactor(factor)
        let nested = root["text_config"] as? [String: Any]
        var text = nested ?? root
        guard let native = positiveInt(text["max_position_embeddings"]) else {
            throw Refusal(reason: "config.json has no max_position_embeddings to scale")
        }
        if let scaling = text["rope_scaling"], !(scaling is NSNull) { throw Refusal(reason: "config.json already sets rope_scaling") }
        var rope = text["rope_parameters"] as? [String: Any] ?? [:]
        if let conflict = existingNonDefaultRopeType(in: rope) {
            throw Refusal(reason: "rope_parameters already uses rope_type \(conflict)")
        }
        for key in ["rope_theta", "partial_rotary_factor"] where rope[key] == nil { rope[key] = text[key] }
        rope["rope_type"] = "yarn"
        rope["type"] = "yarn"
        rope["factor"] = factor
        rope["original_max_position_embeddings"] = native
        let effective = try scaledContext(native: native, factor: factor)
        text["rope_parameters"] = rope
        text["max_position_embeddings"] = effective
        var config = root
        if nested != nil { config["text_config"] = text } else { config = text }
        return (config, native, effective)
    }

    static func stagingDirectory(for directory: URL, factor: Double, root: URL) -> URL {
        let digest = SHA256.hash(data: Data(directory.standardizedFileURL.path.utf8)).map { String(format: "%02x", $0) }.joined()
        return root.appending(component: "\(digest.prefix(16))-yarn-x\(factor)")
    }

    static func stage(directory: URL, modelType: String?, factor: Double, root: URL) throws(Refusal) -> Staged {
        if let modelType, let refusal = refusal(modelType: modelType) { throw refusal }
        try validateFactor(factor)
        guard let root0 = loadConfig(at: directory) else {
            throw Refusal(reason: "config.json is unreadable")
        }
        let textType = textSection(root0)["model_type"] as? String
        let effectiveType = modelType ?? (root0["model_type"] as? String) ?? textType
        if let refusal = refusal(modelType: effectiveType) { throw refusal }
        if let textType, textType.lowercased().hasPrefix("gemma4"), let refusal = refusal(modelType: textType) {
            throw refusal
        }
        let (config, native, effective) = try rewritten(root0, factor: factor)
        let staging = stagingDirectory(for: directory, factor: factor, root: root)
        do {
            try publish(config: JSONSerialization.data(withJSONObject: config, options: [.sortedKeys]), source: directory, at: staging)
        } catch {
            throw Refusal(reason: "the staged config could not be written to \(staging.path): \(error.localizedDescription)")
        }
        return Staged(directory: staging, nativeContext: native, effectiveContext: effective)
    }

    private static func loadConfig(at directory: URL) -> [String: Any]? {
        guard let data = try? Data(contentsOf: directory.appending(component: "config.json")),
              let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        return root
    }

    private static func textSection(_ root: [String: Any]) -> [String: Any] {
        (root["text_config"] as? [String: Any]) ?? root
    }

    private static func positiveInt(_ value: Any?) -> Int? {
        guard !(value is Bool), let number = value as? Int, number > 0 else { return nil }
        return number
    }

    private static func positiveDouble(_ value: Any?) -> Double? {
        guard !(value is Bool), let number = value as? NSNumber else { return nil }
        let raw = number.doubleValue
        return raw.isFinite && raw > 0 ? raw : nil
    }

    private static func existingNonDefaultRopeType(in rope: [String: Any]) -> String? {
        for key in ["rope_type", "type"] {
            if let value = rope[key] as? String, value != "default" { return value }
        }
        return nil
    }

    private static func isYarnEntry(_ rope: [String: Any]) -> Bool {
        for key in ["rope_type", "type"] {
            if let value = rope[key] as? String, value == "yarn" { return true }
        }
        return false
    }
}

extension RopeYarnStage {
    static func publish(config: Data, source: URL, at staging: URL) throws {
        let fm = FileManager.default
        let names = try fm.contentsOfDirectory(atPath: source.path).filter { $0 != "config.json" && !$0.hasPrefix(".") }
        if matches(staging, config: config, names: names, source: source) { return }
        let parent = staging.deletingLastPathComponent()
        try fm.createDirectory(at: parent, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        try fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: parent.path)
        sweepAbandonedTemporaries(beside: staging, olderThan: Date().addingTimeInterval(-3600))
        let temporary = parent.appending(component: "\(staging.lastPathComponent).\(UUID().uuidString)")
        try fm.createDirectory(at: temporary, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        try fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: temporary.path)
        defer { try? fm.removeItem(at: temporary) }
        let configURL = temporary.appending(component: "config.json")
        try config.write(to: configURL)
        try fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: configURL.path)
        for name in names {
            try fm.createSymbolicLink(at: temporary.appending(component: name), withDestinationURL: source.appending(component: name).resolvingSymlinksInPath())
        }
        guard rename(temporary.path, staging.path) != 0 else { return }
        if !matches(staging, config: config, names: names, source: source) {
            _ = try fm.replaceItemAt(staging, withItemAt: temporary)
        }
    }

    static func matches(_ staging: URL, config: Data, names: [String], source: URL) -> Bool {
        guard (try? Data(contentsOf: staging.appending(component: "config.json"))) == config,
              let present = try? FileManager.default.contentsOfDirectory(atPath: staging.path).filter({ !$0.hasPrefix(".") }),
              Set(present) == Set(names + ["config.json"]) else { return false }
        return names.allSatisfy { name in
            staging.appending(component: name).resolvingSymlinksInPath() == source.appending(component: name).resolvingSymlinksInPath()
        }
    }

    static func sweepAbandonedTemporaries(beside staging: URL, olderThan cutoff: Date) {
        let fm = FileManager.default
        let parent = staging.deletingLastPathComponent()
        for name in (try? fm.contentsOfDirectory(atPath: parent.path)) ?? [] where name.hasPrefix("\(staging.lastPathComponent).") {
            let url = parent.appending(component: name)
            guard let modified = (try? url.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate,
                  modified < cutoff else { continue }
            try? fm.removeItem(at: url)
        }
    }
}
