import Foundation

public enum ServedAdapterSource: Sendable, Equatable {
    case directory(URL)
    case repository(String)

    public struct Invalid: Error, Equatable, CustomStringConvertible {
        public let description: String
    }

    public static let repositoryPrefix = "hf:"

    public static func parse(_ specs: [String]) throws(Invalid) -> [String: ServedAdapterSource] {
        var sources: [String: ServedAdapterSource] = [:]
        for spec in specs {
            let parts = spec.split(separator: "=", maxSplits: 1).map(String.init)
            guard parts.count == 2, !parts[0].isEmpty, !parts[1].isEmpty else {
                throw Invalid(description: "--adapter takes name=directory or name=hf:org/repo, got \(spec)")
            }
            guard sources[parts[0]] == nil else { throw Invalid(description: "--adapter \(parts[0]) is given twice") }
            sources[parts[0]] = try source(parts[1])
        }
        return sources
    }

    public static func isAdapterDirectory(_ directory: URL) -> Bool {
        let names = [
            "adapter_config.json",
            "adapter_model.safetensors",
            "adapters.safetensors",
            "full_rank_deltas.safetensors",
            "edit.json",
            "edit.safetensors",
            "ckpt_best.json",
            "ckpt_best.safetensors",
            "ckpt_best_alesha_v3.json",
            "ckpt_best_alesha_v3.safetensors",
            "loop_adapter_mlx.json",
            "loop_adapter_mlx.safetensors",
        ]
        if hasAdapterFiles(names.filter { FileManager.default.fileExists(atPath: directory.appending(component: $0).path) }) {
            return true
        }
        let nested = directory.appending(path: "mlx/default_t3")
        return FileManager.default.fileExists(atPath: nested.appending(component: "loop_adapter_mlx.json").path)
            && FileManager.default.fileExists(atPath: nested.appending(component: "loop_adapter_mlx.safetensors").path)
    }

    public static func hasAdapterFiles(_ names: [String]) -> Bool {
        let hasStandard = names.contains("adapter_config.json")
            && (names.contains("adapter_model.safetensors")
                || names.contains("adapters.safetensors")
                || names.contains("full_rank_deltas.safetensors"))
        let hasEdit = names.contains("edit.json") && names.contains("edit.safetensors")
        let hasLooped = (names.contains("ckpt_best.json") && names.contains("ckpt_best.safetensors"))
            || (names.contains("ckpt_best_alesha_v3.json") && names.contains("ckpt_best_alesha_v3.safetensors"))
            || (names.contains("loop_adapter_mlx.json") && names.contains("loop_adapter_mlx.safetensors"))
        return hasStandard || hasEdit || hasLooped
    }

    public static func parseSingle(_ value: String) throws(Invalid) -> ServedAdapterSource {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw Invalid(description: "--adapter value must not be empty")
        }
        if trimmed.hasPrefix(repositoryPrefix) {
            return try source(trimmed)
        }
        let expanded = (trimmed as NSString).expandingTildeInPath
        let looksLocal = trimmed.hasPrefix("/") || trimmed.hasPrefix(".") || trimmed.hasPrefix("~")
            || FileManager.default.fileExists(atPath: expanded)
        if !looksLocal, trimmed.split(separator: "/", omittingEmptySubsequences: false).count == 2,
           HuggingFaceHub.isRepoId(trimmed) {
            return .repository(trimmed)
        }
        return .directory(URL(fileURLWithPath: expanded))
    }

    public static func cachedDirectory(for repo: String, cacheRoot: URL = ModelCache.root) -> URL? {
        let folder = cacheRoot.appending(path: "models--" + repo.replacingOccurrences(of: "/", with: "--"))
        let snaps = folder.appending(component: "snapshots")
        if let names = try? FileManager.default.contentsOfDirectory(atPath: snaps.path).filter({ !$0.hasPrefix(".") }).sorted(),
           let last = names.last {
            let candidate = snaps.appending(component: last)
            if isAdapterDirectory(candidate) { return candidate }
        }
        if cacheRoot == ModelCache.root {
            let flat = ModelCache.cacheDir(for: repo)
            if isAdapterDirectory(flat) { return flat }
        }
        return nil
    }

    static func source(_ value: String) throws(Invalid) -> ServedAdapterSource {
        guard value.hasPrefix(repositoryPrefix) else { return .directory(URL(fileURLWithPath: (value as NSString).expandingTildeInPath)) }
        let repo = String(value.dropFirst(repositoryPrefix.count))
        guard repo.split(separator: "/", omittingEmptySubsequences: false).count == 2, HuggingFaceHub.isRepoId(repo) else {
            throw Invalid(description: "--adapter \(value): hf: takes a Hugging Face repo id of the form org/repo")
        }
        return .repository(repo)
    }
}
