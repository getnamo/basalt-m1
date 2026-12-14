import ArgumentParser
import BasaltCore
import BasaltInference
import Darwin
import Foundation
import Yams

public enum LockPolicyCLI: String, ExpressibleByArgument, Sendable, CaseIterable {
    case strictFail = "strict-fail"
    case boundedFallback = "bounded-fallback"
}

private struct LockProfileOverrides: Sendable {
    var minAvailableUMABytes: Int64?
    var requiredKernels: [String]?
    var perLayerMinBitwidth: [String: Double]?
    var maxTieredKVTier: Int?
    var minBits: Double?
    var allowKernelSubstitution: Bool?
}

public struct LockCommand: AsyncParsableCommand {
    public init() {}

    public static let configuration = CommandConfiguration(
        commandName: "lock",
        abstract: "Generate a production basalt.lock.json pinning shard digests and runtime plan bounds"
    )

    @Argument(help: "Local model directory or cached Hugging Face repo ID")
    var model: String

    @Option(name: .long, help: "Optional YAML runtime plan profile")
    var profile: String?

    @Option(name: .long, help: "Mismatch enforcement policy (strict-fail or bounded-fallback)")
    var policy: LockPolicyCLI = .strictFail

    @Option(name: .customLong("min-bits"), help: "Minimum per-layer bitwidth allowed under bounded-fallback")
    var minBits: Double = 4.0

    @Option(name: .customLong("max-kv-tier"), help: "Maximum TieredKV tier (0=L0 FP16, 1=L1 Q8/Q4, 2=L2 NVMe)")
    var maxKvTier: Int = 0

    @Flag(name: .customLong("allow-kernel-substitution"), help: "Allow kernel substitution under bounded-fallback")
    var allowKernelSubstitution: Bool = false

    @Option(name: .long, help: "Output lockfile path (default: <model>/basalt.lock.json)")
    var out: String?

    @Flag(name: .long, help: "Emit generated lockfile as canonical JSON to stdout")
    var json: Bool = false

    public func validate() throws {
        guard !model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ValidationError("model argument cannot be empty")
        }
        guard minBits.isFinite, minBits > 0, minBits <= 32 else {
            throw ValidationError("--min-bits must be finite in (0, 32]")
        }
        guard (0...2).contains(maxKvTier) else {
            throw ValidationError("--max-kv-tier must be 0, 1, or 2")
        }
        if let profile {
            try Self.validatePathArg(profile, flag: "--profile")
        }
        if let out {
            try Self.validatePathArg(out, flag: "--out")
        }
    }

    public mutating func run() async throws {
        let modelDirectory = try Self.resolveModelDirectory(model)
        let profileData: Data?
        let overrides: LockProfileOverrides
        if let profile {
            let profileURL = URL(fileURLWithPath: (profile as NSString).expandingTildeInPath)
            let data = try BasaltLockfileIO.readRegularFileData(at: profileURL, maxBytes: BasaltLockfile.maxFileBytes)
            profileData = data
            overrides = try Self.parseProfileYAML(data, path: profileURL.path)
        } else {
            profileData = nil
            overrides = LockProfileOverrides()
        }

        let effectiveTier = overrides.maxTieredKVTier ?? maxKvTier
        guard (0...2).contains(effectiveTier) else {
            throw ValidationError("effective TieredKV tier must be 0, 1, or 2")
        }
        let effectiveKernels = overrides.requiredKernels ?? LockfileVerifier.activeKernels(from: .standard)
        let inferredBits = try LockfileVerifier.inferPerLayerMinBitwidth(in: modelDirectory)
        let effectivePerLayer = overrides.perLayerMinBitwidth ?? inferredBits
        let effectiveUMA = overrides.minAvailableUMABytes ?? SystemProfiler.availableSystemMemory()
        let modelID = LockfileVerifier.inferModelID(directory: modelDirectory)
        let manifestSHA256 = try LockfileVerifier.computeManifestSHA256(
            directory: modelDirectory,
            modelID: modelID,
            profileData: profileData,
            requiredKernels: effectiveKernels,
            perLayerMinBitwidth: effectivePerLayer,
            maxTieredKVTier: effectiveTier
        )
        let expectation = LockedPlanExpectation(
            manifestSHA256: manifestSHA256,
            minAvailableUMABytes: max(0, effectiveUMA),
            requiredKernels: effectiveKernels,
            perLayerMinBitwidth: effectivePerLayer,
            maxTieredKVTier: effectiveTier
        )
        let resolvedPolicy = Self.buildPolicy(
            cliPolicy: policy,
            minBits: overrides.minBits ?? minBits,
            maxKvTier: effectiveTier,
            allowKernelSubstitution: overrides.allowKernelSubstitution ?? allowKernelSubstitution
        )
        let lockfile = try LockfileVerifier.generate(
            directory: modelDirectory,
            modelID: modelID,
            expectation: expectation,
            policy: resolvedPolicy
        )
        let outputURL = Self.resolveOutputURL(out: out, modelDirectory: modelDirectory)
        try BasaltLockfileIO.write(lockfile, to: outputURL)
        if json {
            let canonical = try lockfile.canonicalJSONData()
            print(String(decoding: canonical, as: UTF8.self))
        } else {
            print("LOCK \(lockfile.modelID) shards=\(lockfile.shards.count) policy=\(policy.rawValue) out=\(outputURL.path)")
        }
    }

    static func buildPolicy(
        cliPolicy: LockPolicyCLI,
        minBits: Double,
        maxKvTier: Int,
        allowKernelSubstitution: Bool
    ) -> LockfileMismatchPolicy {
        switch cliPolicy {
        case .strictFail:
            return .strictFail
        case .boundedFallback:
            return .boundedFallback(BoundedFallbackBounds(
                minPerLayerBitwidth: minBits,
                maxTieredKVCompressionTier: maxKvTier,
                allowKernelSubstitution: allowKernelSubstitution
            ))
        }
    }

    static func resolveOutputURL(out: String?, modelDirectory: URL) -> URL {
        guard let out else {
            return modelDirectory.appending(component: BasaltLockfile.defaultFileName)
        }
        let expanded = (out as NSString).expandingTildeInPath
        return URL(fileURLWithPath: expanded)
    }

    private static func validatePathArg(_ raw: String, flag: String) throws {
        guard !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, !raw.contains("\0") else {
            throw ValidationError("\(flag) must be a non-empty path")
        }
        if raw.split(separator: "/", omittingEmptySubsequences: false).contains("..") {
            throw ValidationError("\(flag) cannot contain '..' path traversal")
        }
    }

    private static func resolveModelDirectory(_ identifier: String) throws -> URL {
        let expanded = (identifier as NSString).expandingTildeInPath
        try validatePathArg(expanded, flag: "model")
        var st = stat()
        if Darwin.lstat(expanded, &st) == 0 {
            let url = URL(fileURLWithPath: expanded)
            try BasaltLockfileIO.validateDirectoryNoSymlink(url)
            return url
        }
        if let cached = ModelCache.resolve(repoId: identifier) {
            try BasaltLockfileIO.validateDirectoryNoSymlink(cached)
            return cached
        }
        throw ValidationError("Model '\(identifier)' not found locally or in cache")
    }

    private static func parseProfileYAML(_ data: Data, path: String) throws -> LockProfileOverrides {
        let text = String(decoding: data, as: UTF8.self)
        let node: Node?
        do {
            node = try Yams.compose(yaml: text)
        } catch {
            throw ValidationError("invalid profile YAML at '\(path)': \(error.localizedDescription)")
        }
        guard let mapping = node?.mapping else {
            throw ValidationError("profile YAML at '\(path)' must be a mapping")
        }
        var out = LockProfileOverrides()
        if let umaBytes = mapping["min_available_uma_bytes"]?.int {
            out.minAvailableUMABytes = Int64(umaBytes)
        } else if let umaNode = mapping["min_uma_gb"],
                  let umaGB = umaNode.int.map(Double.init) ?? umaNode.float,
                  umaGB.isFinite, umaGB >= 0 {
            out.minAvailableUMABytes = Int64(umaGB * 1_073_741_824.0)
        }
        if let kernels = mapping["required_kernels"]?.sequence {
            out.requiredKernels = kernels.compactMap(\.string)
        }
        if let layerMap = mapping["per_layer_min_bitwidth"]?.mapping {
            var parsed: [String: Double] = [:]
            for (k, v) in layerMap {
                if let name = k.string, let bits = v.int.map(Double.init) ?? v.float, bits.isFinite {
                    parsed[name] = bits
                }
            }
            out.perLayerMinBitwidth = parsed
        }
        out.maxTieredKVTier = mapping["max_kv_tier"]?.int
        if let minBitsNode = mapping["min_bits"],
           let parsedBits = minBitsNode.int.map(Double.init) ?? minBitsNode.float,
           parsedBits.isFinite {
            out.minBits = parsedBits
        }
        out.allowKernelSubstitution = mapping["allow_kernel_substitution"]?.bool
        return out
    }
}
