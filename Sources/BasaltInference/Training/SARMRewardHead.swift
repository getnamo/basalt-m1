import Darwin
import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

public final class SARMRewardHead: Module, RewardScoringHead {
    @ModuleInfo(key: "sae") public var sae: SparseAutoencoderModule
    @ModuleInfo(key: "reward_proj") public var rewardProj: Linear

    public let config: SARMConfig
    public var inputDim: Int { config.inputDim }
    public var saeDim: Int { config.saeDim }

    public init(config: SARMConfig) {
        self.config = config
        _sae.wrappedValue = SparseAutoencoderModule(
            inputDim: config.inputDim,
            saeDim: config.saeDim,
            sparsityMode: config.sparsityMode
        )
        _rewardProj.wrappedValue = Linear(config.saeDim, 1, bias: true)
        super.init()
        train(false)
        eval(self)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let z = sae.encode(x)
        return rewardProj(z).asType(.float32).squeezed(axis: -1)
    }

    public func forwardWithLatents(_ x: MLXArray) -> (reward: MLXArray, latents: MLXArray, reconstruction: MLXArray) {
        let (z, xHat) = sae(x)
        let r = rewardProj(z).asType(.float32).squeezed(axis: -1)
        return (r, z, xHat)
    }

    public func scoreWithAttribution(
        _ x: MLXArray,
        overrides: [Int: Float] = [:],
        topK: Int = 16
    ) throws(BasaltError) -> SARMFeatureAttribution {
        let h: MLXArray
        if x.ndim == 1, x.dim(0) == inputDim {
            h = x.reshaped([1, inputDim])
        } else if x.ndim == 2, x.dim(0) == 1, x.dim(1) == inputDim {
            h = x
        } else {
            throw .invalidRequestStructure(details: "sarm: expected hidden shape [\(inputDim)] or [1, \(inputDim)]")
        }
        var z = sae.encode(h).reshaped([saeDim])
        if !overrides.isEmpty {
            z = try applyOverrides(overrides, to: z)
        }
        let scoreArr = rewardProj(z.reshaped([1, saeDim])).asType(.float32).squeezed()
        let wArr = rewardProj.weight.reshaped([saeDim]).asType(.float32)
        let bArr = rewardProj.bias?.reshaped([1]).asType(.float32) ?? MLXArray.zeros([1], dtype: .float32)
        eval(z, scoreArr, wArr, bArr)
        let observed = scoreArr.item(Float.self)
        guard observed.isFinite else {
            throw .inferenceError("sarm: reward score became non-finite")
        }
        return try SARMAttributionMath.attribute(
            activations: z.asArray(Float.self),
            weights: wArr.asArray(Float.self),
            bias: bArr.item(Float.self),
            observedReward: observed,
            topK: topK
        )
    }

    public func save(to directory: URL, prefix: String = "sarm_head") throws {
        try config.validate(prefix: "sarm")
        let configData = try JSONEncoder().encode(config)
        try RewardHeadLoader.saveArtifacts(
            to: directory,
            names: Self.artifactNames(prefix: prefix),
            configData: configData,
            module: self,
            prefix: "sarm"
        )
    }

    public static func load(
        from path: String,
        prefix: String = "sarm_head",
        expectedInputDim: Int? = nil
    ) throws -> SARMRewardHead {
        let expanded = (path as NSString).expandingTildeInPath
        try RewardHeadLoader.verifyNotSymlink(at: expanded, prefix: "sarm")
        let url = URL(fileURLWithPath: expanded)
        let isFile = url.pathExtension == "safetensors"
        let (configName, weightsName) = artifactNames(prefix: prefix)
        let dirURL = isFile ? url.deletingLastPathComponent() : url
        let weightsURL = isFile ? url : dirURL.appending(component: weightsName)
        let configURL = dirURL.appending(component: configName)
        let configData = try RewardHeadLoader.readRegularFile(at: configURL.path, prefix: "sarm")
        let config: SARMConfig
        do {
            config = try JSONDecoder().decode(SARMConfig.self, from: configData)
        } catch {
            throw BasaltError.invalidRequestStructure(details: "sarm: cannot decode config at \(configURL.path)")
        }
        try config.validate(prefix: "sarm")
        if let expectedInputDim, config.inputDim != expectedInputDim {
            throw BasaltError.invalidRequestStructure(
                details: "sarm: head inputDim \(config.inputDim) does not match model hiddenDim \(expectedInputDim)"
            )
        }
        try RewardHeadLoader.verifyRegularFile(at: weightsURL.path, maxBytes: RewardHeadLoader.maxWeightsBytes, prefix: "sarm")
        let head = SARMRewardHead(config: config)
        do {
            let arrays = try MLX.loadArrays(url: weightsURL)
            try head.update(parameters: ModuleParameters.unflattened(arrays), verify: .all)
            head.invalidateCompiledTraces()
            head.train(false)
            eval(head)
        } catch {
            throw BasaltError.invalidRequestStructure(
                details: "sarm: cannot load weights at \(weightsURL.path): \(error.localizedDescription)"
            )
        }
        try RewardHeadLoader.verifyFiniteParameters(of: head, prefix: "sarm")
        return head
    }

    private func applyOverrides(_ overrides: [Int: Float], to z: MLXArray) throws(BasaltError) -> MLXArray {
        guard overrides.count <= SARMFeatureOverrideParser.maxOverrides else {
            throw .invalidRequestStructure(details: "sarm: override count exceeds \(SARMFeatureOverrideParser.maxOverrides)")
        }
        let sorted = overrides.sorted { $0.key < $1.key }
        for (idx, val) in sorted {
            guard (0 ..< saeDim).contains(idx), val.isFinite else {
                throw .invalidRequestStructure(details: "sarm: invalid feature override \(idx)=\(val)")
            }
        }
        let idxArr = MLXArray(sorted.map { Int32($0.key) })
        let valArr = MLXArray(sorted.map(\.value))
        return putAlong(z, idxArr, values: valArr, axis: 0)
    }

    private static func artifactNames(prefix: String) -> (config: String, weights: String) {
        if prefix == "sarm_head" || prefix == "reward_head" {
            return ("sarm_config.json", "sarm_head.safetensors")
        }
        return ("\(prefix)_config.json", "\(prefix).safetensors")
    }
}
