import BasaltCore
import Darwin
import Foundation
import MLX
import MLXNN

public struct RewardSHAPHeadOutput: Sendable, Equatable {
    public var score: Double
    public var conceptContributions: [RewardConceptContribution]?

    public init(score: Double, conceptContributions: [RewardConceptContribution]? = nil) {
        self.score = score
        self.conceptContributions = conceptContributions
    }
}

public protocol RewardSHAPScoringHead {
    var expectedInputDim: Int { get }
    func score(hidden: MLXArray) throws(BasaltError) -> RewardSHAPHeadOutput
    func score(hidden: MLXArray, topK: Int) throws(BasaltError) -> RewardSHAPHeadOutput
    func scoreBatch(hidden: MLXArray, topK: Int, extractConcepts: Bool) throws(BasaltError) -> [RewardSHAPHeadOutput]
}

extension RewardSHAPScoringHead {
    public func score(hidden: MLXArray, topK: Int) throws(BasaltError) -> RewardSHAPHeadOutput {
        try score(hidden: hidden)
    }

    public func scoreBatch(
        hidden: MLXArray,
        topK: Int = 16,
        extractConcepts: Bool = false
    ) throws(BasaltError) -> [RewardSHAPHeadOutput] {
        guard hidden.ndim == 2 else {
            return [try score(hidden: hidden, topK: topK)]
        }
        var results: [RewardSHAPHeadOutput] = []
        results.reserveCapacity(hidden.dim(0))
        for row in 0 ..< hidden.dim(0) {
            results.append(try score(hidden: hidden[row], topK: topK))
        }
        return results
    }
}

extension ScalarProjectionHead: RewardSHAPScoringHead {
    public var expectedInputDim: Int { inputDim }

    public func score(hidden: MLXArray) throws(BasaltError) -> RewardSHAPHeadOutput {
        let batch = hidden.ndim == 1 ? hidden.reshaped([1, hidden.dim(0)]) : hidden
        let outputs = try scoreBatch(hidden: batch, topK: 16, extractConcepts: false)
        guard let first = outputs.first else {
            throw .inferenceError("reward_shap: scalar head returned empty output")
        }
        return first
    }

    public func scoreBatch(
        hidden: MLXArray,
        topK: Int = 16,
        extractConcepts: Bool = false
    ) throws(BasaltError) -> [RewardSHAPHeadOutput] {
        guard hidden.ndim == 2, hidden.dim(1) == inputDim else {
            throw .invalidRequestStructure(
                details: "reward_shap: hidden dimension \(hidden.dim(-1)) does not match reward head inputDim \(inputDim)"
            )
        }
        let batch = hidden.dim(0)
        guard batch > 0 else { return [] }
        let raw = self(hidden.asType(.float32)).asType(.float32)
        eval(raw)
        let values = raw.asArray(Float.self)
        var outputs: [RewardSHAPHeadOutput] = []
        outputs.reserveCapacity(values.count)
        for (idx, val) in values.enumerated() {
            let score = Double(val)
            guard score.isFinite else {
                throw .inferenceError("reward_shap: scalar reward head produced non-finite score at batch index \(idx)")
            }
            outputs.append(RewardSHAPHeadOutput(score: score, conceptContributions: nil))
        }
        return outputs
    }
}

extension SARMRewardHead: RewardSHAPScoringHead {
    public var expectedInputDim: Int { inputDim }

    public func score(hidden: MLXArray) throws(BasaltError) -> RewardSHAPHeadOutput {
        try score(hidden: hidden, topK: 16)
    }

    public func score(hidden: MLXArray, topK: Int) throws(BasaltError) -> RewardSHAPHeadOutput {
        let clampedTopK = max(1, min(topK, RewardSHAPRequest.topKRange.upperBound))
        let attribution = try scoreWithAttribution(hidden, topK: clampedTopK)
        let concepts = attribution.topFeatures.map {
            RewardConceptContribution(
                featureIndex: $0.featureIndex,
                activation: Double($0.activation),
                weight: Double($0.weight),
                contribution: $0.contribution
            )
        }
        return RewardSHAPHeadOutput(score: attribution.reward, conceptContributions: concepts)
    }

    public func scoreBatch(
        hidden: MLXArray,
        topK: Int = 16,
        extractConcepts: Bool = false
    ) throws(BasaltError) -> [RewardSHAPHeadOutput] {
        guard hidden.ndim == 2, hidden.dim(1) == inputDim else {
            throw .invalidRequestStructure(
                details: "reward_shap: hidden dimension \(hidden.dim(-1)) does not match sarm_head inputDim \(inputDim)"
            )
        }
        let batch = hidden.dim(0)
        guard batch > 0 else { return [] }
        if extractConcepts {
            var results: [RewardSHAPHeadOutput] = []
            results.reserveCapacity(batch)
            for row in 0 ..< batch {
                results.append(try score(hidden: hidden[row], topK: topK))
            }
            return results
        }
        let raw = self(hidden.asType(.float32)).asType(.float32)
        eval(raw)
        let values = raw.asArray(Float.self)
        var outputs: [RewardSHAPHeadOutput] = []
        outputs.reserveCapacity(values.count)
        for (idx, val) in values.enumerated() {
            let score = Double(val)
            guard score.isFinite else {
                throw .inferenceError("reward_shap: sarm_head produced non-finite score at batch index \(idx)")
            }
            outputs.append(RewardSHAPHeadOutput(score: score, conceptContributions: nil))
        }
        return outputs
    }
}

public enum SARMHeadLoaderSeam {
    public static func load(from path: String, expectedHiddenDim: Int) throws(BasaltError) -> any RewardSHAPScoringHead {
        let (configURL, weightsURL, prefix) = try RewardSHAPHeadLoader.resolveSARMHeadFiles(rawPath: path)
        let configData = try RewardSHAPHeadLoader.readRegularFileNoFollow(
            at: configURL.path,
            maxBytes: RewardSHAPHeadLoader.maxConfigBytes,
            label: "sarm_head config"
        )
        let config: SARMConfig
        do {
            config = try JSONDecoder().decode(SARMConfig.self, from: configData)
        } catch {
            throw .invalidRequestStructure(
                details: "reward_shap: invalid sarm_head config at \(configURL.path): \(error.localizedDescription)"
            )
        }
        try config.validate(prefix: "sarm")
        guard config.inputDim == expectedHiddenDim else {
            throw .invalidRequestStructure(
                details: "reward_shap: sarm_head inputDim \(config.inputDim) does not match model hiddenDim \(expectedHiddenDim)"
            )
        }
        try RewardSHAPHeadLoader.verifyRegularFileNoFollow(
            at: weightsURL.path,
            maxBytes: RewardSHAPHeadLoader.maxWeightsBytes,
            label: "sarm_head weights"
        )
        let head: SARMRewardHead
        do {
            head = try SARMRewardHead.load(from: path, prefix: prefix)
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .invalidRequestStructure(
                details: "reward_shap: cannot load sarm_head at '\(path)': \(error.localizedDescription)"
            )
        }
        guard head.inputDim == expectedHiddenDim else {
            throw .invalidRequestStructure(
                details: "reward_shap: sarm_head inputDim \(head.inputDim) does not match model hiddenDim \(expectedHiddenDim)"
            )
        }
        try RewardSHAPHeadLoader.verifyFiniteWeights(of: head)
        return head
    }
}

public enum RewardSHAPHeadLoader {
    static let maxConfigBytes = 1024 * 1024
    static let maxWeightsBytes: Int64 = 512 * 1024 * 1024

    public static func load(
        source: RewardSHAPSource,
        path: String,
        expectedHiddenDim: Int
    ) throws(BasaltError) -> any RewardSHAPScoringHead {
        switch source {
        case .rewardHead:
            return try loadScalarProjectionHead(from: path, expectedHiddenDim: expectedHiddenDim)
        case .sarmHead:
            return try SARMHeadLoaderSeam.load(from: path, expectedHiddenDim: expectedHiddenDim)
        case .implicitDPO:
            throw .invalidRequestStructure(details: "reward_shap: implicit_dpo does not load a reward head")
        }
    }

    public static func loadScalarProjectionHead(
        from rawPath: String,
        expectedHiddenDim: Int
    ) throws(BasaltError) -> ScalarProjectionHead {
        let (configURL, weightsURL) = try resolveScalarHeadFiles(rawPath: rawPath, prefix: "reward_head")
        let configData = try readRegularFileNoFollow(at: configURL.path, maxBytes: maxConfigBytes, label: "reward_head config")
        let config: ScalarProjectionConfig
        do {
            config = try JSONDecoder().decode(ScalarProjectionConfig.self, from: configData)
        } catch {
            throw .invalidRequestStructure(details: "reward_shap: invalid reward_head config at \(configURL.path): \(error.localizedDescription)")
        }
        guard config.inputDim > 0, config.inputDim == expectedHiddenDim else {
            throw .invalidRequestStructure(
                details: "reward_shap: reward_head inputDim \(config.inputDim) does not match model hiddenDim \(expectedHiddenDim)"
            )
        }
        if let hiddenDim = config.hiddenDim {
            guard (1 ... SARMConfig.maxSAEDim).contains(hiddenDim) else {
                throw .invalidRequestStructure(
                    details: "reward_shap: reward_head hiddenDim \(hiddenDim) must be in 1...\(SARMConfig.maxSAEDim)"
                )
            }
        }
        try verifyRegularFileNoFollow(at: weightsURL.path, maxBytes: maxWeightsBytes, label: "reward_head weights")
        let head = ScalarProjectionHead(inputDim: config.inputDim, hiddenDim: config.hiddenDim)
        do {
            let arrays = try MLX.loadArrays(url: weightsURL)
            try head.update(parameters: ModuleParameters.unflattened(arrays), verify: .all)
            head.train(false)
            eval(head)
        } catch {
            throw .invalidRequestStructure(details: "reward_shap: failed to load reward_head weights at \(weightsURL.path): \(error.localizedDescription)")
        }
        try verifyFiniteWeights(of: head)
        return head
    }

    static func resolveHeadPathKind(rawPath: String) throws(BasaltError) -> (url: URL, isDirectory: Bool) {
        let expanded = (rawPath as NSString).expandingTildeInPath
        guard !expanded.isEmpty, !expanded.contains("\0") else {
            throw .invalidRequestStructure(details: "reward_shap: invalid empty headPath")
        }
        let standardized = URL(fileURLWithPath: expanded).standardizedFileURL
        let fd = Darwin.open(standardized.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        if fd < 0 {
            let code = errno
            let reason = code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
            throw .invalidRequestStructure(details: "reward_shap: cannot open headPath '\(standardized.path)': \(reason)")
        }
        var st = stat()
        let statOK = Darwin.fstat(fd, &st) == 0
        _ = Darwin.close(fd)
        guard statOK else {
            throw .invalidRequestStructure(details: "reward_shap: cannot stat headPath '\(standardized.path)'")
        }
        let mode = st.st_mode & S_IFMT
        if mode == S_IFDIR {
            return (standardized, true)
        }
        guard mode == S_IFREG, standardized.pathExtension == "safetensors" else {
            throw .invalidRequestStructure(details: "reward_shap: headPath must be a regular .safetensors file or directory")
        }
        return (standardized, false)
    }

    private static func resolveScalarHeadFiles(rawPath: String, prefix: String) throws(BasaltError) -> (config: URL, weights: URL) {
        let (url, isDir) = try resolveHeadPathKind(rawPath: rawPath)
        if isDir {
            return (
                config: url.appending(component: "\(prefix)_config.json"),
                weights: url.appending(component: "\(prefix).safetensors")
            )
        }
        let stem = url.deletingPathExtension().lastPathComponent
        let dir = url.deletingLastPathComponent()
        return (config: dir.appending(component: "\(stem)_config.json"), weights: url)
    }

    static func resolveSARMHeadFiles(rawPath: String) throws(BasaltError) -> (config: URL, weights: URL, prefix: String) {
        let (url, isDir) = try resolveHeadPathKind(rawPath: rawPath)
        if isDir {
            return (
                config: url.appending(component: "sarm_config.json"),
                weights: url.appending(component: "sarm_head.safetensors"),
                prefix: "sarm_head"
            )
        }
        let stem = url.deletingPathExtension().lastPathComponent
        let dir = url.deletingLastPathComponent()
        if stem == "sarm_head" || stem == "reward_head" {
            return (config: dir.appending(component: "sarm_config.json"), weights: url, prefix: "sarm_head")
        }
        let stemConfig = dir.appending(component: "\(stem)_config.json")
        var st = stat()
        if Darwin.lstat(stemConfig.path, &st) == 0 {
            return (config: stemConfig, weights: url, prefix: stem)
        }
        return (config: dir.appending(component: "sarm_config.json"), weights: url, prefix: "sarm_head")
    }

    static func verifyRegularFileNoFollow(at path: String, maxBytes: Int64, label: String) throws(BasaltError) {
        let fd = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        if fd < 0 {
            let code = errno
            let reason = code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
            throw .invalidRequestStructure(details: "reward_shap: cannot open \(label) at \(path): \(reason)")
        }
        var st = stat()
        let statOK = Darwin.fstat(fd, &st) == 0
        _ = Darwin.close(fd)
        guard statOK, (st.st_mode & S_IFMT) == S_IFREG else {
            throw .invalidRequestStructure(details: "reward_shap: \(label) at \(path) must be a regular file")
        }
        guard st.st_size >= 0, st.st_size <= maxBytes else {
            throw .invalidRequestStructure(details: "reward_shap: \(label) at \(path) exceeds size limit")
        }
    }

    static func readRegularFileNoFollow(at path: String, maxBytes: Int, label: String) throws(BasaltError) -> Data {
        let fd = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        if fd < 0 {
            let code = errno
            let reason = code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
            throw .invalidRequestStructure(details: "reward_shap: cannot open \(label) at \(path): \(reason)")
        }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            _ = Darwin.close(fd)
            throw .invalidRequestStructure(details: "reward_shap: \(label) at \(path) must be a regular file")
        }
        guard st.st_size >= 0, st.st_size <= Int64(maxBytes) else {
            _ = Darwin.close(fd)
            throw .invalidRequestStructure(details: "reward_shap: \(label) at \(path) exceeds \(maxBytes) byte limit")
        }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        do {
            let data = try handle.read(upToCount: maxBytes + 1) ?? Data()
            guard data.count <= maxBytes else {
                throw BasaltError.invalidRequestStructure(details: "reward_shap: \(label) at \(path) exceeds \(maxBytes) byte limit")
            }
            return data
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .invalidRequestStructure(details: "reward_shap: cannot read \(label) at \(path): \(error.localizedDescription)")
        }
    }

    static func verifyFiniteWeights(of head: Module) throws(BasaltError) {
        let flat = head.parameters().flattened()
        for (name, tensor) in flat {
            let bad = (isNaN(tensor) .|| isInf(tensor)).any()
            eval(bad)
            if bad.item(Bool.self) {
                throw .inferenceError("reward_shap: reward head weight '\(name)' contains non-finite values")
            }
        }
    }
}
