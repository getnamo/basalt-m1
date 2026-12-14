import Darwin
import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXOptimizers
import BasaltCore

public protocol RewardScoringHead: Module, UnaryLayer {
    var inputDim: Int { get }
    func save(to directory: URL, prefix: String) throws
}

public enum RewardHeadLoader {
    public static let maxConfigBytes = 256 * 1024
    public static let maxWeightsBytes: Int64 = 512 * 1024 * 1024

    public static func load(from path: String, prefix: String = "reward_head") throws -> any RewardScoringHead {
        let expanded = (path as NSString).expandingTildeInPath
        try verifyNotSymlink(at: expanded, prefix: prefix)
        let url = URL(fileURLWithPath: expanded)
        let isFile = url.pathExtension == "safetensors"
        let dirURL = isFile ? url.deletingLastPathComponent() : url
        let sarmConfigPath = dirURL.appending(component: "sarm_config.json").path
        let sarmWeightsPath = dirURL.appending(component: "sarm_head.safetensors").path
        let hasSARM = pathExistsIncludingSymlinks(sarmConfigPath) || pathExistsIncludingSymlinks(sarmWeightsPath)
        if (isFile && (url.lastPathComponent == "sarm_head.safetensors" || hasSARM)) || (!isFile && hasSARM) {
            return try SARMRewardHead.load(from: expanded, prefix: "sarm_head")
        }
        return try ScalarProjectionHead.load(from: expanded, prefix: prefix)
    }

    static func pathExistsIncludingSymlinks(_ path: String) -> Bool {
        var st = stat()
        return Darwin.lstat(path, &st) == 0
    }

    static func verifyNotSymlink(at path: String, prefix: String) throws(BasaltError) {
        var st = stat()
        guard Darwin.lstat(path, &st) == 0 else {
            throw .invalidRequestStructure(details: "\(prefix): path does not exist: \(path)")
        }
        guard (st.st_mode & S_IFMT) != S_IFLNK else {
            throw .invalidRequestStructure(details: "\(prefix): symbolic links are not permitted at \(path)")
        }
    }

    static func verifyRegularFile(
        at path: String,
        maxBytes: Int64 = maxWeightsBytes,
        prefix: String
    ) throws(BasaltError) {
        let fd = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        if fd < 0 {
            let code = errno
            let reason = code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
            throw .invalidRequestStructure(details: "\(prefix): cannot open file \(path): \(reason)")
        }
        defer { _ = Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw .invalidRequestStructure(details: "\(prefix): \(path) must be a regular file")
        }
        guard st.st_size >= 0, st.st_size <= maxBytes else {
            throw .invalidRequestStructure(details: "\(prefix): file \(path) exceeds \(maxBytes) byte limit")
        }
    }

    static func readRegularFile(
        at path: String,
        maxBytes: Int = maxConfigBytes,
        prefix: String
    ) throws(BasaltError) -> Data {
        let fd = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        if fd < 0 {
            let code = errno
            let reason = code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
            throw .invalidRequestStructure(details: "\(prefix): cannot open file \(path): \(reason)")
        }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            _ = Darwin.close(fd)
            throw .invalidRequestStructure(details: "\(prefix): \(path) must be a regular file")
        }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        do {
            let data = try handle.read(upToCount: maxBytes + 1) ?? Data()
            guard data.count <= maxBytes else {
                throw BasaltError.invalidRequestStructure(details: "\(prefix): config file \(path) exceeds \(maxBytes) byte limit")
            }
            return data
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .invalidRequestStructure(details: "\(prefix): cannot read file \(path): \(error.localizedDescription)")
        }
    }

    static func verifyFiniteParameters(of module: Module, prefix: String) throws(BasaltError) {
        for (name, tensor) in module.parameters().flattened() {
            let bad = (isNaN(tensor) .|| isInf(tensor)).any()
            eval(bad)
            if bad.item(Bool.self) {
                throw .invalidRequestStructure(details: "\(prefix): weight '\(name)' contains non-finite values")
            }
        }
    }

    static func saveArtifacts(
        to directory: URL,
        names: (config: String, weights: String),
        configData: Data,
        module: Module,
        prefix: String
    ) throws {
        try withTaskCancellationShield {
            try FileManager.default.createDirectory(
                at: directory,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            guard Darwin.chmod(directory.path, 0o700) == 0 else {
                throw BasaltError.inferenceError("\(prefix): chmod 0700 failed on \(directory.path)")
            }
            try atomicWriteFile(configData, to: directory.appending(component: names.config), prefix: prefix)
            let weights = Dictionary(uniqueKeysWithValues: module.parameters().flattened())
            eval(Array(weights.values))
            let tempWeights = directory.appending(component: ".\(names.weights).\(UUID().uuidString).tmp.safetensors")
            let finalWeights = directory.appending(component: names.weights)
            var keepTemp = false
            defer {
                if !keepTemp { try? FileManager.default.removeItem(at: tempWeights) }
            }
            try MLX.save(arrays: weights, url: tempWeights)
            guard Darwin.chmod(tempWeights.path, 0o600) == 0 else {
                throw BasaltError.inferenceError("\(prefix): chmod 0600 failed on \(tempWeights.path)")
            }
            guard Darwin.rename(tempWeights.path, finalWeights.path) == 0 else {
                throw BasaltError.inferenceError("\(prefix): atomic rename failed for \(finalWeights.path)")
            }
            keepTemp = true
        }
    }

    private static func atomicWriteFile(_ data: Data, to destination: URL, prefix: String) throws {
        let dir = destination.deletingLastPathComponent()
        let temp = dir.appending(component: ".\(destination.lastPathComponent).\(UUID().uuidString).tmp")
        let fd = Darwin.open(temp.path, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard fd >= 0 else {
            throw BasaltError.inferenceError("\(prefix): cannot create temp file \(temp.path)")
        }
        var committed = false
        defer {
            if !committed { try? FileManager.default.removeItem(at: temp) }
        }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        try handle.write(contentsOf: data)
        try handle.synchronize()
        try handle.close()
        guard Darwin.chmod(temp.path, 0o600) == 0 else {
            throw BasaltError.inferenceError("\(prefix): chmod 0600 failed on \(temp.path)")
        }
        guard Darwin.rename(temp.path, destination.path) == 0 else {
            throw BasaltError.inferenceError("\(prefix): atomic rename failed for \(destination.path)")
        }
        committed = true
    }
}

public struct ScalarProjectionConfig: Codable, Sendable, Equatable {
    public var inputDim: Int
    public var hiddenDim: Int?

    public init(inputDim: Int, hiddenDim: Int? = nil) {
        self.inputDim = inputDim
        self.hiddenDim = hiddenDim
    }

    public func validate(prefix: String = "rm") throws(BasaltError) {
        try ConfigBounds.requireInt(inputDim, in: 1 ... SARMConfig.maxInputDim, name: "inputDim", prefix: prefix)
        if let hiddenDim {
            try ConfigBounds.requireInt(hiddenDim, in: 1 ... SARMConfig.maxSAEDim, name: "hiddenDim", prefix: prefix)
        }
    }
}

public final class ScalarProjectionHead: Module, RewardScoringHead {
    @ModuleInfo(key: "fc1") var fc1: Linear?
    @ModuleInfo(key: "proj") var proj: Linear

    public let inputDim: Int
    public let hiddenDim: Int?

    public init(inputDim: Int, hiddenDim: Int? = nil) {
        self.inputDim = inputDim
        self.hiddenDim = hiddenDim
        if let hiddenDim {
            _fc1.wrappedValue = Linear(inputDim, hiddenDim, bias: true)
            _proj.wrappedValue = Linear(hiddenDim, 1, bias: true)
        } else {
            _fc1.wrappedValue = nil
            _proj.wrappedValue = Linear(inputDim, 1, bias: true)
        }
        super.init()
        eval(self)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x.asType(.float32)
        let activated = fc1.map { silu($0(h)) } ?? h
        return proj(activated).squeezed(axis: -1)
    }

    public func save(to directory: URL, prefix: String) throws {
        let config = ScalarProjectionConfig(inputDim: inputDim, hiddenDim: hiddenDim)
        try config.validate(prefix: prefix)
        let configData = try JSONEncoder().encode(config)
        try RewardHeadLoader.saveArtifacts(
            to: directory,
            names: ("\(prefix)_config.json", "\(prefix).safetensors"),
            configData: configData,
            module: self,
            prefix: prefix
        )
    }

    public static func load(from path: String, prefix: String) throws -> ScalarProjectionHead {
        let expanded = (path as NSString).expandingTildeInPath
        try RewardHeadLoader.verifyNotSymlink(at: expanded, prefix: prefix)
        let url = URL(fileURLWithPath: expanded)
        let isFile = url.pathExtension == "safetensors"
        let weightsURL = isFile ? url : url.appending(component: "\(prefix).safetensors")
        let dirURL = isFile ? url.deletingLastPathComponent() : url
        let configURL = dirURL.appending(component: "\(prefix)_config.json")
        let configData = try RewardHeadLoader.readRegularFile(at: configURL.path, prefix: prefix)
        let config: ScalarProjectionConfig
        do {
            config = try JSONDecoder().decode(ScalarProjectionConfig.self, from: configData)
        } catch {
            throw BasaltError.invalidRequestStructure(details: "\(prefix): cannot decode config at \(configURL.path)")
        }
        try config.validate(prefix: prefix)
        try RewardHeadLoader.verifyRegularFile(at: weightsURL.path, maxBytes: RewardHeadLoader.maxWeightsBytes, prefix: prefix)
        let head = ScalarProjectionHead(inputDim: config.inputDim, hiddenDim: config.hiddenDim)
        do {
            let arrays = try MLX.loadArrays(url: weightsURL)
            try head.update(parameters: ModuleParameters.unflattened(arrays), verify: .all)
            head.invalidateCompiledTraces()
            head.train(false)
            eval(head)
        } catch {
            throw BasaltError.invalidRequestStructure(details: "\(prefix): cannot load weights at \(weightsURL.path): \(error.localizedDescription)")
        }
        try RewardHeadLoader.verifyFiniteParameters(of: head, prefix: prefix)
        return head
    }
}

enum ForwardHiddenExtractor {
    static func validateSupport(
        model: any LanguageModel,
        prefix: String
    ) throws -> (norm: any UnaryLayer, hiddenDim: Int) {
        guard let norm = MultiHeadDecisionEngine.finalNorm(of: model) else {
            throw BasaltError.invalidRequestStructure(
                details: "\(prefix): architecture exposes no final normalization layer for ForwardProbe"
            )
        }
        let probeTokens = MLXArray([Int32(0), Int32(0)]).reshaped([1, 2])
        let probe = FinalResidual()
        _ = forwardModel(model, inputs: probeTokens, probe: probe)
        guard let residual = probe.hidden, residual.ndim == 3, residual.dim(-1) > 0 else {
            throw BasaltError.invalidRequestStructure(
                details: "\(prefix): architecture does not report residual hidden states to ForwardProbe"
            )
        }
        let hiddenDim = residual.dim(-1)
        Memory.clearCache()
        return (norm, hiddenDim)
    }

    static func forwardWithHidden(
        model: any LanguageModel,
        inputs: MLXArray
    ) throws -> (logits: MLXArray, residual: MLXArray) {
        let probe = FinalResidual()
        let logits = forwardModel(model, inputs: inputs, probe: probe)
        guard let residual = probe.hidden else {
            throw BasaltError.invalidRequestStructure(
                details: "forward: architecture reported no residual hidden states to ForwardProbe"
            )
        }
        return (logits, residual)
    }

    static func forwardWithOptionalHidden(
        model: any LanguageModel,
        inputs: MLXArray
    ) -> (logits: MLXArray, residual: MLXArray?) {
        let probe = FinalResidual()
        let logits = forwardModel(model, inputs: inputs, probe: probe)
        return (logits, probe.hidden)
    }

    static func lastTokenHidden(
        model: any LanguageModel,
        norm: any UnaryLayer,
        tokens: [Int]
    ) throws -> MLXArray {
        let input = MLXArray(tokens.map(Int32.init)).reshaped([1, tokens.count])
        let (_, residual) = try forwardWithHidden(model: model, inputs: input)
        let lastSlice = residual[0 ..< 1, (tokens.count - 1) ..< tokens.count]
        return norm(lastSlice)[0, 0].asType(.float32)
    }

    private static func forwardModel(
        _ model: any LanguageModel,
        inputs: MLXArray,
        probe: FinalResidual
    ) -> MLXArray {
        if let probable = model as? any BasaltProbableModel {
            return probable.forwardWithProbe(inputs, cache: nil, probe: probe)
        }
        return withForwardProbe(probe) { model(inputs, cache: nil) }
    }
}

struct CachedHiddenPair: Sendable {
    let chosen: [Float]
    let rejected: [Float]
}

public enum RewardHeadTrainer {
    public static func bradleyTerryLoss(chosenScores: MLXArray, rejectedScores: MLXArray) -> MLXArray {
        ADPOTrainer.negLogSigmoid(chosenScores - rejectedScores).mean()
    }

    static func train(
        pairs: [PreferencePair],
        config: RewardHeadConfig,
        directory: URL?,
        context: ModelContext
    ) throws -> (head: ScalarProjectionHead, report: RewardHeadReport) {
        let (norm, hiddenDim) = try ForwardHiddenExtractor.validateSupport(model: context.model, prefix: "rm")
        let tokenized = try OfflineDPOTrainer.tokenize(pairs, maxSeqLen: config.maxSeqLen, context: context)
        guard !tokenized.isEmpty else {
            throw BasaltError.invalidRequestStructure(
                details: "rm: no valid tokenized preference pairs within maxSeqLen \(config.maxSeqLen)"
            )
        }
        let cached = try extractHiddenPairs(tokenized: tokenized, model: context.model, norm: norm)
        let head = withRandomState(MLXRandom.RandomState(seed: config.seed)) {
            ScalarProjectionHead(inputDim: hiddenDim, hiddenDim: config.hiddenDim)
        }
        let before = evaluate(head: head, cached: cached, hiddenDim: hiddenDim)
        let losses = try optimizeHead(head: head, cached: cached, hiddenDim: hiddenDim, config: config)
        let after = evaluate(head: head, cached: cached, hiddenDim: hiddenDim)
        if let directory {
            try head.save(to: directory, prefix: "reward_head")
        }
        var report = RewardHeadReport(outputPath: directory?.path ?? "")
        report.losses = losses
        report.accuracyBefore = before.accuracy
        report.accuracyAfter = after.accuracy
        report.meanMarginBefore = before.meanMargin
        report.meanMarginAfter = after.meanMargin
        return (head, report)
    }

    static func extractHiddenPairs(
        tokenized: [TokenizedPreferencePair],
        model: any LanguageModel,
        norm: any UnaryLayer
    ) throws -> [CachedHiddenPair] {
        var cached: [CachedHiddenPair] = []
        cached.reserveCapacity(tokenized.count)
        for pair in tokenized {
            try Task.checkCancellation()
            let ch = try ForwardHiddenExtractor.lastTokenHidden(model: model, norm: norm, tokens: pair.promptIds + pair.chosenIds)
            let rj = try ForwardHiddenExtractor.lastTokenHidden(model: model, norm: norm, tokens: pair.promptIds + pair.rejectedIds)
            eval(ch, rj)
            cached.append(CachedHiddenPair(chosen: ch.asArray(Float.self), rejected: rj.asArray(Float.self)))
            Memory.clearCache()
        }
        return cached
    }

    private static func optimizeHead(
        head: ScalarProjectionHead,
        cached: [CachedHiddenPair],
        hiddenDim: Int,
        config: RewardHeadConfig
    ) throws -> [Float] {
        let optimizer = AdamW(learningRate: config.learningRate, weightDecay: config.weightDecay)
        let stepFn = valueAndGrad(model: head) { head, arrays in
            let rW = head(arrays[0])
            let rL = head(arrays[1])
            return [bradleyTerryLoss(chosenScores: rW, rejectedScores: rL)]
        }
        var rng = SplitMix64(seed: config.seed)
        var order: [Int] = []
        var cursor = 0
        var losses: [Float] = []
        losses.reserveCapacity(config.iterations)
        for step in 0 ..< config.iterations {
            try Task.checkCancellation()
            let batch = OfflineDPOTrainer.nextBatch(from: cached, batchSize: config.batchSize, order: &order, cursor: &cursor, rng: &rng)
            let chosenArr = MLXArray(batch.flatMap(\.chosen)).reshaped([batch.count, hiddenDim])
            let rejectedArr = MLXArray(batch.flatMap(\.rejected)).reshaped([batch.count, hiddenDim])
            let (values, grads) = stepFn(head, [chosenArr, rejectedArr])
            let (clipped, _) = clipGradNorm(gradients: grads, maxNorm: config.maxGradNorm)
            optimizer.update(model: head, gradients: clipped)
            eval(head, optimizer, values)
            let loss = values[0].item(Float.self)
            guard loss.isFinite else {
                throw BasaltError.inferenceError("rm: reward head loss became non-finite at step \(step)")
            }
            losses.append(loss)
        }
        return losses
    }

    private static func evaluate(
        head: ScalarProjectionHead,
        cached: [CachedHiddenPair],
        hiddenDim: Int
    ) -> (accuracy: Float, meanMargin: Float) {
        let chosenArr = MLXArray(cached.flatMap(\.chosen)).reshaped([cached.count, hiddenDim])
        let rejectedArr = MLXArray(cached.flatMap(\.rejected)).reshaped([cached.count, hiddenDim])
        let margins = head(chosenArr) - head(rejectedArr)
        eval(margins)
        let values = margins.asArray(Float.self)
        let correct = values.count { $0 > 0 }
        let meanMargin = values.reduce(Float(0), +) / Float(max(1, values.count))
        return (Float(correct) / Float(max(1, values.count)), meanMargin)
    }
}
