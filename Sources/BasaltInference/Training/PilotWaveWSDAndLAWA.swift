import BasaltCore
import CryptoKit
import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers

public final class MuPMuonOptimizer: Optimizer {
    public var learningRate: Float
    public var momentum: Float
    public var weightDecay: Float
    public var nesterov: Bool
    public var nsSteps: Int
    public var useMuPScaling: Bool
    private var momentumState: [String: MLXArray] = [:]

    public init(
        learningRate: Float,
        momentum: Float = 0.95,
        weightDecay: Float = 0.0,
        nesterov: Bool = true,
        nsSteps: Int = 5,
        useMuPScaling: Bool = true
    ) {
        (self.learningRate, self.momentum, self.weightDecay, self.nesterov, self.useMuPScaling) = (learningRate, momentum, weightDecay, nesterov, useMuPScaling)
        self.nsSteps = max(1, nsSteps)
    }

    public func applySingle(gradient: MLXArray, parameter: MLXArray, state: MLXArray?) -> (MLXArray, MLXArray) {
        let g32 = gradient.asType(.float32)
        let prev = state?.asType(.float32) ?? MLXArray.zeros(g32.shape, dtype: .float32)
        let p32 = parameter.asType(.float32)
        let v = momentum * prev + (1 - momentum) * g32
        var update = nesterov ? ((1 - momentum) * g32 + momentum * v) : v
        var scale: Float = 1.0
        if update.ndim >= 2 {
            let originalShape = update.shape
            let reshapeNeeded = update.ndim > 2
            if reshapeNeeded { update = update.reshaped([update.dim(0), -1]) }
            let (rows, cols) = (update.dim(0), update.dim(1))
            if rows > 0, cols > 0 {
                update = MatchedRMSMuonOptimizer.zeropowerViaNewtonSchulz5(update, steps: nsSteps)
                if reshapeNeeded { update = update.reshaped(originalShape) }
                if useMuPScaling {
                    let aspect = MuPConfig.muonAspectScale(rows: rows, cols: cols)
                    if aspect.isFinite, aspect > 0 { scale = Float(aspect) }
                }
            } else if reshapeNeeded {
                update = update.reshaped(originalShape)
            }
        }
        let decayed = weightDecay != 0 ? p32 * (1 - learningRate * weightDecay) : p32
        return ((decayed - (learningRate * scale) * update).asType(parameter.dtype), v)
    }

    public func update(model: Module, gradients: ModuleParameters) {
        let flatGrads = gradients.flattened()
        guard !flatGrads.isEmpty else { return }
        let params = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        var updates: [(String, MLXArray)] = []
        updates.reserveCapacity(flatGrads.count)
        for (key, gradient) in flatGrads {
            guard let parameter = params[key] else { continue }
            let (updated, nextState) = applySingle(gradient: gradient, parameter: parameter, state: momentumState[key])
            momentumState[key] = nextState
            updates.append((key, updated))
        }
        if !updates.isEmpty { model.update(parameters: ModuleParameters.unflattened(updates)) }
    }

    public func innerState() -> [MLXArray] { momentumState.sorted { $0.key < $1.key }.map(\.value) }
    public func state() -> ModuleParameters {
        momentumState.isEmpty ? ModuleParameters() : ModuleParameters.unflattened(momentumState.sorted { $0.key < $1.key })
    }
    public func update(parameters: ModuleParameters) {
        for (key, value) in parameters.flattened() { momentumState[key] = value }
    }
}

public final class PilotWaveOptimizer: Optimizer {
    public let config: MuPConfig
    public let matrixMuon: MuPMuonOptimizer
    public let embedNormAdamW: AdamW
    public let headAdamW: AdamW
    private let composite: MultiOptimizer

    public var learningRate: Float {
        didSet {
            guard learningRate.isFinite, learningRate >= 0 else {
                learningRate = oldValue
                return
            }
            matrixMuon.learningRate = learningRate
            embedNormAdamW.learningRate = learningRate
            if config.enabled {
                let m = config.widthMultiplier
                headAdamW.learningRate = (m.isFinite && m > 0) ? Float(Double(learningRate) / m) : 0
            } else {
                headAdamW.learningRate = learningRate
            }
        }
    }

    public init(config: MuPConfig) throws(BasaltError) {
        try config.validate(prefix: "pilot_wave.mup")
        self.config = config
        let baseLR = Float(config.baseLearningRate)
        let headLR = Float(config.headLearningRate)
        guard baseLR.isFinite, baseLR > 0, headLR.isFinite, headLR > 0 else {
            throw .invalidRequestStructure(details: "pilot_wave.mup: learning rates must be finite and positive in Float32")
        }
        let wd = Float(config.weightDecay)
        let matrix = MuPMuonOptimizer(
            learningRate: baseLR, momentum: Float(config.muonMomentum), weightDecay: wd, nesterov: true,
            nsSteps: config.newtonSchulzSteps, useMuPScaling: config.enabled
        )
        let embedNorm = AdamW(learningRate: baseLR, weightDecay: wd, biasCorrection: true)
        let head = AdamW(learningRate: headLR, weightDecay: wd, biasCorrection: true)
        (self.matrixMuon, self.embedNormAdamW, self.headAdamW, self.learningRate) = (matrix, embedNorm, head, baseLR)
        self.composite = MultiOptimizer(
            optimizers: [matrix, embedNorm, head],
            filters: [
                { key, grad in MuPConfig.classifyParameter(key: key, ndim: grad.ndim) == .matrix },
                { key, grad in MuPConfig.classifyParameter(key: key, ndim: grad.ndim) == .embeddingOrNorm },
            ]
        )
    }

    public func applyScheduleMultiplier(_ multiplier: Double) {
        guard multiplier.isFinite, multiplier >= 0 else { return }
        let scaled = Float(config.baseLearningRate * multiplier)
        guard scaled.isFinite, scaled >= 0 else { return }
        learningRate = scaled
    }

    public static func scaleLogits(_ logits: MLXArray, config: MuPConfig) -> MLXArray {
        (config.enabled && config.scaleLogitsByWidth) ? (logits * Float(config.logitScale)) : logits
    }

    public func update(model: Module, gradients: ModuleParameters) {
        guard !gradients.flattened().isEmpty else { return }
        composite.update(model: model, gradients: gradients)
    }

    public func innerState() -> [MLXArray] { composite.innerState() }
    public func state() -> ModuleParameters { composite.state() }
    public func update(parameters: ModuleParameters) { composite.update(parameters: parameters) }

    public static func validate3GroupState(optimizerArrays: [String: [Int]], trainable: [String: [Int]]) -> String? {
        var matrixExpected: [String: [Int]] = [:]
        var embedTrainable: [String: [Int]] = [:]
        var headTrainable: [String: [Int]] = [:]
        for (key, shape) in trainable {
            switch MuPConfig.classifyParameter(key: key, ndim: shape.count) {
            case .matrix: matrixExpected["states.0.\(key)"] = shape
            case .embeddingOrNorm: embedTrainable[key] = shape
            case .head: headTrainable[key] = shape
            }
        }
        let s0 = optimizerArrays.filter { $0.key.hasPrefix("states.0.") }
        let s1 = optimizerArrays.filter { $0.key.hasPrefix("states.1.") }
        let s2 = optimizerArrays.filter { $0.key.hasPrefix("states.2.") }
        guard s0.count + s1.count + s2.count == optimizerArrays.count else {
            return "optimizer state contains unexpected keys outside states.0..2"
        }
        guard s0 == matrixExpected else { return "matrix Muon optimizer state (states.0.*) mismatch" }
        if embedTrainable.isEmpty {
            guard s1.isEmpty else { return "embed/norm optimizer state (states.1.*) must be empty" }
        } else if AdapterCheckpoint.adamMismatch(optimizer: s1, trainable: embedTrainable, prefix: "states.1.") != nil {
            return "embed/norm AdamW optimizer state (states.1.*) mismatch"
        }
        if headTrainable.isEmpty {
            guard s2.isEmpty else { return "head optimizer state (states.2.*) must be empty" }
        } else if AdapterCheckpoint.adamMismatch(optimizer: s2, trainable: headTrainable, prefix: "states.2.") != nil {
            return "head AdamW optimizer state (states.2.*) mismatch"
        }
        return nil
    }
}

public struct WSDTrunkLedger: Codable, Sendable, Equatable {
    public var step: Int
    public var branchName: String
    public var parentStep: Int?
    public var prngSeed: UInt64
    public var prngOffset: UInt64
    public var losses: [Float]
    public var weightsSHA256: String
    public var optimizerSHA256: String
    public var mup: MuPConfig
    public var schedule: WSDScheduleConfig

    public init(
        step: Int, branchName: String, parentStep: Int?, prngOffset: UInt64, losses: [Float], spec: PilotWaveSpec
    ) {
        (self.step, self.branchName, self.parentStep) = (step, branchName, parentStep)
        (self.prngSeed, self.prngOffset, self.losses) = (spec.seed, prngOffset, losses)
        (self.weightsSHA256, self.optimizerSHA256, self.mup, self.schedule) = ("", "", spec.mup, spec.wsd)
    }
}

public enum WSDTrunkStore {
    public static let maxLedgerBytes = 4 * 1024 * 1024
    public static let maxTensorFileBytes: Int64 = 16 * 1024 * 1024 * 1024

    public static func trunkRelativePath(step: Int) -> String { "trunks/step_\(step)" }
    public static func branchRelativePath(name: String, step: Int) -> String { "branches/\(name)/step_\(step)" }

    public static func tensorDigest(_ arrays: [String: MLXArray]) -> String {
        var hash = SHA256()
        for (key, value) in arrays.sorted(by: { $0.key < $1.key }) {
            hash.update(data: Data(key.utf8))
            hash.update(data: Data([0]))
            hash.update(data: Data(value.shape.map(String.init).joined(separator: ",").utf8))
            hash.update(data: Data([0]))
            let fp32 = asFloat32CPU(value)
            eval(fp32)
            fp32.asArray(Float.self).withUnsafeBytes { hash.update(bufferPointer: $0) }
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    public static func saveCheckpoint(
        relativePath: String, under root: URL, model: Module, optimizer: PilotWaveOptimizer, ledger: inout WSDTrunkLedger
    ) throws(BasaltError) {
        let targetDir = try PilotWavePathGuard.resolveContainedURL(relativePath, under: root, label: "pilot_wave.checkpoint")
        let weights = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened())
        let optArrays = Dictionary(uniqueKeysWithValues: optimizer.state().flattened())
        try verifyFinite(weights, label: "weights")
        try verifyFinite(optArrays, label: "optimizer")
        ledger.weightsSHA256 = tensorDigest(weights)
        ledger.optimizerSHA256 = tensorDigest(optArrays)
        try writeAtomicCheckpoint(targetDir: targetDir, weights: weights, optArrays: optArrays, ledger: ledger)
    }

    public static func restoreCheckpoint(
        relativePath: String, under root: URL, model: Module, optimizer: PilotWaveOptimizer
    ) throws(BasaltError) -> WSDTrunkLedger {
        let targetDir = try PilotWavePathGuard.resolveContainedURL(relativePath, under: root, label: "pilot_wave.checkpoint")
        let ledgerData = try PilotWavePathGuard.readRegularFileNoFollow(
            at: targetDir.appending(component: "ledger.json"), under: root, maxBytes: maxLedgerBytes, label: "pilot_wave.ledger"
        )
        let ledger: WSDTrunkLedger
        do { ledger = try JSONDecoder().decode(WSDTrunkLedger.self, from: ledgerData) } catch {
            throw .invalidRequestStructure(details: "pilot_wave: unreadable ledger.json: \(error.localizedDescription)")
        }
        guard ledger.step >= 0 else {
            throw .invalidRequestStructure(details: "pilot_wave: ledger.step must be non-negative")
        }
        try ledger.mup.validate(prefix: "pilot_wave.ledger.mup")
        try ledger.schedule.validate(prefix: "pilot_wave.ledger.wsd")
        let weights = try loadSafetensorsChecked(
            url: targetDir.appending(component: "weights.safetensors"), under: root, expectedDigest: ledger.weightsSHA256, label: "weights"
        )
        let trainable = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened().map { ($0.0, $0.1.shape) })
        guard weights.mapValues(\.shape) == trainable else {
            throw .invalidRequestStructure(details: "pilot_wave: restored weights do not match model trainable parameters")
        }
        let optArrays = try loadOptimizerChecked(targetDir: targetDir, root: root, ledger: ledger, trainable: trainable)
        do { try model.update(parameters: ModuleParameters.unflattened(weights), verify: .noUnusedKeys) } catch {
            throw .invalidRequestStructure(details: "pilot_wave: failed to apply restored weights: \(error.localizedDescription)")
        }
        if !optArrays.isEmpty { optimizer.update(parameters: ModuleParameters.unflattened(optArrays)) }
        PHMAdapterApplicator.reFreezeQuantizedModules(in: model)
        model.invalidateCompiledTraces()
        eval(model, optimizer.innerState())
        return ledger
    }

    private static func loadSafetensorsChecked(
        url: URL, under root: URL, expectedDigest: String, label: String
    ) throws(BasaltError) -> [String: MLXArray] {
        try PilotWavePathGuard.verifyRegularFileNoFollow(at: url, under: root, maxBytes: maxTensorFileBytes, label: "pilot_wave.\(label)")
        let loaded: [String: MLXArray]
        do { loaded = try MLX.loadArrays(url: url) } catch {
            throw .weightsCorrupted(path: url.path, reason: error.localizedDescription)
        }
        try verifyFinite(loaded, label: label)
        guard tensorDigest(loaded) == expectedDigest else {
            throw .weightsCorrupted(path: url.path, reason: "SHA-256 mismatch on \(label)")
        }
        return loaded
    }

    private static func loadOptimizerChecked(
        targetDir: URL, root: URL, ledger: WSDTrunkLedger, trainable: [String: [Int]]
    ) throws(BasaltError) -> [String: MLXArray] {
        let optURL = targetDir.appending(component: "optimizer.safetensors")
        var st = stat()
        let optArrays: [String: MLXArray]
        if Darwin.lstat(optURL.path, &st) == 0 {
            guard (st.st_mode & S_IFMT) == S_IFREG else {
                throw .invalidRequestStructure(details: "pilot_wave.optimizer: '\(optURL.path)' must be a regular file")
            }
            optArrays = try loadSafetensorsChecked(url: optURL, under: root, expectedDigest: ledger.optimizerSHA256, label: "optimizer")
        } else if errno == ENOENT {
            optArrays = [:]
        } else {
            throw .invalidRequestStructure(details: "pilot_wave.optimizer: cannot stat '\(optURL.path)': \(String(cString: strerror(errno)))")
        }
        if ledger.step > 0 || !optArrays.isEmpty {
            if let problem = PilotWaveOptimizer.validate3GroupState(optimizerArrays: optArrays.mapValues(\.shape), trainable: trainable) {
                throw .invalidRequestStructure(details: "pilot_wave: \(problem)")
            }
        }
        return optArrays
    }

    private static func writeAtomicCheckpoint(
        targetDir: URL, weights: [String: MLXArray], optArrays: [String: MLXArray], ledger: WSDTrunkLedger
    ) throws(BasaltError) {
        do {
            try withTaskCancellationShield {
                let files = FileManager.default
                let parent = targetDir.deletingLastPathComponent()
                try files.createDirectory(at: parent, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
                let staging = parent.appending(component: ".\(targetDir.lastPathComponent).next-\(UUID().uuidString)")
                try? files.removeItem(at: staging)
                try files.createDirectory(at: staging, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
                let (weightsURL, ledgerURL) = (staging.appending(component: "weights.safetensors"), staging.appending(component: "ledger.json"))
                try MLX.save(arrays: weights, url: weightsURL)
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.sortedKeys]
                try encoder.encode(ledger).write(to: ledgerURL)
                var written = [weightsURL, ledgerURL]
                if !optArrays.isEmpty {
                    let optURL = staging.appending(component: "optimizer.safetensors")
                    try MLX.save(arrays: optArrays, url: optURL)
                    written.append(optURL)
                }
                try (written + [staging]).forEach(AdapterCheckpoint.fullSync)
                if files.fileExists(atPath: targetDir.path) {
                    _ = try files.replaceItemAt(targetDir, withItemAt: staging)
                } else {
                    try files.moveItem(at: staging, to: targetDir)
                }
            }
        } catch let err as BasaltError { throw err } catch {
            throw .invalidRequestStructure(details: "pilot_wave: checkpoint write failed: \(error.localizedDescription)")
        }
    }

    static func verifyFinite(_ arrays: [String: MLXArray], label: String) throws(BasaltError) {
        for (key, value) in arrays where hasNonFinite(value) {
            throw .invalidRequestStructure(details: "pilot_wave: \(label) '\(key)' contains NaN or Inf")
        }
    }

    static func hasNonFinite(_ tensor: MLXArray) -> Bool {
        let bad: MLXArray = (tensor.dtype == .float64 && Device.defaultDevice() == .gpu)
            ? Device.withDefaultDevice(.cpu) { (isNaN(tensor) .|| isInf(tensor)).any() }
            : (isNaN(tensor) .|| isInf(tensor)).any()
        eval(bad)
        return bad.item(Bool.self)
    }

    static func asFloat32CPU(_ tensor: MLXArray) -> MLXArray {
        (tensor.dtype == .float64 && Device.defaultDevice() == .gpu)
            ? Device.withDefaultDevice(.cpu) { tensor.asType(.float32) }
            : tensor.asType(.float32)
    }
}

public struct LAWAAverager {
    public let config: LAWAConfig
    private var window: [[String: MLXArray]] = []

    public var count: Int { window.count }

    public init(config: LAWAConfig) throws(BasaltError) {
        try config.validate(prefix: "pilot_wave.lawa")
        self.config = config
    }

    private var targetDType: DType { config.precision == .float64 ? .float64 : .float32 }

    private func runOnPrecisionDevice<T>(_ body: () -> T) -> T {
        (config.precision == .float64 && Device.defaultDevice() == .gpu) ? Device.withDefaultDevice(.cpu, body) : body()
    }

    @discardableResult
    public mutating func record(parameters: [(String, MLXArray)], step: Int) throws(BasaltError) -> Bool {
        guard config.shouldSample(step: step) else { return false }
        guard !parameters.isEmpty else { throw .invalidRequestStructure(details: "lawa: cannot record empty parameter set") }
        let incoming = Dictionary(uniqueKeysWithValues: parameters)
        if let first = window.first, incoming.mapValues(\.shape) != first.mapValues(\.shape) {
            throw .invalidRequestStructure(details: "lawa: parameter keys or shapes changed across steps")
        }
        try WSDTrunkStore.verifyFinite(incoming, label: "lawa")
        let dtype = targetDType
        let casted = runOnPrecisionDevice {
            var casted = [String: MLXArray]()
            for (key, value) in incoming {
                casted[key] = value.dtype == dtype ? stopGradient(value) : value.asType(dtype)
            }
            eval(Array(casted.values))
            return casted
        }
        if window.count == config.windowSize { window.removeFirst() }
        window.append(casted)
        return true
    }

    public func averagedWeights(targetDTypes: [String: DType] = [:]) throws(BasaltError) -> [String: MLXArray] {
        guard let first = window.first else { throw .invalidRequestStructure(details: "lawa: no snapshots recorded yet") }
        let divisor = Double(window.count)
        let out = runOnPrecisionDevice {
            var result: [String: MLXArray] = [:]
            for key in first.keys {
                var sum = first[key]!
                for idx in 1 ..< window.count {
                    sum = sum + window[idx][key]!
                }
                let mean = config.precision == .float64 ? (sum / divisor) : (sum / Float(divisor))
                let outType = targetDTypes[key] ?? mean.dtype
                result[key] = outType == mean.dtype ? mean : mean.asType(outType)
            }
            eval(Array(result.values))
            return result
        }
        try WSDTrunkStore.verifyFinite(out, label: "lawa.mean")
        return out
    }

    public func applyAveragedWeights(to model: Module) throws(BasaltError) {
        let dtypes = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened().map { ($0.0, $0.1.dtype) })
        let mean = try averagedWeights(targetDTypes: dtypes)
        do { try model.update(parameters: ModuleParameters.unflattened(mean), verify: .noUnusedKeys) } catch {
            throw .invalidRequestStructure(details: "lawa: failed to apply averaged weights: \(error.localizedDescription)")
        }
        PHMAdapterApplicator.reFreezeQuantizedModules(in: model)
        model.invalidateCompiledTraces()
        eval(model)
    }
}

public struct PilotWaveBranchResult: Sendable, Equatable {
    public var name: String
    public var fromStep: Int
    public var preBranchHash: String
    public var postBranchHash: String
    public var losses: [Float]
    public var lawaCount: Int
}

public struct PilotWaveTreeResult: Sendable, Equatable {
    public var trunkHashes: [Int: String]
    public var trunkLosses: [Float]
    public var branches: [String: PilotWaveBranchResult]
    public var mainBranch: PilotWaveBranchResult?
}

public enum PilotWaveTrainer {
    public typealias Batch = (inputs: MLXArray, targets: MLXArray, mask: MLXArray)

    public static func configureTrainableParameters(in model: Module) throws(BasaltError) {
        model.unfreeze()
        PHMAdapterApplicator.reFreezeQuantizedModules(in: model)
        model.invalidateCompiledTraces()
        guard !model.trainableParameters().flattened().isEmpty else {
            throw .invalidRequestStructure(details: "pilot_wave: model has no trainable parameters")
        }
    }

    public static func step(
        model: any LanguageModel, optimizer: PilotWaveOptimizer, batch: Batch, mup: MuPConfig, lrMultiplier: Double
    ) throws(BasaltError) -> Float {
        optimizer.applyScheduleMultiplier(lrMultiplier)
        let module: Module = model
        let stepFn = valueAndGrad(model: module) { _, arrays in
            let logits = PilotWaveOptimizer.scaleLogits(model(arrays[0], cache: nil).asType(.float32), config: mup)
            let loss = (crossEntropy(logits: logits, targets: arrays[1], reduction: .none) * arrays[2]).sum() / maximum(arrays[2].sum(), 1)
            return [loss]
        }
        let stepResult: Result<Float, BasaltError> = MLXInferenceEngine.withTrainingMode(module) {
            let (values, grads) = stepFn(module, [batch.inputs, batch.targets, batch.mask])
            eval(values)
            let loss = values[0].item(Float.self)
            guard loss.isFinite else {
                return .failure(.invalidRequestStructure(details: "pilot_wave: non-finite loss \(loss)"))
            }
            optimizer.update(model: module, gradients: grads)
            eval(module, optimizer.innerState())
            return .success(loss)
        }
        return try stepResult.get()
    }

    public static func runWSDTree(
        model: any LanguageModel, spec: PilotWaveSpec, batches: [Batch], under root: URL
    ) throws(BasaltError) -> PilotWaveTreeResult {
        try spec.validate(prefix: "pilot_wave")
        guard !batches.isEmpty else { throw .invalidRequestStructure(details: "pilot_wave: batches cannot be empty") }
        try configureTrainableParameters(in: model)
        let optimizer = try PilotWaveOptimizer(config: spec.mup)
        let trunkSteps = Set(spec.wsd.resolvedTrunkSteps())
        var (trunkHashes, losses, prngOffset) = ([Int: String](), [Float](), UInt64(0))
        if trunkSteps.contains(0) {
            var ledger = WSDTrunkLedger(step: 0, branchName: "trunk", parentStep: nil, prngOffset: prngOffset, losses: losses, spec: spec)
            trunkHashes[0] = try savePhaseCheckpoint(rel: WSDTrunkStore.trunkRelativePath(step: 0), root: root, model: model, optimizer: optimizer, ledger: &ledger)
        }
        for stepIndex in 0 ..< spec.wsd.decayStartStep {
            let batch = batches[Int((spec.seed &+ prngOffset) % UInt64(batches.count))]
            losses.append(try step(model: model, optimizer: optimizer, batch: batch, mup: spec.mup, lrMultiplier: try spec.wsd.lrMultiplier(at: stepIndex)))
            prngOffset &+= 1
            let completed = stepIndex + 1
            if trunkSteps.contains(completed) {
                var ledger = WSDTrunkLedger(step: completed, branchName: "trunk", parentStep: nil, prngOffset: prngOffset, losses: losses, spec: spec)
                trunkHashes[completed] = try savePhaseCheckpoint(rel: WSDTrunkStore.trunkRelativePath(step: completed), root: root, model: model, optimizer: optimizer, ledger: &ledger)
            }
        }
        var branchResults: [String: PilotWaveBranchResult] = [:]
        var mainResult: PilotWaveBranchResult?
        if spec.wsd.branches.isEmpty, spec.wsd.decaySteps > 0 {
            let decayBranch = WSDBranchSpec(name: "main", fromStep: spec.wsd.decayStartStep, decaySteps: spec.wsd.decaySteps)
            var ledger = WSDTrunkLedger(step: spec.wsd.decayStartStep, branchName: "trunk", parentStep: nil, prngOffset: prngOffset, losses: losses, spec: spec)
            let preHash = try savePhaseCheckpoint(rel: WSDTrunkStore.trunkRelativePath(step: spec.wsd.decayStartStep), root: root, model: model, optimizer: optimizer, ledger: &ledger)
            trunkHashes[spec.wsd.decayStartStep] = preHash
            mainResult = try runBranch(decayBranch, model: model, spec: spec, batches: batches, under: root)
        } else {
            for branch in spec.wsd.branches {
                branchResults[branch.name] = try runBranch(branch, model: model, spec: spec, batches: batches, under: root)
            }
        }
        return PilotWaveTreeResult(trunkHashes: trunkHashes, trunkLosses: losses, branches: branchResults, mainBranch: mainResult)
    }

    private static func runBranch(
        _ branch: WSDBranchSpec, model: any LanguageModel, spec: PilotWaveSpec, batches: [Batch], under root: URL
    ) throws(BasaltError) -> PilotWaveBranchResult {
        let optimizer = try PilotWaveOptimizer(config: spec.mup)
        let ledger = try WSDTrunkStore.restoreCheckpoint(
            relativePath: WSDTrunkStore.trunkRelativePath(step: branch.fromStep), under: root, model: model, optimizer: optimizer
        )
        let branchSchedule = spec.wsd.branchSchedule(for: branch)
        let branchSeed = branch.seed ?? spec.seed
        var (lawa, branchLosses, offset) = (try LAWAAverager(config: spec.lawa), [Float](), branch.seed == nil ? ledger.prngOffset : UInt64(0))
        for localStep in 0 ..< branch.decaySteps {
            let batch = batches[Int((branchSeed &+ offset) % UInt64(batches.count))]
            branchLosses.append(try step(model: model, optimizer: optimizer, batch: batch, mup: spec.mup, lrMultiplier: try branchSchedule.lrMultiplier(at: localStep)))
            offset &+= 1
            _ = try lawa.record(parameters: model.trainableParameters().flattened(), step: branch.fromStep + localStep + 1)
        }
        if lawa.count > 0 { try lawa.applyAveragedWeights(to: model) }
        var postLedger = WSDTrunkLedger(
            step: branch.fromStep + branch.decaySteps, branchName: branch.name, parentStep: branch.fromStep,
            prngOffset: offset, losses: branchLosses, spec: spec
        )
        let postHash = try savePhaseCheckpoint(
            rel: WSDTrunkStore.branchRelativePath(name: branch.name, step: postLedger.step),
            root: root, model: model, optimizer: optimizer, ledger: &postLedger
        )
        return PilotWaveBranchResult(
            name: branch.name, fromStep: branch.fromStep, preBranchHash: ledger.weightsSHA256,
            postBranchHash: postHash, losses: branchLosses, lawaCount: lawa.count
        )
    }

    private static func savePhaseCheckpoint(
        rel: String, root: URL, model: Module, optimizer: PilotWaveOptimizer, ledger: inout WSDTrunkLedger
    ) throws(BasaltError) -> String {
        try WSDTrunkStore.saveCheckpoint(relativePath: rel, under: root, model: model, optimizer: optimizer, ledger: &ledger)
        return ledger.weightsSHA256
    }
}
