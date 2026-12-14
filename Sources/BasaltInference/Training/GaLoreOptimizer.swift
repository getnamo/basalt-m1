import Foundation
import MLX
import MLXNN
import MLXOptimizers
import BasaltCore

public final class GaLoreOptimizer: Optimizer {
    public struct State: Updatable {
        public var step: MLXArray
        public var dims: MLXArray
        public var projector: GaLoreQuantizedProjector?
        public var m: GaLoreQuantizedMoment
        public var v: GaLoreQuantizedMoment
        public var cachedStep: Int
        public var cachedRank: Int
        public var rows: Int
        public var cols: Int

        public init(
            step: MLXArray,
            dims: MLXArray,
            projector: GaLoreQuantizedProjector?,
            m: GaLoreQuantizedMoment,
            v: GaLoreQuantizedMoment
        ) {
            self.step = step
            self.dims = dims
            self.projector = projector
            self.m = m
            self.v = v
            self.cachedStep = Int(step.asType(.int32).item(Int32.self))
            let dimsHost = dims.asType(.int32).asArray(Int32.self)
            self.rows = dimsHost.count > 0 ? Int(dimsHost[0]) : 0
            self.cols = dimsHost.count > 1 ? Int(dimsHost[1]) : 0
            self.cachedRank = dimsHost.count > 2 ? Int(dimsHost[2]) : m.rows
        }

        public init(
            rows: Int,
            cols: Int,
            rank: Int,
            m: GaLoreQuantizedMoment,
            v: GaLoreQuantizedMoment
        ) {
            self.step = MLXArray(Int32(0))
            self.dims = MLXArray([Int32(rows), Int32(cols), Int32(rank)])
            self.projector = nil
            self.m = m
            self.v = v
            self.cachedStep = 0
            self.cachedRank = rank
            self.rows = rows
            self.cols = cols
        }

        public func innerState() -> [MLXArray] {
            var arrays = [step, dims]
            if let projector {
                arrays.append(contentsOf: projector.innerState())
            }
            arrays.append(contentsOf: m.innerState())
            arrays.append(contentsOf: v.innerState())
            return arrays
        }
    }

    public var learningRate: Float
    public var weightDecay: Float
    public var config: GaLoreConfig
    public var biasCorrection: Bool
    var states: [String: State] = [:]

    public init(
        learningRate: Float,
        options: TrainingOptimizerOptions = TrainingOptimizerOptions(kind: .galore),
        biasCorrection: Bool = true
    ) {
        self.learningRate = learningRate
        self.weightDecay = options.weightDecay
        self.config = options.effectiveGaLoreConfig
        self.biasCorrection = biasCorrection
    }

    public init(
        learningRate: Float,
        config: GaLoreConfig = .galoreDefault,
        weightDecay: Float = 0.0,
        biasCorrection: Bool = true
    ) {
        self.learningRate = learningRate
        self.weightDecay = weightDecay
        self.config = config
        self.biasCorrection = biasCorrection
    }

    public func projector(for key: String) -> MLXArray? {
        guard let packed = states[key]?.projector else { return nil }
        return GaLoreQuantizedCodec.unpackProjector(packed)
    }

    public func currentRank(for key: String) -> Int? {
        states[key]?.cachedRank
    }

    public func newState(parameter: MLXArray) -> State {
        let canonical = GaLoreMath.canonicalShape(rows: parameter.dim(0), cols: parameter.dim(1))
        let rEff = min(config.rank, canonical.mEff)
        let zeroMoment = MLXArray.zeros([rEff, canonical.nEff], dtype: .float32)
        let m = GaLoreQuantizedCodec.quantizeMoment(zeroMoment, bits: config.stateBits, isSigned: true)
        let v = GaLoreQuantizedCodec.quantizeMoment(zeroMoment, bits: config.stateBits, isSigned: false)
        return State(rows: canonical.mEff, cols: canonical.nEff, rank: rEff, m: m, v: v)
    }

    public func update(model: Module, gradients: ModuleParameters) {
        let flatGrads = gradients.flattened()
        guard !flatGrads.isEmpty else { return }
        let params = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        var updates: [(String, MLXArray)] = []
        var evalBatch: [MLXArray] = []
        updates.reserveCapacity(flatGrads.count)
        for (key, gradient) in flatGrads {
            guard let parameter = params[key] else { continue }
            let (updated, nextState) = applySingle(gradient: gradient, parameter: parameter, state: states[key])
            states[key] = nextState
            updates.append((key, updated))
            evalBatch.append(updated)
            evalBatch.append(contentsOf: nextState.innerState())
            if evalBatch.count >= 64 {
                eval(evalBatch)
                evalBatch.removeAll(keepingCapacity: true)
                Memory.clearCache()
            }
        }
        if !evalBatch.isEmpty {
            eval(evalBatch)
        }
        if !updates.isEmpty {
            model.update(parameters: ModuleParameters.unflattened(updates))
        }
    }

    public func innerState() -> [MLXArray] {
        states.sorted { $0.key < $1.key }.flatMap { $0.value.innerState() }
    }
}
