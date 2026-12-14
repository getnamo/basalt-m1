import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

package protocol WSCResidualLayer: Module {
    var residualConfig: WSCResidualConfig { get }
    var adapter: WSCResidualMLPBlock { get }
    func reverted() -> Module
}

public final class WSCResidualMLPBlock: Module {
    @ModuleInfo(key: "down_proj") public var downProj: Linear
    @ModuleInfo(key: "up_proj") public var upProj: Linear
    @ParameterInfo(key: "gate") public var gate: MLXArray

    public let vocabSize: Int
    public let hiddenSize: Int
    public let residualConfig: WSCResidualConfig

    public init(
        vocabSize: Int,
        hiddenSize: Int,
        config: WSCResidualConfig,
        seed: UInt64? = nil
    ) throws(BasaltError) {
        try config.validate(prefix: "wsc_residual")
        guard vocabSize > 0, hiddenSize > 0 else {
            throw .invalidRequestStructure(
                details: "wsc_residual: embedding dimensions (\(vocabSize), \(hiddenSize)) must be positive"
            )
        }
        self.vocabSize = vocabSize
        self.hiddenSize = hiddenSize
        self.residualConfig = config
        let resolvedSeed = seed ?? UInt64.random(in: 1 ... UInt64.max)
        let downKey = MLXRandom.key(resolvedSeed)
        let upKey = MLXRandom.key(resolvedSeed &+ 1)
        let downWeight = MLXRandom.normal(
            [config.bottleneckDim, hiddenSize + 4],
            dtype: .float32,
            loc: 0,
            scale: 0.02,
            key: downKey
        )
        let upWeight = MLXRandom.normal(
            [hiddenSize, config.bottleneckDim],
            dtype: .float32,
            loc: 0,
            scale: 0.02,
            key: upKey
        )
        self._downProj.wrappedValue = Linear(
            weight: downWeight,
            bias: MLXArray.zeros([config.bottleneckDim], dtype: .float32)
        )
        self._upProj.wrappedValue = Linear(
            weight: upWeight,
            bias: MLXArray.zeros([hiddenSize], dtype: .float32)
        )
        self._gate.wrappedValue = MLXArray.zeros([1], dtype: .float32)
        super.init()
        eval(self)
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        if let keys {
            try super.freeze(recursive: recursive, keys: keys, strict: strict)
        }
    }

    public func callAsFunction(
        _ x: MLXArray,
        baseOutput: MLXArray,
        lookupEmbeddings: (MLXArray) -> MLXArray
    ) -> MLXArray {
        let wasOneDim = x.ndim == 1
        let tokens2D = wasOneDim ? x.reshaped(1, x.dim(0)) : x
        guard tokens2D.ndim == 2 else { return baseOutput }
        let batchSize = tokens2D.dim(0)
        let seqLen = tokens2D.dim(1)
        guard batchSize > 0, seqLen > 0 else { return baseOutput }
        let h0 = wasOneDim ? baseOutput.reshaped(1, seqLen, hiddenSize) : baseOutput
        let batch = WSCResidualRuntimeResolver.resolve(
            tokens2D: tokens2D,
            batchSize: batchSize,
            seqLen: seqLen,
            config: residualConfig
        )
        if !training, !batch.hasActiveHit {
            return baseOutput
        }
        let (ids, probs, meta) = batch.makeMLXArrays()
        let candidateEmbeds = stopGradient(lookupEmbeddings(ids)).asType(.float32)
        let probWeights = probs.reshaped(batchSize, seqLen, residualConfig.topK, 1)
        let pooled = (candidateEmbeds * probWeights).sum(axis: 2)
        let combined = concatenated([pooled, meta], axis: -1)
        let hidden = silu(downProj(combined))
        let delta = upProj(hidden)
        let activeMask = (meta[0..., 0..., 0 ..< 1] .> MLXArray(Float(0)))
        let maskedDelta = MLX.where(activeMask, delta, MLXArray(Float(0)))
        let residual = (gate.asType(.float32) * maskedDelta).asType(h0.dtype)
        let output = h0 + residual
        return wasOneDim ? output.reshaped(seqLen, hiddenSize) : output
    }
}

public final class WSCResidualEmbedding: Embedding, WSCResidualLayer {
    @ModuleInfo(key: "adapter") public var adapter: WSCResidualMLPBlock
    package let residualConfig: WSCResidualConfig

    public init(
        base: Embedding,
        config: WSCResidualConfig,
        seed: UInt64? = nil
    ) throws(BasaltError) {
        let (vocabSize, dimensions) = base.shape
        self.residualConfig = config
        self._adapter.wrappedValue = try WSCResidualMLPBlock(
            vocabSize: vocabSize,
            hiddenSize: dimensions,
            config: config,
            seed: seed
        )
        super.init(weight: base.weight)
        train(base.training)
        try? super.freeze(recursive: false, keys: ["weight"], strict: false)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseOutput = super.callAsFunction(x)
        return adapter(x, baseOutput: baseOutput) { ids in
            super.callAsFunction(ids)
        }
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        if let keys {
            try super.freeze(recursive: recursive, keys: keys, strict: strict)
            return
        }
        try super.freeze(recursive: false, keys: ["weight"], strict: false)
    }

    package func reverted() -> Module {
        Embedding(weight: weight)
    }
}

package enum WSCResidualRuntimeResolver {
    package static func resolve(
        tokens2D: MLXArray,
        batchSize: Int,
        seqLen: Int,
        config: WSCResidualConfig
    ) -> WSCSparseLookupBatch {
        if let cursor = WSCResidualContextSlot.current {
            return cursor.consume(batchSize: batchSize, seqLen: seqLen, width: config.topK)
        }
        if let resolver = currentBasaltForwardProbe as? any WSCResidualBatchResolver {
            return resolver.resolveSparseBatch(forTokens: tokens2D, width: config.topK, n0: config.n0)
        }
        return .empty(batchSize: batchSize, seqLen: seqLen, width: config.topK)
    }
}

public enum WSCModeBQuantizerSupport {
    public static func validate(model: Module) throws(BasaltError) {
        for (path, module) in model.namedModules() {
            if let reason = unsupportedReason(for: module) {
                let target = path.isEmpty ? "<root>" : path
                throw .invalidRequestStructure(
                    details: "wsc_residual: module '\(target)' uses unsupported \(reason) without differentiable Mode B training support"
                )
            }
        }
    }

    private static func unsupportedReason(for module: Module) -> String? {
        if module is HadamardQuantizedEmbedding { return "HadamardQuantizedEmbedding" }
        if module is HadamardQuantizedLinear { return "HadamardQuantizedLinear" }
        if module is E8PLinear { return "E8PLinear" }
        if module is QTIPSwitchLinear { return "QTIPSwitchLinear" }
        if module is DiskEmbedding { return "DiskEmbedding" }
        if module is StreamedSwitchLinear { return "StreamedSwitchLinear" }
        if module is TernaryBitNetLinear { return "TernaryBitNetLinear" }
        if module is GGUFEmbedding { return "GGUFEmbedding" }
        guard module is any Quantized else { return nil }
        return isDifferentiableQuantizer(module) ? nil : String(describing: type(of: module))
    }

    private static let supportedQuantizerTypeIDs: Set<ObjectIdentifier> = [
        ObjectIdentifier(QuantizedLinear.self),
        ObjectIdentifier(QuantizedEmbedding.self),
        ObjectIdentifier(QuantizedSwitchLinear.self),
        ObjectIdentifier(QuantizedWSCResidualEmbedding.self),
        ObjectIdentifier(MACaQQuantizedLinear.self),
        ObjectIdentifier(MACaQSwitchLinear.self),
        ObjectIdentifier(PVAffineLinear.self),
        ObjectIdentifier(StaticW4A8Linear.self),
        ObjectIdentifier(FlatQuantLinear.self),
        ObjectIdentifier(LIRQuantLinear.self),
        ObjectIdentifier(SmallMQuantizedLinear.self),
        ObjectIdentifier(FusedRMSNormQuantizedLinear.self),
        ObjectIdentifier(Raon1GlobalScaledLinear.self),
        ObjectIdentifier(Raon1QuantizedMultiLinear.self),
        ObjectIdentifier(GSQRCOSwitchLinear.self),
        ObjectIdentifier(QTIPLinear.self),
        ObjectIdentifier(NF4Linear.self),
        ObjectIdentifier(NF4SwitchLinear.self),
        ObjectIdentifier(GGUFLinear.self),
    ]

    private static func isDifferentiableQuantizer(_ module: Module) -> Bool {
        supportedQuantizerTypeIDs.contains(ObjectIdentifier(type(of: module)))
    }
}

public final class QuantizedWSCResidualEmbedding: QuantizedEmbedding, WSCResidualLayer {
    @ModuleInfo(key: "adapter") public var adapter: WSCResidualMLPBlock
    package let residualConfig: WSCResidualConfig

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseOutput = super.callAsFunction(x)
        return adapter(x, baseOutput: baseOutput) { ids in
            super.callAsFunction(ids)
        }
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        if let keys {
            try super.freeze(recursive: recursive, keys: keys, strict: strict)
            return
        }
        let keys = Self.frozenKeys(hasBiases: biases != nil, hasGlobalScale: globalScale != nil)
        try super.freeze(recursive: false, keys: keys, strict: false)
    }

    package func reverted() -> Module {
        QuantizedEmbedding(
            weight: weight,
            scales: scales,
            biases: biases,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        )
    }

    private static func frozenKeys(hasBiases: Bool, hasGlobalScale: Bool) -> [String] {
        var keys = ["weight", "scales"]
        if hasBiases { keys.append("biases") }
        if hasGlobalScale { keys.append("global_scale") }
        return keys
    }

    public convenience init(
        base: QuantizedEmbedding,
        config: WSCResidualConfig,
        seed: UInt64? = nil
    ) throws(BasaltError) {
        let (vocabSize, dimensions) = base.shape
        let block = try WSCResidualMLPBlock(
            vocabSize: vocabSize,
            hiddenSize: dimensions,
            config: config,
            seed: seed
        )
        self.init(validated: block, base: base, config: config)
    }

    private init(validated block: WSCResidualMLPBlock, base: QuantizedEmbedding, config: WSCResidualConfig) {
        self.residualConfig = config
        self._adapter.wrappedValue = block
        super.init(weight: base.weight, scales: base.scales, biases: base.biases, groupSize: base.groupSize, bits: base.bits, mode: base.mode, globalScale: base.globalScale)
        train(base.training)
        let keys = Self.frozenKeys(hasBiases: base.biases != nil, hasGlobalScale: base.globalScale != nil)
        try? super.freeze(recursive: false, keys: keys, strict: false)
    }
}
