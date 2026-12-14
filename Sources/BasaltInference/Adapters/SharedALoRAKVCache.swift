import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct SharedALoRALayerBasis: Sendable {
    public let kA: MaterializedArray?
    public let vA: MaterializedArray?

    public init(kA: MLXArray? = nil, vA: MLXArray? = nil) {
        self.kA = kA.map { MLX.materialize(contiguous($0)) }
        self.vA = vA.map { MLX.materialize(contiguous($0)) }
    }
}

public struct SharedALoRASharedBasis: Sendable {
    public let layers: [Int: SharedALoRALayerBasis]
    public let sharedAFingerprint: String

    public init(layers: [Int: SharedALoRALayerBasis]) {
        self.layers = layers
        self.sharedAFingerprint = Self.computeFingerprint(layers: layers)
    }

    public static func computeFingerprint(layers: [Int: SharedALoRALayerBasis]) -> String {
        var payload = Data()
        for layerIndex in layers.keys.sorted() {
            guard let basis = layers[layerIndex] else { continue }
            appendTensor("layer:\(layerIndex):kA", basis.kA, to: &payload)
            appendTensor("layer:\(layerIndex):vA", basis.vA, to: &payload)
        }
        return PEFTKVCoDesignDigest.sha256Hex(payload)
    }

    private static func appendTensor(_ label: String, _ tensor: MLXArray?, to data: inout Data) {
        data.append(contentsOf: label.utf8)
        guard let tensor else {
            data.append(0)
            return
        }
        data.append(1)
        let f32 = tensor.asType(.float32)
        eval(f32)
        for dim in f32.shape {
            var value = Int64(dim)
            data.append(Data(bytes: &value, count: MemoryLayout<Int64>.size))
        }
        data.append(f32.asData().data)
    }
}

public struct CoDesignRestorableProjection {
    let path: String
    let original: Module
    weak var model: Module?

    public func restore() {
        guard let model else { return }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: [(path, original)])
        model.invalidateCompiledTraces()
    }
}

public struct SharedALoRATenantLayerHead: Sendable {
    public let kB: MaterializedArray?
    public let vB: MaterializedArray?
    public let scale: Float

    public init(kB: MLXArray? = nil, vB: MLXArray? = nil, scale: Float = 1.0) {
        self.kB = kB.map { MLX.materialize(contiguous($0)) }
        self.vB = vB.map { MLX.materialize(contiguous($0)) }
        self.scale = scale
    }
}

public struct SharedALoRATenantAdapter: Sendable {
    public let tenantID: String
    public let sharedAFingerprint: String
    public let layers: [Int: SharedALoRATenantLayerHead]

    public init(tenantID: String, sharedAFingerprint: String, layers: [Int: SharedALoRATenantLayerHead]) {
        self.tenantID = tenantID
        self.sharedAFingerprint = sharedAFingerprint
        self.layers = layers
    }

    public func tenantKey(baseNamespace: String) -> SharedALoRATenantKey {
        SharedALoRATenantKey(baseNamespace: baseNamespace, sharedAFingerprint: sharedAFingerprint, tenantID: tenantID)
    }

    public func applyIndependent(to model: any LanguageModel, basis: SharedALoRASharedBasis) -> [CoDesignRestorableProjection] {
        guard let graph = CoDesignModelGraph(model) else { return [] }
        var applied: [CoDesignRestorableProjection] = []
        var updates: [(String, Module)] = []
        for idx in layers.keys.sorted() {
            guard graph.layers.indices.contains(idx),
                  let head = layers[idx],
                  let shared = basis.layers[idx] else {
                continue
            }
            let prefix = graph.layers[idx].prefix
            if let kA = shared.kA, let kB = head.kB, let kLinear = graph.layers[idx].k as? Linear {
                let path = "\(prefix).self_attn.k_proj"
                if let wrapped = wrapWithLoRA(linear: kLinear, a: kA, b: kB, scale: head.scale) {
                    updates.append((path, wrapped))
                    applied.append(CoDesignRestorableProjection(path: path, original: kLinear, model: model))
                }
            }
            if let vA = shared.vA, let vB = head.vB, let vLinear = graph.layers[idx].v as? Linear {
                let path = "\(prefix).self_attn.v_proj"
                if let wrapped = wrapWithLoRA(linear: vLinear, a: vA, b: vB, scale: head.scale) {
                    updates.append((path, wrapped))
                    applied.append(CoDesignRestorableProjection(path: path, original: vLinear, model: model))
                }
            }
        }
        guard !updates.isEmpty else { return [] }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: updates)
        model.invalidateCompiledTraces()
        return applied
    }

    private func wrapWithLoRA(linear: Linear, a: MLXArray, b: MLXArray, scale: Float) -> Module? {
        let rank = a.dim(1)
        guard rank > 0, b.dim(0) == rank else { return nil }
        let replacement = withRandomState(MLXRandom.RandomState(seed: 0)) {
            LoRALinear.from(linear: linear, rank: rank, scale: scale, dropout: 0.0)
        }
        replacement.update(parameters: ModuleParameters.unflattened(["lora_a": a, "lora_b": b]))
        eval(replacement)
        return replacement
    }
}

public struct SharedALoRALayerPrefill: Sendable {
    public let layerIndex: Int
    public let preNormK0: MaterializedArray
    public let v0: MaterializedArray
    public let uK: MaterializedArray?
    public let uV: MaterializedArray?

    public init(layerIndex: Int, preNormK0: MLXArray, v0: MLXArray, uK: MLXArray?, uV: MLXArray?) {
        self.layerIndex = layerIndex
        self.preNormK0 = MLX.materialize(contiguous(preNormK0))
        self.v0 = MLX.materialize(contiguous(v0))
        self.uK = uK.map { MLX.materialize(contiguous($0)) }
        self.uV = uV.map { MLX.materialize(contiguous($0)) }
    }

    public var byteCount: Int {
        preNormK0.nbytes + v0.nbytes + (uK?.nbytes ?? 0) + (uV?.nbytes ?? 0)
    }

    public var baseKVBytes: Int {
        preNormK0.nbytes + v0.nbytes
    }
}

public struct SharedALoRAPrefillState: Sendable {
    public let prefixTokens: [Int]
    public let layers: [SharedALoRALayerPrefill]

    public var byteCount: Int { layers.reduce(0) { $0 + $1.byteCount } }
    public var baseKVBytes: Int { layers.reduce(0) { $0 + $1.baseKVBytes } }
}

public struct SharedALoRAKVSlice {
    public let keys: MLXArray
    public let values: MLXArray

    public init(keys: MLXArray, values: MLXArray) {
        self.keys = keys
        self.values = values
    }
}

public struct SharedALoRASuffixQuery {
    public let baseNamespace: String
    public let prefixTokens: [Int]
    public let suffixTokens: [Int]
    public let sharedBasis: SharedALoRASharedBasis
    public let tenant: SharedALoRATenantAdapter

    public init(
        baseNamespace: String,
        prefixTokens: [Int],
        suffixTokens: [Int],
        sharedBasis: SharedALoRASharedBasis,
        tenant: SharedALoRATenantAdapter
    ) {
        self.baseNamespace = baseNamespace
        self.prefixTokens = prefixTokens
        self.suffixTokens = suffixTokens
        self.sharedBasis = sharedBasis
        self.tenant = tenant
    }
}

public struct SharedALoRACacheStore {
    public private(set) var policy: SharedALoRACachePolicy
    private var sharedEntries: [SharedALoRASharedKey: SharedALoRAPrefillState] = [:]
    private var tenantSuffixStates: [SharedALoRATenantKey: [SharedALoRAKVSlice]] = [:]

    public init(byteBudget: Int = 512 << 20) {
        self.policy = SharedALoRACachePolicy(byteBudget: byteBudget)
    }

    public var metrics: SharedALoRACacheMetrics { policy.metrics }

    public func isolatedSuffixStates(for tenantKey: SharedALoRATenantKey) -> [SharedALoRAKVSlice]? {
        tenantSuffixStates[tenantKey]
    }

    public mutating func storeSharedPrefix(
        baseNamespace: String,
        model: any LanguageModel,
        tokens: [Int],
        sharedBasis: SharedALoRASharedBasis
    ) throws(BasaltError) {
        guard !tokens.isEmpty, let graph = CoDesignModelGraph(model) else {
            throw .invalidRequestStructure(details: "shared-a kv: empty prefix or unsupported model architecture")
        }
        var hidden = graph.embedInput(MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count))
        let perLayer = graph.projectPerLayerInputs(MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count), hidden: hidden)
        var layerStates: [SharedALoRALayerPrefill] = []
        var sharedKV: [Int: (keys: MLXArray, values: MLXArray)] = [:]
        for idx in graph.layers.indices {
            let layer = graph.layers[idx]
            let prev = layer.kvSourceLayerIndex.flatMap { sharedKV[$0] }
            let step = layer.prefillSnapshot(
                hidden: hidden, seqLen: tokens.count,
                perLayerInput: perLayer.map { $0[0..., 0..., idx, 0...] },
                sharedKV: prev)
            let basis = sharedBasis.layers[layer.index]
            let uK = layer.k == nil ? nil : basis?.kA.map { matmul(step.xNorm.asType(.float32), $0.asType(.float32)).asType(step.xNorm.dtype) }
            let uV = layer.v == nil ? nil : basis?.vA.map { matmul(step.xNorm.asType(.float32), $0.asType(.float32)).asType(step.xNorm.dtype) }
            sharedKV[idx] = (step.rotatedK, step.values)
            hidden = step.hiddenOut
            let evalList: [MLXArray] = [step.preNormK, step.values, hidden] + [uK, uV].compactMap { $0 }
            eval(evalList)
            layerStates.append(SharedALoRALayerPrefill(
                layerIndex: layer.index, preNormK0: step.preNormK, v0: step.values, uK: uK, uV: uV))
        }
        let state = SharedALoRAPrefillState(prefixTokens: tokens, layers: layerStates)
        let key = SharedALoRASharedKey(baseNamespace: baseNamespace, sharedAFingerprint: sharedBasis.sharedAFingerprint, tokens: tokens)
        let evicted = policy.registerShared(key: key, byteCost: state.byteCount, baseKVBytes: state.baseKVBytes)
        if policy.byteBudget >= state.byteCount {
            sharedEntries[key] = state
        }
        for dropped in evicted {
            sharedEntries.removeValue(forKey: dropped)
        }
    }

    public mutating func materializePrefixKV(
        baseNamespace: String,
        tokens: [Int],
        tenant: SharedALoRATenantAdapter,
        model: any LanguageModel
    ) throws(BasaltError) -> [SharedALoRAKVSlice] {
        let key = SharedALoRASharedKey(baseNamespace: baseNamespace, sharedAFingerprint: tenant.sharedAFingerprint, tokens: tokens)
        guard try policy.lookup(sharedKey: key, tenant: tenant.tenantKey(baseNamespace: baseNamespace)),
              let entry = sharedEntries[key],
              let graph = CoDesignModelGraph(model),
              graph.layers.count == entry.layers.count else {
            throw .invalidRequestStructure(details: "shared-a kv: shared prefix entry missing or mismatched for tenant \(tenant.tenantID)")
        }
        var materialized: [SharedALoRAKVSlice] = []
        for idx in entry.layers.indices {
            let layer = graph.layers[idx]
            if let sourceIdx = layer.kvSourceLayerIndex, sourceIdx < materialized.count {
                materialized.append(materialized[sourceIdx])
            } else {
                materialized.append(Self.materializeLayer(
                    prefill: entry.layers[idx], head: tenant.layers[layer.index], layer: layer, seqLen: tokens.count))
            }
        }
        return materialized
    }

    public mutating func forwardWithSharedKV(
        model: any LanguageModel, query: SharedALoRASuffixQuery
    ) throws(BasaltError) -> (logits: MLXArray, prefixKV: [SharedALoRAKVSlice]) {
        guard !query.suffixTokens.isEmpty, let graph = CoDesignModelGraph(model) else {
            throw .invalidRequestStructure(details: "shared-a kv: empty suffix or unsupported model")
        }
        guard query.tenant.sharedAFingerprint == query.sharedBasis.sharedAFingerprint else {
            _ = try? policy.lookup(
                sharedKey: SharedALoRASharedKey(
                    baseNamespace: query.baseNamespace,
                    sharedAFingerprint: query.sharedBasis.sharedAFingerprint,
                    tokens: query.prefixTokens),
                tenant: query.tenant.tenantKey(baseNamespace: query.baseNamespace))
            throw .invalidRequestStructure(details: "shared-a kv: tenant sharedAFingerprint does not match sharedBasis")
        }
        let prefixKV = try materializePrefixKV(
            baseNamespace: query.baseNamespace, tokens: query.prefixTokens, tenant: query.tenant, model: model)
        let prefixLen = query.prefixTokens.count
        let suffixArray = MLXArray(query.suffixTokens.map(Int32.init)).reshaped(1, query.suffixTokens.count)
        var hidden = graph.embedInput(suffixArray)
        let perLayer = graph.projectPerLayerInputs(suffixArray, hidden: hidden)
        var suffixStates: [SharedALoRAKVSlice] = []
        for idx in graph.layers.indices {
            let layer = graph.layers[idx]
            let prevSuffix = layer.kvSourceLayerIndex.map { suffixStates[$0] }
            let suffixCtx = SharedALoRASuffixContext(
                basis: query.sharedBasis.layers[layer.index], head: query.tenant.layers[layer.index],
                perLayerInput: perLayer.map { $0[0..., 0..., idx, 0...] }, sharedSuffixKV: prevSuffix)
            let (out, slice) = forwardSuffixLayer(
                layer: layer, hidden: hidden, prefixKV: prefixKV[layer.index], offset: prefixLen, context: suffixCtx)
            hidden = out
            suffixStates.append(slice)
        }
        tenantSuffixStates[query.tenant.tenantKey(baseNamespace: query.baseNamespace)] = suffixStates
        let logits = graph.projectLogits(hidden)
        eval(logits)
        return (logits, prefixKV)
    }

    static func materializeLayer(
        prefill: SharedALoRALayerPrefill, head: SharedALoRATenantLayerHead?, layer: CoDesignAttentionLayer, seqLen: Int
    ) -> SharedALoRAKVSlice {
        var rawK: MLXArray = prefill.preNormK0
        if let uK = prefill.uK, let kB = head?.kB, let scale = head?.scale {
            let dk = (scale * matmul(uK.asType(.float32), kB.asType(.float32)))
                .asType(rawK.dtype)
                .reshaped(1, seqLen, layer.kvHeads, layer.headDim)
                .transposed(0, 2, 1, 3)
            rawK = rawK + dk
        }
        let preNormK = rawK.transposed(0, 2, 1, 3)
        let normedK = (layer.kNorm?(preNormK) ?? preNormK).transposed(0, 2, 1, 3)
        let keys = layer.rope(normedK, offset: 0)
        let values: MLXArray
        if layer.kEqV {
            values = layer.applyVNorm(preNormK).transposed(0, 2, 1, 3)
        } else {
            var rawV: MLXArray = prefill.v0
            if let uV = prefill.uV, let vB = head?.vB, let scale = head?.scale {
                let dv = (scale * matmul(uV.asType(.float32), vB.asType(.float32)))
                    .asType(rawV.dtype)
                    .reshaped(1, seqLen, layer.kvHeads, layer.headDim)
                    .transposed(0, 2, 1, 3)
                rawV = rawV + dv
            }
            values = (layer.hasVNorm || layer.vNorm != nil)
                ? layer.applyVNorm(rawV.transposed(0, 2, 1, 3)).transposed(0, 2, 1, 3)
                : rawV
        }
        return SharedALoRAKVSlice(keys: keys, values: values)
    }

    private struct SharedALoRASuffixContext {
        let basis: SharedALoRALayerBasis?
        let head: SharedALoRATenantLayerHead?
        let perLayerInput: MLXArray?
        let sharedSuffixKV: SharedALoRAKVSlice?
    }

    private func forwardSuffixLayer(
        layer: CoDesignAttentionLayer, hidden: MLXArray, prefixKV: SharedALoRAKVSlice,
        offset: Int, context: SharedALoRASuffixContext
    ) -> (hiddenOut: MLXArray, suffixSlice: SharedALoRAKVSlice) {
        let suffixLen = hidden.dim(1)
        let xNorm = layer.inputNorm(hidden)
        let keys: MLXArray
        let values: MLXArray
        if let sharedSuffixKV = context.sharedSuffixKV {
            (keys, values) = (sharedSuffixKV.keys, sharedSuffixKV.values)
        } else if let kProj = layer.k {
            var rawK = kProj(xNorm)
            if let kA = context.basis?.kA, let kB = context.head?.kB, let scale = context.head?.scale {
                rawK = rawK + (scale * matmul(matmul(xNorm.asType(.float32), kA.asType(.float32)), kB.asType(.float32))).asType(rawK.dtype)
            }
            let kHeads = rawK.reshaped(1, suffixLen, layer.kvHeads, layer.headDim)
            let kNormed = layer.kNorm?(kHeads) ?? kHeads
            keys = layer.rope(kNormed.transposed(0, 2, 1, 3), offset: offset)
            if layer.kEqV {
                values = layer.applyVNorm(kHeads).transposed(0, 2, 1, 3)
            } else if let vProj = layer.v {
                var rawV = vProj(xNorm)
                if let vA = context.basis?.vA, let vB = context.head?.vB, let scale = context.head?.scale {
                    rawV = rawV + (scale * matmul(matmul(xNorm.asType(.float32), vA.asType(.float32)), vB.asType(.float32))).asType(rawV.dtype)
                }
                let vHeads = rawV.reshaped(1, suffixLen, layer.kvHeads, layer.headDim)
                values = layer.applyVNorm(vHeads).transposed(0, 2, 1, 3)
            } else {
                values = prefixKV.values[0..., 0..., ..<0, 0...]
            }
        } else {
            (keys, values) = (prefixKV.keys[0..., 0..., ..<0, 0...], prefixKV.values[0..., 0..., ..<0, 0...])
        }
        var queries = layer.q(xNorm).reshaped(1, suffixLen, layer.attentionHeads, layer.headDim)
        if let qNorm = layer.qNorm { queries = qNorm(queries) }
        queries = layer.rope(queries.transposed(0, 2, 1, 3), offset: offset)
        let (allK, allV) = (concatenated([prefixKV.keys, keys], axis: 2), concatenated([prefixKV.values, values], axis: 2))
        let mask = layer.attentionMaskMode(seqLen: suffixLen, keyLen: allK.dim(2))
        let attended = MLXFast.scaledDotProductAttention(
            queries: queries, keys: allK, values: allV, scale: layer.attentionScale, mask: mask)
        let hiddenOut = layer.finishLayer(
            hidden: hidden, attnOut: layer.o(attended.transposed(0, 2, 1, 3).reshaped(1, suffixLen, -1)),
            patchResidual: nil, perLayerInput: context.perLayerInput)
        return (hiddenOut, SharedALoRAKVSlice(keys: keys, values: values))
    }
}
