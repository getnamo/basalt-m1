import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package enum KandinskyImageSR2Checkpoint {
    package static func sanitize(
        _ weights: [String: MLXArray],
        config: KandinskyImageSR2Configuration
    ) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            if isIgnoredKey(rawKey) { continue }
            let key = stripPrefix(rawKey)
            if isOutOfRangeBlockKey(key, config: config) { continue }
            if config.bakedVisualModulation && key.contains(".visual_modulation.") { continue }
            if !config.bakedVisualModulation && key.hasSuffix(".visual_modulation_table") { continue }
            out[key] = value
        }
        return out
    }

    private static func stripPrefix(_ rawKey: String) -> String {
        var key = rawKey
        let prefixes = ["transformer.", "model."]
        var changed = true
        while changed {
            changed = false
            for prefix in prefixes where key.hasPrefix(prefix) {
                key = String(key.dropFirst(prefix.count))
                changed = true
                break
            }
        }
        return key
    }

    private static func isIgnoredKey(_ rawKey: String) -> Bool {
        rawKey.hasPrefix("vae.")
            || rawKey.hasPrefix("visual_rope_embeddings.")
            || rawKey.hasSuffix(".inv_freq")
            || rawKey.hasSuffix(".position_ids")
            || rawKey == "initted"
            || rawKey == "step"
    }

    private static func isOutOfRangeBlockKey(_ key: String, config: KandinskyImageSR2Configuration) -> Bool {
        let parts = key.split(separator: ".")
        guard parts.count >= 2, parts[0] == "visual_transformer_blocks", let idx = Int(parts[1]) else {
            return false
        }
        return idx < 0 || idx >= config.numVisualBlocks
    }
}

extension KandinskyImageSR2Checkpoint {
    package static func sanitizeVAE(
        _ weights: [String: MLXArray],
        expected: [String: MLXArray],
        requireVAEPrefix: Bool = false,
        path: String = "kandinsky_image_sr_2.vae"
    ) throws(BasaltError) -> (mapped: [String: MLXArray], transposedConv2dCount: Int) {
        let hasVAEPrefixed = weights.keys.contains { $0.hasPrefix("vae.") }
        if requireVAEPrefix && !hasVAEPrefixed {
            return ([:], 0)
        }
        let onlyVAEPrefixed = requireVAEPrefix || hasVAEPrefixed
        let entries = try remapVAEEntries(
            weights,
            expected: expected,
            onlyVAEPrefixed: onlyVAEPrefixed,
            path: path
        )
        let shouldTranspose = try inferVAEConv2dTranspose(entries: entries, expected: expected, path: path)
        var mapped: [String: MLXArray] = [:]
        mapped.reserveCapacity(entries.count)
        var transposedCount = 0
        for entry in entries {
            if shouldTranspose,
               let target = expected[entry.key],
               isTransposableConv2dWeight(entry.tensor, targetShape: target.shape, key: entry.key) {
                mapped[entry.key] = entry.tensor.transposed(0, 2, 3, 1)
                transposedCount += 1
            } else {
                mapped[entry.key] = entry.tensor
            }
        }
        return (mapped, transposedCount)
    }

    private static func remapVAEEntries(
        _ weights: [String: MLXArray],
        expected: [String: MLXArray],
        onlyVAEPrefixed: Bool,
        path: String
    ) throws(BasaltError) -> [(key: String, tensor: MLXArray)] {
        var entries: [(key: String, tensor: MLXArray)] = []
        entries.reserveCapacity(weights.count)
        var seen: Set<String> = []
        for rawKey in weights.keys.sorted() {
            if onlyVAEPrefixed && !rawKey.hasPrefix("vae.") { continue }
            if ImageStrictWeightLoader.isIgnoredMetadataKey(rawKey) { continue }
            let stripped = rawKey.hasPrefix("vae.") ? String(rawKey.dropFirst("vae.".count)) : rawKey
            if ImageStrictWeightLoader.isIgnoredMetadataKey(stripped) { continue }
            guard let tensor = weights[rawKey] else { continue }
            let targetKey = remapVAEKey(stripped, expected: expected)
            guard seen.insert(targetKey).inserted else {
                throw .weightsCorrupted(
                    path: path,
                    reason: "kandinsky_image_sr_2.vae: duplicate mapped tensor '\(targetKey)'"
                )
            }
            entries.append((targetKey, tensor))
        }
        return entries
    }

    private static func remapVAEKey(_ strippedKey: String, expected: [String: MLXArray]) -> String {
        if expected[strippedKey] != nil {
            return strippedKey
        }
        let remapped = ImageStrictWeightLoader.remapDiffusersKey("vae." + strippedKey)
        return remapped.hasPrefix("vae.") ? String(remapped.dropFirst("vae.".count)) : remapped
    }

    private static func inferVAEConv2dTranspose(
        entries: [(key: String, tensor: MLXArray)],
        expected: [String: MLXArray],
        path: String
    ) throws(BasaltError) -> Bool {
        var sawOHWI = false
        var sawNCHW = false
        for entry in entries {
            guard entry.key.hasSuffix(".weight"),
                  entry.tensor.ndim == 4,
                  let target = expected[entry.key],
                  target.ndim == 4 else {
                continue
            }
            let matchesOHWI = entry.tensor.shape == target.shape
            let matchesNCHW = [entry.tensor.dim(0), entry.tensor.dim(2), entry.tensor.dim(3), entry.tensor.dim(1)] == target.shape
            if matchesOHWI && !matchesNCHW { sawOHWI = true }
            if matchesNCHW && !matchesOHWI { sawNCHW = true }
        }
        if sawOHWI && sawNCHW {
            throw .weightsCorrupted(
                path: path,
                reason: "kandinsky_image_sr_2.vae: mixed Conv2d layouts (both OHWI and NCHW) in checkpoint"
            )
        }
        return sawNCHW
    }

    private static func isTransposableConv2dWeight(
        _ tensor: MLXArray,
        targetShape: [Int],
        key: String
    ) -> Bool {
        guard key.hasSuffix(".weight"), tensor.ndim == 4, targetShape.count == 4 else {
            return false
        }
        return [tensor.dim(0), tensor.dim(2), tensor.dim(3), tensor.dim(1)] == targetShape
    }
}

package enum KandinskyImageSR2Tiler {
    package static func tilePositions(length: Int, tile: Int, stride: Int) -> [Int] {
        let clampedTile = max(1, tile)
        guard length > clampedTile else { return [0] }
        let step = max(1, stride)
        var positions: [Int] = []
        var pos = 0
        while pos < length - clampedTile {
            positions.append(pos)
            pos += step
        }
        if let last = positions.last, last + clampedTile < length {
            positions.append(length - clampedTile)
        } else if positions.isEmpty {
            positions.append(max(0, length - clampedTile))
        }
        return positions
    }

    package static func boundaryAwareWindow(
        height: Int,
        width: Int,
        edges: SeedVR2TileBlender.TileEdgeMask
    ) -> MLXArray {
        let h = max(1, height)
        let w = max(1, width)
        var wy = (0 ..< h).map { idx in
            Float(0.5 - 0.5 * cos(2.0 * Double.pi * Double(idx) / Double(h)))
        }
        var wx = (0 ..< w).map { idx in
            Float(0.5 - 0.5 * cos(2.0 * Double.pi * Double(idx) / Double(w)))
        }
        if edges.top {
            for idx in 0 ..< (h / 2) { wy[idx] = 1.0 }
        }
        if edges.bottom {
            for idx in (h / 2) ..< h { wy[idx] = 1.0 }
        }
        if edges.left {
            for idx in 0 ..< (w / 2) { wx[idx] = 1.0 }
        }
        if edges.right {
            for idx in (w / 2) ..< w { wx[idx] = 1.0 }
        }
        let yArr = MLXArray(wy).reshaped(1, h, 1, 1)
        let xArr = MLXArray(wx).reshaped(1, 1, w, 1)
        return yArr * xArr
    }

    package static func padToMinTile(_ nhwc: MLXArray, tile: Int) -> (padded: MLXArray, origH: Int, origW: Int) {
        let origH = nhwc.dim(1)
        let origW = nhwc.dim(2)
        let padH = max(0, tile - origH)
        let padW = max(0, tile - origW)
        guard padH > 0 || padW > 0 else { return (nhwc, origH, origW) }
        var current = nhwc
        if padH > 0 {
            let bottomRow = current[0..., (origH - 1) ..< origH, 0..., 0...]
            let bottomPad = repeated(bottomRow, count: padH, axis: 1)
            current = concatenated([current, bottomPad], axis: 1)
        }
        if padW > 0 {
            let rightCol = current[0..., 0..., (origW - 1) ..< origW, 0...]
            let rightPad = repeated(rightCol, count: padW, axis: 2)
            current = concatenated([current, rightPad], axis: 2)
        }
        return (current, origH, origW)
    }
}

public final class KandinskyImageSR2Model: Module, LLMModel, KVCacheDimensionProvider {
    public static let modelType = KandinskyImageSR2Configuration.modelType
    public static let supportedModelTypes = KandinskyImageSR2Configuration.supportedModelTypes

    public let configuration: KandinskyImageSR2Configuration
    public let vocabularySize: Int
    public let kvHeads: [Int]

    @ModuleInfo(key: "visual_embeddings") var visualEmbeddings: Kandinsky5VisualEmbeddings
    @ModuleInfo(key: "visual_transformer_blocks") var visualTransformerBlocks: [KandinskyImageSRBakedBlock]
    @ModuleInfo(key: "out_layer") var outLayer: Kandinsky5OutLayer
    @ParameterInfo(key: "time_embed_table") var timeEmbedTable: MLXArray

    public init(_ configuration: KandinskyImageSR2Configuration) {
        self.configuration = configuration
        self.vocabularySize = configuration.vocabSize
        self.kvHeads = Array(repeating: configuration.numAttentionHeads, count: configuration.numVisualBlocks)
        self._visualEmbeddings.wrappedValue = Kandinsky5VisualEmbeddings(
            visualDim: configuration.visualEmbedDim,
            modelDim: configuration.modelDim,
            patchSize: configuration.patchSize
        )
        self._visualTransformerBlocks.wrappedValue = (0 ..< configuration.numVisualBlocks).map { _ in
            KandinskyImageSRBakedBlock(
                modelDim: configuration.modelDim,
                timeDim: configuration.timeDim,
                ffDim: configuration.ffDim,
                headDim: configuration.headDim,
                numTimesteps: configuration.bakedTimesteps.count,
                bakedVisualModulation: configuration.bakedVisualModulation
            )
        }
        self._outLayer.wrappedValue = Kandinsky5OutLayer(
            modelDim: configuration.modelDim,
            timeDim: configuration.timeDim,
            outVisualDim: configuration.outVisualDim,
            patchSize: configuration.patchSize
        )
        self._timeEmbedTable.wrappedValue = MLXArray.zeros(
            [configuration.bakedTimesteps.count, configuration.timeDim],
            dtype: .float32
        )
        super.init()
        train(false)
    }

    public convenience init(configurationData data: Data) throws {
        let decoded = try JSONDecoder.json5().decode(KandinskyImageSR2Configuration.self, from: data).validated()
        self.init(decoded)
    }

    public var loraLayers: [Module] {
        visualTransformerBlocks
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        []
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let modelDType = visualEmbeddings.inLayer.weight.dtype
        let side = max(configuration.patchSize[1], configuration.patchSize[2]) * 2
        if inputs.ndim == 5 || inputs.ndim == 4 {
            let pred = predictVelocity(hiddenStates: inputs, timestepIndex: 0)
            return pred.asType(.float32)
        }
        let batch = inputs.ndim >= 2 ? inputs.dim(0) : 1
        let seqLen = inputs.ndim >= 2 ? inputs.dim(1) : inputs.dim(0)
        let ids = (inputs.ndim == 1 ? inputs.expandedDimensions(axis: 0) : inputs).asType(.float32)
        let tokenSignal = mean(ids, axis: -1, keepDims: true) / Float(max(1, configuration.vocabSize))
        let spatial = broadcast(
            tokenSignal.reshaped(batch, 1, 1, 1, 1),
            to: [batch, 1, side, side, configuration.visualEmbedDim]
        ).asType(modelDType)
        let pred = predictVelocity(hiddenStates: spatial, timestepIndex: 0)
        let pooled = mean(pred.asType(.float32), axes: [1, 2, 3]).reshaped(batch, 1, configuration.outVisualDim)
        return broadcast(pooled, to: [batch, seqLen, configuration.outVisualDim])
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let sanitized = KandinskyImageSR2Checkpoint.sanitize(weights, config: configuration)
        let expected = Dictionary(parameters().flattened(), uniquingKeysWith: { first, _ in first })
        var filtered: [String: MLXArray] = [:]
        filtered.reserveCapacity(sanitized.count)
        for (key, value) in sanitized where expected[key] != nil {
            filtered[key] = value
        }
        return filtered
    }

    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try KandinskyImageSR2Model(configurationData: data)
            }
        }
    }
}

extension KandinskyImageSR2Model {
    public func resolveTimestepIndex(_ timestep: Float) throws(BasaltError) -> Int {
        guard timestep.isFinite, timestep > 0, timestep < 1 else {
            throw .invalidRequestStructure(details: "kandinsky_image_sr_2: timestep must lie in (0, 1)")
        }
        let target = Double(timestep)
        var bestIdx = 0
        var bestDist = Double.infinity
        for (idx, candidate) in configuration.bakedTimesteps.enumerated() {
            let dist = abs(candidate - target)
            if dist < bestDist {
                bestDist = dist
                bestIdx = idx
            }
        }
        guard bestDist <= 1e-5 else {
            throw .invalidRequestStructure(
                details: "kandinsky_image_sr_2: timestep \(timestep) is not in baked_timesteps \(configuration.bakedTimesteps)"
            )
        }
        return bestIdx
    }

    public func resolveTimestep(
        upscaleFactor: Int,
        oneStepT: Float? = nil,
        creativity: Int? = nil
    ) throws(BasaltError) -> (timestep: Float, index: Int) {
        if oneStepT != nil && creativity != nil {
            throw .invalidRequestStructure(details: "kandinsky_image_sr_2: one_step_t and creativity are mutually exclusive")
        }
        let resolvedFloat: Float
        if let creativity {
            guard (0 ... 8).contains(creativity),
                  let table = KandinskyImageSR2Configuration.creativityTimestepsByFactor[upscaleFactor] else {
                throw .invalidRequestStructure(
                    details: "kandinsky_image_sr_2: creativity must be 0...8 for upscale_factor in {1, 2, 4}"
                )
            }
            resolvedFloat = Float(table[creativity])
        } else if let oneStepT {
            resolvedFloat = oneStepT
        } else if let fallback = configuration.defaultTimestep(for: upscaleFactor) {
            resolvedFloat = Float(fallback)
        } else {
            resolvedFloat = Float(configuration.bakedTimesteps[configuration.bakedTimesteps.count / 2])
        }
        let index = try resolveTimestepIndex(resolvedFloat)
        return (resolvedFloat, index)
    }

    public func predictVelocity(
        hiddenStates: MLXArray,
        timestep: Float,
        scaleFactor: [Double]? = nil
    ) throws(BasaltError) -> MLXArray {
        let index = try resolveTimestepIndex(timestep)
        return predictVelocity(hiddenStates: hiddenStates, timestepIndex: index, scaleFactor: scaleFactor)
    }

    public func predictVelocity(
        hiddenStates: MLXArray,
        timestepIndex: Int,
        scaleFactor: [Double]? = nil
    ) -> MLXArray {
        let squeezed = hiddenStates.ndim == 4
        let input5D = squeezed ? hiddenStates.expandedDimensions(axis: 1) : hiddenStates
        let modelDType = visualEmbeddings.inLayer.weight.dtype
        let typedInput = (modelDType.isFloatingPoint && input5D.dtype != modelDType)
            ? input5D.asType(modelDType)
            : input5D
        let clampedIndex = max(0, min(configuration.bakedTimesteps.count - 1, timestepIndex))
        let batch = typedInput.dim(0)
        let timeRow = timeEmbedTable[clampedIndex].asType(.float32).reshaped(1, configuration.timeDim)
        let timeEmbed = batch > 1 ? broadcast(timeRow, to: [batch, configuration.timeDim]) : timeRow
        let embedded = visualEmbeddings(typedInput)
        let tPatch = embedded.dim(1)
        let hPatch = embedded.dim(2)
        let wPatch = embedded.dim(3)
        let rope = Kandinsky5RoPE3D.frequencies(
            duration: tPatch,
            height: hPatch,
            width: wPatch,
            axesDims: configuration.axesDims,
            scaleFactor: scaleFactor ?? configuration.scaleFactor
        )
        var tokens = embedded.reshaped(batch, tPatch * hPatch * wPatch, configuration.modelDim)
        for block in visualTransformerBlocks {
            tokens = block(
                tokens,
                timeEmbed: timeEmbed,
                ropeCos: rope.cos,
                ropeSin: rope.sin,
                timestepIndex: clampedIndex
            )
        }
        let unflattened = tokens.reshaped(batch, tPatch, hPatch, wPatch, configuration.modelDim)
        let out = outLayer(unflattened, timeEmbed: timeEmbed)
        return squeezed ? out.squeezed(axis: 1) : out
    }

    public func superResolveLatents(
        lq: MLXArray,
        timestep: Float,
        scaleFactor: [Double]? = nil
    ) throws(BasaltError) -> MLXArray {
        let lq5D = lq.ndim == 4 ? lq.expandedDimensions(axis: 1) : lq
        let hiddenStates: MLXArray
        if configuration.visualCond {
            let mask = MLXArray.ones(
                [lq5D.dim(0), lq5D.dim(1), lq5D.dim(2), lq5D.dim(3), 1],
                dtype: lq5D.dtype
            )
            hiddenStates = concatenated([lq5D, lq5D, mask], axis: -1)
        } else {
            hiddenStates = lq5D
        }
        let pred = try predictVelocity(hiddenStates: hiddenStates, timestep: timestep, scaleFactor: scaleFactor)
        let corrected = lq5D.asType(.float32) - timestep * pred.asType(.float32)
        return lq.ndim == 4 ? corrected.squeezed(axis: 1) : corrected
    }
}
