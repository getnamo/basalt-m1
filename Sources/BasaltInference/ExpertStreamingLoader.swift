import Foundation
import MLX
import MLXNN
import MLXLLM
import MLXVLM
import MLXLMCommon
import BasaltCore

struct SafetensorsShard {
    let url: URL
    let headerLength: Int
    let fileSize: Int64
    let entries: [String: Any]

    init(url: URL) throws(BasaltError) {
        self.url = url
        let size = (try? FileManager.default.attributesOfItem(atPath: url.resolvingSymlinksInPath().path)[.size] as? Int64) ?? 0
        guard let handle = try? FileHandle(forReadingFrom: url), let prefix = try? handle.read(upToCount: 8),
              let length = ModelInspector.safetensorsHeaderLength(prefix, fileSize: size),
              let header = try? handle.read(upToCount: length), header.count == length,
              let entries = (try? JSONSerialization.jsonObject(with: header)) as? [String: Any] else {
            throw .inferenceError("expert streaming: \(url.lastPathComponent) has no readable safetensors header")
        }
        headerLength = length
        fileSize = size
        self.entries = entries
    }

    func span(of key: String) -> (offset: Int64, length: Int64)? {
        guard let offsets = (entries[key] as? [String: Any])?["data_offsets"] as? [Int], offsets.count == 2,
              offsets[0] >= 0, offsets[0] <= offsets[1] else { return nil }
        let (base, ov1) = Int64(8).addingReportingOverflow(Int64(headerLength))
        let (start, ov2) = base.addingReportingOverflow(Int64(offsets[0]))
        let length = Int64(offsets[1]) - Int64(offsets[0])
        let (end, ov3) = start.addingReportingOverflow(length)
        guard !ov1, !ov2, !ov3, end <= fileSize else { return nil }
        return (start, length)
    }

    func header(placeholders: [String: Int], dropping dropped: Set<String>) throws(BasaltError) -> Data {
        var entries = self.entries.filter { !dropped.contains($0.key) }
        for (key, itemSize) in placeholders {
            guard var entry = entries[key] as? [String: Any], let begin = (entry["data_offsets"] as? [Int])?.first else { continue }
            entry["shape"] = [1]
            entry["data_offsets"] = [begin, begin + itemSize]
            entries[key] = entry
        }
        guard let data = try? JSONSerialization.data(withJSONObject: entries, options: [.sortedKeys, .withoutEscapingSlashes]), data.count <= headerLength else {
            throw .inferenceError("expert streaming: the resident header of \(url.lastPathComponent) does not fit its original length")
        }
        return data + Data(repeating: 0x20, count: headerLength - data.count)
    }
}

struct ExpertPlan {
    typealias LayerQuant = (groupSize: Int, bits: Int, mode: QuantizationMode)
    var layouts: [ExpertLayout] = []
    var placeholders: [Int: [String: Int]] = [:]
    var renamedPlaceholders: [Int: [String: RenamedPlaceholder]] = [:]
    var dropped: [Int: Set<String>] = [:]
    var macaqShared: [String: MACaQSharedArrays] = [:]

    var expertBytes: ByteCount { layouts.reduce(.zero) { $0 + $1.totalBytes } }

    init(model: any LanguageModel, shards: [SafetensorsShard], quantization: BaseConfiguration.PerLayerQuantization?) throws(BasaltError) {
        let pleDropped = NGramRowStore.droppedResidentKeys(in: shards)
        var sources: [ObjectIdentifier: (shard: Int, key: String)] = [:]
        var rawIndex: [String: (shard: Int, key: String)] = [:]
        var weights: [String: MLXArray] = [:]
        var metadata: [String: String] = [:]
        for (index, shard) in shards.enumerated() {
            guard let loaded = try? loadArraysAndMetadata(url: shard.url) else {
                throw .inferenceError("expert streaming: \(shard.url.lastPathComponent) did not open as safetensors")
            }
            let skipKeys = pleDropped[index] ?? []
            for (key, array) in loaded.0 where !skipKeys.contains(key) {
                sources[ObjectIdentifier(array)] = (index, key)
                rawIndex[key] = (index, key)
                weights[key] = array
            }
            if metadata.isEmpty { metadata = loaded.1 }
        }
        let sanitized = Qwen35MoEUnfusedLoader.sanitizeForModel(model, weights: weights, metadata: metadata)
        let rawContext = RawContext(shards: shards, rawIndex: rawIndex, rawWeights: weights)
        for (path, module) in model.namedModules() where module is SwitchLinear {
            let layerQuant = (module as? QuantizedSwitchLinear).map { ($0.groupSize, $0.bits, $0.mode) }
                ?? (module as? MACaQSwitchLinear).map { ($0.groupSize, $0.bits, $0.mode) }
                ?? (sanitized["\(path).scales"] != nil ? quantization?.resolvedQuantization(layer: path)?.asTuple : nil)
            let meta = LayerAddMeta(
                quantization: layerQuant,
                ggmlType: (module as? GSQRCOSwitchLinear)?.spec.type,
                macaq: module as? MACaQSwitchLinear)
            try add(path, sanitized: sanitized, sources: sources, context: rawContext, meta: meta)
        }
        for (shardIndex, pleKeys) in pleDropped {
            dropped[shardIndex, default: []].formUnion(pleKeys)
        }
    }

    private struct LayerAddMeta {
        let quantization: LayerQuant?
        let ggmlType: GGMLType?
        let macaq: MACaQSwitchLinear?
    }

    private mutating func add(
        _ path: String, sanitized: [String: MLXArray], sources: [ObjectIdentifier: (shard: Int, key: String)], context: RawContext,
        meta: LayerAddMeta
    ) throws(BasaltError) {
        let quantization = meta.quantization
        let ggmlType = meta.ggmlType
        let shards = context.shards
        if let weightArray = sanitized["\(path).weight"], weightArray.dim(0) > 0,
           sources[ObjectIdentifier(weightArray)] == nil,
           rawViewSource(path: path, suffix: "weight", array: weightArray, context: context) == nil {
            try addUnfused(path, experts: weightArray.dim(0), context: context, quantization: quantization)
            return
        }
        func tensor(_ suffix: String, experts: Int) throws(BasaltError) -> ExpertTensor? {
            guard let array = sanitized["\(path).\(suffix)"] else { return nil }
            let resolved = sources[ObjectIdentifier(array)].map { (shard: $0.shard, key: $0.key, itemSize: array.itemSize) }
                ?? rawViewSource(path: path, suffix: suffix, array: array, context: context)
            guard let source = resolved else {
                throw .inferenceError("expert streaming: \(path).\(suffix) is rewritten by the model's sanitize, so it cannot be read in place; convert the checkpoint with mlx-lm first")
            }
            guard let span = shards[source.shard].span(of: source.key), span.length == Int64(array.nbytes), array.nbytes % experts == 0 else {
                throw .inferenceError("expert streaming: \(source.key) in \(shards[source.shard].url.lastPathComponent) does not hold \(array.nbytes) bytes for \(experts) experts inside the file (truncated shard or data_offsets that disagree with the shape)")
            }
            let offset = span.offset
            if suffix == "weight" { placeholders[source.shard, default: [:]][source.key] = source.itemSize } else { dropped[source.shard, default: []].insert(source.key) }
            return ExpertTensor(file: source.shard, offset: offset, expertBytes: array.nbytes / experts, shape: Array(array.shape.dropFirst()), dtype: array.dtype)
        }
        guard let experts = sanitized["\(path).weight"]?.dim(0), experts > 0, let weight = try tensor("weight", experts: experts) else {
            throw .inferenceError("expert streaming: the checkpoint has no stacked expert weight for \(path)")
        }
        var layout = ExpertLayout(path: path, numExperts: experts, weight: weight)
        layout.ggmlType = ggmlType
        (layout.scales, layout.biases, layout.bias) = (
            try tensor("scales", experts: experts),
            try tensor("biases", experts: experts),
            try tensor("bias", experts: experts))
        if let gsArray = sanitized["\(path).global_scale"] {
            guard gsArray.shape == [experts] else {
                throw .inferenceError("expert streaming: \(path).global_scale has shape \(gsArray.shape), expected [\(experts)]")
            }
            if let source = sources[ObjectIdentifier(gsArray)] {
                dropped[source.shard, default: []].insert(source.key)
            }
            let f32 = gsArray.asType(.float32)
            eval(f32)
            layout.globalScales = f32.asArray(Float.self)
        }
        if layout.scales != nil {
            guard let config = quantization else {
                throw .inferenceError("expert streaming: \(path) is quantized without a quantization config this build can stream")
            }
            if layout.globalScales != nil && config.mode != .nvfp4 {
                throw .inferenceError("expert streaming: \(path).global_scale is only supported for nvfp4 mode")
            }
            layout.quantization = config
        }
        if let macaq = meta.macaq {
            try addMACaQExtras(
                path: path, experts: experts, macaq: macaq, layout: &layout,
                context: MACaQTensorContext(sanitized: sanitized, sources: sources, shards: shards))
        }
        layouts.append(layout)
    }
}

public enum ExpertStreamingLoader {
    public static func canStream(_ directory: URL) -> Bool {
        ModelFitAnalyzer.hasStackedExperts(in: directory)
    }

    struct Family {
        let types: ModelTypeRegistry<any LanguageModel>
        let factory: @Sendable (ModelTypeRegistry<any LanguageModel>) -> any ModelFactory
    }

    static let families = [
        Family(types: VLMModelFactory.shared.typeRegistry) { registry in
            let stock = VLMModelFactory.shared
            return VLMModelFactory(
                typeRegistry: registry, processorRegistry: stock.processorRegistry, modelRegistry: stock.modelRegistry,
                conventionsRegistry: stock.conventionsRegistry, processorLoadingRegistry: stock.processorLoadingRegistry)
        },
        Family(types: LLMModelFactory.shared.typeRegistry) { LLMModelFactory(typeRegistry: $0, modelRegistry: LLMRegistry.shared) },
    ]

    struct LoadBudget {
        let streaming: ExpertStreaming
        let kvBytes: ByteCount
    }

    static func loadContainer(
        from directory: URL,
        streaming: ExpertStreaming,
        kvBytes: ByteCount? = nil,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> ModelContainer? {
        await MLXInferenceEngine.registerAliases()
        let configuration = try Data(contentsOf: directory.appending(component: "config.json"))
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configuration)
        let resolvedKV = kvBytes ?? ModelFitAnalyzer.estimatedKVBytes(directory: directory)
        let budget = LoadBudget(streaming: streaming, kvBytes: resolvedKV)
        var failure: (any Error)?
        for family in families where await family.types.contains(base.modelType) {
            do {
                return try await load(
                    directory, family: family, base: base, configuration: configuration,
                    budget: budget, tokenizerLoader: tokenizerLoader)
            } catch {
                failure = error
            }
        }
        throw failure ?? BasaltError.inferenceError("expert streaming: no model factory knows model_type \(base.modelType)")
    }

    static func load(
        _ directory: URL, family: Family, base: BaseConfiguration, configuration: Data, budget: LoadBudget,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> ModelContainer? {
        let headerSummary = BaseConfiguration.PerLayerQuantization.safetensorsHeaderSummary(in: directory)
        let model = try await prepareModel(
            directory, family: family, base: base, configuration: configuration, headerSummary: headerSummary)
        let shards = try shardURLs(in: directory).map { try SafetensorsShard(url: $0) }
        let plan = try ExpertPlan(model: model, shards: shards, quantization: base.perLayerQuantization)
        guard !plan.layouts.isEmpty else { return nil }
        let ssdResident = ModelFitAnalyzer.ssdResidentBytes(in: directory)
        let capacityInputs = makeCapacityInputs(shards: shards, plan: plan, kvBytes: budget.kvBytes, ssdResident: ssdResident)
        Memory.clearCache()
        let baselineActive = Int64(Memory.activeMemory)
        let store = try ExpertStore(files: shards.map(\.url), layouts: plan.layouts, capacity: .zero)
        _ = store.attachExpertPack(in: directory)
        try install(store, in: model, macaqShared: plan.macaqShared)
        let pleSetup = (model is any Qwen4PLEHost && ssdResident > .zero)
            ? try NGramRowStore.prepareDiskPLE(
                for: model,
                shards: shards,
                maxCacheBytes: budget.streaming.ngramRowCacheBytes ?? ModelFitAnalyzer.defaultNGramRowCacheBytes,
                bypassOSPageCache: true
            )
            : nil
        let view = try residentView(
            of: directory,
            shards: shards,
            plan: plan,
            extraPlaceholders: pleSetup?.placeholders ?? [:]
        )
        defer { try? FileManager.default.removeItem(at: view) }
        let request = ModelContainerLoadRequest(
            weightDirectory: view,
            configDirectory: directory,
            base: base,
            modelType: base.modelType,
            headerSummary: headerSummary,
            quantizationForSanitized: nil)
        let container: ModelContainer
        do {
            container = try await request.finalize(model: model, family: family, tokenizerLoader: tokenizerLoader)
        } catch {
            pleSetup?.closeAll()
            throw error
        }
        Memory.clearCache()
        try await configurePostLoad(
            container: container,
            inputs: capacityInputs,
            streaming: budget.streaming,
            baselineActive: baselineActive
        )
        return container
    }

    private static func configurePostLoad(
        container: ModelContainer,
        inputs: CapacityInputs,
        streaming: ExpertStreaming,
        baselineActive: Int64
    ) async throws {
        let postHost = ExpertArenaHost.current()
        let activeDelta = Int64(Memory.activeMemory) - baselineActive
        let finalBudget = reconcilePostLoadBudget(
            inputs: inputs,
            streaming: streaming,
            postLoadHost: postHost,
            activeDeltaBytes: activeDelta
        )
        try await container.perform {
            guard let installed = Self.store(in: $0.model) else { return }
            try installed.configureSlots(capacity: finalBudget.cacheBytes, budget: finalBudget)
            installed.applyWiredArenaIfEligible(host: postHost, wireArena: streaming.wireArena)
            installed.attachRouters(in: $0.model)
        }
    }
}

extension ExpertStreamingLoader {
    static func isStreamingModel(_ model: Module) -> Bool {
        store(in: model) != nil || model.namedModules().contains { $0.1 is Edge0StreamedSwitchMLP }
    }

    static func store(in model: Module) -> ExpertStore? {
        model.namedModules().lazy.compactMap {
            ($0.1 as? StreamedSwitchLinear)?.store ?? ($0.1 as? MACaQStreamedSwitchLinear)?.store
        }.first
    }

    static func shardURLs(in directory: URL) throws -> [URL] {
        let index = directory.appending(component: "model.safetensors.index.json")
        if let data = try? Data(contentsOf: index),
           let map = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["weight_map"] as? [String: String] {
            let names = Set(map.values).sorted()
            let urls = names.map { directory.appending(component: $0) }
            if !names.isEmpty, names.allSatisfy(ModelFitAnalyzer.isSafeShardName),
               urls.allSatisfy({ FileManager.default.fileExists(atPath: $0.path) }) { return urls }
        }
        let entries = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        let primary = entries.filter { !ModelFitAnalyzer.isSidecarSafetensorsName($0.lastPathComponent) }
        return primary.isEmpty ? entries : primary
    }

    static func install(_ store: ExpertStore, in model: Module, macaqShared: [String: MACaQSharedArrays] = [:]) throws {
        let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        for (index, layout) in store.layouts.enumerated() {
            var parts = layout.path.split(separator: ".").map(String.init)
            guard let key = parts.popLast(), let parent = modules[parts.joined(separator: ".")] else {
                throw BasaltError.inferenceError("expert streaming: \(layout.path) has no parent module")
            }
            if let shared = macaqShared[layout.path] {
                store.macaqShared[index] = shared
            }
            let replacement: SwitchLinear = layout.macaq != nil
                ? MACaQStreamedSwitchLinear(store: store, module: index)
                : StreamedSwitchLinear(store: store, module: index)
            try parent.update(modules: ModuleChildren.unflattened([(key, replacement)]), verify: .noUnusedKeys)
        }
        model.invalidateCompiledTraces()
    }

    static func residentView(
        of directory: URL,
        shards: [SafetensorsShard],
        plan: ExpertPlan,
        in scratch: URL? = nil,
        extraPlaceholders: [String: MLXArray] = [:]
    ) throws -> URL {
        let files = FileManager.default
        let view = try scratch ?? files.url(for: .itemReplacementDirectory, in: .userDomainMask, appropriateFor: directory, create: true)
        do {
            try fill(view, from: directory, shards: shards, plan: plan, extraPlaceholders: extraPlaceholders)
        } catch {
            try? files.removeItem(at: view)
            throw error
        }
        return view
    }

    static func fill(
        _ view: URL,
        from directory: URL,
        shards: [SafetensorsShard],
        plan: ExpertPlan,
        extraPlaceholders: [String: MLXArray] = [:]
    ) throws {
        let files = FileManager.default
        let rewritten = Dictionary(uniqueKeysWithValues: shards.enumerated().map { ($1.url.lastPathComponent, $0) })
        var droppedShards: Set<String> = []
        for (index, shard) in shards.enumerated() {
            let retained = shard.hasRetainedTensors(
                placeholders: plan.placeholders[index] ?? [:],
                renamed: plan.renamedPlaceholders[index] ?? [:],
                dropping: plan.dropped[index] ?? [])
            if !retained { droppedShards.insert(shard.url.lastPathComponent) }
        }
        if !extraPlaceholders.isEmpty {
            eval(Array(extraPlaceholders.values))
            try MLX.save(arrays: extraPlaceholders, url: view.appending(component: NGramRowStore.plePlaceholderFilename))
        }
        for item in try files.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) {
            let name = item.lastPathComponent
            let target = view.appending(component: name)
            if name == "model.safetensors.index.json", (!droppedShards.isEmpty || !extraPlaceholders.isEmpty) {
                if extraPlaceholders.isEmpty {
                    try writeFilteredIndex(from: item, to: target, droppedShards: droppedShards)
                } else {
                    try writeFilteredIndexWithPlaceholders(
                        from: item, to: target, droppedShards: droppedShards, extraKeys: Array(extraPlaceholders.keys)
                    )
                }
                continue
            }
            guard let index = rewritten[name] else {
                try files.createSymbolicLink(at: target, withDestinationURL: item)
                continue
            }
            guard !droppedShards.contains(name) else { continue }
            try shards[index].writeResidentCopy(
                from: item,
                to: target,
                placeholders: plan.placeholders[index] ?? [:],
                renamed: plan.renamedPlaceholders[index] ?? [:],
                dropping: plan.dropped[index] ?? [])
        }
    }

    private static func writeFilteredIndexWithPlaceholders(
        from source: URL,
        to target: URL,
        droppedShards: Set<String>,
        extraKeys: [String]
    ) throws {
        guard let data = try? Data(contentsOf: source),
              var json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let map = json["weight_map"] as? [String: String] else {
            try FileManager.default.createSymbolicLink(at: target, withDestinationURL: source)
            return
        }
        var filtered = map.filter { !droppedShards.contains($0.value) }
        for key in extraKeys {
            filtered[key] = NGramRowStore.plePlaceholderFilename
        }
        json["weight_map"] = filtered
        let encoded = try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys, .withoutEscapingSlashes])
        let writer = try SafetensorsShard.createOwnerOnlyFile(at: target)
        defer { try? writer.close() }
        try writer.write(contentsOf: encoded)
    }
}

extension ExpertStreamingLoader {
    struct CapacityInputs: Sendable, Equatable {
        let denseWeights: ByteCount
        let expertBytes: ByteCount
        let kvBytes: ByteCount
        let ssdResident: ByteCount
        let maxLayerExpertBytes: ByteCount
    }

    static func automaticCache(
        streaming: ExpertStreaming = ExpertStreaming(),
        denseWeights: ByteCount,
        expertBytes: ByteCount,
        kvBytes: ByteCount = .zero,
        host: ExpertArenaHost = .current()
    ) -> ByteCount {
        streaming.resolvedCacheBytes(denseWeights: denseWeights, expertBytes: expertBytes, kvBytes: kvBytes, host: host)
    }

    static func resolveCapacity(
        inputs: CapacityInputs,
        streaming: ExpertStreaming,
        host: ExpertArenaHost = .current()
    ) -> ByteCount {
        resolveBudget(inputs: inputs, streaming: streaming, host: host).cacheBytes
    }

    static func resolveBudget(
        inputs: CapacityInputs,
        streaming: ExpertStreaming,
        host: ExpertArenaHost = .current()
    ) -> ExpertCacheBudgetPlan {
        let scratch = ExpertStreaming.derivedScratchBytes(
            denseWeights: inputs.denseWeights,
            expertBytes: inputs.expertBytes,
            host: host,
            maxLayerExpertBytes: inputs.maxLayerExpertBytes
        )
        let ngramBytes = inputs.ssdResident > .zero ? ModelFitAnalyzer.defaultNGramRowCacheBytes : .zero
        let workload = ExpertArenaWorkload(
            denseWeightsBytes: max(.zero, inputs.denseWeights),
            kvCacheBytes: max(.zero, inputs.kvBytes),
            scratchOverheadBytes: scratch,
            expertBytesTotal: max(.zero, inputs.expertBytes),
            ngramRowCacheBytes: ngramBytes
        )
        return streaming.budgetPlan(workload: workload, host: host)
    }

    static func reconcilePostLoadCapacity(
        inputs: CapacityInputs,
        streaming: ExpertStreaming,
        postLoadHost: ExpertArenaHost,
        activeDeltaBytes: Int64
    ) -> ByteCount {
        reconcilePostLoadBudget(
            inputs: inputs,
            streaming: streaming,
            postLoadHost: postLoadHost,
            activeDeltaBytes: activeDeltaBytes
        ).cacheBytes
    }

    static func reconcilePostLoadBudget(
        inputs: CapacityInputs,
        streaming: ExpertStreaming,
        postLoadHost: ExpertArenaHost,
        activeDeltaBytes: Int64
    ) -> ExpertCacheBudgetPlan {
        let clampedDense = max(0, inputs.denseWeights.rawValue)
        let maxDelta = clampedDense > Int64.max / 2 ? Int64.max : clampedDense * 2
        let boundedDelta = ByteCount(min(max(0, activeDeltaBytes), maxDelta))
        let adjustedDense = max(inputs.denseWeights, boundedDelta)
        let adjustedInputs = CapacityInputs(
            denseWeights: adjustedDense,
            expertBytes: inputs.expertBytes,
            kvBytes: inputs.kvBytes,
            ssdResident: inputs.ssdResident,
            maxLayerExpertBytes: inputs.maxLayerExpertBytes
        )
        return resolveBudget(inputs: adjustedInputs, streaming: streaming, host: postLoadHost)
    }

    private static func prepareModel(
        _ directory: URL,
        family: Family,
        base: BaseConfiguration,
        configuration: Data,
        headerSummary: SafetensorsHeaderSummary
    ) async throws -> any LanguageModel {
        let model = try await family.types.createModel(configuration: configuration, modelType: base.modelType)
        try InjectedBiasLoader.installIfPresent(in: directory, model: model)
        if let ggufEntries = GGUFNativeLoader.entries(in: directory) {
            try GGUFNativeLoader.install(ggufEntries, in: model)
        }
        let skipPLE = (model is any Qwen4PLEHost) && ModelFitAnalyzer.ssdResidentBytes(in: directory) > .zero
        if let macaqManifest = try MACaQNativeLoader.manifest(in: directory) {
            try MACaQNativeLoader.install(macaqManifest.modules, in: model)
            if let perLayer = base.perLayerQuantization {
                try MACaQNativeLoader.installUntouchedQuantized(
                    perLayer: perLayer,
                    scaleKeys: headerSummary.scaleKeys,
                    globalScaleKeys: headerSummary.globalScaleKeys,
                    skipSSDResidentPLE: skipPLE,
                    in: model)
            }
        } else if let perLayer = base.perLayerQuantization {
            try perLayer.installUntouchedQuantized(
                in: model,
                scaleKeys: headerSummary.scaleKeys,
                globalScaleKeys: headerSummary.globalScaleKeys,
                skipSSDResidentPLE: skipPLE,
                onlyPrefixMismatched: !headerSummary.needsVLMQwen35SanitizeWithMLXFormat)
        }
        return model
    }

    private static func makeCapacityInputs(
        shards: [SafetensorsShard],
        plan: ExpertPlan,
        kvBytes: ByteCount,
        ssdResident: ByteCount
    ) -> CapacityInputs {
        let totalShardBytes = ByteCount(shards.reduce(Int64(0)) { $0 + $1.fileSize })
        let denseWeights = max(.zero, totalShardBytes - plan.expertBytes - ssdResident)
        let maxLayerExpertBytes = plan.layouts.map(\.totalBytes).max() ?? .zero
        return CapacityInputs(
            denseWeights: denseWeights,
            expertBytes: plan.expertBytes,
            kvBytes: kvBytes,
            ssdResident: ssdResident,
            maxLayerExpertBytes: maxLayerExpertBytes
        )
    }
}
