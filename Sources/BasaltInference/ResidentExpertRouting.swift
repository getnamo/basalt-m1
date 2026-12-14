import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

final class ResidentExpertRoutingStore {
    static let defaultMaxPendingBytes = 4 * 1024 * 1024
    private(set) var routing = ExpertRouting()
    let expertCountsByLayer: [Int: Int]
    let maxPendingBytes: Int
    private var pending: [(layer: Int, indices: MLXArray)] = []
    private(set) var pendingBytes = 0

    init(expertCountsByLayer: [Int: Int], maxPendingBytes: Int = defaultMaxPendingBytes) {
        self.expertCountsByLayer = expertCountsByLayer
        self.maxPendingBytes = max(1, maxPendingBytes)
    }

    var pendingCount: Int { pending.count }

    func record(layer: Int, indices: MLXArray) {
        guard indices.size > 0 else { return }
        let entryBytes = max(1, indices.nbytes)
        if !pending.isEmpty, pendingBytes + entryBytes > maxPendingBytes {
            drain()
        }
        pending.append((layer, stopGradient(indices)))
        pendingBytes += entryBytes
        if pendingBytes >= maxPendingBytes {
            drain()
        }
    }

    func drain() {
        guard !pending.isEmpty else { return }
        let batch = pending
        pending.removeAll(keepingCapacity: true)
        pendingBytes = 0
        let flat = batch.map { $0.indices.reshaped(-1).asType(.int32) }
        eval(flat)
        for (item, arr) in zip(batch, flat) {
            let experts = arr.asArray(Int32.self).map(Int.init)
            routing.record(module: item.layer, experts)
        }
    }

    func snapshot() -> ExpertTelemetry {
        drain()
        return ExpertTelemetry(
            cache: ExpertCacheStats(),
            capacityBytes: 0,
            layers: routing.layers(expertCounts: expertCountsByLayer)
        )
    }
}

private protocol ResidentExpertTapMarker: AnyObject {
    var routingStore: ResidentExpertRoutingStore { get }
}

final class TappedSwitchLinear: SwitchLinear, ResidentExpertTapMarker, UntracedModule {
    let routingStore: ResidentExpertRoutingStore
    let layerIndex: Int

    init?(wrapping source: SwitchLinear, layerIndex: Int, store: ResidentExpertRoutingStore) {
        let params = Dictionary(source.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        guard let weight = params["weight"], weight.ndim >= 3 else { return nil }
        self.routingStore = store
        self.layerIndex = layerIndex
        super.init(
            inputDims: weight.dim(2),
            outputDims: weight.dim(1),
            numExperts: weight.dim(0),
            weight: weight,
            bias: params["bias"]
        )
        train(source.training)
    }

    override func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false) -> MLXArray {
        if x.ndim > 0, x.size == x.dim(-1) {
            routingStore.record(layer: layerIndex, indices: indices)
        }
        return super.callAsFunction(x, indices, sortedIndices: sortedIndices)
    }
}

package enum ResidentExpertRoutingTap {
    package static func installIfNeeded(in model: Module) {
        guard !(model is Inkling2Model),
              ExpertStreamingLoader.store(in: model) == nil,
              store(in: model) == nil else {
            return
        }
        var selected: [(path: String, layer: Int, module: SwitchLinear, experts: Int)] = []
        var seenLayers = Set<Int>()
        for (path, module) in model.namedModules() {
            guard let sw = module as? SwitchLinear,
                  !(sw is StreamedSwitchLinear),
                  !(sw is MACaQStreamedSwitchLinear),
                  !(sw is ResidentExpertTapMarker),
                  isExactTappable(sw),
                  let experts = expertCount(of: sw) else {
                continue
            }
            let layer = layerIndex(from: path) ?? selected.count
            guard seenLayers.insert(layer).inserted else { continue }
            selected.append((path, layer, sw, experts))
        }
        guard !selected.isEmpty else { return }
        let counts = Dictionary(uniqueKeysWithValues: selected.map { ($0.layer, $0.experts) })
        let store = ResidentExpertRoutingStore(expertCountsByLayer: counts)
        var updates: [(String, Module)] = []
        for entry in selected {
            if let tapped = wrap(entry.module, layerIndex: entry.layer, store: store) {
                updates.append((entry.path, tapped))
            }
        }
        guard !updates.isEmpty else { return }
        do {
            try model.update(modules: ModuleChildren.unflattened(updates), verify: .noUnusedKeys)
            model.invalidateCompiledTraces()
        } catch {
            BasaltLogger(module: "ExpertRouting").warn("ResidentExpertRoutingTap install failed: \(error.localizedDescription)")
        }
    }

    static func store(in model: Module) -> ResidentExpertRoutingStore? {
        model.namedModules().lazy.compactMap { ($0.1 as? any ResidentExpertTapMarker)?.routingStore }.first
    }

    private static func wrap(_ module: SwitchLinear, layerIndex: Int, store: ResidentExpertRoutingStore) -> Module? {
        if let quantized = module as? QuantizedSwitchLinear {
            let params = Dictionary(quantized.parameters().flattened(), uniquingKeysWith: { first, _ in first })
            guard let weight = params["weight"], weight.ndim >= 3, let scales = params["scales"] else { return nil }
            let source = TappedQuantizedSwitchLinear.Source(linear: quantized, weight: weight, scales: scales, params: params)
            return TappedQuantizedSwitchLinear(source: source, layerIndex: layerIndex, store: store)
        }
        return TappedSwitchLinear(wrapping: module, layerIndex: layerIndex, store: store)
    }

    private static func isExactTappable(_ module: SwitchLinear) -> Bool {
        let id = ObjectIdentifier(type(of: module))
        return id == ObjectIdentifier(QuantizedSwitchLinear.self) || id == ObjectIdentifier(SwitchLinear.self)
    }

    private static func expertCount(of module: SwitchLinear) -> Int? {
        guard let weight = module.parameters().flattened().first(where: { $0.0 == "weight" })?.1,
              weight.ndim >= 3, weight.dim(0) > 1 else {
            return nil
        }
        return weight.dim(0)
    }

    private static func layerIndex(from path: String) -> Int? {
        let parts = path.split(separator: ".")
        for index in parts.indices where parts[index] == "layers" || parts[index] == "blocks" {
            let next = parts.index(after: index)
            if next < parts.endIndex, let parsed = Int(parts[next]) {
                return parsed
            }
        }
        return nil
    }
}

package enum ActiveWeightEstimator {
    package static func activeBytes(model: Module, expertsPerToken: Int?) -> UInt64 {
        let streamedStore = ExpertStreamingLoader.store(in: model)
        if streamedStore != nil, (expertsPerToken ?? 0) <= 0 {
            return 0
        }
        let routedCounts = routedExpertCounts(in: model)
        let inputOnlyRows = inputOnlyEmbeddingRows(in: model)
        let diskEmbeddings = diskEmbeddingPaths(in: model)
        var total: Double = 0
        for (name, array) in model.parameters().flattened() {
            let bytes = Double(max(0, array.nbytes))
            let owner = name.split(separator: ".").dropLast().joined(separator: ".")
            if diskEmbeddings.contains(owner) {
                continue
            } else if let totalExperts = routedCounts[owner],
               let k = expertsPerToken,
               k > 0, totalExperts > 0, k < totalExperts {
                total += bytes * Double(k) / Double(totalExperts)
            } else if let rows = inputOnlyRows[owner] {
                total += bytes / Double(rows)
            } else {
                total += bytes
            }
        }
        if let streamedStore, let k = expertsPerToken, k > 0 {
            for layout in streamedStore.layouts {
                total += Double(layout.expertBytes.rawValue) * Double(min(k, layout.numExperts))
            }
        }
        guard total.isFinite, total > 0 else { return 0 }
        return UInt64(total.rounded())
    }

    private static func diskEmbeddingPaths(in model: Module) -> Set<String> {
        Set(model.namedModules().compactMap { $0.1 is DiskEmbedding ? $0.0 : nil })
    }

    private static func routedExpertCounts(in model: Module) -> [String: Int] {
        var counts: [String: Int] = [:]
        for (path, module) in model.namedModules() {
            if let sw = module as? SwitchLinear,
               let weight = sw.parameters().flattened().first(where: { $0.0 == "weight" })?.1,
               weight.ndim >= 3, weight.dim(0) > 1 {
                counts[path] = weight.dim(0)
            } else if let qtip = module as? QTIPSwitchLinear, qtip.weight.ndim >= 3, qtip.weight.dim(0) > 1 {
                counts[path] = qtip.weight.dim(0)
            }
        }
        return counts
    }

    private static func inputOnlyEmbeddingRows(in model: Module) -> [String: Int] {
        var tables: [(path: String, shape: [Int])] = []
        var headShapes = Set<[Int]>()
        for (path, module) in model.namedModules() {
            if let table = module as? Embedding, table.weight.ndim == 2, table.weight.dim(0) > 0 {
                tables.append((path, [table.shape.0, table.shape.1]))
            } else if let head = module as? Linear, head.weight.ndim == 2 {
                headShapes.insert([head.shape.0, head.shape.1])
            }
        }
        var rows: [String: Int] = [:]
        for table in tables where headShapes.contains(table.shape) || table.path.hasSuffix("_per_layer") {
            rows[table.path] = table.shape[0]
        }
        return rows
    }

    package static func resolveExpertsPerToken(from json: [String: Any]) -> Int? {
        let text = json["text_config"] as? [String: Any]
        for key in ["num_experts_per_tok", "num_experts_per_token", "top_k_experts", "moe_topk", "num_selected_experts"] {
            if let value = text?[key] as? Int ?? json[key] as? Int, value > 0 {
                return value
            }
        }
        return nil
    }
}

final class TappedQuantizedSwitchLinear: QuantizedSwitchLinear, ResidentExpertTapMarker, UntracedModule {
    let routingStore: ResidentExpertRoutingStore
    let layerIndex: Int

    struct Source {
        let linear: QuantizedSwitchLinear
        let weight: MLXArray
        let scales: MLXArray
        let params: [String: MLXArray]
    }

    override func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false) -> MLXArray {
        if x.ndim > 0, x.size == x.dim(-1) {
            routingStore.record(layer: layerIndex, indices: indices)
        }
        return super.callAsFunction(x, indices, sortedIndices: sortedIndices)
    }

    init(source: Source, layerIndex: Int, store: ResidentExpertRoutingStore) {
        self.routingStore = store
        self.layerIndex = layerIndex
        super.init(
            weight: source.weight,
            scales: source.scales,
            biases: source.params["biases"],
            bias: source.params["bias"],
            inputDims: source.scales.dim(2) * source.linear.groupSize,
            outputDims: source.weight.dim(1),
            numExperts: source.weight.dim(0),
            groupSize: source.linear.groupSize,
            bits: source.linear.bits,
            mode: source.linear.mode,
            globalScale: source.params["global_scale"]
        )
        train(source.linear.training)
    }
}
