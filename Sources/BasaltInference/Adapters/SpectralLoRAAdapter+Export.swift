import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

struct SpectralSaveOptions: Sendable {
    var initMethod: AdapterInitMethod
    var exportMode: SpectralExportMode = .compensated
    var perLayerRanks: [String: Int] = [:]
    var perLayerScales: [String: Float] = [:]
    var sourceModelDirectory: URL? = nil
}

extension SpectralLoRAApplicator {
    public static func compensatedLoRAParameters(in model: Module) -> [String: MLXArray] {
        compensatedLoRAParameters(in: model, perLayerScales: [:]).arrays
    }

    static func compensatedLoRAParameters(
        in model: Module,
        perLayerScales: [String: Float]
    ) -> (arrays: [String: MLXArray], ranks: [String: Int], scales: [String: Float]) {
        var out: [String: MLXArray] = [:]
        var ranks: [String: Int] = [:]
        var scales: [String: Float] = [:]
        for (path, module) in model.namedModules() {
            guard let spectral = module as? SpectralLoRAAdapterLayer else { continue }
            if !spectral.initMethod.modifiesBaseWeight {
                out["\(path).lora_a"] = spectral.loraA
                out["\(path).lora_b"] = spectral.loraB
                ranks[path] = spectral.loraA.dim(1)
            } else {
                let aCat = concatenated([spectral.loraA, spectral.initialLoraA], axis: 1)
                let bCat = concatenated([spectral.loraB, -spectral.initialLoraB], axis: 0)
                eval(aCat, bCat)
                out["\(path).lora_a"] = aCat
                out["\(path).lora_b"] = bCat
                ranks[path] = aCat.dim(1)
            }
            scales[path] = perLayerScales[path] ?? spectral.adapterScale
            if let mag = spectral.doraMagnitude {
                out["\(path).m"] = mag
            }
        }
        return (out, ranks, scales)
    }

    static func svdCompressedParameters(
        in model: Module,
        perLayerRanks: [String: Int],
        perLayerScales: [String: Float]
    ) -> (arrays: [String: MLXArray], ranks: [String: Int], scales: [String: Float]) {
        var out: [String: MLXArray] = [:]
        var ranks: [String: Int] = [:]
        var scales: [String: Float] = [:]
        for (path, module) in model.namedModules() {
            guard let spectral = module as? SpectralLoRAAdapterLayer else { continue }
            let targetRank = perLayerRanks[path] ?? spectral.loraA.dim(1)
            if !spectral.initMethod.modifiesBaseWeight {
                out["\(path).lora_a"] = spectral.loraA
                out["\(path).lora_b"] = spectral.loraB
            } else {
                let (aComp, bComp) = SpectralInitMath.svdCompressDelta(
                    a: spectral.loraA,
                    b: spectral.loraB,
                    a0: spectral.initialLoraA,
                    b0: spectral.initialLoraB,
                    targetRank: targetRank
                )
                let dtype = spectral.loraA.dtype
                let aTyped = aComp.asType(dtype)
                let bTyped = bComp.asType(dtype)
                eval(aTyped, bTyped)
                out["\(path).lora_a"] = aTyped
                out["\(path).lora_b"] = bTyped
            }
            ranks[path] = targetRank
            scales[path] = perLayerScales[path] ?? spectral.adapterScale
            if let mag = spectral.doraMagnitude {
                out["\(path).m"] = mag
            }
        }
        return (out, ranks, scales)
    }

    static func rawSpectralParameters(
        in model: Module,
        perLayerRanks: [String: Int],
        perLayerScales: [String: Float]
    ) -> (arrays: [String: MLXArray], ranks: [String: Int], scales: [String: Float]) {
        var out: [String: MLXArray] = [:]
        var ranks: [String: Int] = [:]
        var scales: [String: Float] = [:]
        for (path, module) in model.namedModules() {
            guard let spectral = module as? SpectralLoRAAdapterLayer else { continue }
            out["\(path).lora_a"] = spectral.loraA
            out["\(path).lora_b"] = spectral.loraB
            ranks[path] = perLayerRanks[path] ?? spectral.loraA.dim(1)
            scales[path] = perLayerScales[path] ?? spectral.adapterScale
            if let mag = spectral.doraMagnitude {
                out["\(path).m"] = mag
            }
        }
        return (out, ranks, scales)
    }

    public static func saveCompensatedAdapter(
        configuration: LoRAConfiguration,
        initMethod: AdapterInitMethod,
        model: Module,
        to directory: URL
    ) throws {
        try saveAdapter(
            configuration: configuration,
            model: model,
            options: SpectralSaveOptions(initMethod: initMethod),
            to: directory
        )
    }

    static func saveAdapter(
        configuration: LoRAConfiguration,
        model: Module,
        options: SpectralSaveOptions,
        to directory: URL
    ) throws {
        options.warnIfLargeCompensated(configuration: configuration, model: model)
        let exported: (arrays: [String: MLXArray], ranks: [String: Int], scales: [String: Float]) = switch options.exportMode {
        case .compensated:
            compensatedLoRAParameters(in: model, perLayerScales: options.perLayerScales)
        case .svdCompressed:
            svdCompressedParameters(in: model, perLayerRanks: options.perLayerRanks, perLayerScales: options.perLayerScales)
        case .residualBase:
            rawSpectralParameters(in: model, perLayerRanks: options.perLayerRanks, perLayerScales: options.perLayerScales)
        }
        let effectiveRank = options.exportMode == .compensated && options.initMethod.modifiesBaseWeight
            ? configuration.loraParameters.rank * 2
            : configuration.loraParameters.rank
        let outConfig = LoRAConfiguration(
            numLayers: configuration.numLayers,
            fineTuneType: configuration.fineTuneType,
            loraParameters: .init(
                rank: effectiveRank,
                scale: configuration.loraParameters.scale,
                dropout: configuration.loraParameters.dropout,
                keys: configuration.loraParameters.keys
            )
        )
        try withTaskCancellationShield {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            let metadata = options.configJSON(configuration: outConfig, ranks: exported.ranks, scales: exported.scales)
            let configData = try JSONSerialization.data(withJSONObject: metadata, options: [.prettyPrinted, .sortedKeys])
            try configData.write(to: directory.appending(component: "adapter_config.json"))
            try MLX.save(arrays: exported.arrays, url: directory.appending(component: "adapters.safetensors"))
            if options.exportMode == .residualBase {
                try ResidualBaseWriter.write(
                    from: options.sourceModelDirectory,
                    model: model,
                    initMethod: options.initMethod,
                    rank: configuration.loraParameters.rank,
                    to: directory.appending(component: "residual_base")
                )
            }
        }
    }
}

extension SpectralSaveOptions {
    func warnIfLargeCompensated(configuration: LoRAConfiguration, model: Module) {
        guard exportMode == .compensated, initMethod.modifiesBaseWeight else { return }
        let hasQuantized = model.namedModules().contains { $0.1 is SpectralLoRAAdapterLayer && $0.1 is QuantizedLinear }
        guard configuration.loraParameters.rank > 32 || hasQuantized else { return }
        BasaltLogger(module: "SpectralLoRA").warn(
            "spectral-export=compensated doubles rank to \(configuration.loraParameters.rank * 2) and retains residual quantization noise; prefer --spectral-export svd-compressed, --spectral-export residual-base, or basalt models convert for deployment"
        )
    }

    func configJSON(
        configuration: LoRAConfiguration,
        ranks: [String: Int],
        scales: [String: Float]
    ) -> [String: Any] {
        var json: [String: Any] = [
            "num_layers": configuration.numLayers,
            "fine_tune_type": configuration.fineTuneType.rawValue,
            "lora_parameters": [
                "rank": configuration.loraParameters.rank,
                "scale": configuration.loraParameters.scale,
                "dropout": configuration.loraParameters.dropout,
                "keys": configuration.loraParameters.keys ?? [],
            ] as [String: Any],
            "init_lora_weights": initMethod.rawValue,
            "spectral_export_mode": exportMode.rawValue,
        ]
        if exportMode == .compensated {
            json["basalt_compensated"] = true
        }
        let isHetero = Set(ranks.values).count > 1 || Set(scales.values).count > 1
        if isHetero {
            json["per_layer_ranks"] = ranks
            json["per_layer_scales"] = scales.mapValues(Double.init)
        }
        return json
    }
}

private enum ResidualBaseWriter {
    static func write(
        from sourceDirectory: URL?,
        model: Module,
        initMethod: AdapterInitMethod,
        rank: Int,
        to destination: URL
    ) throws {
        guard let sourceDirectory else {
            throw BasaltError.invalidRequestStructure(details: "spectral-export residual-base requires a local source model directory")
        }
        let srcStd = sourceDirectory.standardizedFileURL
        let dstStd = destination.standardizedFileURL
        guard srcStd != dstStd else {
            throw BasaltError.invalidRequestStructure(details: "spectral-export residual-base refuses to overwrite the source model directory")
        }
        let fm = FileManager.default
        if fm.fileExists(atPath: dstStd.path) {
            try fm.removeItem(at: dstStd)
        }
        try fm.createDirectory(at: dstStd, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        try copySupportFiles(from: srcStd, to: dstStd)
        try patchConfig(from: srcStd, to: dstStd, initMethod: initMethod, rank: rank)
        let replacements = collectResidualTensors(in: model)
        try writeShards(from: srcStd, to: dstStd, replacements: replacements)
    }

    private static func copySupportFiles(from source: URL, to destination: URL) throws {
        let fm = FileManager.default
        let items = try fm.contentsOfDirectory(at: source, includingPropertiesForKeys: nil)
        for item in items {
            let name = item.lastPathComponent
            if name.hasSuffix(".safetensors") || name == "model.safetensors.index.json" || name == "config.json" {
                continue
            }
            let resolved = item.resolvingSymlinksInPath()
            guard fm.fileExists(atPath: resolved.path) else { continue }
            let target = destination.appending(component: name)
            try fm.copyItem(at: resolved, to: target)
        }
    }

    private static func patchConfig(from source: URL, to destination: URL, initMethod: AdapterInitMethod, rank: Int) throws {
        let srcConfig = source.appending(component: "config.json")
        guard FileManager.default.fileExists(atPath: srcConfig.path) else { return }
        let data = try Data(contentsOf: srcConfig)
        guard var json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            try data.write(to: destination.appending(component: "config.json"))
            return
        }
        json["quant_aligned_init"] = ["method": initMethod.rawValue, "rank": rank] as [String: Any]
        let out = try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
        try out.write(to: destination.appending(component: "config.json"))
    }

    private static func collectResidualTensors(in model: Module) -> [String: MLXArray] {
        var tensors: [String: MLXArray] = [:]
        for (path, module) in model.namedModules() {
            guard module is SpectralLoRAAdapterLayer else { continue }
            if let q = module as? QuantizedLinear {
                tensors["\(path).weight"] = q.weight
                tensors["\(path).scales"] = q.scales
                if let biases = q.biases { tensors["\(path).biases"] = biases }
                if let globalScale = q.globalScale { tensors["\(path).global_scale"] = globalScale }
                if let bias = q.bias { tensors["\(path).bias"] = bias }
            } else if let linear = module as? Linear {
                tensors["\(path).weight"] = linear.weight
                if let bias = linear.bias { tensors["\(path).bias"] = bias }
            }
        }
        return tensors
    }

    private static func writeShards(
        from source: URL,
        to destination: URL,
        replacements: [String: MLXArray]
    ) throws {
        let shardFiles = try discoverShards(in: source)
        var writer = ShardWriter(directory: destination, maxBytes: 4 * 1024 * 1024 * 1024, metadata: ["format": "mlx"])
        var consumed = Set<String>()
        for shard in shardFiles {
            let loaded = try loadArrays(url: shard)
            var out: [String: MLXArray] = [:]
            out.reserveCapacity(loaded.count)
            for (key, value) in loaded {
                if let replacement = replacements[key] {
                    out[key] = replacement
                    consumed.insert(key)
                } else {
                    out[key] = value
                }
            }
            try writer.add(out)
        }
        let remaining = replacements.filter { !consumed.contains($0.key) }
        if !remaining.isEmpty {
            try writer.add(remaining)
        }
        _ = try writer.finish()
    }

    private static func discoverShards(in source: URL) throws -> [URL] {
        let items = try FileManager.default.contentsOfDirectory(at: source, includingPropertiesForKeys: nil)
        return items.filter { $0.pathExtension == "safetensors" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }
}

extension PEFTBaseContext {
    func basaltSpectralResidualRefusal(at directory: URL) -> String? {
        let cfgURL = directory.appending(component: "adapter_config.json")
        guard let data = try? Data(contentsOf: cfgURL),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        return basaltSpectralResidualRefusal(in: json)
    }

    func basaltSpectralResidualRefusal(in json: [String: Any]?) -> String? {
        guard let json else { return nil }
        let mode = json["spectral_export_mode"] as? String
        let initRaw = json["init_lora_weights"] as? String
        let compensated = (json["basalt_compensated"] as? Bool) ?? false
        let servesOnUnmodifiedBase = compensated || mode == SpectralExportMode.svdCompressed.rawValue
        let isResidual = mode == SpectralExportMode.residualBase.rawValue
            || (!servesOnUnmodifiedBase && initRaw.flatMap(AdapterInitMethod.init(rawValue:))?.modifiesBaseWeight == true)
        guard isResidual, !allowsResidualInit else { return nil }
        return "adapter uses residual-base spectral init (\(initRaw ?? mode ?? "residual-base")); pass its residual_base model directory or --assume-residual-base"
    }
}

