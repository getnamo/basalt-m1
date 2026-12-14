import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum StaticW4A8Calibrator {
    private final class ActScaleObserver: Linear {
        let base: QuantizedLinear
        let granularity: QATActivationGranularity
        let groupSize: Int
        var maxAbs: MLXArray?

        init(base: QuantizedLinear, granularity: QATActivationGranularity, groupSize: Int) {
            self.base = base
            self.granularity = granularity
            self.groupSize = groupSize
            super.init(weight: MLXArray.zeros([1, 1], dtype: .bfloat16), bias: nil)
            freeze()
            train(false)
        }

        override func callAsFunction(_ x: MLXArray) -> MLXArray {
            if x.size > 0, x.ndim >= 1 {
                let absX = abs(x.asType(.float32))
                let batchMax: MLXArray
                switch granularity {
                case .perTensor:
                    batchMax = absX.max().reshaped(1)
                case .perChannel:
                    let axes = Array(0 ..< max(0, absX.ndim - 1))
                    batchMax = axes.isEmpty ? absX : absX.max(axes: axes)
                case .perGroup:
                    let k = absX.dim(-1)
                    let grouped = absX.reshaped(-1, k / groupSize, groupSize)
                    batchMax = grouped.max(axes: [0, 2])
                }
                let next = maxAbs.map { maximum($0, batchMax) } ?? batchMax
                eval(next)
                maxAbs = next
            }
            return base(x)
        }

        func calibratedScales() throws(BasaltError) -> MLXArray {
            let floor = MLXArray(Float(1e-6))
            let peak = maxAbs ?? MLXArray.full(defaultShape, values: MLXArray(Float(448.0e-6)), dtype: .float32)
            let scales = maximum(peak / Float(448.0), floor).asType(.float32)
            eval(scales)
            let spec = QATStaticActivationSpec(granularity: granularity, groupSize: groupSize, activationBits: 8)
            try spec.validateShape(scales.shape, inputs: base.shape.1)
            return scales
        }

        private var defaultShape: [Int] {
            switch granularity {
            case .perTensor: [1]
            case .perChannel: [base.shape.1]
            case .perGroup: [max(1, base.shape.1 / groupSize)]
            }
        }
    }

    @discardableResult
    package static func calibrateAndExport(
        model: any LanguageModel,
        tokenBatches: [MLXArray],
        granularity: QATActivationGranularity = .perChannel,
        groupSize: Int = 32,
        into directory: URL
    ) throws -> Int {
        guard !tokenBatches.isEmpty else { return 0 }
        try QATStaticActivationSpec(granularity: granularity, groupSize: groupSize, activationBits: 8).validate()
        let root = model as Module
        let observers = attachObservers(to: root, granularity: granularity, groupSize: groupSize)
        guard !observers.isEmpty else { return 0 }
        var restored = false
        defer {
            if !restored {
                let rollback = observers.map { ($0.path, $0.observer.base as Module) }
                FlintModel.applyLeafModuleUpdates(rollback, in: root)
            }
        }
        for tokens in tokenBatches {
            let output = model(LMInput.Text(tokens: tokens), cache: nil, state: nil)
            eval(output.logits)
        }
        var calibrated: [(path: String, layer: StaticW4A8Linear, scales: MLXArray)] = []
        var replacement: [(String, Module)] = []
        for entry in observers {
            let sc = try entry.observer.calibratedScales()
            let layer = StaticW4A8Linear(replacing: entry.observer.base, actScales: sc)
            calibrated.append((entry.path, layer, sc))
            replacement.append((entry.path, layer))
        }
        FlintModel.applyLeafModuleUpdates(replacement, in: root)
        restored = true
        eval(calibrated.map(\.scales))
        let scaleMap = Dictionary(uniqueKeysWithValues: calibrated.map { ($0.path, $0.scales) })
        let written = try writeActScaleTensors(scaleMap, into: directory)
        if written > 0 {
            let manifest = StaticW4A8NativeLoader.Manifest(granularity: granularity, groupSize: groupSize, activationBits: 8)
            try writeManifest(manifest, into: directory)
        }
        return written
    }

    private static func attachObservers(
        to root: Module,
        granularity: QATActivationGranularity,
        groupSize: Int
    ) -> [(path: String, observer: ActScaleObserver)] {
        var wrapped: [(String, ActScaleObserver)] = []
        var updates: [(String, Module)] = []
        for (path, mod) in root.leafModules().flattened() {
            guard type(of: mod) == QuantizedLinear.self || mod is SmallMQuantizedLinear,
                  !MACaQRefiner.isExcludedTargetPath(path),
                  let ql = mod as? QuantizedLinear,
                  ql.mode == .affine,
                  StaticW4A8Matmul.supportedBits.contains(ql.bits),
                  StaticW4A8Matmul.supportedGroups.contains(ql.groupSize) else {
                continue
            }
            if granularity == .perGroup, !ql.shape.1.isMultiple(of: groupSize) { continue }
            let observer = ActScaleObserver(base: ql, granularity: granularity, groupSize: groupSize)
            wrapped.append((path, observer))
            updates.append((path, observer))
        }
        FlintModel.applyLeafModuleUpdates(updates, in: root)
        return wrapped
    }

    package static func writeActScaleTensors(
        _ scalesByModulePath: [String: MLXArray],
        into directory: URL
    ) throws -> Int {
        guard !scalesByModulePath.isEmpty else { return 0 }
        let fm = FileManager.default
        let shardFiles = try fm.contentsOfDirectory(atPath: directory.path)
            .filter { $0.lowercased().hasSuffix(".safetensors") && !$0.hasPrefix(".") }
            .sorted()
            .map { directory.appending(component: $0) }
        var addedToIndex: [String: String] = [:]
        var remaining = scalesByModulePath
        var written = 0
        for shardURL in shardFiles {
            var arrays = try loadArrays(url: shardURL)
            var changed = false
            for (path, tensor) in remaining {
                let key = resolvedActScaleKey(modulePath: path, shardArrays: arrays)
                guard let key else { continue }
                arrays[key] = tensor
                addedToIndex[key] = shardURL.lastPathComponent
                remaining.removeValue(forKey: path)
                written += 1
                changed = true
            }
            guard changed else { continue }
            eval(Array(arrays.values))
            let tempURL = directory.appending(component: ".\(shardURL.lastPathComponent).w4a8.safetensors")
            try? fm.removeItem(at: tempURL)
            try save(arrays: arrays, metadata: ["format": "mlx"], url: tempURL)
            _ = try fm.replaceItemAt(shardURL, withItemAt: tempURL)
            Memory.clearCache()
        }
        try updateIndexIfPresent(addedToIndex, in: directory)
        return written
    }

    private static func resolvedActScaleKey(modulePath: String, shardArrays: [String: MLXArray]) -> String? {
        for candidate in [modulePath, "language_model.\(modulePath)"] {
            if shardArrays["\(candidate).weight"] != nil || shardArrays["\(candidate).act_scales"] != nil {
                return "\(candidate).act_scales"
            }
        }
        if modulePath.hasPrefix("language_model.") {
            let stripped = String(modulePath.dropFirst("language_model.".count))
            if shardArrays["\(stripped).weight"] != nil || shardArrays["\(stripped).act_scales"] != nil {
                return "\(stripped).act_scales"
            }
        }
        return nil
    }

    private static func updateIndexIfPresent(_ additions: [String: String], in directory: URL) throws {
        guard !additions.isEmpty else { return }
        let indexURL = directory.appending(component: "model.safetensors.index.json")
        guard let raw = try? Data(contentsOf: indexURL),
              var json = try? JSONSerialization.jsonObject(with: raw) as? [String: Any],
              var weightMap = json["weight_map"] as? [String: String] else {
            return
        }
        for (k, v) in additions { weightMap[k] = v }
        json["weight_map"] = weightMap
        let encoded = try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
        let tmp = directory.appending(component: ".index.w4a8.tmp.json")
        defer { try? FileManager.default.removeItem(at: tmp) }
        try encoded.write(to: tmp, options: .atomic)
        _ = try FileManager.default.replaceItemAt(indexURL, withItemAt: tmp)
    }

    package static func writeManifest(_ manifest: StaticW4A8NativeLoader.Manifest, into directory: URL) throws {
        let cfgURL = directory.appending(component: "config.json")
        guard let raw = try? Data(contentsOf: cfgURL),
              var json = try? JSONSerialization.jsonObject(with: raw) as? [String: Any] else {
            return
        }
        let encodedManifest = try JSONEncoder().encode(manifest)
        json[StaticW4A8NativeLoader.configKey] = try JSONSerialization.jsonObject(with: encodedManifest)
        let encoded = try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
        let tmp = directory.appending(component: ".config.w4a8.tmp.json")
        defer { try? FileManager.default.removeItem(at: tmp) }
        try encoded.write(to: tmp, options: .atomic)
        _ = try FileManager.default.replaceItemAt(cfgURL, withItemAt: tmp)
    }
}
