import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension GSQRCOConverter {
    package static func convertFixedGGUFDirectory(
        source: URL,
        output: URL,
        type: GGMLType = .q2_0,
        onStep: (@Sendable (String) -> Void)? = nil
    ) async throws -> (shards: Int, bytesAfter: Int) {
        guard GSQRCOBlockEncoder.supports(type) else {
            throw BasaltError.invalidRequestStructure(details: "GGUF target \(type.name) is not supported for encoding")
        }
        try QTIPNativeLoader.validateOutput(source: source, output: output)
        let engine = MLXInferenceEngine(.conversion)
        defer { await withTaskCancellationShield { await engine.unload(); Memory.clearCache() } }
        try await engine.load(modelPath: source.path)
        guard let container = await engine.container else { throw BasaltError.modelNotLoaded }
        do {
            return try await container.perform { ctx in
                try quantizeFixedGGUF(ctx.model, type: type, onStep: onStep)
                let written = try writeGSQDirectory(model: ctx.model as Module, source: source, output: output)
                return (written.shards, written.bytes)
            }
        } catch {
            try? FileManager.default.removeItem(at: output)
            throw error
        }
    }

    package static func quantizeFixedGGUF(
        _ model: any LanguageModel,
        type: GGMLType,
        onStep: ((String) -> Void)? = nil
    ) throws {
        let root = model as Module
        root.train(false)
        let blockElements = type.block.elements
        var updates: [(String, Module)] = []
        for (path, mod) in root.namedModules() {
            guard PVTuner.textBlockIndex(path) != nil,
                  !path.contains("router"),
                  !path.hasSuffix("in_proj_a"),
                  !path.hasSuffix("in_proj_b") else { continue }
            if let sw = mod as? SwitchLinear, switchInputDims(sw)?.isMultiple(of: blockElements) == true {
                let packedMod = try encodeSwitchLinear(sw, type: type)
                updates.append((path, packedMod))
            } else if !(mod is SwitchLinear), let info = linearGeometry(mod),
                      !info.hasBias, info.inp.isMultiple(of: blockElements), info.out >= 16 {
                let (dense, _) = QTIPQuantizer.extractDenseWeight(mod)
                let flat = dense.asType(.float32).reshaped(info.out * info.inp)
                eval(flat)
                let bytes = GSQRCOBlockEncoder.encodeMatrix(
                    flat.asArray(Float.self), rows: info.out, columns: info.inp, type: type)
                let packed = MLXArray(bytes, [info.out, bytes.count / info.out])
                let gLayer = GGUFLinear(type: type, outputs: info.out, inputs: info.inp)
                try gLayer.update(parameters: ModuleParameters.unflattened(["weight": packed]), verify: .all)
                eval(gLayer)
                updates.append((path, gLayer))
            }
        }
        FlintModel.applyLeafModuleUpdates(updates, in: root)
        MLXInferenceEngine.settle(root)
        Memory.clearCache()
        onStep?("\(type.name) encoded \(updates.count) layer(s)")
    }

    private static func switchInputDims(_ sw: SwitchLinear) -> Int? {
        let params = Dictionary(uniqueKeysWithValues: sw.parameters().flattened())
        guard let w = params["weight"], w.ndim == 3 else { return nil }
        return (sw as? QuantizedSwitchLinear).map { w.dim(2) * 32 / $0.bits } ?? w.dim(2)
    }

    private static func encodeSwitchLinear(_ sw: SwitchLinear, type: GGMLType) throws -> GSQRCOSwitchLinear {
        let params = Dictionary(uniqueKeysWithValues: sw.parameters().flattened())
        let dense: MLXArray
        if let qsw = sw as? QuantizedSwitchLinear,
           let w = params["weight"], let s = params["scales"] {
            dense = UniversalSourceReader.dequantizeWithGlobalScale(
                w,
                scales: s,
                biases: params["biases"],
                globalScale: qsw.globalScale ?? params["global_scale"],
                quantization: BaseConfiguration.Quantization(groupSize: qsw.groupSize, bits: qsw.bits, mode: qsw.mode),
                dtype: .float32
            )
        } else if let w = params["weight"] {
            dense = w
        } else {
            throw BasaltError.invalidRequestStructure(details: "SwitchLinear missing weight parameter")
        }
        let replaced = try GSQRCOSwitchLinear(denseWeights: dense, bias: params["bias"], type: type)
        eval(replaced)
        return replaced
    }
}
