import BasaltCore
import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class Edge0ExpertPoolReader {
    public let geometry: Edge0ExpertPoolGeometry
    public let fileURL: URL
    private var fd: OwnedFileDescriptor?

    public init(url: URL, geometry: Edge0ExpertPoolGeometry, bypassOSPageCache: Bool = true) throws(BasaltError) {
        self.fileURL = url
        self.geometry = geometry
        self.fd = try OwnedFileDescriptor(opening: url, noCache: bypassOSPageCache)
    }

    public func close() {
        fd.take()?.close()
    }

    public func readExpertRecord(layer: Int, expert: Int) throws(BasaltError) -> Data {
        try readExpertRecords(layer: layer, experts: [expert])
    }

    public func readExpertRecords(layer: Int, experts: [Int]) throws(BasaltError) -> Data {
        guard let descriptor = fd?.descriptor else {
            throw .inferenceError("edge0 experts.bin reader is closed")
        }
        guard !experts.isEmpty else { return Data() }
        let stride = geometry.recordBytes
        var buffer = Data(count: experts.count * stride)
        var offsets: [Int64] = []
        offsets.reserveCapacity(experts.count)
        for expert in experts {
            guard let off = geometry.recordOffset(layer: layer, expert: expert) else {
                throw .inferenceError("edge0 experts.bin out-of-range (layer=\(layer), expert=\(expert))")
            }
            offsets.append(off)
        }
        buffer.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            var requests: [ExpertReader.Request] = []
            requests.reserveCapacity(offsets.count)
            for (index, off) in offsets.enumerated() {
                requests.append(ExpertReader.Request(
                    descriptor: descriptor,
                    offset: off,
                    destination: base + index * stride,
                    count: stride
                ))
            }
            ExpertReader.read(requests)
        }
        return buffer
    }

    public func splitExperts(
        from records: Data,
        count: Int
    ) throws(BasaltError) -> (gate: MLXArray, up: MLXArray, down: MLXArray) {
        let stride = geometry.recordBytes
        guard count > 0, records.count == count * stride else {
            throw .inferenceError("edge0 experts.bin record buffer size mismatch: got \(records.count), expected \(count * stride)")
        }
        let guRowBytes = (geometry.latentSize / GGMLType.q3K.block.elements) * GGMLType.q3K.block.bytes
        let downRowBytes = (geometry.moeIntermediateSize / GGMLType.iq4NL.block.elements) * GGMLType.iq4NL.block.bytes
        var gateBytes = Data(capacity: count * geometry.gateBytes)
        var upBytes = Data(capacity: count * geometry.upBytes)
        var downBytes = Data(capacity: count * geometry.downBytes)
        for index in 0 ..< count {
            let base = index * stride
            gateBytes.append(records[(base + geometry.gateRangeInRecord.lowerBound) ..< (base + geometry.gateRangeInRecord.upperBound)])
            upBytes.append(records[(base + geometry.upRangeInRecord.lowerBound) ..< (base + geometry.upRangeInRecord.upperBound)])
            downBytes.append(records[(base + geometry.downRangeInRecord.lowerBound) ..< (base + geometry.downRangeInRecord.upperBound)])
        }
        return (
            gate: MLXArray(gateBytes, [count, geometry.moeIntermediateSize, guRowBytes], dtype: .uint8),
            up: MLXArray(upBytes, [count, geometry.moeIntermediateSize, guRowBytes], dtype: .uint8),
            down: MLXArray(downBytes, [count, geometry.latentSize, downRowBytes], dtype: .uint8)
        )
    }
}

package final class Edge0StreamedSwitchMLP: GroupLatentSwitchMLP, UntracedModule {
    private let reader: Edge0ExpertPoolReader
    private let layerIndex: Int
    private let gateSpec: GSQRCOSwitchSpec
    private let upSpec: GSQRCOSwitchSpec
    private let downSpec: GSQRCOSwitchSpec

    package init(reader: Edge0ExpertPoolReader, layerIndex: Int) throws(BasaltError) {
        self.reader = reader
        self.layerIndex = layerIndex
        let g = reader.geometry
        self.gateSpec = try GSQRCOSwitchSpec(numExperts: g.expertsPerLayer, outputDims: g.moeIntermediateSize, inputDims: g.latentSize, type: .q3K)
        self.upSpec = try GSQRCOSwitchSpec(numExperts: g.expertsPerLayer, outputDims: g.moeIntermediateSize, inputDims: g.latentSize, type: .q3K)
        self.downSpec = try GSQRCOSwitchSpec(numExperts: g.expertsPerLayer, outputDims: g.latentSize, inputDims: g.moeIntermediateSize, type: .iq4NL)
        super.init(inputDims: g.latentSize, hiddenDims: g.moeIntermediateSize, numExperts: g.expertsPerLayer, bias: false)
        freeze()
    }

    public override func callAsFunction(
        _ zIn: MLXArray,
        _ indices: MLXArray,
        sortedIndices: Bool = false
    ) -> MLXArray {
        if indices.size == 0 {
            return MLXArray.zeros(indices.shape + [reader.geometry.latentSize], dtype: zIn.dtype)
        }
        let flat = indices.flattened().asType(.int32)
        eval(flat)
        let routed = flat.asArray(Int32.self).map(Int.init)
        let unique = Array(Set(routed)).sorted()
        var remap: [Int: Int32] = [:]
        remap.reserveCapacity(unique.count)
        for (slot, expert) in unique.enumerated() {
            remap[expert] = Int32(slot)
        }
        let localIndices = MLXArray(routed.map { remap[$0] ?? 0 }, indices.shape)
        do {
            let raw = try reader.readExpertRecords(layer: layerIndex, experts: unique)
            let packed = try reader.splitExperts(from: raw, count: unique.count)
            let localGate = try GSQRCOSwitchSpec(numExperts: unique.count, outputDims: gateSpec.outputDims, inputDims: gateSpec.inputDims, type: .q3K)
            let localUp = try GSQRCOSwitchSpec(numExperts: unique.count, outputDims: upSpec.outputDims, inputDims: upSpec.inputDims, type: .q3K)
            let localDown = try GSQRCOSwitchSpec(numExperts: unique.count, outputDims: downSpec.outputDims, inputDims: downSpec.inputDims, type: .iq4NL)
            let gateOut = GSQRCOExpertMetal.gatherMatmul(zIn, packed: packed.gate, indices: localIndices, spec: localGate)
            let upOut = GSQRCOExpertMetal.gatherMatmul(zIn, packed: packed.up, indices: localIndices, spec: localUp)
            let mid = MLXNN.silu(gateOut) * upOut
            return GSQRCOExpertMetal.gatherMatmul(mid, packed: packed.down, indices: localIndices, spec: localDown).squeezed(axis: -2)
        } catch {
            BasaltLogger(module: "Edge0PackReader").error(
                "Edge0StreamedSwitchMLP layer \(layerIndex) read failed: \(error.localizedDescription)"
            )
            preconditionFailure("Edge0StreamedSwitchMLP layer \(layerIndex) read failed: \(error)")
        }
    }
}

public struct Edge0PackReader {
    public let directory: URL
    public let manifest: Edge0PackManifest
    public let expertPool: Edge0ExpertPoolReader

    public init(directory: URL, validateOptionalSizes: Bool = true) throws(BasaltError) {
        let resolvedManifest: Edge0PackManifest
        do {
            resolvedManifest = try Edge0PackManifest.load(directory: directory, validateOptionalSizes: validateOptionalSizes)
        } catch {
            throw .modelConfigurationInvalid(path: directory.path, reason: error.localizedDescription)
        }
        self.directory = directory
        self.manifest = resolvedManifest
        self.expertPool = try Edge0ExpertPoolReader(
            url: directory.appending(component: "experts.bin"),
            geometry: Edge0ExpertPoolGeometry(manifest: resolvedManifest)
        )
    }

    public func close() {
        expertPool.close()
    }

    public func loadLabels() throws(BasaltError) -> [[Int32]] {
        let url = directory.appending(component: "labels.bin")
        let data = try readFile(url)
        do {
            return try Edge0LabelsFormat.parse(
                data,
                numLayers: manifest.numLayers,
                expertsPerLayer: manifest.expertsPerLayer,
                numGroups: manifest.numGroups
            )
        } catch {
            throw .weightsCorrupted(path: url.path, reason: error.localizedDescription)
        }
    }

    public func loadLatentDense(layer: Int, dtype: DType = .float32) throws(BasaltError) -> (down: MLXArray, up: MLXArray) {
        let name = manifest.latentDenseFormat == 4 ? "latent_dense_q4.bin" : "latent_dense_q8.bin"
        let url = directory.appending(component: name)
        let data = try readFile(url)
        let geom = Edge0LatentDenseFormat.Geometry(manifest: manifest)
        let decoded: (down: [Float], up: [Float])
        do {
            decoded = try Edge0LatentDenseFormat.decodeLayer(data, layer: layer, geometry: geom)
        } catch {
            throw .weightsCorrupted(path: url.path, reason: error.localizedDescription)
        }
        let dArr = MLXArray(decoded.down, [manifest.numGroups, manifest.latentSize, manifest.hiddenSize])
        let uArr = MLXArray(decoded.up, [manifest.numGroups, manifest.hiddenSize, manifest.latentSize])
        return dtype == .float32 ? (dArr, uArr) : (dArr.asType(dtype), uArr.asType(dtype))
    }

    public func loadColumnScales(layer: Int) throws(BasaltError) -> MLXArray? {
        let url = directory.appending(component: "scales").appending(component: "l\(layer).f32")
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let data = try readFile(url)
        do {
            let scales = try Edge0ColumnScaleFormat.parse(data, latentSize: manifest.latentSize, fileName: url.lastPathComponent)
            return MLXArray(scales, [manifest.latentSize])
        } catch {
            throw .weightsCorrupted(path: url.path, reason: error.localizedDescription)
        }
    }

    public func loadRoutingProfile() throws(BasaltError) -> (slots: Int, profile: ExpertRoutingProfile)? {
        let url = directory.appending(component: "profile.bin")
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let data = try readFile(url)
        do {
            return try Edge0RoutingProfileFormat.parse(
                data,
                expectedLayers: manifest.numLayers,
                expectedExperts: manifest.expertsPerLayer,
                modelId: manifest.modelName
            )
        } catch {
            throw .weightsCorrupted(path: url.path, reason: error.localizedDescription)
        }
    }

    public func loadSkeletonWeights(dtype: DType = .float32) throws(BasaltError) -> [String: MLXArray] {
        let url = directory.appending(component: "model-skeleton.gguf")
        let file = try GGUFFile(url: url)
        let layout = GGUFQwen4ExpLayout()
        var mapped: [String: MLXArray] = [:]
        for tensor in file.tensors {
            guard let plan = layout.plan(tensor) else { continue }
            let targetShape = tensor.dims.count == 1 ? [tensor.count] : Array(tensor.dims.reversed())
            var arr = MLXArray(file.floats(tensor), targetShape)
            switch plan.transform {
            case .logOfNegated:
                arr = log(-arr)
            case .convChannels(let from):
                let head = arr[..<from]
                let tail = arr[from...]
                arr = (from == 0 ? tail : concatenated([head, tail], axis: 0)).expandedDimensions(axis: -1)
            case .none, .subtractOne, .vHeadRows, .vHeadColumns:
                break
            }
            if arr.ndim == 1, plan.target.hasSuffix(".mlp.shared_expert_gate.weight") {
                arr = arr.expandedDimensions(axis: 0)
            }
            mapped[plan.target] = dtype == .float32 ? arr : arr.asType(dtype)
        }
        return mapped
    }

    public func openPLERowStore(config: NGramRowStoreConfig = NGramRowStoreConfig()) throws(BasaltError) -> NGramRowStore {
        try NGramRowStore(pleGGUF: directory.appending(component: "ple-fp8.gguf"), config: config)
    }

    package func install(
        into model: Qwen4ExpModel,
        mode: ExpertArenaPlan.Mode = .streaming,
        dtype: DType = .float32
    ) throws(BasaltError) {
        let skeleton = try loadSkeletonWeights(dtype: dtype)
        if !skeleton.isEmpty {
            model.update(parameters: ModuleParameters.unflattened(skeleton))
        }
        let labels = try loadLabels()
        for layerIdx in 0 ..< min(manifest.numLayers, model.model.layers.count) {
            guard let mixer = model.model.layers[layerIdx].mlp as? GroupLatentMoEMixer else { continue }
            let du = try loadLatentDense(layer: layerIdx, dtype: dtype)
            var params: [(String, MLXArray)] = [
                ("down_proj_groups", du.down),
                ("up_proj_groups", du.up),
                ("labels", MLXArray(labels[layerIdx])),
            ]
            if let colScale = try loadColumnScales(layer: layerIdx) {
                params.append(("col_scale", colScale))
            }
            mixer.update(parameters: ModuleParameters.unflattened(params))
            if mode == .streaming {
                let streamed = try Edge0StreamedSwitchMLP(reader: expertPool, layerIndex: layerIdx)
                mixer.update(modules: ModuleChildren.unflattened([("switch_mlp", streamed)]))
            } else {
                let allRecords = try expertPool.readExpertRecords(layer: layerIdx, experts: Array(0 ..< manifest.expertsPerLayer))
                let packed = try expertPool.splitExperts(from: allRecords, count: manifest.expertsPerLayer)
                let g = expertPool.geometry
                let gateSpec = try GSQRCOSwitchSpec(numExperts: g.expertsPerLayer, outputDims: g.moeIntermediateSize, inputDims: g.latentSize, type: .q3K)
                let upSpec = try GSQRCOSwitchSpec(numExperts: g.expertsPerLayer, outputDims: g.moeIntermediateSize, inputDims: g.latentSize, type: .q3K)
                let downSpec = try GSQRCOSwitchSpec(numExperts: g.expertsPerLayer, outputDims: g.latentSize, inputDims: g.moeIntermediateSize, type: .iq4NL)
                let gateProj = try GSQRCOSwitchLinear(spec: gateSpec, packedWeight: packed.gate)
                let upProj = try GSQRCOSwitchLinear(spec: upSpec, packedWeight: packed.up)
                let downProj = try GSQRCOSwitchLinear(spec: downSpec, packedWeight: packed.down)
                mixer.switchMLP.update(modules: ModuleChildren.unflattened([
                    ("gate_proj", gateProj),
                    ("up_proj", upProj),
                    ("down_proj", downProj),
                ]))
            }
        }
        model.invalidateCompiledTraces()
    }

    private func readFile(_ url: URL) throws(BasaltError) -> Data {
        do {
            return try Data(contentsOf: url, options: .alwaysMapped)
        } catch {
            throw .weightsCorrupted(path: url.path, reason: error.localizedDescription)
        }
    }
}
