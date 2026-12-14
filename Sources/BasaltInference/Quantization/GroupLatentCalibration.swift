import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct SwitchLinearReader {
    package static let nvfp4ScaleDivisor: Float = 448.0 * 6.0

    package let numExperts: Int
    package let outputDims: Int
    package let inputDims: Int
    package let exactByteSize: Int64
    let weight: MLXArray?
    let scales: MLXArray?
    let biases: MLXArray?
    let globalScale: MLXArray?
    let bias: MLXArray?
    let streamed: StreamedSwitchLinear?
    let groupSize: Int
    let bits: Int
    let mode: QuantizationMode
    let isQuantized: Bool

    package init?(module: Module) {
        if let streamedModule = module as? StreamedSwitchLinear {
            let layout = streamedModule.store.layouts[streamedModule.module]
            let dims = layout.dimensions
            self.numExperts = layout.numExperts
            self.outputDims = dims.output
            self.inputDims = dims.input
            let globalScaleBytes = Int64((layout.globalScales?.count ?? 0) * MemoryLayout<Float>.stride)
            self.exactByteSize = layout.totalBytes.rawValue + globalScaleBytes
            self.streamed = streamedModule
            (self.weight, self.scales, self.biases, self.globalScale) = (nil, nil, nil, nil)
            self.bias = streamedModule.store.readBias(module: streamedModule.module)
            if let q = layout.quantization {
                (self.groupSize, self.bits, self.mode, self.isQuantized) = (q.groupSize, q.bits, q.mode, true)
            } else {
                (self.groupSize, self.bits, self.mode, self.isQuantized) = (0, 0, .affine, false)
            }
            return
        }
        guard module is SwitchLinear else { return nil }
        let params = Dictionary(uniqueKeysWithValues: module.parameters().flattened())
        guard let weight = params["weight"], weight.ndim == 3 else { return nil }
        self.streamed = nil
        (self.numExperts, self.outputDims, self.weight, self.bias) = (weight.dim(0), weight.dim(1), weight, params["bias"])
        if let quantized = module as? QuantizedSwitchLinear, let scales = params["scales"] {
            let biases = params["biases"]
            let gs = quantized.globalScale ?? params["global_scale"]
            (self.scales, self.biases, self.globalScale) = (scales, biases, gs)
            (self.groupSize, self.bits, self.mode, self.isQuantized) = (quantized.groupSize, quantized.bits, quantized.mode, true)
            self.inputDims = scales.dim(2) * quantized.groupSize
            self.exactByteSize = Int64(weight.nbytes + scales.nbytes + (biases?.nbytes ?? 0) + (gs?.nbytes ?? 0) + (bias?.nbytes ?? 0))
        } else {
            guard type(of: module) == SwitchLinear.self, weight.dtype.isFloatingPoint else { return nil }
            (self.scales, self.biases, self.globalScale) = (nil, nil, nil)
            (self.groupSize, self.bits, self.mode, self.isQuantized) = (0, 0, .affine, false)
            self.inputDims = weight.dim(2)
            self.exactByteSize = Int64(weight.nbytes + (bias?.nbytes ?? 0))
        }
    }

    package var coreQuantization: GroupLatentCoreQuantization? {
        guard isQuantized else { return nil }
        switch mode {
        case .affine: return .affine(bits: bits, groupSize: groupSize)
        case .mxfp4: return .mxfp4
        case .nvfp4: return .nvfp4
        default: return nil
        }
    }

    package var expertFormat: GroupLatentByteBudget.ExpertFormat {
        if let coreQuantization { return coreQuantization.expertFormat }
        let elemBytes = weight?.dtype.size ?? 2
        return .dense(bytesPerElement: max(1, elemBytes))
    }

    package func expert(_ index: Int) -> MLXArray {
        if let streamed {
            let arrays = streamed.store.read(module: streamed.module, [index])
            guard isQuantized, let scales = arrays.scales else {
                return arrays.weight[0].asType(.float32)
            }
            let q = BaseConfiguration.Quantization(groupSize: groupSize, bits: bits, mode: mode)
            return UniversalSourceReader.dequantizeWithGlobalScale(
                arrays.weight[0], scales: scales[0], biases: arrays.biases.map { $0[0] },
                globalScale: arrays.globalScale.map { $0[0] }, quantization: q, dtype: .float32)
        }
        guard let weight else { return MLXArray.zeros([outputDims, inputDims], dtype: .float32) }
        guard isQuantized, let scales else { return weight[index].asType(.float32) }
        let sliceGS: MLXArray? = globalScale.map { gs in
            UniversalSourceReader.isPerLeadingSliceGlobalScale(gs, count: numExperts)
                ? gs.reshaped([numExperts])[index] : gs
        }
        let q = BaseConfiguration.Quantization(groupSize: groupSize, bits: bits, mode: mode)
        return UniversalSourceReader.dequantizeWithGlobalScale(
            weight[index], scales: scales[index], biases: biases.map { $0[index] },
            globalScale: sliceGS, quantization: q, dtype: .float32)
    }

    package func dequantizeAll() -> MLXArray {
        if streamed != nil {
            let all = stacked((0 ..< numExperts).map { expert($0) }, axis: 0)
            eval(all)
            return all
        }
        guard let weight else { return MLXArray.zeros([numExperts, outputDims, inputDims], dtype: .float32) }
        guard isQuantized, let scales else { return weight.asType(.float32) }
        let q = BaseConfiguration.Quantization(groupSize: groupSize, bits: bits, mode: mode)
        return UniversalSourceReader.dequantizeWithGlobalScale(
            weight, scales: scales, biases: biases, globalScale: globalScale, quantization: q, dtype: .float32)
    }
}

package struct GroupLatentQuantizedCore {
    package let weight: MLXArray
    package let scales: MLXArray
    package let biases: MLXArray?
    package let globalScale: MLXArray?
    package let quantization: GroupLatentCoreQuantization

    package var nbytes: Int64 {
        Int64(weight.nbytes + scales.nbytes + (biases?.nbytes ?? 0) + (globalScale?.nbytes ?? 0))
    }

    package func gatherProject(_ x: MLXArray, indices: MLXArray, sorted: Bool) -> MLXArray {
        MLX.gatherQuantizedMM(
            x,
            weight,
            scales: scales,
            biases: biases,
            rhsIndices: indices,
            transpose: true,
            groupSize: quantization.groupSize,
            bits: quantization.bits,
            mode: quantization.mode,
            globalScale: globalScale,
            sortedIndices: sorted)
    }

    package func dequantizeExpert(_ index: Int) -> MLXArray {
        let count = weight.dim(0)
        let sliceGS: MLXArray? = globalScale.map { gs in
            UniversalSourceReader.isPerLeadingSliceGlobalScale(gs, count: count)
                ? gs.reshaped([count])[index] : gs
        }
        let q = BaseConfiguration.Quantization(
            groupSize: quantization.groupSize, bits: quantization.bits, mode: quantization.mode)
        return UniversalSourceReader.dequantizeWithGlobalScale(
            weight[index], scales: scales[index], biases: biases.map { $0[index] },
            globalScale: sliceGS, quantization: q, dtype: .float32)
    }

    static func packSingle(
        _ matrix: MLXArray,
        quantization: GroupLatentCoreQuantization,
        dtype: DType = .bfloat16
    ) -> (w: MLXArray, s: MLXArray, b: MLXArray?, gs: MLXArray?, deq: MLXArray) {
        let castMat = matrix.asType(dtype)
        let q = BaseConfiguration.Quantization(
            groupSize: quantization.groupSize, bits: quantization.bits, mode: quantization.mode)
        switch quantization {
        case .nvfp4:
            let (wq, scales, gs) = WeightConverter.quantizedNVFP4(castMat)
            let deq = UniversalSourceReader.dequantizeWithGlobalScale(
                wq, scales: scales, biases: nil, globalScale: gs, quantization: q, dtype: .float32)
            eval(wq, scales, gs, deq)
            return (wq, scales, nil, gs, deq)
        case .mxfp4:
            let (wq, scales, _) = MLX.quantized(castMat, groupSize: 32, bits: 4, mode: .mxfp4, globalScale: nil)
            let deq = MLX.dequantized(wq, scales: scales, biases: nil, groupSize: 32, bits: 4, mode: .mxfp4, dtype: .float32)
            eval(wq, scales, deq)
            return (wq, scales, nil, nil, deq)
        case .affine(let bits, let groupSize):
            let (wq, scales, biases) = MLX.quantized(castMat, groupSize: groupSize, bits: bits, mode: .affine, globalScale: nil)
            let deq = MLX.dequantized(wq, scales: scales, biases: biases, groupSize: groupSize, bits: bits, mode: .affine, dtype: .float32)
            eval(wq, scales, deq)
            if let biases { eval(biases) }
            return (wq, scales, biases, nil, deq)
        }
    }
}

package struct GroupLatentQuantizedCores {
    package let gate: GroupLatentQuantizedCore
    package let up: GroupLatentQuantizedCore
    package let down: GroupLatentQuantizedCore

    package var nbytes: Int64 {
        gate.nbytes + up.nbytes + down.nbytes
    }
}

struct GroupLatentQuantizedCoreAccumulator {
    struct Slices {
        var weights: [MLXArray] = []
        var scales: [MLXArray] = []
        var biases: [MLXArray] = []
        var globalScales: [MLXArray] = []

        mutating func append(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray?, _ gs: MLXArray?) {
            weights.append(w)
            scales.append(s)
            if let b { biases.append(b) }
            if let gs { globalScales.append(gs) }
        }

        func stack(quantization: GroupLatentCoreQuantization) -> GroupLatentQuantizedCore {
            let w = stacked(weights, axis: 0)
            let s = stacked(scales, axis: 0)
            let b = biases.isEmpty ? nil : stacked(biases, axis: 0)
            let gs = globalScales.isEmpty ? nil : stacked(globalScales, axis: 0)
            eval(w, s)
            if let b { eval(b) }
            if let gs { eval(gs) }
            return GroupLatentQuantizedCore(weight: w, scales: s, biases: b, globalScale: gs, quantization: quantization)
        }
    }

    let quantization: GroupLatentCoreQuantization
    var gate = Slices()
    var up = Slices()
    var down = Slices()

    mutating func append(
        gate gMat: MLXArray, up uMat: MLXArray, down dMat: MLXArray
    ) -> (gateDeq: MLXArray, upDeq: MLXArray, downDeq: MLXArray) {
        let gp = GroupLatentQuantizedCore.packSingle(gMat, quantization: quantization)
        let upPacked = GroupLatentQuantizedCore.packSingle(uMat, quantization: quantization)
        let dp = GroupLatentQuantizedCore.packSingle(dMat, quantization: quantization)
        gate.append(gp.w, gp.s, gp.b, gp.gs)
        up.append(upPacked.w, upPacked.s, upPacked.b, upPacked.gs)
        down.append(dp.w, dp.s, dp.b, dp.gs)
        return (gp.deq, upPacked.deq, dp.deq)
    }

    func finalize() -> GroupLatentQuantizedCores {
        GroupLatentQuantizedCores(
            gate: gate.stack(quantization: quantization),
            up: up.stack(quantization: quantization),
            down: down.stack(quantization: quantization))
    }
}

package struct GroupLatentQualityMetrics: Sendable, Equatable {
    package let meanKL: Double
    package let top1Agreement: Double
    package let perplexity: Double
    package let tokensEvaluated: Int
    package let decodeTokensPerSec: Double
}

package enum GroupLatentCalibration {
    static func collectBlockSwitchEntries(_ root: Module, block: Int) -> [MACaQRefiner.SwitchEntry] {
        var entries: [MACaQRefiner.SwitchEntry] = []
        for (path, mod) in root.namedModules() {
            guard PVTuner.textBlockIndex(path) == block,
                  !MACaQRefiner.isExcludedTargetPath(path),
                  !(mod is MACaQSwitchLinear),
                  let reader = SwitchLinearReader(module: mod) else { continue }
            entries.append(MACaQRefiner.SwitchEntry(
                path: path,
                routerPath: path,
                module: mod,
                numExperts: reader.numExperts,
                outFeatures: reader.outputDims,
                inFeatures: reader.inputDims))
        }
        return entries
    }

    package static func captureBlockCalibration(
        block: Int,
        model: any LanguageModel,
        batches: [[Int32]],
        estimator: MoERouterWeightedHessian = MoERouterWeightedHessian()
    ) throws -> GroupLatentLayerCalibration? {
        let root = model as Module
        let routers = MoERWPipeline.discoverRouters(in: root)
        return try captureBlockCalibration(
            block: block, model: model, routers: routers, batches: batches, estimator: estimator)
    }

    static func captureBlockCalibration(
        block: Int,
        model: any LanguageModel,
        routers: [Int: MoERWPipeline.RouterSite],
        batches: [[Int32]],
        estimator: MoERouterWeightedHessian = MoERouterWeightedHessian()
    ) throws -> GroupLatentLayerCalibration? {
        let root = model as Module
        let switches = collectBlockSwitchEntries(root, block: block)
        guard let first = switches.first(where: { !$0.path.hasSuffix("down_proj") }),
              let down = switches.first(where: { $0.path.hasSuffix("down_proj") }) else { return nil }
        let captured = try MoERWPipeline.captureMoEGroup(
            model: model, root: root,
            targets: .init(linears: [], switches: [first, down]),
            routers: routers, batches: batches, maxSwitchRows: .max)
        guard let inRes = captured.switches[first.path], let outRes = captured.switches[down.path] else { return nil }
        var totalInH: MLXArray?
        var weights = [Float](repeating: 0, count: first.numExperts)
        var outHessians = [MLXArray?](repeating: nil, count: down.numExperts)
        for e in 0 ..< first.numExperts {
            if inRes.countsByExpert[e] >= estimator.minRoutedTokens {
                let hIn = estimator.hessian(
                    activations: concatenated(inRes.routedX[e], axis: 0),
                    gatingWeights: MLXArray(inRes.routedC[e]))
                let sum = totalInH.map { $0 + hIn } ?? hIn
                eval(sum)
                totalInH = sum
                weights[e] = inRes.routedC[e].reduce(0) { $0 + $1 * $1 }
            }
            if outRes.countsByExpert[e] >= estimator.minRoutedTokens {
                let hOut = estimator.hessian(
                    activations: concatenated(outRes.routedX[e], axis: 0),
                    gatingWeights: MLXArray(outRes.routedC[e]))
                eval(hOut)
                outHessians[e] = hOut
            }
        }
        return GroupLatentLayerCalibration(
            inputHessian: totalInH,
            expertWeights: weights,
            outputHessians: outHessians)
    }

    package static func factorizeModelCalibrated(
        _ model: any LanguageModel,
        batches: [[Int32]],
        config: GroupLatentConfig,
        maxLayers: Int = .max
    ) throws -> [String: GroupLatentMetrics] {
        let root = model as Module
        root.train(false)
        let routers = MoERWPipeline.discoverRouters(in: root)
        let allPaths = GroupLatentFactorizer.switchGLUPaths(in: root)
        let blocks = Set(allPaths.compactMap { PVTuner.textBlockIndex($0) }).sorted().prefix(maxLayers)
        var results: [String: GroupLatentMetrics] = [:]
        for block in blocks {
            let blockPaths = allPaths.filter { PVTuner.textBlockIndex($0) == block }
            guard !blockPaths.isEmpty else { continue }
            do {
                let cal = try captureBlockCalibration(
                    block: block, model: model, routers: routers, batches: batches) ?? GroupLatentLayerCalibration()
                for path in blockPaths {
                    if let metrics = try GroupLatentFactorizer.factorizeAndSwap(
                        path: path, in: root, config: config, calibration: cal
                    ) {
                        results[path] = metrics
                    }
                }
            }
            Memory.clearCache()
        }
        return results
    }

    package static func quantizeExpertsPlainAffine(
        _ root: Module,
        bits: Int,
        groupSize: Int = 64,
        maxLayers: Int = .max
    ) throws -> (originalBytes: Int64, quantizedBytes: Int64, layers: Int) {
        let allPaths = GroupLatentFactorizer.switchGLUPaths(in: root)
        let blocks = Set(allPaths.compactMap { PVTuner.textBlockIndex($0) }).sorted().prefix(maxLayers)
        var (origTotal, quantTotal, count) = (Int64(0), Int64(0), 0)
        for block in blocks {
            for path in allPaths where PVTuner.textBlockIndex(path) == block {
                guard let glu = GroupLatentFactorizer.resolveSwitchGLU(at: path, in: root) else { continue }
                let children = Dictionary(glu.namedModules(), uniquingKeysWith: { first, _ in first })
                var updates: [(String, Module)] = []
                for key in ["gate_proj", "up_proj", "down_proj"] {
                    guard let mod = children[key], let reader = SwitchLinearReader(module: mod) else { continue }
                    origTotal += reader.exactByteSize
                    let packed = packPlainAffineSwitchLinear(reader: reader, bits: bits, groupSize: groupSize)
                    quantTotal += packed.bytes
                    updates.append((key, packed.module))
                }
                if updates.count == 3 {
                    try glu.update(modules: ModuleChildren.unflattened(updates), verify: .noUnusedKeys)
                    count += 1
                }
            }
            Memory.clearCache()
        }
        if count > 0 { root.invalidateCompiledTraces() }
        return (origTotal, quantTotal, count)
    }

    private static func packPlainAffineSwitchLinear(
        reader: SwitchLinearReader, bits: Int, groupSize: Int
    ) -> (module: QuantizedSwitchLinear, bytes: Int64) {
        let effGroup = reader.inputDims.isMultiple(of: groupSize) ? groupSize : 32
        var (wList, sList, bList) = ([MLXArray](), [MLXArray](), [MLXArray]())
        for e in 0 ..< reader.numExperts {
            let dense = reader.expert(e).asType(.bfloat16)
            let (wq, sc, bi) = MLX.quantized(dense, groupSize: effGroup, bits: bits, mode: .affine, globalScale: nil)
            eval(wq, sc)
            if let bi { eval(bi); bList.append(bi) }
            wList.append(wq)
            sList.append(sc)
        }
        let (wAll, sAll) = (stacked(wList, axis: 0), stacked(sList, axis: 0))
        let bAll = bList.isEmpty ? nil : stacked(bList, axis: 0)
        eval(wAll, sAll)
        if let bAll { eval(bAll) }
        let bias = reader.bias?.asType(.bfloat16)
        let bytes = Int64(wAll.nbytes + sAll.nbytes + (bAll?.nbytes ?? 0) + (bias?.nbytes ?? 0))
        let mod = QuantizedSwitchLinear(
            weight: wAll, scales: sAll, biases: bAll, bias: bias,
            inputDims: reader.inputDims, outputDims: reader.outputDims, numExperts: reader.numExperts,
            groupSize: effGroup, bits: bits, mode: .affine, globalScale: nil)
        return (mod, bytes)
    }
}

extension GroupLatentCalibration {
    package static func saveTeacherLogits(
        _ model: any LanguageModel,
        batches: [[Int32]],
        directory: URL
    ) throws -> (perplexity: Double, tokens: Int) {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var (nllSum, nllCount) = (0.0, 0)
        for (idx, tokens) in batches.enumerated() where tokens.count >= 2 {
            let logits = model(LMInput.Text(tokens: MLXArray(tokens)[.newAxis]), cache: nil, state: nil)
                .logits.squeezed(axis: 0)
            let (nll, count) = batchNLL(logits: logits, tokens: tokens)
            nllSum += nll
            nllCount += count
            let saved = logits.asType(.bfloat16)
            eval(saved)
            try MLX.save(arrays: ["logits": saved], url: directory.appending(component: "batch_\(idx).safetensors"))
            Memory.clearCache()
        }
        let ppl = nllCount > 0 ? exp(nllSum / Double(nllCount)) : .infinity
        return (ppl, nllCount)
    }

    package static func evaluateAgainstSavedTeacher(
        teacherDirectory: URL,
        student: any LanguageModel,
        batches: [[Int32]],
        decodeTokens: Int = 0
    ) throws -> GroupLatentQualityMetrics {
        var (klSum, nllSum, top1Hits, totalPos, nllCount) = (0.0, 0.0, 0, 0, 0)
        for (idx, tokens) in batches.enumerated() where tokens.count >= 2 {
            let teacherURL = teacherDirectory.appending(component: "batch_\(idx).safetensors")
            let loaded = try MLX.loadArrays(url: teacherURL)
            guard let tLogits = loaded["logits"] else { continue }
            let sLogits = student(LMInput.Text(tokens: MLXArray(tokens)[.newAxis]), cache: nil, state: nil)
                .logits.squeezed(axis: 0)
            let stats = compareBatchLogits(teacher: tLogits, student: sLogits, tokens: tokens)
            klSum += stats.klSum
            nllSum += stats.nllSum
            top1Hits += stats.top1Hits
            totalPos += stats.positions
            nllCount += stats.nllCount
            Memory.clearCache()
        }
        let tokPerSec: Double = if decodeTokens > 0, let prompt = batches.first, !prompt.isEmpty {
            try benchmarkDecodeTokPerSec(student, prompt: Array(prompt.prefix(64)), decodeTokens: decodeTokens)
        } else {
            0.0
        }
        return GroupLatentQualityMetrics(
            meanKL: totalPos > 0 ? klSum / Double(totalPos) : 0.0,
            top1Agreement: totalPos > 0 ? Double(top1Hits) / Double(totalPos) : 0.0,
            perplexity: nllCount > 0 ? exp(nllSum / Double(nllCount)) : .infinity,
            tokensEvaluated: totalPos,
            decodeTokensPerSec: tokPerSec)
    }

    package static func benchmarkDecodeTokPerSec(
        _ model: any LanguageModel,
        prompt: [Int32],
        decodeTokens: Int
    ) throws -> Double {
        guard !prompt.isEmpty, decodeTokens > 0 else { return 0.0 }
        let cache = try model.newCache(parameters: nil)
        let prefill = model(LMInput.Text(tokens: MLXArray(prompt)[.newAxis]), cache: cache, state: nil)
        var state = prefill.state
        var nextToken = argMax(prefill.logits[0, -1], axis: -1).item(Int32.self)
        let warmup = min(2, decodeTokens)
        for _ in 0 ..< warmup {
            let step = model(LMInput.Text(tokens: MLXArray([nextToken])[.newAxis]), cache: cache, state: state)
            state = step.state
            nextToken = argMax(step.logits[0, -1], axis: -1).item(Int32.self)
        }
        let start = ContinuousClock.now
        for _ in 0 ..< decodeTokens {
            let step = model(LMInput.Text(tokens: MLXArray([nextToken])[.newAxis]), cache: cache, state: state)
            state = step.state
            nextToken = argMax(step.logits[0, -1], axis: -1).item(Int32.self)
        }
        let elapsed = ContinuousClock.now - start
        let seconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
        return seconds > 1e-9 ? Double(decodeTokens) / seconds : 0.0
    }

    private static func batchNLL(logits: MLXArray, tokens: [Int32]) -> (nllSum: Double, count: Int) {
        let count = tokens.count - 1
        guard count > 0 else { return (0.0, 0) }
        let fLogits = logits[0 ..< count].asType(.float32)
        let logProbs = fLogits - logSumExp(fLogits, axis: -1, keepDims: true)
        let targets = MLXArray(Array(tokens.dropFirst())).asType(.int32).reshaped(count, 1)
        let chosen = takeAlong(logProbs, targets, axis: -1).squeezed(axis: -1)
        let sumNLL = -chosen.sum()
        eval(sumNLL)
        let val = Double(sumNLL.item(Float.self))
        return (val.isFinite ? val : Double.infinity, count)
    }

    package static func compareBatchLogits(
        teacher: MLXArray, student: MLXArray, tokens: [Int32]
    ) -> (klSum: Double, nllSum: Double, top1Hits: Int, positions: Int, nllCount: Int) {
        let tF = teacher.asType(.float32)
        let sF = student.asType(.float32)
        let logP = tF - logSumExp(tF, axis: -1, keepDims: true)
        let logQ = sF - logSumExp(sF, axis: -1, keepDims: true)
        let p = exp(logP)
        let klMask = (p .> Float(0)) .|| isNaN(p) .|| isNaN(logQ)
        let klTerms = MLX.where(klMask, p * (logP - logQ), MLXArray(Float(0)))
        let rowKL = sum(klTerms, axis: -1)
        let klTotal = MLX.where(isNaN(rowKL), rowKL, maximum(rowKL, Float(0))).sum()
        let finiteRows = all(isFinite(tF), axis: -1) .&& all(isFinite(sF), axis: -1)
        let hits = (finiteRows .&& (argMax(tF, axis: -1) .== argMax(sF, axis: -1))).asType(.int32).sum()
        eval(klTotal, hits)
        let nll = batchNLL(logits: sF, tokens: tokens)
        let klVal = Double(klTotal.item(Float.self))
        return (
            klSum: klVal.isFinite ? klVal : Double.infinity,
            nllSum: nll.nllSum,
            top1Hits: Int(hits.item(Int32.self)),
            positions: tF.dim(0),
            nllCount: nll.count)
    }
}
