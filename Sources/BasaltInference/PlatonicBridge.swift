import Foundation
import MLX
import BasaltCore

public struct PlatonicBridgeMetrics: Sendable, Equatable {
    public var meanCosine: Float
    public var recallAt1: Float
    public var recallAt5: Float
    public var recallAt10: Float
    public var leaveOneOutMeanCosine: Float
    public var leaveOneOutRecallAt1: Float
    public var reverseMeanCosine: Float
    public var reverseRecallAt1: Float
    public var conditionNumber: Double
    public var numericalRank: Int
    public var effectiveRank: Double
    public var sigma: Float?
}

public struct PlatonicBridge {
    public static let weightsFileName = "bridge.safetensors"
    public static let metadataFileName = "bridge_metadata.json"

    public let weights: MLXArray
    public let reverseWeights: MLXArray
    public let meanAnchor: MLXArray
    public let meanText: MLXArray
    public let config: PlatonicBridgeConfig
    public let metadata: PlatonicBridgeMetadata

    public var anchorDim: Int { weights.dim(0) }
    public var textDim: Int { weights.dim(1) }

    public static func fit(
        anchors x: MLXArray,
        texts y: MLXArray,
        config: PlatonicBridgeConfig = PlatonicBridgeConfig()
    ) throws(BasaltError) -> PlatonicBridge {
        try config.validate()
        try OrthogonalProcrustes.check(x, y)
        guard x.dim(0) >= 2 else {
            throw .invalidRequestStructure(details: "platonic bridge: at least 2 paired embeddings are required, got \(x.dim(0))")
        }
        try validateFinite(x, name: "anchors")
        try validateFinite(y, name: "texts")

        let forward = try solveDirected(source: x, target: y, config: config)
        let reverse = try solveDirected(source: y, target: x, config: config)
        let forwardEval = try evaluateMapping(
            source: x, target: y, weights: forward.weights,
            meanSource: forward.meanSource, meanTarget: forward.meanTarget, config: config
        )
        let reverseEval = try evaluateMapping(
            source: y, target: x, weights: reverse.weights,
            meanSource: reverse.meanSource, meanTarget: reverse.meanTarget, config: config
        )
        let loo = try evaluateLeaveOneOut(anchors: x, texts: y, config: config)
        var metadata = PlatonicBridgeMetadata(
            method: config.method,
            anchorDim: x.dim(1),
            textDim: y.dim(1),
            pairCount: x.dim(0),
            createdAt: ISO8601DateFormatter().string(from: Date())
        )
        metadata.regularization = config.regularization
        metadata.normalizeRows = config.normalizeRows
        metadata.center = config.center
        metadata.meanCosine = forwardEval.meanCosine
        metadata.recallAt1 = forwardEval.recallAt1
        metadata.recallAt5 = forwardEval.recallAt5
        metadata.recallAt10 = forwardEval.recallAt10
        metadata.leaveOneOutMeanCosine = loo.meanCosine
        metadata.leaveOneOutRecallAt1 = loo.recallAt1
        metadata.reverseMeanCosine = reverseEval.meanCosine
        metadata.reverseRecallAt1 = reverseEval.recallAt1
        metadata.conditionNumber = forward.conditionNumber
        metadata.numericalRank = forward.numericalRank
        metadata.effectiveRank = forward.effectiveRank
        metadata.sigma = try? CalibratedNoiseInjector.sigma(forMeanCosine: forwardEval.meanCosine)
        return PlatonicBridge(
            weights: forward.weights, reverseWeights: reverse.weights,
            meanAnchor: forward.meanSource, meanText: forward.meanTarget,
            config: config, metadata: metadata)
    }

    public func mapAnchorToText(_ anchors: MLXArray, normalize: Bool = true) throws(BasaltError) -> MLXArray {
        let matrix = try normalizeInputMatrix(anchors, expectedWidth: anchorDim, name: "anchors")
        return Self.project(
            matrix, weights: weights, meanSource: meanAnchor, meanTarget: meanText,
            config: config, normalize: normalize)
    }

    public func mapTextToAnchor(_ texts: MLXArray, normalize: Bool = false) throws(BasaltError) -> MLXArray {
        let matrix = try normalizeInputMatrix(texts, expectedWidth: textDim, name: "texts")
        return Self.project(
            matrix, weights: reverseWeights, meanSource: meanText, meanTarget: meanAnchor,
            config: config, normalize: normalize)
    }

    public func evaluate(anchors x: MLXArray, texts y: MLXArray) throws(BasaltError) -> PlatonicBridgeMetrics {
        try OrthogonalProcrustes.check(x, y)
        guard x.dim(1) == anchorDim, y.dim(1) == textDim else {
            throw .invalidRequestStructure(
                details: "platonic bridge: pairs are \(x.dim(1)) x \(y.dim(1)), expected \(anchorDim) x \(textDim)"
            )
        }
        let forwardEval = try Self.evaluateMapping(
            source: x, target: y, weights: weights,
            meanSource: meanAnchor, meanTarget: meanText, config: config
        )
        let reverseEval = try Self.evaluateMapping(
            source: y, target: x, weights: reverseWeights,
            meanSource: meanText, meanTarget: meanAnchor, config: config
        )
        return PlatonicBridgeMetrics(
            meanCosine: forwardEval.meanCosine,
            recallAt1: forwardEval.recallAt1,
            recallAt5: forwardEval.recallAt5,
            recallAt10: forwardEval.recallAt10,
            leaveOneOutMeanCosine: metadata.leaveOneOutMeanCosine,
            leaveOneOutRecallAt1: metadata.leaveOneOutRecallAt1,
            reverseMeanCosine: reverseEval.meanCosine,
            reverseRecallAt1: reverseEval.recallAt1,
            conditionNumber: metadata.conditionNumber,
            numericalRank: metadata.numericalRank,
            effectiveRank: metadata.effectiveRank,
            sigma: try? CalibratedNoiseInjector.sigma(forMeanCosine: forwardEval.meanCosine)
        )
    }

    public func save(to directory: URL) throws(BasaltError) {
        let manager = FileManager.default
        let resolved = directory.resolvingSymlinksInPath()
        let safetensorsURL = resolved.appending(component: Self.weightsFileName)
        let metadataURL = resolved.appending(component: Self.metadataFileName)
        do {
            try withTaskCancellationShield {
                try manager.createDirectory(at: resolved, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
                try manager.setAttributes([.posixPermissions: 0o700], ofItemAtPath: resolved.path)
                let arrays: [String: MLXArray] = [
                    "w_bridge": weights,
                    "w_reverse": reverseWeights,
                    "mean_anchor": meanAnchor,
                    "mean_text": meanText,
                ]
                try MLX.save(arrays: arrays, url: safetensorsURL)
                try manager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: safetensorsURL.path)
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                try encoder.encode(metadata).write(to: metadataURL, options: .atomic)
                try manager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: metadataURL.path)
            }
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .inferenceError("platonic bridge: failed to save to \(resolved.path): \(error.localizedDescription)")
        }
    }

    public static func load(from directory: URL) throws(BasaltError) -> PlatonicBridge {
        let resolved = directory.resolvingSymlinksInPath()
        let metadataURL = resolved.appending(component: Self.metadataFileName)
        let safetensorsURL = resolved.appending(component: Self.weightsFileName)
        let metadata: PlatonicBridgeMetadata
        do {
            metadata = try JSONDecoder().decode(PlatonicBridgeMetadata.self, from: Data(contentsOf: metadataURL))
        } catch {
            throw .invalidRequestStructure(details: "platonic bridge: invalid or missing \(metadataFileName): \(error.localizedDescription)")
        }
        let arrays: [String: MLXArray]
        do {
            arrays = try MLX.loadArrays(url: safetensorsURL, stream: .cpu)
        } catch {
            throw .invalidRequestStructure(details: "platonic bridge: failed to load \(weightsFileName): \(error.localizedDescription)")
        }
        guard let w = arrays["w_bridge"],
              let wRev = arrays["w_reverse"],
              let meanA = arrays["mean_anchor"],
              let meanT = arrays["mean_text"],
              w.shape == [metadata.anchorDim, metadata.textDim],
              wRev.shape == [metadata.textDim, metadata.anchorDim],
              meanA.shape == [metadata.anchorDim],
              meanT.shape == [metadata.textDim] else {
            throw .invalidRequestStructure(
                details: "platonic bridge: \(safetensorsURL.path) tensors do not match metadata dimensions \(metadata.anchorDim) x \(metadata.textDim)"
            )
        }
        try validateFinite(w, name: "w_bridge")
        try validateFinite(wRev, name: "w_reverse")
        try validateFinite(meanA, name: "mean_anchor")
        try validateFinite(meanT, name: "mean_text")
        let config = PlatonicBridgeConfig(
            method: metadata.method,
            regularization: metadata.regularization,
            normalizeRows: metadata.normalizeRows,
            center: metadata.center
        )
        return PlatonicBridge(
            weights: w.asType(.float32, stream: .cpu),
            reverseWeights: wRev.asType(.float32, stream: .cpu),
            meanAnchor: meanA.asType(.float32, stream: .cpu),
            meanText: meanT.asType(.float32, stream: .cpu),
            config: config,
            metadata: metadata
        )
    }
}

extension PlatonicBridge {
    private struct DirectedFit {
        let weights: MLXArray
        let meanSource: MLXArray
        let meanTarget: MLXArray
        let conditionNumber: Double
        let numericalRank: Int
        let effectiveRank: Double
    }

    private struct SpectralSummary {
        let gains: [Double]
        let conditionNumber: Double
        let numericalRank: Int
        let effectiveRank: Double
    }

    private static func validateFinite(_ tensor: MLXArray, name: String) throws(BasaltError) {
        let check = MLX.all(MLX.isFinite(tensor.asType(.float32)))
        eval(check)
        guard check.item(Bool.self) else {
            throw .invalidRequestStructure(details: "platonic bridge: \(name) contains NaN or infinite values")
        }
    }

    private func normalizeInputMatrix(_ tensor: MLXArray, expectedWidth: Int, name: String) throws(BasaltError) -> MLXArray {
        let matrix = tensor.ndim == 1 ? tensor.reshaped(1, tensor.dim(0)) : tensor
        guard matrix.ndim == 2, matrix.dim(0) > 0, matrix.dim(1) == expectedWidth else {
            throw .invalidRequestStructure(
                details: "platonic bridge: \(name) must have shape [N, \(expectedWidth)], got \(tensor.shape)"
            )
        }
        try Self.validateFinite(matrix, name: name)
        return matrix
    }

    private static func solveDirected(
        source x: MLXArray,
        target y: MLXArray,
        config: PlatonicBridgeConfig
    ) throws(BasaltError) -> DirectedFit {
        do {
            return try Device.withDefaultDevice(.cpu) {
                try solveDirectedOnCPU(source: x, target: y, config: config)
            }
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .inferenceError("platonic bridge: SVD solver failed: \(error.localizedDescription)")
        }
    }

    private static func solveDirectedOnCPU(
        source x: MLXArray,
        target y: MLXArray,
        config: PlatonicBridgeConfig
    ) throws(BasaltError) -> DirectedFit {
        let x64 = x.asType(.float64)
        let y64 = y.asType(.float64)
        let meanX = config.center ? x64.mean(axis: 0) : MLXArray.zeros([x.dim(1)], dtype: .float64)
        let meanY = config.center ? y64.mean(axis: 0) : MLXArray.zeros([y.dim(1)], dtype: .float64)
        var xc = x64 - meanX
        var yc = y64 - meanY
        if config.normalizeRows {
            xc = l2Normalize(xc, floor: 1e-12)
            yc = l2Normalize(yc, floor: 1e-12)
        }
        let meanX32 = meanX.asType(.float32)
        let meanY32 = meanY.asType(.float32)
        if config.method == .procrustes {
            let q = fitOrthogonalFactor(source: xc, target: yc)
            let spectral = try summarizeSpectrum(xc: xc, config: config)
            eval(q, meanX32, meanY32)
            return DirectedFit(
                weights: q,
                meanSource: meanX32,
                meanTarget: meanY32,
                conditionNumber: spectral.conditionNumber,
                numericalRank: spectral.numericalRank,
                effectiveRank: spectral.effectiveRank
            )
        }
        let (u, s, vt) = MLXLinalg.svd(xc, stream: .cpu)
        eval(u, s, vt)
        let r = min(x.dim(0), x.dim(1))
        let spectral = try analyzeSingularValues(s.asArray(Double.self), rows: x.dim(0), cols: x.dim(1), config: config)
        let ur = u[0..., ..<r]
        let vrt = vt[..<r, 0...]
        let gains = MLXArray(spectral.gains).reshaped(r, 1)
        let w64 = matmul(vrt.T, gains * matmul(ur.T, yc))
        var w32 = w64.asType(.float32)
        if config.method == .ridgeProcrustes {
            let q = fitOrthogonalFactor(source: matmul(xc, w64), target: yc)
            w32 = matmul(w32, q)
        }
        eval(w32, meanX32, meanY32)
        return DirectedFit(
            weights: w32,
            meanSource: meanX32,
            meanTarget: meanY32,
            conditionNumber: spectral.conditionNumber,
            numericalRank: spectral.numericalRank,
            effectiveRank: spectral.effectiveRank
        )
    }

    private static func fitOrthogonalFactor(source: MLXArray, target: MLXArray) -> MLXArray {
        let sNorm = l2Normalize(source.asType(.float64), floor: 1e-12)
        let tNorm = l2Normalize(target.asType(.float64), floor: 1e-12)
        let m = matmul(sNorm.T, tNorm)
        let (u, _, vt) = MLXLinalg.svd(m, stream: .cpu)
        let k = min(source.dim(1), target.dim(1))
        return matmul(u[0..., ..<k], vt[..<k, 0...]).asType(.float32)
    }
}

extension PlatonicBridge {

    private static func summarizeSpectrum(xc: MLXArray, config: PlatonicBridgeConfig) throws(BasaltError) -> SpectralSummary {
        let s: MLXArray = MLXLinalg.svd(xc, stream: .cpu)
        eval(s)
        return try analyzeSingularValues(s.asArray(Double.self), rows: xc.dim(0), cols: xc.dim(1), config: config)
    }

    private static func analyzeSingularValues(
        _ singularValues: [Double],
        rows: Int,
        cols: Int,
        config: PlatonicBridgeConfig
    ) throws(BasaltError) -> SpectralSummary {
        guard singularValues.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "platonic bridge: SVD produced non-finite singular values")
        }
        let sMax = singularValues.max() ?? 0.0
        guard sMax > config.singularValueThreshold else {
            throw .invalidRequestStructure(details: "platonic bridge: source embeddings have zero variance (rank 0)")
        }
        let tol = max(Double(max(rows, cols)) * 2.220446049250313e-16 * sMax, config.singularValueThreshold)
        let positive = singularValues.filter { $0 > tol }
        let numericalRank = positive.count
        let sumS = singularValues.reduce(0.0) { $0 + max($1, 0.0) }
        let entropy = sumS > 0
            ? singularValues.reduce(0.0) { acc, sv in
                guard sv > 0 else { return acc }
                let p = sv / sumS
                return acc - p * log(p)
            }
            : 0.0
        let sMin = positive.min() ?? tol
        let rawRatio = (numericalRank < singularValues.count) ? (sMax / tol) : (sMax / max(sMin, tol))
        let conditionNumber = min(1e16, max(1.0, rawRatio))
        let gains = singularValues.map { sv -> Double in
            guard sv > tol else { return 0.0 }
            return config.regularization > 0 ? sv / (sv * sv + config.regularization) : 1.0 / sv
        }
        return SpectralSummary(
            gains: gains,
            conditionNumber: conditionNumber,
            numericalRank: numericalRank,
            effectiveRank: exp(entropy)
        )
    }

    private static func project(
        _ source: MLXArray,
        weights: MLXArray,
        meanSource: MLXArray,
        meanTarget: MLXArray,
        config: PlatonicBridgeConfig,
        normalize: Bool
    ) -> MLXArray {
        var centered = config.center ? (source.asType(.float32) - meanSource) : source.asType(.float32)
        if config.normalizeRows {
            centered = l2Normalize(centered, floor: 1e-9)
        }
        var projected = matmul(centered, weights)
        if config.center && !config.normalizeRows {
            projected = projected + meanTarget
        }
        if normalize {
            projected = l2Normalize(projected, floor: 1e-9)
        }
        eval(projected)
        return projected
    }

    private static func l2Normalize(_ rows: MLXArray, floor: Double) -> MLXArray {
        let sq = (rows * rows).sum(axis: -1, keepDims: true)
        return rows / maximum(sqrt(sq), MLXArray(floor, dtype: rows.dtype))
    }
}

extension PlatonicBridge {
    private static func evaluateMapping(
        source: MLXArray,
        target: MLXArray,
        weights: MLXArray,
        meanSource: MLXArray,
        meanTarget: MLXArray,
        config: PlatonicBridgeConfig
    ) throws(BasaltError) -> ProcrustesAlignment {
        let projected = project(
            source,
            weights: weights,
            meanSource: meanSource,
            meanTarget: meanTarget,
            config: config,
            normalize: false
        )
        let aligned = config.center && !config.normalizeRows
            ? l2Normalize(projected - meanTarget, floor: 1e-9)
            : l2Normalize(projected, floor: 1e-9)
        let targets = config.center
            ? OrthogonalProcrustes.normalized(target, meanTarget)
            : l2Normalize(target.asType(.float32), floor: 1e-9)
        let simEval = cosineRecallMetrics(queries: aligned, targets: targets)
        return simEval
    }

    private static func evaluateLeaveOneOut(
        anchors x: MLXArray,
        texts y: MLXArray,
        config: PlatonicBridgeConfig
    ) throws(BasaltError) -> (meanCosine: Float, recallAt1: Float) {
        let n = x.dim(0)
        guard n >= 3 else {
            let direct = try solveDirected(source: x, target: y, config: config)
            let metrics = try evaluateMapping(
                source: x, target: y, weights: direct.weights,
                meanSource: direct.meanSource, meanTarget: direct.meanTarget, config: config
            )
            return (metrics.meanCosine, metrics.recallAt1)
        }
        let foldCount = min(n, config.maxLeaveOneOutFolds)
        let folds = foldCount == n ? Array(0 ..< n) : (0 ..< foldCount).map { ($0 * n) / foldCount }
        var cosineSum = 0.0
        var hits = 0
        for row in folds {
            let keep = MLXArray((0 ..< n).filter { $0 != row }.map(Int32.init))
            let xMinus = x.take(keep, axis: 0)
            let yMinus = y.take(keep, axis: 0)
            guard let fold = try? solveDirected(source: xMinus, target: yMinus, config: config) else {
                continue
            }
            let pred = project(
                x[row ..< (row + 1)],
                weights: fold.weights,
                meanSource: fold.meanSource,
                meanTarget: fold.meanTarget,
                config: config,
                normalize: false
            )
            let query = config.center && !config.normalizeRows
                ? l2Normalize(pred - fold.meanTarget, floor: 1e-9)
                : l2Normalize(pred, floor: 1e-9)
            let targets = config.center
                ? OrthogonalProcrustes.normalized(y, fold.meanTarget)
                : l2Normalize(y.asType(.float32), floor: 1e-9)
            let similarities = matmul(query, targets.T)[0]
            eval(similarities)
            let hostScores = similarities.asArray(Float.self)
            let ownScore = hostScores[row]
            guard ownScore.isFinite else { continue }
            cosineSum += Double(ownScore)
            if hostScores.contains(where: { $0 != 0 }), !hostScores.contains(where: { $0 > ownScore }) {
                hits += 1
            }
        }
        let denom = Double(max(1, folds.count))
        return (Float(cosineSum / denom), Float(Double(hits) / denom))
    }

    private static func cosineRecallMetrics(queries: MLXArray, targets: MLXArray) -> ProcrustesAlignment {
        let n = queries.dim(0)
        let meanCosine = (queries * targets).sum(axis: 1).mean()
        var hits = [0, 0, 0]
        for start in stride(from: 0, to: n, by: OrthogonalProcrustes.recallRows) {
            let rows = start ..< min(n, start + OrthogonalProcrustes.recallRows)
            let similarity = matmul(queries[rows], targets.T)
            let own = similarity[MLXArray(0 ..< rows.count), MLXArray(Int32(rows.lowerBound) ..< Int32(rows.upperBound))]
            let rank = (similarity .> own.expandedDimensions(axis: 1)).sum(axis: 1)
            for (index, k) in [1, 5, 10].enumerated() {
                hits[index] += (rank .< k).sum().item(Int.self)
            }
        }
        eval(meanCosine)
        let count = Float(n)
        return ProcrustesAlignment(
            meanCosine: meanCosine.item(Float.self), recallAt1: Float(hits[0]) / count,
            recallAt5: Float(hits[1]) / count, recallAt10: Float(hits[2]) / count
        )
    }
}

extension PlatonicBridge {
    public static func loadMatrix(from url: URL, tensorKey: String? = nil, allow1D: Bool = false) throws(BasaltError) -> MLXArray {
        let resolved = url.resolvingSymlinksInPath()
        let ext = (url.pathExtension.isEmpty ? resolved.pathExtension : url.pathExtension).lowercased()
        let mlxURL = url.pathExtension.lowercased() == ext ? url : resolved
        let matrix: MLXArray
        switch ext {
        case "safetensors": matrix = try loadSafetensorsMatrix(url: mlxURL, allow1D: allow1D, tensorKey: tensorKey)
        case "npy": matrix = try loadNpyMatrix(url: mlxURL, resolved: resolved, allow1D: allow1D)
        case "jsonl": matrix = try loadJSONLMatrix(url: resolved)
        default:
            throw .invalidRequestStructure(details: "platonic bridge: unsupported embedding extension '.\(ext)'; expected .safetensors, .npy, or .jsonl")
        }
        try validateFinite(matrix, name: url.lastPathComponent)
        guard matrix.dim(0) > 0, matrix.dim(1) > 0 else {
            throw .invalidRequestStructure(details: "platonic bridge: \(url.lastPathComponent) matrix must be non-empty")
        }
        return matrix
    }

    private static func loadSafetensorsMatrix(url: URL, allow1D: Bool, tensorKey: String?) throws(BasaltError) -> MLXArray {
        let tensors: [String: MLXArray]
        do { tensors = try MLX.loadArrays(url: url, stream: .cpu) } catch {
            throw .invalidRequestStructure(details: "platonic bridge: could not read \(url.path): \(error.localizedDescription)")
        }
        if let tensorKey {
            guard let tensor = tensors[tensorKey] else {
                throw .invalidRequestStructure(details: "platonic bridge: tensor key '\(tensorKey)' not found in \(url.lastPathComponent)")
            }
            return try normalizeLoadedMatrix(tensor, allow1D: allow1D, label: tensorKey)
        }
        for key in tensors.keys.sorted() {
            if let tensor = tensors[key], isSupportedFloatTensor(tensor, allow1D: allow1D) {
                return try normalizeLoadedMatrix(tensor, allow1D: allow1D, label: key)
            }
        }
        throw .invalidRequestStructure(details: "platonic bridge: no floating-point matrix found in \(url.lastPathComponent)")
    }

    private static func loadNpyMatrix(url: URL, resolved: URL, allow1D: Bool) throws(BasaltError) -> MLXArray {
        try validateNpyFileHeader(at: resolved, allow1D: allow1D, label: url.lastPathComponent)
        let tensor: MLXArray
        do { tensor = try MLX.loadArray(url: url, stream: .cpu) } catch {
            throw .invalidRequestStructure(details: "platonic bridge: could not read \(url.path): \(error.localizedDescription)")
        }
        return try normalizeLoadedMatrix(tensor, allow1D: allow1D, label: url.lastPathComponent)
    }

    private static func validateNpyFileHeader(at url: URL, allow1D: Bool, label: String) throws(BasaltError) {
        let resolvedURL = url.resolvingSymlinksInPath()
        let fileSize: Int
        let prefix: Data
        do {
            let attrs = try FileManager.default.attributesOfItem(atPath: resolvedURL.path)
            fileSize = (attrs[.size] as? NSNumber)?.intValue ?? 0
            let handle = try FileHandle(forReadingFrom: resolvedURL)
            defer { try? handle.close() }
            prefix = (try handle.read(upToCount: min(fileSize, NpyHeaderValidator.maxHeaderBytes + 12))) ?? Data()
        } catch {
            throw .invalidRequestStructure(details: "platonic bridge: could not read \(resolvedURL.path): \(error.localizedDescription)")
        }
        try NpyHeaderValidator.validate(prefix: prefix, fileSize: fileSize, allow1D: allow1D, label: label)
    }

    private static func loadJSONLMatrix(url: URL) throws(BasaltError) -> MLXArray {
        do {
            let text = try String(contentsOf: url, encoding: .utf8)
            let parsed = try EMeansCore.parseJSONLVectors(text)
            return MLXArray(parsed.values, [parsed.rows, parsed.cols])
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .invalidRequestStructure(details: "platonic bridge: \(error.localizedDescription)")
        }
    }

    private static func isSupportedFloatTensor(_ tensor: MLXArray, allow1D: Bool) -> Bool {
        (tensor.ndim == 2 || (allow1D && tensor.ndim == 1)) && tensor.dtype.isFloatingPoint && !tensor.dtype.isComplex
    }

    private static func normalizeLoadedMatrix(_ tensor: MLXArray, allow1D: Bool, label: String) throws(BasaltError) -> MLXArray {
        guard isSupportedFloatTensor(tensor, allow1D: allow1D) else {
            throw .invalidRequestStructure(details: "platonic bridge: tensor '\(label)' must be a 2-D floating-point array")
        }
        let f32 = tensor.ndim == 1 ? tensor.reshaped(1, tensor.dim(0)).asType(.float32) : tensor.asType(.float32)
        eval(f32)
        return f32
    }
}
