import Foundation
import MLX

package enum GroupLatentCoreQuantization: Sendable, Equatable {
    case affine(bits: Int, groupSize: Int)
    case mxfp4
    case nvfp4

    package var bits: Int {
        switch self {
        case .affine(let bits, _): bits
        case .mxfp4, .nvfp4: 4
        }
    }

    package var groupSize: Int {
        switch self {
        case .affine(_, let groupSize): groupSize
        case .mxfp4: 32
        case .nvfp4: 16
        }
    }

    package var mode: QuantizationMode {
        switch self {
        case .affine: .affine
        case .mxfp4: .mxfp4
        case .nvfp4: .nvfp4
        }
    }

    package var label: String {
        switch self {
        case .affine(let bits, let groupSize): "affine:\(bits):\(groupSize)"
        case .mxfp4: "mxfp4"
        case .nvfp4: "nvfp4"
        }
    }

    package var expertFormat: GroupLatentByteBudget.ExpertFormat {
        switch self {
        case .affine(let bits, let groupSize): .affine(bits: bits, groupSize: groupSize, scaleBytes: 2)
        case .mxfp4: .mxfp4
        case .nvfp4: .nvfp4
        }
    }
}

package enum GroupLatentByteBudget {
    package enum ExpertFormat: Sendable, Equatable {
        case dense(bytesPerElement: Int)
        case affine(bits: Int, groupSize: Int, scaleBytes: Int = 2)
        case mxfp4
        case nvfp4

        package var groupSize: Int {
            switch self {
            case .dense: 1
            case .affine(_, let groupSize, _): max(1, groupSize)
            case .mxfp4: 32
            case .nvfp4: 16
            }
        }

        package var label: String {
            switch self {
            case .dense(let bytes): "dense:\(bytes * 8)b"
            case .affine(let bits, let groupSize, _): "affine:\(bits):\(groupSize)"
            case .mxfp4: "mxfp4"
            case .nvfp4: "nvfp4"
            }
        }
    }

    package struct Geometry: Sendable, Equatable {
        package let numExperts: Int
        package let hiddenSize: Int
        package let intermediateSize: Int
        package let hasBias: Bool

        package init(
            numExperts: Int,
            hiddenSize: Int,
            intermediateSize: Int,
            hasBias: Bool = false
        ) {
            self.numExperts = numExperts
            self.hiddenSize = hiddenSize
            self.intermediateSize = intermediateSize
            self.hasBias = hasBias
        }

        package var originalParameters: Int {
            3 * numExperts * intermediateSize * hiddenSize
        }
    }

    package struct Spec: Sendable, Equatable {
        package let groups: Int
        package let latentRank: Int
        package let compressOutput: Bool
        package let coreFormat: ExpertFormat
        package let basisBytesPerElement: Int

        package init(
            groups: Int,
            latentRank: Int,
            compressOutput: Bool = true,
            coreFormat: ExpertFormat,
            basisBytesPerElement: Int = 2
        ) {
            self.groups = groups
            self.latentRank = latentRank
            self.compressOutput = compressOutput
            self.coreFormat = coreFormat
            self.basisBytesPerElement = basisBytesPerElement
        }
    }

    package struct Breakdown: Sendable, Equatable {
        package let coresBytes: Int64
        package let inputBasesBytes: Int64
        package let outputBasesBytes: Int64
        package let metadataBytes: Int64
        package let biasBytes: Int64

        package var totalBytes: Int64 {
            coresBytes + inputBasesBytes + outputBasesBytes + metadataBytes + biasBytes
        }
    }

    package struct BaselineComparison: Sendable, Equatable {
        package let label: String
        package let baselineFormat: ExpertFormat
        package let originalBytes: Int64
        package let baselineBytes: Int64
        package let factorizedBytes: Int64
        package let originalParameters: Int

        package var ratioVsOriginal: Double {
            factorizedBytes > 0 ? Double(originalBytes) / Double(factorizedBytes) : 1.0
        }

        package var baselineRatioVsOriginal: Double {
            baselineBytes > 0 ? Double(originalBytes) / Double(baselineBytes) : 1.0
        }

        package var ratioVsBaseline: Double {
            factorizedBytes > 0 ? Double(baselineBytes) / Double(factorizedBytes) : 1.0
        }

        package var effectiveBPW: Double {
            originalParameters > 0 ? Double(factorizedBytes * 8) / Double(originalParameters) : 0.0
        }

        package var baselineBPW: Double {
            originalParameters > 0 ? Double(baselineBytes * 8) / Double(originalParameters) : 0.0
        }

        package var fitsWithinBaseline: Bool {
            factorizedBytes <= baselineBytes
        }
    }
}

extension GroupLatentByteBudget {
    package static func alignedLatentRank(
        rawRank: Int,
        hiddenSize: Int,
        alignment: Int
    ) -> Int {
        let step = max(1, alignment)
        let maxValid = hiddenSize >= step ? (hiddenSize / step) * step : hiddenSize
        guard step > 1, maxValid >= step else {
            return min(max(1, rawRank), hiddenSize)
        }
        let clamped = min(max(step, rawRank), maxValid)
        let lower = (clamped / step) * step
        let upper = min(lower + step, maxValid)
        if upper == lower { return lower }
        return (clamped - lower) <= (upper - clamped) ? lower : upper
    }

    package static func projectionBytes(
        numExperts: Int,
        outDims: Int,
        inDims: Int,
        format: ExpertFormat
    ) -> Int64 {
        guard numExperts > 0, outDims > 0, inDims > 0 else { return 0 }
        let rows = Int64(numExperts) * Int64(outDims)
        switch format {
        case .dense(let bytesPerElement):
            return rows * Int64(inDims) * Int64(max(1, bytesPerElement))
        case .affine(let bits, let groupSize, let scaleBytes):
            let wordsPerRow = Int64((inDims * bits + 31) / 32)
            let groupsPerRow = Int64((inDims + max(1, groupSize) - 1) / max(1, groupSize))
            return rows * (wordsPerRow * 4 + groupsPerRow * Int64(max(1, scaleBytes) * 2))
        case .mxfp4:
            let wordsPerRow = Int64((inDims * 4 + 31) / 32)
            let groupsPerRow = Int64((inDims + 31) / 32)
            return rows * (wordsPerRow * 4 + groupsPerRow)
        case .nvfp4:
            let wordsPerRow = Int64((inDims * 4 + 31) / 32)
            let groupsPerRow = Int64((inDims + 15) / 16)
            return rows * (wordsPerRow * 4 + groupsPerRow) + Int64(numExperts) * 4
        }
    }

    package static func switchGLUBytes(
        geometry: Geometry,
        format: ExpertFormat,
        biasBytesPerElement: Int = 2
    ) -> Int64 {
        let gate = projectionBytes(
            numExperts: geometry.numExperts,
            outDims: geometry.intermediateSize,
            inDims: geometry.hiddenSize,
            format: format)
        let down = projectionBytes(
            numExperts: geometry.numExperts,
            outDims: geometry.hiddenSize,
            inDims: geometry.intermediateSize,
            format: format)
        let bias = biasTotalBytes(geometry: geometry, biasBytesPerElement: biasBytesPerElement)
        return gate * 2 + down + bias
    }

    package static func factorizedBytes(
        geometry: Geometry,
        spec: Spec,
        biasBytesPerElement: Int = 2
    ) -> Breakdown {
        let gate = projectionBytes(
            numExperts: geometry.numExperts,
            outDims: geometry.intermediateSize,
            inDims: spec.latentRank,
            format: spec.coreFormat)
        let downOut = spec.compressOutput ? spec.latentRank : geometry.hiddenSize
        let down = projectionBytes(
            numExperts: geometry.numExperts,
            outDims: downOut,
            inDims: geometry.intermediateSize,
            format: spec.coreFormat)
        let basisElem = Int64(max(1, spec.basisBytesPerElement))
        let inBases = Int64(spec.groups) * Int64(spec.latentRank) * Int64(geometry.hiddenSize) * basisElem
        let outBases = spec.compressOutput ? inBases : 0
        let metadata = Int64(geometry.numExperts) * 4
        let bias = biasTotalBytes(geometry: geometry, biasBytesPerElement: biasBytesPerElement)
        return Breakdown(
            coresBytes: gate * 2 + down,
            inputBasesBytes: inBases,
            outputBasesBytes: outBases,
            metadataBytes: metadata,
            biasBytes: bias)
    }

    package static func equalByteLatentRank(
        geometry: Geometry,
        groups: Int,
        compressOutput: Bool = true,
        coreFormat: ExpertFormat,
        baselineFormat: ExpertFormat,
        basisBytesPerElement: Int = 2
    ) -> Int? {
        let target = switchGLUBytes(geometry: geometry, format: baselineFormat)
        let step = coreFormat.groupSize
        let maxRank = geometry.hiddenSize >= step ? (geometry.hiddenSize / step) * step : geometry.hiddenSize
        var best: Int?
        var rank = step
        while rank <= maxRank {
            let spec = Spec(
                groups: groups,
                latentRank: rank,
                compressOutput: compressOutput,
                coreFormat: coreFormat,
                basisBytesPerElement: basisBytesPerElement)
            if factorizedBytes(geometry: geometry, spec: spec).totalBytes <= target {
                best = rank
            }
            rank += step
        }
        return best
    }

    package static let defaultBaselines: [ExpertFormat] = [
        .affine(bits: 3, groupSize: 64),
        .affine(bits: 2, groupSize: 64),
    ]

    package static func compareAgainstBaselines(
        geometry: Geometry,
        originalFormat: ExpertFormat,
        spec: Spec,
        baselines: [ExpertFormat] = defaultBaselines
    ) -> [BaselineComparison] {
        let origBytes = switchGLUBytes(geometry: geometry, format: originalFormat)
        let factBytes = factorizedBytes(geometry: geometry, spec: spec).totalBytes
        return baselines.map { format in
            BaselineComparison(
                label: format.label,
                baselineFormat: format,
                originalBytes: origBytes,
                baselineBytes: switchGLUBytes(geometry: geometry, format: format),
                factorizedBytes: factBytes,
                originalParameters: geometry.originalParameters)
        }
    }

    private static func biasTotalBytes(geometry: Geometry, biasBytesPerElement: Int) -> Int64 {
        guard geometry.hasBias else { return 0 }
        let elems = Int64(geometry.numExperts) * Int64(2 * geometry.intermediateSize + geometry.hiddenSize)
        return elems * Int64(max(1, biasBytesPerElement))
    }
}
