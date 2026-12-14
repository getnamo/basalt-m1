import Foundation
import MLX
import BasaltCore

struct EmbeddingIsotropy: Sendable, Codable, Equatable {
    static let eppsPulleyRowCap = 4096

    var count: Int
    var dimensions: Int
    var effectiveRank: Double
    var eppsPulley: Double
    var eppsPulleyRows: Int

    static func measure(
        _ embeddings: MLXArray, sliceCount: Int = 1024, seed: UInt64 = 42
    ) throws(BasaltError) -> EmbeddingIsotropy {
        guard embeddings.ndim == 2, embeddings.dim(0) >= 2 else {
            throw .invalidRequestStructure(details: "isotropy: expected a [count, dimensions] matrix of at least two embeddings")
        }
        let (count, dimensions) = (embeddings.dim(0), embeddings.dim(1))
        let x = embeddings.asType(.float32)
        let centered = x - x.mean(axis: 0, keepDims: true)
        let eigenvalues = try gramEigenvalues(centered).map { Double(max($0, 0)) }
        let singular = eigenvalues.map { $0.squareRoot() }
        let (energy, total) = (eigenvalues.reduce(0, +), singular.reduce(0, +))
        guard total > 0, total.isFinite else {
            throw .invalidRequestStructure(details: "isotropy: the embeddings are constant or not finite")
        }
        let entropy = singular.reduce(0.0) { $1 > 0 ? $0 - $1 / total * log($1 / total) : $0 }
        let rows = min(count, eppsPulleyRowCap)
        let picked = rows == count ? centered : centered.take(MLXArray((0 ..< rows).map { Int32($0 * count / rows) }), axis: 0)
        let unitVariance = picked * Float((Double(count * dimensions) / energy).squareRoot())
        let statistic = LeJEPALoss(sliceCount: sliceCount).sigRegLoss(unitVariance, seed: seed)
        return EmbeddingIsotropy(
            count: count, dimensions: dimensions, effectiveRank: exp(entropy),
            eppsPulley: Double(statistic.item(Float.self)), eppsPulleyRows: rows)
    }

    static func gramEigenvalues(_ centered: MLXArray) throws(BasaltError) -> [Float] {
        do {
            return try withError {
                let gram = WeightSpectrum.gram(rows: centered.dim(0), columns: centered.dim(1)) { centered[$0] }
                let values = MLXLinalg.eigvalsh(gram, stream: .cpu)
                eval(values)
                return values.asArray(Float.self)
            }
        } catch {
            throw .invalidRequestStructure(details: "isotropy: eigvalsh failed: \(error)")
        }
    }
}
