import BasaltCore
import MLX

public extension EMeans {
    static func invertedFile(_ points: MLXArray, config: EMeansConfig) throws(EMeansError) -> InvertedFileIndex {
        let centroids = try fit(points, config: config).centroids.asType(.float32)
        let x = points.asType(.float32)
        let rows = x.dim(0)
        let chunk = max(1, 4_194_304 / max(1, config.clusters))
        var assignments: [Int32] = []
        assignments.reserveCapacity(rows)
        for start in stride(from: 0, to: rows, by: chunk) {
            let nearest = nearestIndices(
                points: x[start ..< min(rows, start + chunk)], centroids: centroids, precision: config.assignmentDType)
            assignments.append(contentsOf: nearest.asArray(Int32.self))
        }
        return try InvertedFileIndex(
            vectors: x.asArray(Float.self), centroids: centroids.asArray(Float.self), dimensions: x.dim(1),
            assignments: assignments)
    }
}
