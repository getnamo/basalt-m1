import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Inverted-file search over e-means lists: exact at full probe, recall against brute force, list balance (#930)", .serialized)
struct InvertedFileIndexTests {
    static func gaussian(_ rows: Int, _ dimensions: Int, seed: UInt64) -> MLXArray {
        MLXRandom.normal([rows, dimensions], dtype: .float32, key: MLXRandom.key(seed))
    }

    static func index(_ points: MLXArray, lists: Int, epochs: Double = 2.5) throws -> InvertedFileIndex {
        try EMeans.invertedFile(points, config: EMeansConfig(clusters: lists, epochs: epochs, seed: 3))
    }

    @Test("Probing every list returns the brute-force neighbours with the same distances in the same order")
    func fullProbeIsBruteForce() throws {
        let index = try Self.index(Self.gaussian(600, 16, seed: 1), lists: 16)
        let queries = Self.gaussian(24, 16, seed: 2).asArray(Float.self)
        #expect(index.lists.reduce(0) { $0 + $1.count } == 600)
        for row in 0 ..< 24 {
            let query = index.row(row, of: queries)
            let exact = index.exact(query, k: 10)
            #expect(exact.count == 10)
            #expect(index.search(query, k: 10, nprobe: 16) == exact)
        }
        let truth = index.exactNeighbors(queries: queries, k: 10)
        #expect(index.recall(queries: queries, truth: truth, nprobe: 16) == 1)
    }

    @Test("Recall@10 never falls as more lists are probed, is below 1 at one list and reaches 1 at all of them")
    func recallGrowsWithProbes() throws {
        let index = try Self.index(Self.gaussian(2000, 16, seed: 4), lists: 32)
        let queries = Self.gaussian(40, 16, seed: 5).asArray(Float.self)
        let truth = index.exactNeighbors(queries: queries, k: 10)
        let recalls = [1, 4, 16, 32].map { index.recall(queries: queries, truth: truth, nprobe: $0) }
        #expect(zip(recalls, recalls.dropFirst()).allSatisfy { $0 <= $1 }, "\(recalls)")
        #expect(recalls[0] > 0 && recalls[0] < 1 && recalls[3] == 1, "\(recalls)")
    }

    @Test("An isotropic Gaussian set gives lists of more equal size than the same set stretched 30× along one axis")
    func isotropicIsMoreBalanced() throws {
        let points = Self.gaussian(4096, 32, seed: 6)
        let stretch = MLXArray([Float(30)] + [Float](repeating: 1, count: 31))
        let isotropic = try Self.index(points, lists: 32, epochs: 8).statistics
        let stretched = try Self.index(points * stretch, lists: 32, epochs: 8).statistics
        #expect(isotropic.listGini < stretched.listGini, "\(isotropic) against \(stretched)")
        #expect(isotropic.vectors == 4096 && isotropic.lists == 32)
        #expect(isotropic.relativeQuantizationError > 0 && isotropic.relativeQuantizationError < 1)
    }

    @Test("Statistics of a hand-built index: error per vector, its share of the spread, list Gini, max-to-mean and empty lists")
    func statisticsByHand() throws {
        let index = try InvertedFileIndex(
            vectors: [0, 0, 2, 0, 0, 2, 10, 10], centroids: [0, 0, 10, 10, 50, 50], dimensions: 2, assignments: [0, 0, 0, 1])
        let statistics = index.statistics
        #expect(statistics.lists == 3 && statistics.vectors == 4 && statistics.emptyLists == 1)
        #expect(statistics.quantizationError == 2)
        #expect(abs(statistics.relativeQuantizationError - 8.0 / 136.0) < 1e-9)
        #expect(abs(statistics.listGini - 0.5) < 1e-9)
        #expect(abs(statistics.maxToMeanListSize - 2.25) < 1e-9)
        #expect(index.search([9, 9], k: 1, nprobe: 1) == [InvertedFileIndex.Hit(index: 3, distance: 2)])
        #expect(index.search([1, 0], k: 2, nprobe: 1).map(\.index) == [0, 1])
        #expect(index.search([1, 0], k: 5, nprobe: 3).count == 4)
    }

    @Test("Assignments outside the lists, an empty set and a shape mismatch are refused")
    func refusesBadShapes() {
        #expect(throws: EMeansError.self) {
            try InvertedFileIndex(vectors: [0, 0, 1, 1], centroids: [0, 0], dimensions: 2, assignments: [0, 1])
        }
        #expect(throws: EMeansError.self) {
            try InvertedFileIndex(vectors: [], centroids: [0, 0], dimensions: 2, assignments: [])
        }
        #expect(throws: EMeansError.self) {
            try InvertedFileIndex(vectors: [0, 0, 1], centroids: [0, 0], dimensions: 2, assignments: [0, 0])
        }
    }
}
