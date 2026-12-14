import Foundation

public struct InvertedFileStatistics: Sendable, Codable, Equatable {
    public var lists: Int
    public var vectors: Int
    public var quantizationError: Double
    public var relativeQuantizationError: Double
    public var listGini: Double
    public var maxToMeanListSize: Double
    public var emptyLists: Int
}

public struct InvertedFileIndex: Sendable, Equatable {
    public struct Hit: Sendable, Equatable {
        public let index: Int
        public let distance: Float
    }

    public let dimensions: Int
    public let vectors: [Float]
    public let centroids: [Float]
    public let lists: [[Int]]

    public var count: Int { vectors.count / dimensions }

    public init(vectors: [Float], centroids: [Float], dimensions: Int, assignments: [Int32]) throws(EMeansError) {
        guard dimensions >= 1 else { throw .invalidDimension(dimensions) }
        guard !assignments.isEmpty, !centroids.isEmpty, centroids.count.isMultiple(of: dimensions),
              vectors.count == assignments.count * dimensions else {
            throw .invalidInput("inverted file: vectors, centroids and assignments disagree on the shape")
        }
        var lists = [[Int]](repeating: [], count: centroids.count / dimensions)
        for (index, list) in assignments.enumerated() {
            guard lists.indices.contains(Int(list)) else {
                throw .invalidInput("inverted file: vector \(index) is assigned to list \(list), outside 0..<\(lists.count)")
            }
            lists[Int(list)].append(index)
        }
        self.dimensions = dimensions
        self.vectors = vectors
        self.centroids = centroids
        self.lists = lists
    }

    public func search(_ query: [Float], k: Int, nprobe: Int) -> [Hit] {
        guard query.count == dimensions, k > 0, nprobe > 0 else { return [] }
        let probed = Self.nearest(Self.distances(query, rows: centroids, candidates: lists.indices, dimensions: dimensions), nprobe)
        let candidates = probed.flatMap { lists[$0.index] }
        return Self.nearest(Self.distances(query, rows: vectors, candidates: candidates, dimensions: dimensions), k)
    }

    public func exact(_ query: [Float], k: Int) -> [Hit] {
        guard query.count == dimensions, k > 0 else { return [] }
        return Self.nearest(Self.distances(query, rows: vectors, candidates: 0 ..< count, dimensions: dimensions), k)
    }

    public func exactNeighbors(queries: [Float], k: Int) -> [[Int]] {
        (0 ..< queries.count / dimensions).map { row in exact(self.row(row, of: queries), k: k).map(\.index) }
    }

    public func recall(queries: [Float], truth: [[Int]], nprobe: Int) -> Double {
        guard !truth.isEmpty, truth.count == queries.count / dimensions else { return .nan }
        var found = 0
        var wanted = 0
        for (row, neighbors) in truth.enumerated() {
            let expected = Set(neighbors)
            let hits = search(self.row(row, of: queries), k: expected.count, nprobe: nprobe)
            found += hits.count(where: { expected.contains($0.index) })
            wanted += expected.count
        }
        return wanted > 0 ? Double(found) / Double(wanted) : .nan
    }

    public var statistics: InvertedFileStatistics {
        let balance = MoELoadBalanceMath.evaluate(counts: lists.map(\.count))
        var mean = [Float](repeating: 0, count: dimensions)
        for (offset, value) in vectors.enumerated() { mean[offset % dimensions] += value / Float(count) }
        let spread = Self.total(Self.distances(mean, rows: vectors, candidates: 0 ..< count, dimensions: dimensions))
        var error = 0.0
        for (list, members) in lists.enumerated() {
            error += Self.total(Self.distances(row(list, of: centroids), rows: vectors, candidates: members, dimensions: dimensions))
        }
        return InvertedFileStatistics(
            lists: lists.count, vectors: count, quantizationError: error / Double(count),
            relativeQuantizationError: spread > 0 ? error / spread : 0,
            listGini: balance.gini, maxToMeanListSize: balance.maxToMeanRatio, emptyLists: balance.deadExpertCount)
    }

    func row(_ row: Int, of rows: [Float]) -> [Float] {
        Array(rows[row * dimensions ..< (row + 1) * dimensions])
    }

    static func total(_ hits: [Hit]) -> Double {
        hits.reduce(0.0) { $0 + Double($1.distance) }
    }

    static func nearest(_ hits: [Hit], _ limit: Int) -> [Hit] {
        Array(hits.sorted { ($0.distance, $0.index) < ($1.distance, $1.index) }.prefix(limit))
    }

    static func distances(_ query: [Float], rows: [Float], candidates: some Sequence<Int>, dimensions: Int) -> [Hit] {
        query.withUnsafeBufferPointer { q in
            rows.withUnsafeBufferPointer { r in
                candidates.map { row -> Hit in
                    let base = row * dimensions
                    var sum: Float = 0
                    for offset in 0 ..< dimensions {
                        let delta = q[offset] - r[base + offset]
                        sum += delta * delta
                    }
                    return Hit(index: row, distance: sum)
                }
            }
        }
    }
}
