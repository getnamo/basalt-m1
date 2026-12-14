import Foundation

public enum EmbeddingInput: Sendable, Equatable {
    case text(String)
    case tokens([Int])
    case image(ImageInput)
}

public struct ImageTextSimilarity: Sendable, Equatable {
    public let cosines: [[Float]]
    public let logits: [[Float]]
    public let probabilities: [[Float]]

    public init(cosines: [[Float]], logits: [[Float]], probabilities: [[Float]]) {
        self.cosines = cosines
        self.logits = logits
        self.probabilities = probabilities
    }
}

public enum EmbeddingMath {
    public static func l2Normalized(_ vector: [Float], eps: Float = 1e-12) -> [Float] {
        var sumSquares: Double = 0
        for value in vector {
            let v = Double(value)
            sumSquares += v * v
        }
        let invNorm = Float(1.0 / sqrt(max(sumSquares, Double(eps))))
        return vector.map { $0 * invNorm }
    }

    public static func cosineSimilarity(_ a: [Float], _ b: [Float], eps: Float = 1e-12) -> Float {
        guard a.count == b.count, !a.isEmpty else { return 0 }
        var dot: Double = 0
        var normA: Double = 0
        var normB: Double = 0
        for index in a.indices {
            let x = Double(a[index])
            let y = Double(b[index])
            dot += x * y
            normA += x * x
            normB += y * y
        }
        let denom = sqrt(max(normA, Double(eps))) * sqrt(max(normB, Double(eps)))
        return Float(dot / denom)
    }

    public static func calibratedSimilarity(cosine: Float, logitScale: Float, logitBias: Float) -> (logit: Float, probability: Float) {
        let logit = cosine * exp(logitScale) + logitBias
        let probability = Float(1.0 / (1.0 + exp(-Double(logit))))
        return (logit, probability)
    }
}

public struct Embeddings: Sendable, Equatable {
    public let vectors: [[Float]]
    public let promptTokens: Int

    public init(vectors: [[Float]], promptTokens: Int) {
        self.vectors = vectors
        self.promptTokens = promptTokens
    }
}

public struct EmbeddingModelInfo: Sendable, Equatable {
    public let id: String
    public let task: ModelTask
    public let truncatesDimensions: Bool

    public init(id: String, task: ModelTask, truncatesDimensions: Bool = false) {
        self.id = id
        self.task = task
        self.truncatesDimensions = truncatesDimensions
    }
}

public protocol EmbeddingEngine: Sendable {
    var models: [EmbeddingModelInfo] { get }
    func embed(_ inputs: [EmbeddingInput], dimensions: Int?, yieldingTo gate: GenerationGate?) async throws(BasaltError) -> Embeddings
    func rerank(query: String, documents: [String], yieldingTo gate: GenerationGate?) async throws(BasaltError) -> [Double]
}

public enum EmbeddingLimits {
    public static let maxInputs = 512
    public static let maxTokens = 131_072
    public static let maxDocuments = 1_000
}

public struct BesideDecodeEmbeddingEngine: EmbeddingEngine {
    public let inner: any EmbeddingEngine

    public var models: [EmbeddingModelInfo] { inner.models }

    public static func serving(_ engine: (any EmbeddingEngine)?, besideDecode: Bool) -> (any EmbeddingEngine)? {
        guard let engine, besideDecode, !(engine is BesideDecodeEmbeddingEngine) else { return engine }
        return BesideDecodeEmbeddingEngine(inner: engine)
    }

    public func embed(_ inputs: [EmbeddingInput], dimensions: Int?, yieldingTo _: GenerationGate?) async throws(BasaltError) -> Embeddings {
        try await inner.embed(inputs, dimensions: dimensions, yieldingTo: nil)
    }

    public func rerank(query: String, documents: [String], yieldingTo gate: GenerationGate?) async throws(BasaltError) -> [Double] {
        try await inner.rerank(query: query, documents: documents, yieldingTo: gate)
    }
}
