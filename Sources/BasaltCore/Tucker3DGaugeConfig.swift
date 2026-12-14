import Foundation

public struct Tucker3DGaugeConfig: Sendable, Codable, Equatable {
    public static let surgeryType = "tucker3d_gaugerope"
    public static let cliSurgeryName = "tucker3d-gaugerope"
    public static let configKey = "tucker3d_gaugerope"
    public static let codecFileName = "tucker3d_gaugerope.safetensors"

    public var latentHeads: Int
    public var ropeRank: Int?
    public var nopeRank: Int?
    public var valueHeadRank: Int?
    public var valueRank: Int?
    public var inputRank: Int?
    public var hooiIterations: Int = 6
    public var whiteningDamping: Float = 1e-4
    public var obrRidge: Float = 1e-4

    public init(
        latentHeads: Int = 2,
        ropeRank: Int? = nil,
        nopeRank: Int? = nil,
        valueRank: Int? = nil,
        inputRank: Int? = nil
    ) {
        self.latentHeads = latentHeads
        self.ropeRank = ropeRank
        self.nopeRank = nopeRank
        self.valueRank = valueRank
        self.inputRank = inputRank
    }

    public func validate() throws(BasaltError) {
        guard latentHeads >= 1 else {
            throw .invalidRequestStructure(details: "tucker3d-gaugerope: latent_heads must be >= 1, got \(latentHeads)")
        }
        if let ropeRank, ropeRank < 2 || !ropeRank.isMultiple(of: 2) {
            throw .invalidRequestStructure(details: "tucker3d-gaugerope: rope_rank must be an even integer >= 2, got \(ropeRank)")
        }
        try validatePositiveOptional(nopeRank, name: "nope_rank")
        try validatePositiveOptional(valueHeadRank, name: "value_head_rank")
        try validatePositiveOptional(valueRank, name: "val_rank")
        try validatePositiveOptional(inputRank, name: "input_rank")
        guard (1 ... 32).contains(hooiIterations) else {
            throw .invalidRequestStructure(details: "tucker3d-gaugerope: hooi_iterations must be in 1...32")
        }
        guard whiteningDamping.isFinite, whiteningDamping > 0, obrRidge.isFinite, obrRidge >= 0 else {
            throw .invalidRequestStructure(details: "tucker3d-gaugerope: whitening_damping and obr_ridge must be finite and non-negative")
        }
    }

    private func validatePositiveOptional(_ value: Int?, name: String) throws(BasaltError) {
        if let value, value < 1 {
            throw .invalidRequestStructure(details: "tucker3d-gaugerope: \(name) must be >= 1, got \(value)")
        }
    }

    public func resolvedLayerRanks(
        kvHeads: Int,
        headDim: Int,
        rotaryDims: Int,
        hiddenSize: Int
    ) -> Tucker3DLayerRanks {
        let rH = min(max(1, latentHeads), kvHeads)
        let rR = min(max(2, ropeRank ?? rotaryDims), rotaryDims)
        let evenRR = max(2, (rR / 2) * 2)
        let dNope = max(0, headDim - rotaryDims)
        let rNope = dNope > 0 ? min(max(1, nopeRank ?? dNope), dNope) : 0
        let rHv = min(max(1, valueHeadRank ?? latentHeads), kvHeads)
        let rCv = min(max(1, valueRank ?? headDim), headDim)
        let rIn = min(max(1, inputRank ?? hiddenSize), hiddenSize)
        return Tucker3DLayerRanks(rH: rH, rR: evenRR, rNope: rNope, rHv: rHv, rCv: rCv, rIn: rIn)
    }
}

public struct Tucker3DLayerRanks: Sendable, Codable, Equatable {
    public var rH: Int
    public var rR: Int
    public var rHNope: Int
    public var rNope: Int
    public var rHv: Int
    public var rCv: Int
    public var rInK: Int
    public var rInV: Int

    public var keyLatentElements: Int { rH * rR + rHNope * rNope }
    public var valueLatentElements: Int { rHv * rCv }
    public var totalLatentElements: Int { keyLatentElements + valueLatentElements }

    public init(rH: Int, rR: Int, rNope: Int, rHv: Int, rCv: Int, rIn: Int) {
        self.rH = rH
        self.rR = rR
        self.rHNope = rNope > 0 ? rH : 0
        self.rNope = rNope
        self.rHv = rHv
        self.rCv = rCv
        self.rInK = rIn
        self.rInV = rIn
    }

    enum CodingKeys: String, CodingKey {
        case rH = "r_h"
        case rR = "r_r"
        case rHNope = "r_h_nope"
        case rNope = "r_nope"
        case rHv = "r_hv"
        case rCv = "r_cv"
        case rInK = "r_in_k"
        case rInV = "r_in_v"
    }
}

public struct Tucker3DLayerManifest: Sendable, Codable, Equatable {
    public var layerIndex: Int
    public var attentionPath: String
    public var qProjPath: String
    public var kProjPath: String
    public var vProjPath: String
    public var oProjPath: String
    public var kvHeads: Int
    public var attentionHeads: Int
    public var headDim: Int
    public var rotaryDims: Int
    public var ranks: Tucker3DLayerRanks
    public var keptPairIndices: [Int]
    public var invFreqSubset: [Float]
    public var kFactored: Bool
    public var vFactored: Bool

    public struct Paths: Sendable, Equatable {
        public let attn, q, k, v, o: String
        public init(attn: String, q: String, k: String, v: String, o: String) {
            (self.attn, self.q, self.k, self.v, self.o) = (attn, q, k, v, o)
        }
    }

    public struct Shape: Sendable, Equatable {
        public let kvHeads, attentionHeads, headDim, rotaryDims: Int
        public init(kvHeads: Int, attentionHeads: Int, headDim: Int, rotaryDims: Int) {
            (self.kvHeads, self.attentionHeads, self.headDim, self.rotaryDims) = (kvHeads, attentionHeads, headDim, rotaryDims)
        }
    }

    public struct RopeSubset: Sendable, Equatable {
        public let pairs: [Int]
        public let invFreq: [Float]
        public init(pairs: [Int], invFreq: [Float]) {
            (self.pairs, self.invFreq) = (pairs, invFreq)
        }
    }

    public struct Factored: Sendable, Equatable {
        public let k, v: Bool
        public init(k: Bool, v: Bool) {
            (self.k, self.v) = (k, v)
        }
    }

    public init(
        layerIndex: Int,
        paths: Paths,
        shape: Shape,
        ranks: Tucker3DLayerRanks,
        ropeSubset: RopeSubset,
        factored: Factored
    ) {
        self.layerIndex = layerIndex
        self.attentionPath = paths.attn
        self.qProjPath = paths.q
        self.kProjPath = paths.k
        self.vProjPath = paths.v
        self.oProjPath = paths.o
        self.kvHeads = shape.kvHeads
        self.attentionHeads = shape.attentionHeads
        self.headDim = shape.headDim
        self.rotaryDims = shape.rotaryDims
        self.ranks = ranks
        self.keptPairIndices = ropeSubset.pairs
        self.invFreqSubset = ropeSubset.invFreq
        self.kFactored = factored.k
        self.vFactored = factored.v
    }

    enum CodingKeys: String, CodingKey {
        case layerIndex = "layer_index"
        case attentionPath = "attention_path"
        case qProjPath = "q_proj_path"
        case kProjPath = "k_proj_path"
        case vProjPath = "v_proj_path"
        case oProjPath = "o_proj_path"
        case kvHeads = "kv_heads"
        case attentionHeads = "attention_heads"
        case headDim = "head_dim"
        case rotaryDims = "rotary_dims"
        case ranks
        case keptPairIndices = "kept_pair_indices"
        case invFreqSubset = "inv_freq_subset"
        case kFactored = "k_factored"
        case vFactored = "v_factored"
    }
}

public struct Tucker3DManifest: Sendable, Codable, Equatable {
    public var version: Int = 1
    public var surgeryType: String = Tucker3DGaugeConfig.surgeryType
    public var latentHeads: Int
    public var ropeRank: Int?
    public var valueRank: Int?
    public var nopeRank: Int?
    public var inputRank: Int?
    public var ropeBase: Float
    public var layers: [String: Tucker3DLayerManifest]

    public init(config: Tucker3DGaugeConfig, ropeBase: Float, layers: [String: Tucker3DLayerManifest]) {
        self.latentHeads = config.latentHeads
        self.ropeRank = config.ropeRank
        self.valueRank = config.valueRank
        self.nopeRank = config.nopeRank
        self.inputRank = config.inputRank
        self.ropeBase = ropeBase
        self.layers = layers
    }

    enum CodingKeys: String, CodingKey {
        case version
        case surgeryType = "surgery_type"
        case latentHeads = "latent_heads"
        case ropeRank = "rope_rank"
        case valueRank = "val_rank"
        case nopeRank = "nope_rank"
        case inputRank = "input_rank"
        case ropeBase = "rope_base"
        case layers
    }
}

public enum Tucker3DKVGeometry {
    public static func kvElementsPerToken(manifest: Tucker3DManifest) -> (total: Int, keys: Int) {
        var total = 0
        var keys = 0
        for layer in manifest.layers.values {
            keys += layer.ranks.keyLatentElements
            total += layer.ranks.totalLatentElements
        }
        return (total, keys)
    }
}
