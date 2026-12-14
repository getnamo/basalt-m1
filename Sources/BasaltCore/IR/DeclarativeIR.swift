import CryptoKit
import Foundation

public enum DeclarativeIRDType: String, Sendable, Codable, Equatable, CaseIterable, Hashable {
    case bool = "bool"
    case uint8 = "uint8"
    case uint16 = "uint16"
    case uint32 = "uint32"
    case uint64 = "uint64"
    case int8 = "int8"
    case int16 = "int16"
    case int32 = "int32"
    case int64 = "int64"
    case float16 = "float16"
    case bfloat16 = "bfloat16"
    case float32 = "float32"
    case float64 = "float64"
    case fp8E4M3 = "fp8_e4m3"
    case qPackedU32 = "q_packed_u32"

    private static let bsltByWireName: [String: BSLTTensorDType] = Dictionary(
        uniqueKeysWithValues: BSLTTensorDType.allCases.map { ($0.wireName, $0) }
    )

    public init?(bsltDType: BSLTTensorDType) {
        self.init(rawValue: bsltDType.wireName)
    }

    public var bsltDType: BSLTTensorDType {
        Self.bsltByWireName[rawValue] ?? .float32
    }
}

public struct DeclarativeIRTensorSpec: Sendable, Codable, Equatable, Hashable {
    public let name: String
    public let dtype: DeclarativeIRDType
    public let shape: [Int]

    public init(name: String, dtype: DeclarativeIRDType, shape: [Int]) {
        self.name = name
        self.dtype = dtype
        self.shape = shape
    }
}

public enum DeclarativeIROp: String, Sendable, Codable, Equatable, CaseIterable, Hashable {
    case rmsNorm = "rms_norm"
    case layerNorm = "layer_norm"
    case rope = "rope"
    case sdpa = "sdpa"
    case gatedDeltaStep = "gated_delta_step"
    case fusedMoEDispatch = "fused_moe_dispatch"
    case quantizedMatmul = "quantized_matmul"
    case matmul = "matmul"
    case add = "add"
    case sub = "sub"
    case mul = "mul"
    case div = "div"
    case silu = "silu"
    case gelu = "gelu"
    case relu = "relu"
    case softmax = "softmax"
    case transpose = "transpose"
    case reshape = "reshape"
    case slice = "slice"
    case concat = "concat"
    case embedding = "embedding"
    case cast = "cast"
    case reduceSum = "reduce_sum"
    case reduceMean = "reduce_mean"
    case constant = "constant"
}

public struct DeclarativeIRAttributes: Sendable, Codable, Equatable, Hashable {
    public var eps: Double?
    public var dims: Int?
    public var base: Double?
    public var scale: Double?
    public var traditional: Bool?
    public var offset: Int?
    public var causal: Bool?
    public var topK: Int?
    public var normTopkProb: Bool?
    public var softmaxBeforeTopK: Bool?
    public var activation: String?
    public var groupSize: Int?
    public var bits: Int?
    public var quantMode: String?
    public var transposeA: Bool?
    public var transposeB: Bool?
    public var axis: Int?
    public var axes: [Int]?
    public var keepDims: Bool?
    public var shape: [Int]?
    public var starts: [Int]?
    public var ends: [Int]?
    public var steps: [Int]?
    public var dtype: DeclarativeIRDType?
    public var scalarFloat: Double?
    public var scalarInt: Int?
    public var scalarBool: Bool?
    public var valuesFloat: [Double]?
    public var valuesInt: [Int]?
    public var layerIndex: Int?

    public init() {}

    public init(_ configure: (inout DeclarativeIRAttributes) -> Void) {
        self.init()
        configure(&self)
    }

    enum CodingKeys: String, CodingKey {
        case eps, dims, base, scale, traditional, offset, causal, activation, bits, axis, axes, shape, starts, ends, steps, dtype, topK = "top_k", normTopkProb = "norm_topk_prob", softmaxBeforeTopK = "softmax_before_top_k", groupSize = "group_size", quantMode = "quant_mode", transposeA = "transpose_a", transposeB = "transpose_b", keepDims = "keep_dims", scalarFloat = "scalar_float", scalarInt = "scalar_int", scalarBool = "scalar_bool", valuesFloat = "values_float", valuesInt = "values_int", layerIndex = "layer_index"
    }
}

public struct DeclarativeIRNode: Sendable, Codable, Equatable, Hashable {
    public let id: String
    public let op: DeclarativeIROp
    public let inputs: [String]
    public let outputs: [String]
    public let attributes: DeclarativeIRAttributes

    public init(
        id: String,
        op: DeclarativeIROp,
        inputs: [String],
        outputs: [String],
        attributes: DeclarativeIRAttributes = DeclarativeIRAttributes()
    ) {
        self.id = id
        self.op = op
        self.inputs = inputs
        self.outputs = outputs
        self.attributes = attributes
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try container.decode(String.self, forKey: .id)
        self.op = try container.decode(DeclarativeIROp.self, forKey: .op)
        self.inputs = try container.decode([String].self, forKey: .inputs)
        self.outputs = try container.decode([String].self, forKey: .outputs)
        self.attributes = try container.decodeIfPresent(DeclarativeIRAttributes.self, forKey: .attributes) ?? DeclarativeIRAttributes()
    }
}

public struct DeclarativeIRLayerTap: Sendable, Codable, Equatable, Hashable {
    public let layerIndex: Int
    public let value: String

    public init(layerIndex: Int, value: String) {
        self.layerIndex = layerIndex
        self.value = value
    }

    enum CodingKeys: String, CodingKey {
        case layerIndex = "layer_index"
        case value
    }
}

public struct DeclarativeIRGraph: Sendable, Codable, Equatable, Hashable {
    public static let currentIRVersion = "1.0.0"

    public let irVersion: String
    public let modelName: String
    public let inputs: [DeclarativeIRTensorSpec]
    public let weights: [DeclarativeIRTensorSpec]
    public let nodes: [DeclarativeIRNode]
    public let outputs: [String]
    public var layerOutputTaps: [DeclarativeIRLayerTap]
    public var finalHiddenOutput: String?

    public init(
        irVersion: String = DeclarativeIRGraph.currentIRVersion,
        modelName: String,
        inputs: [DeclarativeIRTensorSpec],
        weights: [DeclarativeIRTensorSpec],
        nodes: [DeclarativeIRNode],
        outputs: [String]
    ) {
        self.irVersion = irVersion
        self.modelName = modelName
        self.inputs = inputs
        self.weights = weights
        self.nodes = nodes
        self.outputs = outputs
        self.layerOutputTaps = []
        self.finalHiddenOutput = nil
    }

    public func withTaps(
        _ layerOutputTaps: [DeclarativeIRLayerTap] = [],
        finalHiddenOutput: String? = nil
    ) -> DeclarativeIRGraph {
        var copy = self
        copy.layerOutputTaps = layerOutputTaps
        copy.finalHiddenOutput = finalHiddenOutput
        return copy
    }

    enum CodingKeys: String, CodingKey {
        case irVersion = "ir_version"
        case modelName = "model_name"
        case inputs, weights, nodes, outputs
        case layerOutputTaps = "layer_output_taps"
        case finalHiddenOutput = "final_hidden_output"
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.irVersion = try container.decode(String.self, forKey: .irVersion)
        self.modelName = try container.decode(String.self, forKey: .modelName)
        self.inputs = try container.decode([DeclarativeIRTensorSpec].self, forKey: .inputs)
        self.weights = try container.decode([DeclarativeIRTensorSpec].self, forKey: .weights)
        self.nodes = try container.decode([DeclarativeIRNode].self, forKey: .nodes)
        self.outputs = try container.decode([String].self, forKey: .outputs)
        self.layerOutputTaps = try container.decodeIfPresent([DeclarativeIRLayerTap].self, forKey: .layerOutputTaps) ?? []
        self.finalHiddenOutput = try container.decodeIfPresent(String.self, forKey: .finalHiddenOutput)
    }

    public func canonicalJSONData() throws(BasaltError) -> Data {
        try DeclarativeIRValidator.validate(self)
        return try CanonicalManifestDigest.canonicalJSONData(self)
    }

    public func canonicalJSON() throws(BasaltError) -> String {
        String(decoding: try canonicalJSONData(), as: UTF8.self)
    }

    public func sha256Digest() throws(BasaltError) -> String {
        CanonicalManifestDigest.sha256Hex(of: try canonicalJSONData())
    }

    public func tlvEntry(flags: UInt16 = 0) throws(BasaltError) -> BSLTTLVEntry {
        BSLTTLVEntry(type: .declarativeIR, flags: flags, value: try canonicalJSONData())
    }

    public static func decode(fromCanonicalJSON data: Data) throws(BasaltError) -> DeclarativeIRGraph {
        let decoded: DeclarativeIRGraph
        do {
            decoded = try JSONDecoder().decode(DeclarativeIRGraph.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(
                path: "declarative_ir.json",
                reason: "invalid DeclarativeIR JSON: \(error.localizedDescription)"
            )
        }
        try DeclarativeIRValidator.validate(decoded)
        return decoded
    }

    public static func decode(fromTLV entry: BSLTTLVEntry) throws(BasaltError) -> DeclarativeIRGraph {
        guard entry.type == .declarativeIR else {
            throw .modelConfigurationInvalid(
                path: "declarative_ir.tlv",
                reason: "expected TLV type declarative_ir (4), got \(entry.type.rawValue)"
            )
        }
        return try decode(fromCanonicalJSON: entry.value)
    }

    public static func decode(from manifest: BSLTArtifactManifest) throws(BasaltError) -> DeclarativeIRGraph {
        guard let payload = manifest.tlvValue(for: .declarativeIR) else {
            throw .modelConfigurationInvalid(
                path: "artifact.bslt",
                reason: "missing declarative_ir (TLV type 4) in .bslt manifest"
            )
        }
        return try decode(fromCanonicalJSON: payload)
    }
}
