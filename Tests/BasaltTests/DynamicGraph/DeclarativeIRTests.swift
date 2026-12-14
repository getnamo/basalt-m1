import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

private struct ExoticReferencePayload: Decodable {
    struct InputTensor: Decodable {
        let dtype: String
        let shape: [Int]
        let values: [Int32]
    }

    let topology: String
    let inputs: [String: InputTensor]
    let referenceLogits: [Float]
    let referenceGreedyTokens: [Int32]

    enum CodingKeys: String, CodingKey {
        case topology, inputs
        case referenceLogits = "reference_logits"
        case referenceGreedyTokens = "reference_greedy_tokens"
    }
}

private enum DeclarativeIRTestHelpers {
    static func repoRoot() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    static func runPythonExporter(topology: String, bsltURL: URL, refURL: URL) throws {
        let exporterDir = repoRoot().appending(path: "tools/basalt-export")
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = [
            "python3", "-m", "basalt_export.cli",
            "--synthetic-exotic", topology,
            "--output", bsltURL.path,
            "--emit-reference-json", refURL.path,
            "--json",
        ]
        process.environment = [
            "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
            "PYTHONPATH": exporterDir.path,
            "PYTHONDONTWRITEBYTECODE": "1",
        ]
        let stdout = Pipe()
        let stderr = Pipe()
        process.standardOutput = stdout
        process.standardError = stderr
        try process.run()
        _ = stdout.fileHandleForReading.readDataToEndOfFile()
        let errData = stderr.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        #expect(process.terminationStatus == 0, "basalt_export failed: \(String(decoding: errData, as: UTF8.self))")
    }

    static func buildTopology(from manifest: BSLTArtifactManifest, sourcePath: String) -> CheckpointTopology {
        let descriptors = manifest.tensors.map { t in
            TensorDescriptor(
                name: t.name,
                shape: t.shape.map(Int.init),
                dtype: t.dtype == .uint32 ? "U32" : "F32",
                byteOffset: Int64(t.dataOffset),
                byteLength: Int64(t.dataByteLength),
                shardID: "model.bslt"
            )
        }
        let summary = CheckpointTopology.SourceSummary(
            sourcePath: sourcePath,
            shardNames: ["model.bslt"],
            totalFileBytes: Int64(manifest.header.payloadBaseOffset + manifest.header.payloadTotalBytes),
            tensorCount: descriptors.count,
            metadata: ["format": "bslt"]
        )
        let partitions = CheckpointTopology.Partitions(
            layers: [:],
            embeddingsAndHeads: [],
            multimodalTowers: [],
            auxiliaryBuffers: descriptors
        )
        return CheckpointTopology(
            summary: summary,
            partitions: partitions,
            quantization: QuantizationMetadataHint(),
            config: ConfigSnapshot(rawFields: ["trust_remote_code": .bool(true)])
        )
    }

    static func greedyArgmax(_ logits: MLXArray) -> [Int32] {
        let ids = argMax(logits, axis: -1).asType(.int32)
        eval(ids)
        return ids.asArray(Int32.self)
    }
}

@Suite("BSL-401 DeclarativeIR Validation, Canonical TLV, Zero-Python Interpreter & Exotic End-to-End Parity", .serialized)
struct DeclarativeIRTests {
    @Test("DeclarativeIRValidator rejects cycles, self-loops, duplicate value names, and undefined references")
    func validatorRejectsCyclesAndDuplicates() {
        let baseInput = DeclarativeIRTensorSpec(name: "x", dtype: .float32, shape: [1, 4])

        let cycleGraph = DeclarativeIRGraph(
            modelName: "cycle_net",
            inputs: [baseInput],
            weights: [],
            nodes: [
                DeclarativeIRNode(id: "n0", op: .add, inputs: ["x", "b"], outputs: ["a"]),
                DeclarativeIRNode(id: "n1", op: .add, inputs: ["a", "x"], outputs: ["b"]),
            ],
            outputs: ["b"]
        )
        #expect(throws: BasaltError.self) { try DeclarativeIRValidator.validate(cycleGraph) }

        let selfLoop = DeclarativeIRGraph(
            modelName: "self_loop",
            inputs: [baseInput],
            weights: [],
            nodes: [DeclarativeIRNode(id: "n0", op: .add, inputs: ["x", "y"], outputs: ["y"])],
            outputs: ["y"]
        )
        #expect(throws: BasaltError.self) { try DeclarativeIRValidator.validate(selfLoop) }

        let duplicateOut = DeclarativeIRGraph(
            modelName: "dup_out",
            inputs: [baseInput],
            weights: [],
            nodes: [
                DeclarativeIRNode(id: "n0", op: .relu, inputs: ["x"], outputs: ["dup"]),
                DeclarativeIRNode(id: "n1", op: .silu, inputs: ["x"], outputs: ["dup"]),
            ],
            outputs: ["dup"]
        )
        #expect(throws: BasaltError.self) { try DeclarativeIRValidator.validate(duplicateOut) }

        let undefinedRef = DeclarativeIRGraph(
            modelName: "undef_ref",
            inputs: [baseInput],
            weights: [],
            nodes: [DeclarativeIRNode(id: "n0", op: .relu, inputs: ["missing"], outputs: ["y"])],
            outputs: ["y"]
        )
        #expect(throws: BasaltError.self) { try DeclarativeIRValidator.validate(undefinedRef) }
    }

    @Test("DeclarativeIRValidator rejects non-finite constants")
    func validatorRejectsNonFiniteConstants() {
        let baseInput = DeclarativeIRTensorSpec(name: "x", dtype: .float32, shape: [1, 4])

        let nanConst = DeclarativeIRGraph(
            modelName: "nan_const",
            inputs: [baseInput],
            weights: [],
            nodes: [
                DeclarativeIRNode(
                    id: "c0",
                    op: .constant,
                    inputs: [],
                    outputs: ["bad_c"],
                    attributes: DeclarativeIRAttributes { $0.dtype = .float32; $0.scalarFloat = .nan }
                ),
                DeclarativeIRNode(id: "n0", op: .add, inputs: ["x", "bad_c"], outputs: ["y"]),
            ],
            outputs: ["y"]
        )
        #expect(throws: BasaltError.self) { try DeclarativeIRValidator.validate(nanConst) }

        let infArrayConst = DeclarativeIRGraph(
            modelName: "inf_const",
            inputs: [baseInput],
            weights: [],
            nodes: [
                DeclarativeIRNode(
                    id: "c0",
                    op: .constant,
                    inputs: [],
                    outputs: ["bad_v"],
                    attributes: DeclarativeIRAttributes {
                        $0.dtype = .float32
                        $0.shape = [2]
                        $0.valuesFloat = [1.0, .infinity]
                    }
                ),
                DeclarativeIRNode(id: "n0", op: .add, inputs: ["x", "bad_v"], outputs: ["y"]),
            ],
            outputs: ["y"]
        )
        #expect(throws: BasaltError.self) { try DeclarativeIRValidator.validate(infArrayConst) }
    }

    @Test("DeclarativeIRValidator rejects negative eps and DJ-1/DJ-5 bounds violations")
    func validatorRejectsBoundsViolations() {
        let baseInput = DeclarativeIRTensorSpec(name: "x", dtype: .float32, shape: [1, 4])

        let negativeEps = DeclarativeIRGraph(
            modelName: "neg_eps",
            inputs: [baseInput],
            weights: [],
            nodes: [
                DeclarativeIRNode(
                    id: "n0",
                    op: .rmsNorm,
                    inputs: ["x"],
                    outputs: ["y"],
                    attributes: DeclarativeIRAttributes { $0.eps = -1e-5 }
                ),
            ],
            outputs: ["y"]
        )
        #expect(throws: BasaltError.self) { try DeclarativeIRValidator.validate(negativeEps) }

        let badRank = DeclarativeIRGraph(
            modelName: "bad_rank",
            inputs: [DeclarativeIRTensorSpec(name: "x", dtype: .float32, shape: [Int](repeating: 1, count: 17))],
            weights: [],
            nodes: [DeclarativeIRNode(id: "n0", op: .relu, inputs: ["x"], outputs: ["y"])],
            outputs: ["y"]
        )
        #expect(throws: BasaltError.self) { try DeclarativeIRValidator.validate(badRank) }
    }

    @Test("DeclarativeIRGraph canonical JSON, TLV type 4 round-trip, and topological sorting of valid out-of-order DAG")
    func canonicalJSONTLVRoundTripAndTopologicalSort() throws {
        let graph = DeclarativeIRGraph(
            modelName: "out_of_order_dag",
            inputs: [DeclarativeIRTensorSpec(name: "x", dtype: .float32, shape: [1, 4])],
            weights: [],
            nodes: [
                DeclarativeIRNode(id: "n_last", op: .relu, inputs: ["mid"], outputs: ["out"]),
                DeclarativeIRNode(id: "n_first", op: .silu, inputs: ["x"], outputs: ["mid"]),
            ],
            outputs: ["out"]
        ).withTaps([DeclarativeIRLayerTap(layerIndex: 0, value: "mid")], finalHiddenOutput: "out")
        let sorted = try DeclarativeIRValidator.topologicalOrder(graph)
        #expect(sorted.map(\.id) == ["n_first", "n_last"])

        let tlv = try graph.tlvEntry()
        #expect(tlv.type == .declarativeIR)
        #expect(tlv.type.rawValue == 4)
        let decoded = try DeclarativeIRGraph.decode(fromTLV: tlv)
        #expect(decoded == graph)
        #expect(try decoded.sha256Digest() == graph.sha256Digest())

        let x = MLXArray([Float(-1.0), 0.5, 2.0, -0.25], [1, 4])
        let res = try DeclarativeIRInterpreter.run(graph: decoded, inputs: ["x": x], weights: [:])
        let out = try #require(res.logits)
        eval(out)
        #expect(out.shape == [1, 4])
        #expect(res.layerSnapshots[0] != nil)
        #expect(res.finalHiddenState != nil)
    }
}

@Suite("BSL-401 DeclarativeIR End-to-End Parity & Zero-Python Gates", .serialized)
struct DeclarativeIREndToEndTests {
    @Test(
        "Python basalt-export -> .bslt -> ArchitectureIntrospector BSL-401 rejection -> DeclarativeIRInterpreter parity",
        arguments: ["exotic_gated_norm_attn", "exotic_gated_delta_hybrid", "exotic_moe_quantized"]
    )
    func endToEndPythonExporterToSwiftInterpreterParity(topologyName: String) throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "ir-e2e-\(topologyName)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let bsltURL = dir.appending(component: "\(topologyName).bslt")
        let refURL = dir.appending(component: "\(topologyName).ref.json")
        try DeclarativeIRTestHelpers.runPythonExporter(topology: topologyName, bsltURL: bsltURL, refURL: refURL)

        let mapping = try BSLTFileMapping(url: bsltURL, verifyIntegrity: true)
        try mapping.verifyTensorDigests()
        #expect(mapping.manifest.header.flags.contains(.hasDeclarativeIR))
        #expect(mapping.manifest.tlvValue(for: .declarativeIR) != nil)
        #expect(mapping.manifest.tlvValue(for: .modelConfigJSON) != nil)

        let topology = DeclarativeIRTestHelpers.buildTopology(from: mapping.manifest, sourcePath: bsltURL.path)
        let inspected = ArchitectureIntrospector().inspect(topology)
        #expect(inspected.requiresExoticIR)
        #expect(inspected.diagnostic?.code == ArchitectureDiagnostic.exoticIRCode)
        do {
            _ = try ArchitectureIntrospector().validateFailClosed(topology)
            Issue.record("Expected ArchitectureIntrospector.validateFailClosed to reject exotic topology \(topologyName)")
        } catch let error {
            #expect(error.localizedDescription.contains(ArchitectureDiagnostic.exoticIRCode))
        }

        let refData = try Data(contentsOf: refURL)
        let ref = try JSONDecoder().decode(ExoticReferencePayload.self, from: refData)
        var inputs: [String: MLXArray] = [:]
        for (name, spec) in ref.inputs {
            inputs[name] = MLXArray(spec.values, spec.shape)
        }

        let tap = BufferedHiddenStateTap(capturesAllLayers: true)
        let result = try DeclarativeIRInterpreter.run(mapping: mapping, inputs: inputs, tap: tap)
        (consume mapping).close()
        let logits = try #require(result.logits)
        eval(logits)

        let actual = logits.asType(.float32).asArray(Float.self)
        #expect(actual.count == ref.referenceLogits.count)
        let maxDelta = zip(actual, ref.referenceLogits).map { abs($0 - $1) }.max() ?? Float.infinity
        #expect(maxDelta <= 1e-3, "topology \(topologyName) maxDelta \(maxDelta) exceeded 1e-3")

        let actualTokens = DeclarativeIRTestHelpers.greedyArgmax(logits)
        #expect(actualTokens == ref.referenceGreedyTokens)
        #expect(tap.layerStates[0] != nil)
        #expect(tap.finalHiddenState != nil)
    }

    @Test("DeclarativeIRInterpreter executes reduceSum, constant, cast, and router-only fusedMoEDispatch")
    func remainingPrimitivesAndRouterOnlyMoE() throws {
        let graph = DeclarativeIRGraph(
            modelName: "primitives_router",
            inputs: [DeclarativeIRTensorSpec(name: "logits", dtype: .float32, shape: [1, 2, 4])],
            weights: [],
            nodes: [
                DeclarativeIRNode(
                    id: "c_scale",
                    op: .constant,
                    inputs: [],
                    outputs: ["scale"],
                    attributes: DeclarativeIRAttributes { $0.dtype = .float32; $0.scalarFloat = 2.0 }
                ),
                DeclarativeIRNode(id: "scaled", op: .mul, inputs: ["logits", "scale"], outputs: ["scaled_logits"]),
                DeclarativeIRNode(
                    id: "router",
                    op: .fusedMoEDispatch,
                    inputs: ["scaled_logits"],
                    outputs: ["top_idx", "top_w"],
                    attributes: DeclarativeIRAttributes {
                        $0.topK = 2
                        $0.normTopkProb = true
                        $0.softmaxBeforeTopK = true
                    }
                ),
                DeclarativeIRNode(
                    id: "sum_w",
                    op: .reduceSum,
                    inputs: ["top_w"],
                    outputs: ["sum_out"],
                    attributes: DeclarativeIRAttributes { $0.axes = [-1]; $0.keepDims = false }
                ),
                DeclarativeIRNode(
                    id: "cast_idx",
                    op: .cast,
                    inputs: ["top_idx"],
                    outputs: ["idx_i64"],
                    attributes: DeclarativeIRAttributes { $0.dtype = .int64 }
                ),
            ],
            outputs: ["sum_out", "idx_i64"]
        )

        let logits = MLXArray([Float(0.1), 1.5, -0.3, 0.8, 2.0, -1.0, 0.4, 0.2], [1, 2, 4])
        let res = try DeclarativeIRInterpreter.run(graph: graph, inputs: ["logits": logits], weights: [:])
        let sumOut = try #require(res.outputs["sum_out"])
        let idxOut = try #require(res.outputs["idx_i64"])
        eval(sumOut, idxOut)
        let sums = sumOut.asArray(Float.self)
        #expect(sums.count == 2)
        for s in sums {
            #expect(abs(s - 1.0) <= 1e-5)
        }
        #expect(idxOut.dtype == .int64)
        #expect(idxOut.shape == [1, 2, 2])
    }

    @Test("Sources/ has zero PythonKit or embedded Python runtime dependencies")
    func zeroPythonRuntimeDependenciesInSources() throws {
        let root = DeclarativeIRTestHelpers.repoRoot()
        let packageSwift = try String(contentsOf: root.appending(component: "Package.swift"), encoding: .utf8)
        #expect(!packageSwift.contains("PythonKit"))
        #expect(!packageSwift.contains("Python"))

        let irFile = try String(contentsOf: root.appending(path: "Sources/BasaltCore/IR/DeclarativeIR.swift"), encoding: .utf8)
        let valFile = try String(contentsOf: root.appending(path: "Sources/BasaltCore/IR/DeclarativeIRValidator.swift"), encoding: .utf8)
        let interpFile = try String(contentsOf: root.appending(path: "Sources/BasaltInference/DynamicGraph/DeclarativeIRInterpreter.swift"), encoding: .utf8)
        let opsFile = try String(contentsOf: root.appending(path: "Sources/BasaltInference/DynamicGraph/DeclarativeIRInterpreter+Ops.swift"), encoding: .utf8)

        for content in [irFile, valFile, interpFile, opsFile] {
            let lower = content.lowercased()
            #expect(!lower.contains("python"))
            #expect(!content.contains("Process("))
        }

        let fm = FileManager.default
        let sourcesURL = root.appending(path: "Sources")
        let enumerator = try #require(fm.enumerator(at: sourcesURL, includingPropertiesForKeys: nil))
        for case let fileURL as URL in enumerator where fileURL.pathExtension == "swift" {
            let text = try String(contentsOf: fileURL, encoding: .utf8)
            #expect(!text.contains("import Python"), "Unexpected Python import in \(fileURL.path)")
            #expect(!text.contains("PythonKit"), "Unexpected PythonKit in \(fileURL.path)")
            #expect(!text.contains("Py_Initialize"), "Unexpected Py_Initialize in \(fileURL.path)")
        }
    }
}
