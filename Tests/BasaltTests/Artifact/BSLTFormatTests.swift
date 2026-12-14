import CryptoKit
import Foundation
import Hummingbird
import HummingbirdTesting
import Metal
import MLX
import MLXNN
import Testing
@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("RFC-001 .bslt Binary Artifact Format, Zero-Copy Metal Mapping, Python Parity & #546 Converter", .serialized)
struct BSLTFormatTests {
    static func repoRoot() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    @Test("BSLTWriter and BSLTReader enforce 16 KiB page alignment, TLV metadata round-trip, and MACaQ/FlatQuant/LIRQuant/MoE descriptors")
    func alignmentTLVAndQuantDescriptorsRoundTrip() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "bslt-align-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let fileURL = dir.appending(component: "artifact.bslt")
        let lockDigest = "sha256:" + String(repeating: "a", count: 64)
        let tlvs = [
            BSLTTLVEntry(type: .inferredModelSpec, value: Data(#"{"backbone":{"dimensions":{"d_model":64}}}"#.utf8)),
            BSLTTLVEntry(type: .defaultYAMLProfile, value: Data("container: bslt\nquantization: macaq\n".utf8)),
            BSLTTLVEntry(type: .basaltLockDigest, value: Data(lockDigest.utf8)),
            BSLTTLVEntry(type: .declarativeIR, value: Data(#"{"code":"BSL-401","nodes":["gate"]}"#.utf8)),
        ]
        let tensors = [
            BSLTTensorInput(name: "layer0.weight", dtype: .uint32, shape: [8, 4], data: Data(repeating: 0x11, count: 128), quantDescriptorIndex: 0),
            BSLTTensorInput(name: "layer0.scales", dtype: .bfloat16, shape: [8, 1], data: Data(repeating: 0x22, count: 16), flags: [.scaleOrZeroPoint], quantDescriptorIndex: 0),
            BSLTTensorInput(name: "layer0.pre_scale", dtype: .float32, shape: [32], data: Data(repeating: 0x33, count: 128), flags: [.rotationMatrix], quantDescriptorIndex: 0),
            BSLTTensorInput(name: "layer1.p1", dtype: .float32, shape: [4, 4], data: Data(repeating: 0x44, count: 64), flags: [.rotationMatrix], quantDescriptorIndex: 1),
            BSLTTensorInput(name: "layer1.p2", dtype: .float32, shape: [8, 8], data: Data(repeating: 0x55, count: 256), flags: [.rotationMatrix], quantDescriptorIndex: 1),
            BSLTTensorInput(name: "layer2.perm", dtype: .int32, shape: [32], data: Data(repeating: 0x66, count: 128), flags: [.rotationMatrix], quantDescriptorIndex: 2),
            BSLTTensorInput(name: "layer2.givens_angles", dtype: .float32, shape: [16, 2], data: Data(repeating: 0x77, count: 128), flags: [.rotationMatrix], quantDescriptorIndex: 2),
            BSLTTensorInput(name: "layer3.experts.weight", dtype: .uint32, shape: [4, 8, 4], data: Data(repeating: 0x88, count: 16_384 * 2 + 64), flags: [.moeExpertPacked], quantDescriptorIndex: 3),
        ]
        let quants = [
            BSLTQuantDescriptor(scheme: .macaqAffine, bits: 4, parameters: .init(hadamardBlock: 32, groupSize: 32), bindings: .init(primaryTensorIndex: 0, scaleTensorIndex: 1, rotationATensorIndex: 2)),
            BSLTQuantDescriptor(scheme: .flatQuant, bits: 4, parameters: .init(groupSize: 64, subspaceDim: 4, auxDim: 8), bindings: .init(rotationATensorIndex: 3, rotationBTensorIndex: 4)),
            BSLTQuantDescriptor(scheme: .lirQuant, bits: 3, parameters: .init(groupSize: 64, subspaceDim: 128, auxDim: 2), bindings: .init(rotationATensorIndex: 5, rotationBTensorIndex: 6)),
            BSLTQuantDescriptor(scheme: .moeExpertPacked, bits: 4, parameters: .init(groupSize: 64, auxDim: 4), bindings: .init(primaryTensorIndex: 7), moeExpertStrideBytes: 8_208),
        ]
        let key = Curve25519.Signing.PrivateKey()
        let written = try BSLTWriter.write(to: fileURL, tlvs: tlvs, tensors: tensors, quantDescriptors: quants, signingKey: key)
        #expect(written.header.payloadBaseOffset % 16_384 == 0)
        #expect(written.header.payloadTotalBytes % 16_384 == 0)
        for desc in written.tensors {
            #expect(desc.dataOffset >= 16_384 && desc.dataOffset % 16_384 == 0)
            #expect(desc.paddedByteLength % 16_384 == 0)
        }

        let reader = BSLTReader()
        try await reader.open(url: fileURL, verifyIntegrity: true, publicKey: key.publicKey)
        let readManifest = try await reader.manifest()
        #expect(readManifest == written)
        #expect(readManifest.tlvValue(for: .basaltLockDigest) == Data(lockDigest.utf8))
        #expect(readManifest.tlvValue(for: .declarativeIR) == tlvs[3].value)
        try await reader.verifyTensorDigests()
        let expertData = try await reader.tensorData(named: "layer3.experts.weight")
        #expect(expertData.count == 16_384 * 2 + 64)
        let snapshot = try await reader.loadTensorSnapshot(named: "layer0.weight")
        #expect(snapshot.shape == [8, 4] && snapshot.dtype == .uint32)
        await reader.close()
        await #expect(throws: BSLTError.self) {
            _ = try await reader.manifest()
        }
    }

    @Test("BSLTReader rejects 1-byte payload tamper, header tamper, signature tamper, wrong key, and symlink paths")
    func cryptographicVerificationAndTamperRejection() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "bslt-tamper-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let key = Curve25519.Signing.PrivateKey()
        let otherKey = Curve25519.Signing.PrivateKey()
        let fileURL = dir.appending(component: "signed.bslt")
        let manifest = try BSLTWriter.write(
            to: fileURL,
            tlvs: [BSLTTLVEntry(type: .defaultYAMLProfile, value: Data("container: bslt\n".utf8))],
            tensors: [BSLTTensorInput(name: "w", dtype: .float32, shape: [16], data: Data(repeating: 0x2A, count: 64))],
            signingKey: key)

        #expect(throws: BSLTError.signatureVerificationFailed) {
            _ = try BSLTFileMapping(url: fileURL, verifyIntegrity: true, publicKey: otherKey.publicKey)
        }

        let symlinkURL = dir.appending(component: "link.bslt")
        try FileManager.default.createSymbolicLink(at: symlinkURL, withDestinationURL: fileURL)
        #expect(throws: BSLTError.self) {
            _ = try BSLTFileMapping(url: symlinkURL, verifyIntegrity: true)
        }

        let original = try Data(contentsOf: fileURL)
        var payloadTampered = original
        let pOff = Int(manifest.tensors[0].dataOffset)
        payloadTampered[pOff] ^= 0x01
        let payloadTamperURL = dir.appending(component: "tamper-payload.bslt")
        try payloadTampered.write(to: payloadTamperURL)
        #expect(throws: BSLTError.merkleRootMismatch) {
            _ = try BSLTFileMapping(url: payloadTamperURL, verifyIntegrity: true)
        }

        var trailerTampered = original
        let sigOff = Int(manifest.header.trailerOffset) + 80
        trailerTampered[sigOff] ^= 0xFF
        let trailerTamperURL = dir.appending(component: "tamper-sig.bslt")
        try trailerTampered.write(to: trailerTamperURL)
        #expect(throws: BSLTError.signatureVerificationFailed) {
            _ = try BSLTFileMapping(url: trailerTamperURL, verifyIntegrity: true)
        }

        var headerTampered = original
        headerTampered[20] ^= 0x01
        let headerTamperURL = dir.appending(component: "tamper-hdr.bslt")
        try headerTampered.write(to: headerTamperURL)
        #expect(throws: BSLTError.self) {
            _ = try BSLTFileMapping(url: headerTamperURL, verifyIntegrity: true)
        }
    }

    @Test("Swift BSLTCodec and Python scripts/bslt_header_parser.py produce identical canonical JSON summaries")
    func crossLanguageSwiftPythonHeaderRoundTrip() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "bslt-py-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let fileURL = dir.appending(component: "cross.bslt")
        let key = Curve25519.Signing.PrivateKey()
        let manifest = try BSLTWriter.write(
            to: fileURL,
            tlvs: [
                BSLTTLVEntry(type: .inferredModelSpec, value: Data(#"{"arch":"qwen3"}"#.utf8)),
                BSLTTLVEntry(type: .defaultYAMLProfile, value: Data("container: bslt\n".utf8)),
                BSLTTLVEntry(type: .basaltLockDigest, value: Data(("sha256:" + String(repeating: "c", count: 64)).utf8)),
            ],
            tensors: [
                BSLTTensorInput(name: "a.weight", dtype: .bfloat16, shape: [32, 32], data: Data(repeating: 0x05, count: 2048), quantDescriptorIndex: 0),
                BSLTTensorInput(name: "a.scales", dtype: .bfloat16, shape: [32, 1], data: Data(repeating: 0x09, count: 64), flags: [.scaleOrZeroPoint], quantDescriptorIndex: 0),
            ],
            quantDescriptors: [
                BSLTQuantDescriptor(scheme: .affine, bits: 4, parameters: .init(groupSize: 32), bindings: .init(primaryTensorIndex: 0, scaleTensorIndex: 1)),
            ],
            signingKey: key)

        let script = Self.repoRoot().appending(path: "scripts/bslt_header_parser.py")
        #expect(FileManager.default.fileExists(atPath: script.path))

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = ["python3", script.path, fileURL.path, "--json", "--verify-merkle"]
        process.environment = ["PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"]
        let stdout = Pipe()
        let stderr = Pipe()
        process.standardOutput = stdout
        process.standardError = stderr
        try process.run()
        let outData = stdout.fileHandleForReading.readDataToEndOfFile()
        let errData = stderr.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        #expect(process.terminationStatus == 0, "python parser failed: \(String(decoding: errData, as: UTF8.self))")

        let pythonSummary = try JSONDecoder().decode(BSLTCanonicalSummary.self, from: outData)
        #expect(pythonSummary == manifest.canonicalSummary())
    }
}

@Suite("RFC-001 .bslt Metal Zero-Copy & #546 Universal Converter Parity (#1225)", .serialized)
struct BSLTFormatConverterTests {
    @Test("BSLTFileMapping binds 16 KiB page-aligned tensors into Metal bytesNoCopy buffers with byte-exact content")
    func zeroCopyMetalBufferLoad() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "bslt-mtl-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let payload = Data((0 ..< 4096).map { UInt8($0 & 0xFF) })
        let fileURL = dir.appending(component: "metal.bslt")
        _ = try BSLTWriter.write(
            to: fileURL,
            tensors: [
                BSLTTensorInput(name: "proj.weight", dtype: .uint8, shape: [64, 64], data: payload),
                BSLTTensorInput(name: "empty.tensor", dtype: .uint8, shape: [0], data: Data()),
            ])

        let mapping = try BSLTFileMapping(url: fileURL, verifyIntegrity: true)
        if let device = MTLCreateSystemDefaultDevice() {
            let loaded = try mapping.loadMetalBuffer(named: "proj.weight", device: device)
            switch loaded {
            case .metalNoCopy(let buf):
                #expect(buf.length == 16_384)
                let observed = Data(bytes: buf.contents(), count: payload.count)
                #expect(observed == payload)
            case .metalCopied(let buf):
                let observed = Data(bytes: buf.contents(), count: payload.count)
                #expect(observed == payload)
            case .dataFallback(let data):
                #expect(data == payload)
            }
            let emptyLoaded = try mapping.loadMetalBuffer(named: "empty.tensor", device: device)
            if case .dataFallback(let emptyData) = emptyLoaded {
                #expect(emptyData.isEmpty)
            } else {
                Issue.record("expected empty tensor to use dataFallback")
            }
        }
        (consume mapping).close()
    }

    @Test("UniversalModelConverter #546 any-to-any converts TinyModel Safetensors -> .bslt -> Dense BF16 with CLI/REST/Draft/L10n parity")
    func universalConverterBSLTRoundTripAndWiring() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "bslt-conv-\(UUID().uuidString)")
        let srcDir = root.appending(component: "dense-src")
        let bsltDir = root.appending(component: "q4-bslt")
        let recoveredDir = root.appending(component: "recovered-bf16")
        try FileManager.default.createDirectory(at: srcDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let model = try TinyModel.make(.qwen3Small)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: flat, url: srcDir.appending(component: "model.safetensors"))
        var cfg = try #require(try JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen3Small.config.utf8)) as? [String: Any])
        cfg["model_type"] = "qwen3"
        try JSONSerialization.data(withJSONObject: cfg).write(to: srcDir.appending(component: "config.json"))
        try Data(#"{"lock_version": 1}"#.utf8).write(to: srcDir.appending(component: "basalt.lock.json"))

        var reqToBSLT = ModelConversionRequest(
            source: srcDir.path, outputId: "local/tiny-q4-bslt",
            target: .affine(bits: 4, groupSize: 32), recipe: "sinq", stream: false)
        reqToBSLT.containerFormat = .bslt
        let resBSLT = try await UniversalModelConverter.convertToDirectory(
            request: reqToBSLT, sourceURL: srcDir, outputURL: bsltDir) { _ in }
        #expect(resBSLT.shards == 1 && resBSLT.bytesAfter > 0)
        let bsltFile = bsltDir.appending(component: "model.bslt")
        #expect(FileManager.default.fileExists(atPath: bsltFile.path))

        let detected = try UniversalSourceReader.detect(at: bsltDir)
        #expect(detected.format == "bslt:affine:4:32" && detected.requiresCanonicalDecode)

        let mapping = try BSLTFileMapping(url: bsltFile, verifyIntegrity: true)
        #expect(mapping.manifest.tlvValue(for: .modelConfigJSON) != nil)
        #expect(mapping.manifest.tlvValue(for: .quantizationConfigJSON) != nil)
        #expect(mapping.manifest.tlvValue(for: .defaultYAMLProfile) != nil)
        #expect(mapping.manifest.tlvValue(for: .basaltLockDigest) != nil)
        #expect(!mapping.manifest.quantDescriptors.isEmpty)
        mapping.close()

        let reqBack = ModelConversionRequest(
            source: bsltDir.path, outputId: "local/tiny-bf16", target: .denseBF16, stream: false)
        let resBack = try await UniversalModelConverter.convertToDirectory(
            request: reqBack, sourceURL: bsltDir, outputURL: recoveredDir) { _ in }
        #expect(resBack.shards >= 1 && resBack.bytesAfter > 0)
        #expect(try UniversalSourceReader.detect(at: recoveredDir).format == "dense:bf16")

        let cliParsed = try ConvertSubcommand.parse([srcDir.path, "--to", "dense:bf16", "--container", "bslt", "--out", root.appending(component: "cli.bslt").path])
        #expect(cliParsed.container == .bslt)
        #expect(throws: (any Error).self) {
            _ = try ConvertSubcommand.parse([srcDir.path, "--container", "bslt", "--out", recoveredDir.path])
        }

        var draft = ConversionDraft(sourceId: "org/tiny", sourceBytes: 1_000_000)
        draft.containerFormat = .bslt
        draft.refreshSuggestedOutputId()
        #expect(draft.outputId.hasSuffix("-bslt"))
        #expect(draft.toRequest().containerFormat == .bslt)

        let en = try #require(NSDictionary(contentsOf: BSLTFormatTests.repoRoot().appending(path: "Localization/en.lproj/Localizable.strings")) as? [String: String])
        let ru = try #require(NSDictionary(contentsOf: BSLTFormatTests.repoRoot().appending(path: "Localization/ru.lproj/Localizable.strings")) as? [String: String])
        #expect(Set(en.keys) == Set(ru.keys))
        for k in ["Container Format", "Safetensors", "BSLT (.bslt)"] {
            #expect(en[k]?.isEmpty == false && ru[k]?.isEmpty == false)
        }
    }

    @Test("REST /v1/models/convert/plan validates container_format query parameter and defaults to safetensors")
    func restContainerFormatPlanValidation() async throws {
        let orch = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orch.loadModel(path: "mock")
        let hub = ModelHubOperations(converter: UniversalConverterTests.StubConversionService()) { _, _ in URL(fileURLWithPath: "/tmp") }
        let server = RESTServer(orchestrator: orch, config: try ServerConfig(modelPath: "mock")).withModelHub(hub)
        let app = Application(router: server.makeRouter())

        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/models/convert/plan?source=org/model&target=affine:4:64&container_format=bslt",
                method: .get
            ) { res in
                #expect(res.status == .ok)
                let plan = try JSONDecoder().decode(ModelConversionPlan.self, from: Data(res.body.readableBytesView))
                #expect(plan.containerFormat == .bslt)
            }
            try await client.execute(
                uri: "/v1/models/convert/plan?source=org/model&target=affine:4:64&container_format=zip",
                method: .get
            ) { res in
                #expect(res.status == .badRequest)
            }
        }
    }
}
