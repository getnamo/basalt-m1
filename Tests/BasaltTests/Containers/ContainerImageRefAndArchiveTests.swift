import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("ContainerImageRef, ContainerArchive & TinyModel ModelPack Round-Trip (#1122)")
struct ContainerImageRefAndArchiveTests {
    @Test("ContainerImageRef parses valid cr.hf.co and generic OCI references")
    func validReferences() throws {
        let tagged = try ContainerImageRef.parse("cr.hf.co/my-org/qwen3-4b:v1.2")
        #expect(tagged.registry == "cr.hf.co")
        #expect(tagged.repository == "my-org/qwen3-4b")
        #expect(tagged.tag == "v1.2")
        #expect(tagged.digest == nil)
        #expect(tagged.isHuggingFace)
        #expect(tagged.canonical == "cr.hf.co/my-org/qwen3-4b:v1.2")

        let sha = String(repeating: "a", count: 64)
        let pinned = try ContainerImageRef.parse("cr.hf.co/org/model@sha256:\(sha)")
        #expect(pinned.tag == nil)
        #expect(pinned.digest == "sha256:\(sha)")
        #expect(pinned.isPinnedDigest)

        let defaulted = try ContainerImageRef.parse("org/repo")
        #expect(defaulted.registry == "cr.hf.co")
        #expect(defaulted.tag == "latest")

        let generic = try ContainerImageRef.parse("ghcr.io/team/sub/tool:0.1")
        #expect(!generic.isHuggingFace)
        #expect(generic.registry == "ghcr.io")
        #expect(generic.repository == "team/sub/tool")
    }

    @Test("ContainerImageRef rejects uppercase repos, traversal, bad tags, bad digests, and malformed paths", arguments: [
        "",
        "   ",
        "cr.hf.co/Org/repo:latest",
        "cr.hf.co/org/Repo:latest",
        "cr.hf.co/../secret:latest",
        "cr.hf.co/org/../../etc:latest",
        "cr.hf.co/onlyone:latest",
        "cr.hf.co/org/repo:bad tag",
        "cr.hf.co/org/repo@sha256:short",
        "cr.hf.co/org/repo@md5:0123456789abcdef",
        "cr.hf.co/org/repo?token=leak",
    ])
    func invalidReferences(_ raw: String) {
        #expect(throws: ContainerReferenceError.self) {
            _ = try ContainerImageRef.parse(raw)
        }
    }

    @Test("ContainerArchive tar/gzip round-trip matches diff_id and strictly rejects tar-slip & symlink escapes")
    func archiveSecurityAndDiffId() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "basalt-arc-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let packed = try ContainerArchive.pack(members: [
            TarMember(relativePath: "config.json", data: Data(#"{"hidden_size":64}"#.utf8)),
            TarMember(relativePath: "weights/part.bin", data: Data([1, 2, 3, 4])),
        ], compress: true)
        #expect(packed.diffId.hasPrefix("sha256:"))
        #expect(packed.blobDigest != packed.diffId)
        try ContainerArchive.unpack(packed.wireData, to: dir, expectedDiffId: packed.diffId)
        #expect(FileManager.default.fileExists(atPath: dir.appending(path: "weights/part.bin").path))

        #expect(throws: ContainerArchiveError.self) {
            try ContainerArchive.unpack(packed.wireData, to: dir, expectedDiffId: "sha256:\(String(repeating: "0", count: 64))")
        }

        let traversalTar = Self.rawTar(entries: [(name: "../../outside.txt", typeFlag: 0x30, linkName: "", data: Data("pwn".utf8))])
        #expect(throws: ContainerArchiveError.self) {
            try ContainerArchive.unpack(traversalTar, to: dir)
        }
        let absTar = Self.rawTar(entries: [(name: "/etc/passwd", typeFlag: 0x30, linkName: "", data: Data("pwn".utf8))])
        #expect(throws: ContainerArchiveError.self) {
            try ContainerArchive.unpack(absTar, to: dir)
        }
        let symlinkEscapeTar = Self.rawTar(entries: [
            (name: "escape", typeFlag: 0x32, linkName: "../../secret", data: Data()),
            (name: "escape/file.txt", typeFlag: 0x30, linkName: "", data: Data("x".utf8)),
        ])
        #expect(throws: ContainerArchiveError.self) {
            try ContainerArchive.unpack(symlinkEscapeTar, to: dir)
        }
    }

    @Test("TinyModel packs as OCI ModelPack, unpacks with verified .verified receipt, and restores identical weights")
    func tinyModelModelPackRoundTrip() throws {
        let tmp = FileManager.default.temporaryDirectory.appending(path: "basalt-mp-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let src = tmp.appending(path: "src")
        let dst = tmp.appending(path: "dst")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)

        let model = try TinyModel.make(.qwen3Small)
        eval(model as Module)
        let originalParams = Dictionary(uniqueKeysWithValues: (model as Module).parameters().flattened())
        try MLX.save(arrays: originalParams, metadata: ["format": "mlx"], url: src.appending(path: "model.safetensors"))
        try Data(TinyModel.Family.qwen3Small.config.utf8).write(to: src.appending(path: "config.json"))
        try Data(#"{"version":"1.0"}"#.utf8).write(to: src.appending(path: "tokenizer.json"))

        let ref = try ContainerImageRef.parse("cr.hf.co/tiny-org/qwen3-small:v1")
        let bundle = try ModelPackPackager.packDirectory(src, for: ref, preserveDigests: false)
        #expect(bundle.manifest.isModelPack)
        #expect(bundle.layerBlobs.count == 2)
        #expect(bundle.modelPackConfig?.modelfs.diffIds.count == 2)

        for (idx, layer) in bundle.layerBlobs.enumerated() {
            let expectedDiff = bundle.modelPackConfig?.modelfs.diffIds[idx]
            try ContainerArchive.unpack(layer.data, to: dst, expectedDiffId: expectedDiff)
        }
        let loadedParams = try MLX.loadArrays(url: dst.appending(path: "model.safetensors"))
        #expect(Set(loadedParams.keys) == Set(originalParams.keys))
        for (key, tensor) in originalParams {
            let restored = try #require(loadedParams[key])
            #expect(restored.shape == tensor.shape)
            #expect(abs((restored - tensor).abs().max().item(Float.self)) < 1e-6)
        }

        let (weightDigest, _) = try ContainerArchiveCompression.sha256Digest(ofFileAt: dst.appending(path: "model.safetensors"))
        let receipt = ContainerVerifiedManifest(
            ref: ref.canonical, digest: bundle.manifestDigest, isModelPack: true,
            fileDigests: ["model.safetensors": weightDigest], diffIds: bundle.modelPackConfig?.modelfs.diffIds ?? []
        )
        let hubRoot = tmp.appending(path: "cache/hub")
        let snapDir = ModelCache.containerSnapshotDir(for: ref, hubRoot: hubRoot)
        try FileManager.default.createDirectory(at: snapDir, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: dst.appending(path: "config.json"), to: snapDir.appending(path: "config.json"))
        try FileManager.default.copyItem(at: dst.appending(path: "model.safetensors"), to: snapDir.appending(path: "model.safetensors"))
        try ModelCache.writeContainerVerifiedManifest(receipt, to: snapDir)
        try ModelCache.verifyContainerSnapshot(at: snapDir)
        #expect(ModelCache.resolve(repoId: ref.canonical, root: hubRoot)?.standardizedFileURL == snapDir.standardizedFileURL)
    }

    private static func rawTar(entries: [(name: String, typeFlag: UInt8, linkName: String, data: Data)]) -> Data {
        var out = Data()
        for entry in entries {
            var block = [UInt8](repeating: 0, count: 512)
            for (i, b) in entry.name.utf8.prefix(100).enumerated() { block[i] = b }
            for (i, b) in "0000644".utf8.enumerated() { block[100 + i] = b }
            let sizeStr = String(format: "%011o", entry.data.count)
            for (i, b) in sizeStr.utf8.prefix(11).enumerated() { block[124 + i] = b }
            for i in 148..<156 { block[i] = 0x20 }
            block[156] = entry.typeFlag
            for (i, b) in entry.linkName.utf8.prefix(100).enumerated() { block[157 + i] = b }
            for (i, b) in "ustar\0".utf8.enumerated() { block[257 + i] = b }
            block[263] = 0x30
            block[264] = 0x30
            let sum = block.reduce(0) { $0 + Int($1) }
            for (i, b) in String(format: "%06o", sum).utf8.prefix(6).enumerated() { block[148 + i] = b }
            block[155] = 0x20
            out.append(contentsOf: block)
            if !entry.data.isEmpty {
                out.append(entry.data)
                let rem = entry.data.count % 512
                if rem != 0 { out.append(Data(repeating: 0, count: 512 - rem)) }
            }
        }
        out.append(Data(repeating: 0, count: 1024))
        return out
    }
}
