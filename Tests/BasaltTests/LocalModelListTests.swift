import ArgumentParser
@testable import BasaltCLI
import BasaltCore
import Foundation
import Testing

@Suite("LocalModelListTests")
struct LocalModelListTests {
    @Test
    func localModelsDeduplicatesSymlinksAndPreservesHyphens() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-local-list-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        let modelOneRoot = root.appendingPathComponent("models--org--my--model")
        let blobsDir = modelOneRoot.appendingPathComponent("blobs")
        let snapDir = modelOneRoot.appendingPathComponent("snapshots/rev1")
        try FileManager.default.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snapDir, withIntermediateDirectories: true)

        let blobURL = blobsDir.appendingPathComponent("abc123")
        try Data(repeating: 0x2A, count: 1024).write(to: blobURL)
        let linkURL = snapDir.appendingPathComponent("weights.safetensors")
        try FileManager.default.createSymbolicLink(
            atPath: linkURL.path,
            withDestinationPath: "../../blobs/abc123"
        )

        let modelTwoSnap = root.appendingPathComponent("models--acme--demo/snapshots/main")
        try FileManager.default.createDirectory(at: modelTwoSnap, withIntermediateDirectories: true)
        try Data(repeating: 0x11, count: 512).write(to: modelTwoSnap.appendingPathComponent("config.json"))

        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("datasets--foo--bar"),
            withIntermediateDirectories: true
        )
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent(".locks"),
            withIntermediateDirectories: true
        )

        let listed = ModelCache.localModels(in: root)
        #expect(listed.map(\.id) == ["acme/demo", "org/my--model"])
        #expect(listed.first { $0.id == "acme/demo" }?.sizeBytes == 512)
        #expect(listed.first { $0.id == "org/my--model" }?.sizeBytes == 1024)
        #expect(listed.allSatisfy { $0.modifiedAt != nil })
    }

    @Test
    func localModelsSearchFiltersCaseInsensitively() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-local-search-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        let first = root.appendingPathComponent("models--org--my--model/snapshots/main")
        let second = root.appendingPathComponent("models--acme--demo/snapshots/main")
        try FileManager.default.createDirectory(at: first, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: second, withIntermediateDirectories: true)
        try Data(repeating: 0x01, count: 64).write(to: first.appendingPathComponent("config.json"))
        try Data(repeating: 0x02, count: 64).write(to: second.appendingPathComponent("config.json"))

        let filtered = ModelCache.localModels(in: root, search: "MY--MODEL")
        #expect(filtered.map(\.id) == ["org/my--model"])
    }

    @Test
    func cliParsesListAliasesAndFlags() throws {
        let listParsed = try BasaltCLI.parseAsRoot(["list"])
        #expect(listParsed is ListCommand)

        let aliasParsed = try BasaltCLI.parseAsRoot(["ls"])
        #expect(aliasParsed is ListCommand)

        let flaggedParsed = try #require(
            try BasaltCLI.parseAsRoot(["list", "--json", "--search", "qwen"]) as? ListCommand
        )
        #expect(flaggedParsed.json == true)
        #expect(flaggedParsed.search == "qwen")

        let cacheParsed = try #require(
            try BasaltCLI.parseAsRoot(["models", "cache", "--json"]) as? CacheSubcommand
        )
        #expect(cacheParsed.json == true)
    }
}
