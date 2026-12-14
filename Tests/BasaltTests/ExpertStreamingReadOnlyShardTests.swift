import Foundation
import Testing
@testable import BasaltInference

extension ExpertStreamingParityTests {
    @Test("A resident view builds from a read-only shard, as huggingface_hub stores its blobs, and the original stays untouched")
    func readOnlyShardBuildsView() throws {
        let directory = try Self.copy("lfm2_moe")
        defer { try? FileManager.default.removeItem(at: directory) }
        let shard = directory.appendingPathComponent("model.safetensors")
        let shards = [try SafetensorsShard(url: shard)]
        let plan = try ExpertPlan(model: try TinyModel.make(.lfm2Moe), shards: shards, quantization: nil)
        let original = try Data(contentsOf: shard)
        try FileManager.default.setAttributes([.posixPermissions: 0o444], ofItemAtPath: shard.path)
        let scratch = directory.deletingLastPathComponent().appending(component: "view-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let view = try ExpertStreamingLoader.residentView(of: directory, shards: shards, plan: plan, in: scratch)
        let rewritten = try Data(contentsOf: view.appending(component: "model.safetensors"))
        #expect(rewritten.count == original.count)
        #expect(rewritten != original)
        #expect(try Data(contentsOf: shard) == original)
    }
}
