import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Ring Attention phase 2 value core: loopback hostfile, fingerprint control protocol, monotonic shard planner and failure alarm (#1000 P2)")
struct RingAttentionControlTests {
    @Test("RingHostfile accepts IPv4 loopback addresses and rejects non-loopback, IPv6 brackets, malformed, single-rank, empty-rank or bad-port entries")
    func hostfileValidation() throws {
        let valid = try RingHostfile.parse(data: Data(#"[["127.0.0.1:29500"], ["127.0.0.1:29501", "127.0.1.2:29502"]]"#.utf8))
        #expect(valid.worldSize == 2 && valid.ranks[1].count == 2)
        #expect(throws: RingHostfileError.nonLoopbackAddress(path: "<hostfile>", rank: 1, address: "10.0.0.2:29502")) {
            _ = try RingHostfile.parse(data: Data(#"[["127.0.0.1:29500"], ["10.0.0.2:29502"]]"#.utf8))
        }
        #expect(throws: RingHostfileError.nonLoopbackAddress(path: "<hostfile>", rank: 0, address: "0.0.0.0:29500")) {
            _ = try RingHostfile.parse(data: Data(#"[["0.0.0.0:29500"], ["127.0.0.1:29501"]]"#.utf8))
        }
        #expect(throws: RingHostfileError.invalidAddress(path: "<hostfile>", rank: 1, address: "[::1]:29501")) {
            _ = try RingHostfile.parse(data: Data(#"[["127.0.0.1:29500"], ["[::1]:29501"]]"#.utf8))
        }
        #expect(throws: RingHostfileError.tooFewRanks(path: "<hostfile>", count: 1)) {
            _ = try RingHostfile.parse(data: Data(#"[["127.0.0.1:29500"]]"#.utf8))
        }
        #expect(throws: RingHostfileError.emptyRank(path: "<hostfile>", rank: 1)) {
            _ = try RingHostfile.parse(data: Data(#"[["127.0.0.1:29500"], []]"#.utf8))
        }
        #expect(throws: RingHostfileError.invalidAddress(path: "<hostfile>", rank: 0, address: "127.0.0.1:0")) {
            _ = try RingHostfile.parse(data: Data(#"[["127.0.0.1:0"], ["127.0.0.1:29501"]]"#.utf8))
        }
        #expect(throws: RingHostfileError.invalidJSON(path: "<hostfile>")) {
            _ = try RingHostfile.parse(data: Data(#"{"not":"array"}"#.utf8))
        }
    }

    @Test("RingControlMessage encodes and decodes commands and catches bad worker status, step desync, fingerprint mismatch and truncated headers")
    func controlProtocolValidation() {
        let fp = RingModelFingerprint(hash: 0x1234_5678_9abc_def0)
        let other = RingModelFingerprint(hash: 0xfedc_ba98_7654_3210)
        let hello = RingControlMessage(op: .hello, step: 1, count: fp.lo, arg: fp.hi)
        #expect(RingControlMessage.decode(hello.words) == hello)
        let msg = RingControlMessage(op: .prefill, step: 7, count: 512, arg: 0)
        #expect(RingControlMessage.decode(msg.words) == msg)
        #expect(RingControlMessage.decode([99, 1, 0, 0]) == nil)
        #expect(RingControlMessage.decode([2, 0, 0, 0]) == nil)
        #expect(RingControlMessage.decode([2, 1, -1, 0]) == nil)
        let ok = msg.words + RingControlMessage.workerWords(status: .ok, lastStep: 6, fingerprint: fp)
            + RingControlMessage.workerWords(status: .ok, lastStep: 6, fingerprint: fp)
        #expect(RingControlMessage.validateWorkers(ok, worldSize: 3, expectedLastStep: 6, expectedFingerprint: fp) == nil)
        let desync = msg.words + RingControlMessage.workerWords(status: .ok, lastStep: 6, fingerprint: fp)
            + RingControlMessage.workerWords(status: .ok, lastStep: 5, fingerprint: fp)
        #expect(RingControlMessage.validateWorkers(desync, worldSize: 3, expectedLastStep: 6, expectedFingerprint: fp)?.contains("reported lastStep 5") == true)
        let mismatch = msg.words + RingControlMessage.workerWords(status: .ok, lastStep: 6, fingerprint: other)
        #expect(RingControlMessage.validateWorkers(mismatch, worldSize: 2, expectedLastStep: 6, expectedFingerprint: fp)?.contains("model fingerprint") == true)
        let badStatus = msg.words + [99, 6, fp.lo, fp.hi]
        #expect(RingControlMessage.validateWorkers(badStatus, worldSize: 2, expectedLastStep: 6, expectedFingerprint: fp)?.contains("error status") == true)
        #expect(RingControlMessage.validateWorkers([1, 2], worldSize: 2, expectedLastStep: 0, expectedFingerprint: fp)?.contains("expected 8") == true)
    }

    @Test("RingModelFingerprint changes when config.json or a safetensors header changes")
    func modelFingerprintDetectsDivergence() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "ring-fp-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(#"{"model_type":"qwen3","bits":4}"#.utf8).write(to: dir.appending(component: "config.json"))
        let headerA = Data(#"{"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}"#.utf8)
        var lenA = UInt64(headerA.count).littleEndian
        var shard = withUnsafeBytes(of: &lenA) { Data($0) } + headerA + Data(repeating: 0, count: 4)
        try shard.write(to: dir.appending(component: "model.safetensors"))
        let fpA = try RingModelFingerprint.compute(directory: dir)
        #expect(fpA == (try RingModelFingerprint.compute(directory: dir)))
        try Data(#"{"model_type":"qwen3","bits":8}"#.utf8).write(to: dir.appending(component: "config.json"))
        let fpConfigChanged = try RingModelFingerprint.compute(directory: dir)
        #expect(fpConfigChanged != fpA)
        try Data(#"{"model_type":"qwen3","bits":4}"#.utf8).write(to: dir.appending(component: "config.json"))
        let headerB = Data(#"{"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#.utf8)
        var lenB = UInt64(headerB.count).littleEndian
        shard = withUnsafeBytes(of: &lenB) { Data($0) } + headerB + Data(repeating: 0, count: 4)
        try shard.write(to: dir.appending(component: "model.safetensors"))
        let fpHeaderChanged = try RingModelFingerprint.compute(directory: dir)
        #expect(fpHeaderChanged != fpA)
        shard = withUnsafeBytes(of: &lenA) { Data($0) } + headerA + Data([1, 2, 3, 4])
        try shard.write(to: dir.appending(component: "model.safetensors"))
        let fpDataChanged = try RingModelFingerprint.compute(directory: dir)
        #expect(fpDataChanged != fpA)
    }

    @Test("RingShardPlanner keeps every rank within total/S +/- 1 across uneven prefill chunks, decode tokens and trims",
          arguments: [2, 3, 4])
    func shardPlannerBalanceAndTrim(shards: Int) {
        var planners = (0 ..< shards).map { RingShardPlanner(shardCount: shards, localRank: $0) }
        for chunk in [1, 7, 19, 13, 1, 1, 1, 1, 1, 16] {
            var assigned = 0
            for index in planners.indices {
                if let slice = planners[index].append(length: chunk) {
                    assigned += slice.count
                }
            }
            #expect(assigned == chunk)
            let counts = planners[0].counts
            #expect(planners.allSatisfy { $0.counts == counts })
            #expect((counts.max() ?? 0) - (counts.min() ?? 0) <= 1)
            for rank in 0 ..< shards {
                #expect(planners[rank].localRanges.reduce(0) { $0 + $1.count } == counts[rank])
            }
        }
        let before = planners[0].total
        #expect(before == 61)
        let covered = Set(planners.flatMap { $0.localRanges.flatMap { Array($0) } })
        #expect(covered == Set(0 ..< before))
        var droppedTotal = 0
        for index in planners.indices {
            let result = planners[index].trim(23)
            #expect(result.trimmed == 23 && planners[index].total == before - 23)
            droppedTotal += result.localDropped
        }
        #expect(droppedTotal == 23)
        let afterTrim = Set(planners.flatMap { $0.localRanges.flatMap { Array($0) } })
        #expect(afterTrim == Set(0 ..< (before - 23)))
    }

    @Test("RingFailureAlarm keeps the first failure reason and reports tripped")
    func failureAlarmRecordsFirstReason() {
        let alarm = RingFailureAlarm()
        #expect(!alarm.isTripped && alarm.reason == nil)
        alarm.trip("peer lost")
        alarm.trip("second error")
        #expect(alarm.isTripped && alarm.reason == "peer lost")
    }
}
