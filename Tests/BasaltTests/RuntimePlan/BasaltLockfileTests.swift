@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
import Darwin
import Foundation
import Testing

private enum LockfileTestFixture {
    struct ShardSpec {
        let name: String
        let tensorName: String
        let payload: Data
        let dtype: String
        let shape: [Int]
    }

    static func makeTempDir(_ prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func writeSafetensors(to url: URL, tensorName: String, dtype: String, shape: [Int], payload: Data) throws {
        let headerObj: [String: Any] = [
            tensorName: [
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [0, payload.count],
            ],
        ]
        let headerData = try JSONSerialization.data(withJSONObject: headerObj, options: [.sortedKeys])
        var fileData = Data()
        var lenLE = UInt64(headerData.count).littleEndian
        withUnsafeBytes(of: &lenLE) { fileData.append(contentsOf: $0) }
        fileData.append(headerData)
        fileData.append(payload)
        try fileData.write(to: url)
    }

    static func makeCheckpoint(
        prefix: String,
        shardCount: Int = 2,
        payloadSize: Int = 64
    ) throws -> (directory: URL, shardURLs: [URL]) {
        let dir = try makeTempDir(prefix)
        let configObj: [String: Any] = [
            "model_type": "qwen3",
            "quantization": ["bits": 8, "group_size": 64],
        ]
        let configData = try JSONSerialization.data(withJSONObject: configObj, options: [.sortedKeys])
        try configData.write(to: dir.appending(component: "config.json"))

        var weightMap: [String: String] = [:]
        var urls: [URL] = []
        for idx in 0..<shardCount {
            let shardName = String(format: "model-%05d-of-%05d.safetensors", idx + 1, shardCount)
            let tensorName = "model.layers.\(idx).self_attn.q_proj.weight"
            let payload = Data((0..<payloadSize).map { UInt8(($0 + idx * 17) & 0xff) })
            let shardURL = dir.appending(component: shardName)
            try writeSafetensors(to: shardURL, tensorName: tensorName, dtype: "U32", shape: [2, 8], payload: payload)
            weightMap[tensorName] = shardName
            urls.append(shardURL)
        }
        let indexObj: [String: Any] = ["weight_map": weightMap]
        let indexData = try JSONSerialization.data(withJSONObject: indexObj, options: [.sortedKeys])
        try indexData.write(to: dir.appending(component: "model.safetensors.index.json"))
        return (dir, urls)
    }

    static func defaultExpectation(
        directory: URL,
        modelID: String = "test-model",
        minUMA: Int64 = 4_096 * 1_048_576,
        kernels: [String] = ["attention:standard", "small_m"],
        perLayerMinBitwidth: [String: Double] = ["model.layers.0": 8.0],
        maxTieredKVTier: Int = 0
    ) throws -> (expectation: LockedPlanExpectation, observed: ObservedStartupPlan) {
        let manifestSHA = try LockfileVerifier.computeManifestSHA256(
            directory: directory,
            modelID: modelID,
            requiredKernels: kernels,
            perLayerMinBitwidth: perLayerMinBitwidth,
            maxTieredKVTier: maxTieredKVTier
        )
        let expectation = LockedPlanExpectation(
            manifestSHA256: manifestSHA,
            minAvailableUMABytes: minUMA,
            requiredKernels: kernels,
            perLayerMinBitwidth: perLayerMinBitwidth,
            maxTieredKVTier: maxTieredKVTier
        )
        let observed = ObservedStartupPlan(
            manifestSHA256: manifestSHA,
            availableUMABytes: minUMA,
            activeKernels: kernels,
            perLayerBitwidth: perLayerMinBitwidth,
            tieredKVTier: maxTieredKVTier
        )
        return (expectation, observed)
    }
}

@Suite("BasaltLockfile generation, canonical JSON round-trip, and strict-fail enforcement (#1224)")
struct BasaltLockfileStrictTests {
    @Test("Lockfile generation round-trips through canonical JSON and CanonicalManifestDigest")
    func generationAndCanonicalRoundTrip() throws {
        let fixture = try LockfileTestFixture.makeCheckpoint(prefix: "lock-roundtrip")
        defer { try? FileManager.default.removeItem(at: fixture.directory) }
        let (expectation, observed) = try LockfileTestFixture.defaultExpectation(directory: fixture.directory)

        let lockfile = try LockfileVerifier.generate(
            directory: fixture.directory,
            modelID: "test-model",
            expectation: expectation,
            policy: .strictFail
        )
        let lockURL = fixture.directory.appending(component: BasaltLockfile.defaultFileName)
        try BasaltLockfileIO.write(lockfile, to: lockURL, under: fixture.directory)

        let rawData = try Data(contentsOf: lockURL)
        #expect(rawData == (try CanonicalManifestDigest.canonicalJSONData(lockfile)))
        #expect(CanonicalManifestDigest.sha256Hex(of: rawData) == (try lockfile.canonicalSHA256Hex()))

        let readBack = try BasaltLockfileIO.read(at: lockURL, under: fixture.directory)
        #expect(readBack == lockfile)

        let verified = try LockfileVerifier.verifyStartup(
            directory: fixture.directory,
            lockfileURL: lockURL,
            observedPlan: observed,
            mode: .fullPayload
        )
        #expect(verified == lockfile)
    }

    @Test("Strict-fail halts with exact LockViolationError when shard payload or header bytes are modified")
    func strictFailShardTampering() throws {
        let fixture = try LockfileTestFixture.makeCheckpoint(prefix: "lock-tamper")
        defer { try? FileManager.default.removeItem(at: fixture.directory) }
        let (expectation, observed) = try LockfileTestFixture.defaultExpectation(directory: fixture.directory)
        let lockfile = try LockfileVerifier.generate(directory: fixture.directory, modelID: "test-model", expectation: expectation, policy: .strictFail)
        let lockURL = fixture.directory.appending(component: BasaltLockfile.defaultFileName)
        try BasaltLockfileIO.write(lockfile, to: lockURL)

        let targetShard = fixture.shardURLs[0]
        var bytes = try Data(contentsOf: targetShard)
        bytes[bytes.count - 1] ^= 0x5a
        try bytes.write(to: targetShard)

        let payloadErr = try #require(throws: LockViolationError.self) {
            try LockfileVerifier.verifyStartup(directory: fixture.directory, lockfileURL: lockURL, observedPlan: observed, mode: .fullPayload)
        }
        guard case .shardPayloadDigestMismatch(let shardID, _, _) = payloadErr.reason else {
            Issue.record("Expected shardPayloadDigestMismatch, got \(payloadErr)")
            return
        }
        #expect(shardID == targetShard.lastPathComponent)

        var headerTampered = try Data(contentsOf: targetShard)
        let idx = 10
        headerTampered[idx] = headerTampered[idx] == UInt8(ascii: " ") ? UInt8(ascii: "\t") : headerTampered[idx]
        try LockfileTestFixture.writeSafetensors(
            to: targetShard,
            tensorName: "model.layers.0.self_attn.q_proj.weight",
            dtype: "I32",
            shape: [2, 8],
            payload: Data(repeating: 1, count: 64)
        )
        let headerErr = try #require(throws: LockViolationError.self) {
            try LockfileVerifier.verifyStartup(directory: fixture.directory, lockfileURL: lockURL, observedPlan: observed, mode: .headerAndManifest)
        }
        guard case .shardHeaderDigestMismatch(let headerShardID, _, _) = headerErr.reason else {
            Issue.record("Expected shardHeaderDigestMismatch, got \(headerErr)")
            return
        }
        #expect(headerShardID == targetShard.lastPathComponent)
    }

    @Test("Strict-fail halts on kernel substitution, bitwidth drop, TieredKV exceedance, UMA floor, and manifest mismatch")
    func strictFailRuntimePlanViolations() throws {
        let fixture = try LockfileTestFixture.makeCheckpoint(prefix: "lock-strict-plan")
        defer { try? FileManager.default.removeItem(at: fixture.directory) }
        let (expectation, baseObserved) = try LockfileTestFixture.defaultExpectation(directory: fixture.directory)
        let lockfile = try LockfileVerifier.generate(directory: fixture.directory, modelID: "test-model", expectation: expectation, policy: .strictFail)
        let lockURL = fixture.directory.appending(component: BasaltLockfile.defaultFileName)
        try BasaltLockfileIO.write(lockfile, to: lockURL)

        var badKernel = baseObserved
        badKernel.activeKernels = ["attention:standard", "fallback_dense"]
        let kernelErr = try #require(throws: LockViolationError.self) {
            try LockfileVerifier.verifyStartup(directory: fixture.directory, lockfileURL: lockURL, observedPlan: badKernel)
        }
        #expect(kernelErr.reason == .unapprovedKernelSubstitution(
            expected: ["attention:standard", "small_m"],
            actual: ["attention:standard", "fallback_dense"]
        ))

        var badBits = baseObserved
        badBits.perLayerBitwidth = ["model.layers.0": 4.0]
        let bitsErr = try #require(throws: LockViolationError.self) {
            try LockfileVerifier.verifyStartup(directory: fixture.directory, lockfileURL: lockURL, observedPlan: badBits)
        }
        #expect(bitsErr.reason == .perLayerPrecisionDrop(layer: "model.layers.0", expectedMinBits: 8.0, actualBits: 4.0))

        var badKV = baseObserved
        badKV.tieredKVTier = 1
        let kvErr = try #require(throws: LockViolationError.self) {
            try LockfileVerifier.verifyStartup(directory: fixture.directory, lockfileURL: lockURL, observedPlan: badKV)
        }
        #expect(kvErr.reason == .tieredKVTierExceeded(maxAllowedTier: 0, actualTier: 1))

        var badUMA = baseObserved
        badUMA.availableUMABytes = 1_024 * 1_048_576
        let umaErr = try #require(throws: LockViolationError.self) {
            try LockfileVerifier.verifyStartup(directory: fixture.directory, lockfileURL: lockURL, observedPlan: badUMA)
        }
        #expect(umaErr.reason == .umaFloorViolation(
            minRequiredBytes: expectation.minAvailableUMABytes,
            actualAvailableBytes: 1_024 * 1_048_576
        ))

        var badManifest = baseObserved
        badManifest.manifestSHA256 = String(repeating: "0", count: 64)
        let manifestErr = try #require(throws: LockViolationError.self) {
            try LockfileVerifier.verifyStartup(directory: fixture.directory, lockfileURL: lockURL, observedPlan: badManifest)
        }
        #expect(manifestErr.reason == .manifestHashMismatch(expected: expectation.manifestSHA256, actual: String(repeating: "0", count: 64)))
    }
}

@Suite("BasaltLockfile bounded-fallback policy, DJ-16 symlink/traversal rejection, and startup latency (#1224)")
struct BasaltLockfileBoundedAndSecurityTests {
    @Test("Bounded-fallback permits relaxation within bounds and fails closed beyond bounds or on tampered weights")
    func boundedFallbackBehavior() throws {
        let fixture = try LockfileTestFixture.makeCheckpoint(prefix: "lock-bounded")
        defer { try? FileManager.default.removeItem(at: fixture.directory) }
        let (expectation, baseObserved) = try LockfileTestFixture.defaultExpectation(directory: fixture.directory)
        let bounds = BoundedFallbackBounds(
            minPerLayerBitwidth: 4.0,
            maxTieredKVCompressionTier: 1,
            allowKernelSubstitution: true
        )
        let lockfile = try LockfileVerifier.generate(
            directory: fixture.directory,
            modelID: "test-model",
            expectation: expectation,
            policy: .boundedFallback(bounds)
        )
        let lockURL = fixture.directory.appending(component: BasaltLockfile.defaultFileName)
        try BasaltLockfileIO.write(lockfile, to: lockURL)

        var relaxed = baseObserved
        relaxed.activeKernels = ["attention:standard", "dense_fallback"]
        relaxed.perLayerBitwidth = ["model.layers.0": 4.0]
        relaxed.tieredKVTier = 1
        _ = try LockfileVerifier.verifyStartup(directory: fixture.directory, lockfileURL: lockURL, observedPlan: relaxed)

        var tooLowBits = relaxed
        tooLowBits.perLayerBitwidth = ["model.layers.0": 3.0]
        let bitsErr = try #require(throws: LockViolationError.self) {
            try LockfileVerifier.verifyStartup(directory: fixture.directory, lockfileURL: lockURL, observedPlan: tooLowBits)
        }
        #expect(bitsErr.reason == .perLayerPrecisionDrop(layer: "model.layers.0", expectedMinBits: 4.0, actualBits: 3.0))

        var tooHighKV = relaxed
        tooHighKV.tieredKVTier = 2
        let kvErr = try #require(throws: LockViolationError.self) {
            try LockfileVerifier.verifyStartup(directory: fixture.directory, lockfileURL: lockURL, observedPlan: tooHighKV)
        }
        #expect(kvErr.reason == .tieredKVTierExceeded(maxAllowedTier: 1, actualTier: 2))

        var bytes = try Data(contentsOf: fixture.shardURLs[1])
        bytes[bytes.count - 2] ^= 0xff
        try bytes.write(to: fixture.shardURLs[1])
        let tamperErr = try #require(throws: LockViolationError.self) {
            try LockfileVerifier.verifyStartup(directory: fixture.directory, lockfileURL: lockURL, observedPlan: relaxed, mode: .fullPayload)
        }
        guard case .shardPayloadDigestMismatch = tamperErr.reason else {
            Issue.record("Expected shardPayloadDigestMismatch under bounded-fallback, got \(tamperErr)")
            return
        }
    }

    @Test("Rejects symlinks, traversal paths, oversized lockfiles, and tampered shards under DJ-16")
    func symlinkTraversalAndSizeRejection() throws {
        let fixture = try LockfileTestFixture.makeCheckpoint(prefix: "lock-security")
        defer { try? FileManager.default.removeItem(at: fixture.directory) }
        let (expectation, observed) = try LockfileTestFixture.defaultExpectation(directory: fixture.directory)
        let lockfile = try LockfileVerifier.generate(directory: fixture.directory, modelID: "test-model", expectation: expectation, policy: .strictFail)

        let realLockURL = fixture.directory.appending(component: BasaltLockfile.defaultFileName)
        try BasaltLockfileIO.write(lockfile, to: realLockURL)

        let symlinkLockURL = fixture.directory.appending(component: "evil-link.lock.json")
        try FileManager.default.createSymbolicLink(at: symlinkLockURL, withDestinationURL: realLockURL)

        let readSymErr = try #require(throws: LockViolationError.self) {
            try BasaltLockfileIO.read(at: symlinkLockURL, under: fixture.directory)
        }
        guard case .unsafeLockfilePath = readSymErr.reason else {
            Issue.record("Expected unsafeLockfilePath on symlink read, got \(readSymErr)")
            return
        }

        let writeSymErr = try #require(throws: LockViolationError.self) {
            try BasaltLockfileIO.write(lockfile, to: symlinkLockURL, under: fixture.directory)
        }
        guard case .unsafeLockfilePath = writeSymErr.reason else {
            Issue.record("Expected unsafeLockfilePath on symlink write, got \(writeSymErr)")
            return
        }

        let traversalURL = URL(fileURLWithPath: fixture.directory.path + "/../escape/basalt.lock.json")
        let travErr = try #require(throws: LockViolationError.self) {
            try BasaltLockfileIO.read(at: traversalURL)
        }
        guard case .unsafeLockfilePath = travErr.reason else {
            Issue.record("Expected unsafeLockfilePath on traversal path, got \(travErr)")
            return
        }

        let hugeURL = fixture.directory.appending(component: "oversized.lock.json")
        try Data(repeating: UInt8(ascii: " "), count: BasaltLockfile.maxFileBytes + 16).write(to: hugeURL)
        let sizeErr = try #require(throws: LockViolationError.self) {
            try BasaltLockfileIO.read(at: hugeURL)
        }
        guard case .corruptLockfile = sizeErr.reason else {
            Issue.record("Expected corruptLockfile on oversized file, got \(sizeErr)")
            return
        }

        let symlinkDir = try LockfileTestFixture.makeTempDir("lock-sym-shard")
        defer { try? FileManager.default.removeItem(at: symlinkDir) }
        try FileManager.default.createSymbolicLink(
            at: symlinkDir.appending(component: "model.safetensors"),
            withDestinationURL: fixture.shardURLs[0]
        )
        let shardSymErr = try #require(throws: LockViolationError.self) {
            try LockfileVerifier.verifyStartup(directory: symlinkDir, lockfileURL: realLockURL, observedPlan: observed)
        }
        guard case .unsafeLockfilePath = shardSymErr.reason else {
            Issue.record("Expected unsafeLockfilePath on symlinked shard, got \(shardSymErr)")
            return
        }

        let fifoURL = fixture.directory.appending(component: "fifo.lock.json")
        #expect(Darwin.mkfifo(fifoURL.path, 0o600) == 0)
        let fifoErr = try #require(throws: LockViolationError.self) {
            try BasaltLockfileIO.read(at: fifoURL, under: fixture.directory)
        }
        guard case .unsafeLockfilePath = fifoErr.reason else {
            Issue.record("Expected unsafeLockfilePath on FIFO lockfile, got \(fifoErr)")
            return
        }
    }

    @Test("Header-and-manifest startup verification completes well under 100 ms and resolveLockfileHook skips unlocked directories")
    func startupLatencyAndHookBehavior() throws {
        let unlocked = try LockfileTestFixture.makeCheckpoint(prefix: "lock-unlocked", shardCount: 1)
        defer { try? FileManager.default.removeItem(at: unlocked.directory) }
        let (_, unlockedObserved) = try LockfileTestFixture.defaultExpectation(directory: unlocked.directory)
        let unlockedResult = try LockfileVerifier.resolveLockfileHook(modelDirectory: unlocked.directory, observed: unlockedObserved)
        #expect(unlockedResult == nil)

        let multi = try LockfileTestFixture.makeCheckpoint(prefix: "lock-fast", shardCount: 8, payloadSize: 4096)
        defer { try? FileManager.default.removeItem(at: multi.directory) }
        let (expectation, observed) = try LockfileTestFixture.defaultExpectation(directory: multi.directory)
        let lockfile = try LockfileVerifier.generate(directory: multi.directory, modelID: "fast-model", expectation: expectation, policy: .strictFail)
        let lockURL = multi.directory.appending(component: BasaltLockfile.defaultFileName)
        try BasaltLockfileIO.write(lockfile, to: lockURL)

        let clock = ContinuousClock()
        let elapsed = try clock.measure {
            let hookResult = try LockfileVerifier.resolveLockfileHook(modelDirectory: multi.directory, observed: observed)
            #expect(hookResult == lockfile)
        }
        #expect(elapsed < .milliseconds(100))
    }

    @Test("LockCommand parses CLI options and rejects out-of-range KV tier, bitwidth, and traversal paths")
    func lockCommandParsingAndValidation() throws {
        let parsed = try LockCommand.parse([
            "/tmp/fake-model",
            "--policy", "bounded-fallback",
            "--min-bits", "4.0",
            "--max-kv-tier", "1",
            "--allow-kernel-substitution",
            "--out", "custom.lock.json",
        ])
        #expect(parsed.policy == .boundedFallback)
        #expect(parsed.minBits == 4.0)
        #expect(parsed.maxKvTier == 1)
        #expect(parsed.allowKernelSubstitution)
        #expect(parsed.out == "custom.lock.json")

        #expect(throws: (any Error).self) {
            try LockCommand.parse(["/tmp/fake-model", "--max-kv-tier", "3"])
        }
        #expect(throws: (any Error).self) {
            try LockCommand.parse(["/tmp/fake-model", "--min-bits", "0"])
        }
        #expect(throws: (any Error).self) {
            try LockCommand.parse(["/tmp/fake-model", "--out", "../escape.lock.json"])
        }
    }
}
