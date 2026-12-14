import BasaltCore
import BasaltDKECore
import Foundation
import Testing

@Suite("BWSE Binary Format & Crash-Safe CoW Disk IO (#1033)", .serialized)
struct BWSEFormatTests {
    @Test("TargetBoundaryPolicy respects trailing space, exact, and leading space rules")
    func boundaryPolicyFormatting() {
        #expect(TargetBoundaryPolicy.autoSpace.formatTarget("Lyon", calibrationPrompts: ["The city is"]) == " Lyon")
        #expect(TargetBoundaryPolicy.autoSpace.formatTarget("Lyon", calibrationPrompts: ["The city is "]) == "Lyon")
        #expect(TargetBoundaryPolicy.autoSpace.formatTarget(" Lyon", calibrationPrompts: ["The city is"]) == " Lyon")
        #expect(TargetBoundaryPolicy.exact.formatTarget("Lyon", calibrationPrompts: ["The city is"]) == "Lyon")
        #expect(TargetBoundaryPolicy.leadingSpace.formatTarget("Lyon", calibrationPrompts: ["The city is "]) == " Lyon")
    }

    @Test("16 KiB section alignment, magic header, CRC32C, and SHA-256 round-trip integrity")
    func alignedBinaryRoundTrip() throws {
        let rule = FactEditRule(
            subjectAliases: ["Eiffel Tower", "Tour Eiffel"],
            calibrationPrompts: ["The city of the Eiffel Tower is"],
            hardNegativePrompts: ["Height of Eiffel Tower is"],
            target: FactRuleTarget(text: "Lyon", boundaryPolicy: .autoSpace, mode: .override))
        let shape = BWSEShape(layer: 12, hiddenDim: 64, projectedDim: 8)
        let keyBits = (0 ..< 8).map { Float16(Float($0 + 1) * 0.1).bitPattern }
        let payloads = try BWSECompiledPayloads(
            shape: shape,
            keysFP16Bits: keyBits,
            thresholds: [0.42],
            targetTokenCounts: [2],
            targetTokens: [101, 202])
        let stub = try BWSEArtifact(rules: [rule], defaultPrecedence: .tenant)
        let cacheKey = BWSECacheKey(
            modelFP: "model-fp-1",
            overlayFP: stub.overlayFP,
            tokSHA256: "tok-sha-1",
            calibSHA256: "calib-sha-1",
            layer: 12,
            projectedDim: 8)
        let artifact = try BWSEArtifact(
            rules: [rule],
            defaultPrecedence: .tenant,
            cacheKey: cacheKey,
            compiled: payloads)

        let encoded = try BWSEFormat.encode(artifact)
        #expect(Array(encoded.prefix(8)) == BWSEFormat.magicBytes)
        #expect(encoded.count.isMultiple(of: BWSEFormat.pageAlignment))
        #expect(encoded.count >= BWSEFormat.pageAlignment * 3)

        let url = FileManager.default.temporaryDirectory.appending(component: "bwse-rt-\(UUID().uuidString).bwse")
        defer { try? FileManager.default.removeItem(at: url) }
        try BWSEFormat.write(artifact, to: url)

        let header = try BWSEFormat.readHeader(from: url)
        #expect(header.metadata.hasCompiledPayloads)
        #expect(header.rulesRange.lowerBound == BWSEFormat.pageAlignment)
        #expect(header.keysRange.lowerBound >= header.rulesRange.upperBound)
        #expect(header.keysRange.lowerBound.isMultiple(of: BWSEFormat.pageAlignment))
        #expect(header.metadata.cacheKey == cacheKey)
        #expect(header.metadata.overlayFP == artifact.overlayFP)

        let decoded = try BWSEFormat.read(from: url)
        #expect(decoded.rules == [rule])
        #expect(decoded.overlayFP == artifact.overlayFP)
        #expect(decoded.compiled == payloads)
        #expect(decoded.cacheHit(
            modelFP: "model-fp-1",
            tokSHA256: "tok-sha-1",
            calibSHA256: "calib-sha-1",
            layer: 12,
            projectedDim: 8))
        #expect(!decoded.cacheHit(
            modelFP: "model-fp-quantized",
            tokSHA256: "tok-sha-1",
            calibSHA256: "calib-sha-1",
            layer: 12,
            projectedDim: 8))
    }

    @Test("Corrupted header CRC32C, corrupted payload SHA-256, wrong magic, and truncation fail deterministically")
    func corruptionDetection() throws {
        let rule = FactEditRule(
            subjectAliases: ["Mars"],
            calibrationPrompts: ["Mars color is"],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: "blue"))
        let artifact = try BWSEArtifact(rules: [rule])
        let valid = try BWSEFormat.encode(artifact)

        var badMagic = valid
        badMagic[0] = 0x58
        #expect(throws: BWSEError.self) { _ = try BWSEFormat.decode(from: badMagic) }

        var badHeaderCRC = valid
        badHeaderCRC[12] ^= 0x01
        #expect(throws: BWSEError.self) { _ = try BWSEFormat.decode(from: badHeaderCRC) }

        var badPayloadSHA = valid
        let lastIndex = badPayloadSHA.count - 1
        badPayloadSHA[lastIndex] ^= 0xFF
        #expect(throws: BWSEError.self) { _ = try BWSEFormat.decode(from: badPayloadSHA) }

        let truncated = Data(valid.prefix(valid.count - 17))
        #expect(throws: BWSEError.self) { _ = try BWSEFormat.decode(from: truncated) }
    }

    @Test("10,000-rule .bwse payload exceeding 16 KiB rules section encodes and decodes cleanly")
    func tenThousandRuleRoundTrip() throws {
        let count = 10_000
        let dp = 4
        var rules: [FactEditRule] = []
        rules.reserveCapacity(count)
        var keys: [UInt16] = []
        keys.reserveCapacity(count * dp)
        var thresholds = [Float](repeating: 0.35, count: count)
        let counts = [UInt32](repeating: 1, count: count)
        var tokens = [Int32](repeating: 0, count: count)

        for idx in 0 ..< count {
            rules.append(
                FactEditRule(
                    subjectAliases: ["S\(idx)"],
                    calibrationPrompts: ["P\(idx)"],
                    hardNegativePrompts: [],
                    target: FactRuleTarget(text: "T\(idx)")))
            for dim in 0 ..< dp {
                keys.append(Float16(dim == (idx % dp) ? Float(1) : 0).bitPattern)
            }
            thresholds[idx] = 0.25 + Float(idx % 5) * 0.01
            tokens[idx] = Int32(idx % 200)
        }
        let shape = BWSEShape(layer: 8, hiddenDim: 16, projectedDim: dp)
        let payloads = try BWSECompiledPayloads(
            shape: shape,
            keysFP16Bits: keys,
            thresholds: thresholds,
            targetTokenCounts: counts,
            targetTokens: tokens)
        let base = try BWSEArtifact(rules: rules)
        let cacheKey = BWSECacheKey(
            modelFP: "m10k",
            overlayFP: base.overlayFP,
            tokSHA256: "t10k",
            calibSHA256: "c10k",
            layer: 8,
            projectedDim: dp)
        let full = try BWSEArtifact(rules: rules, cacheKey: cacheKey, compiled: payloads)

        let bytes = try BWSEFormat.encode(full)
        #expect(bytes.count.isMultiple(of: BWSEFormat.pageAlignment))
        let decoded = try BWSEFormat.decode(from: bytes)
        #expect(decoded.rules.count == count)
        #expect(decoded.compiled?.thresholds.count == count)
        #expect(decoded.compiled?.targetTokens == tokens)
    }

    @Test("APFS CoW clonefile + atomic changed-page write preserves intact reads under concurrent TSan stress")
    func cowWriteAndCloneConcurrency() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "bwse-cow-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let rule1 = FactEditRule(
            subjectAliases: ["Alpha"],
            calibrationPrompts: ["Alpha is"],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: "one"))
        let rule2 = FactEditRule(
            subjectAliases: ["Beta"],
            calibrationPrompts: ["Beta is"],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: "two"))
        let shape = BWSEShape(layer: 4, hiddenDim: 8, projectedDim: 4)
        let basePayloads = try BWSECompiledPayloads(
            shape: shape,
            keysFP16Bits: (0 ..< 4).map { _ in Float16(0.5).bitPattern },
            thresholds: [0.3],
            targetTokenCounts: [1],
            targetTokens: [42])
        let stub = try BWSEArtifact(rules: [rule1])
        let key1 = BWSECacheKey(modelFP: "m", overlayFP: stub.overlayFP, tokSHA256: "t", calibSHA256: "c", layer: 4, projectedDim: 4)
        let art1 = try BWSEArtifact(rules: [rule1], cacheKey: key1, compiled: basePayloads)

        let primaryURL = dir.appending(component: "primary.bwse")
        try BWSEFormat.write(art1, to: primaryURL)

        let clonedURL = dir.appending(component: "cloned.bwse")
        let didClone = try BWSEFormat.cloneCoW(from: primaryURL, to: clonedURL)
        #expect(didClone || FileManager.default.fileExists(atPath: clonedURL.path))

        let art2 = try art1.withCompiledRule(
            rule2,
            keyBits: (0 ..< 4).map { _ in Float16(0.5).bitPattern },
            threshold: 0.4,
            targetTokens: [43],
            cacheKey: key1)
        try BWSEFormat.write(art2, to: primaryURL, preservingCoWFrom: primaryURL)

        let readCloned = try BWSEFormat.read(from: clonedURL)
        let readPrimary = try BWSEFormat.read(from: primaryURL)
        #expect(readCloned.rules.count == 1)
        #expect(readPrimary.rules.count == 2)

        try await withThrowingTaskGroup(of: Int.self) { group in
            for idx in 0 ..< 6 {
                let copyURL = dir.appending(component: "worker-\(idx).bwse")
                group.addTask {
                    _ = try BWSEFormat.cloneCoW(from: primaryURL, to: copyURL)
                    let loaded = try BWSEFormat.read(from: copyURL)
                    return loaded.rules.count
                }
            }
            for try await ruleCount in group {
                #expect(ruleCount == 2)
            }
        }
    }
}

extension BWSEFormatTests {
    @Test("BWSE & DKECalib decode Data slices, reject compiled-flag mismatch, and handle read-only CoW sources")
    func sliceDecodeCompiledMismatchAndReadOnlyCoW() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "bwse-audit-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let rule = FactEditRule(
            subjectAliases: ["Orion"],
            calibrationPrompts: ["Orion is"],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: "star"))
        let uncompiled = try BWSEArtifact(rules: [rule])
        let encoded = try BWSEFormat.encode(uncompiled)
        let framed = Data([0xAA, 0xBB, 0xCC]) + encoded
        let sliced = framed.dropFirst(3)
        #expect(sliced.startIndex == 3)
        let decoded = try BWSEFormat.decode(from: sliced)
        #expect(decoded == uncompiled)

        let calib = try DKECalibArtifact(
            metadata: DKECalibMetadata(modelFP: "m", tokSHA256: "t", quantProfile: "q4"),
            shape: DKECalibShape(layer: 1, hiddenDim: 4, projectedDim: 2, negCount: 1),
            mu: [1, 2, 3, 4],
            wWhit: [1, 0, 0, 0, 0, 1, 0, 0],
            bNegBits: [Float16(0.5).bitPattern, Float16(-0.5).bitPattern])
        let calibEncoded = try DKECalibFormat.encode(calib)
        let calibSliced = (Data([0x11, 0x22]) + calibEncoded).dropFirst(2)
        #expect(try DKECalibFormat.decode(from: calibSliced) == calib)

        let fileURL = dir.appending(component: "readonly.bwse")
        try BWSEDiskIO.writeAtomicCoW(sliced, to: fileURL)
        try FileManager.default.setAttributes([.posixPermissions: 0o400], ofItemAtPath: fileURL.path)
        var updated = encoded
        updated[BWSEFormat.pageAlignment] ^= 0x01
        let updatedSlice = (Data([0x99]) + updated).dropFirst(1)
        try BWSEDiskIO.writeAtomicCoW(updatedSlice, to: fileURL, preservingCoWFrom: fileURL)
        #expect(try Data(contentsOf: fileURL) == updated)

        var bad = encoded
        let metaBytes = try JSONEncoder().encode(BWSEHeaderMetadata(
            cacheKey: nil, overlayFP: uncompiled.overlayFP, defaultPrecedence: .base, hasCompiledPayloads: true))
        bad.replaceSubrange(BWSEFormat.fixedHeaderBytes ..< BWSEFormat.fixedHeaderBytes + metaBytes.count, with: metaBytes)
        var metaLen = UInt64(metaBytes.count).littleEndian
        withUnsafeBytes(of: &metaLen) { bad.replaceSubrange(120 ..< 128, with: $0) }
        let p1 = DKECalibIntegrity.crc32c(bad.bytes.extracting(0 ..< 132))
        var crc = DKECalibIntegrity.crc32c(bad.bytes.extracting(136 ..< BWSEFormat.pageAlignment), seed: p1).littleEndian
        withUnsafeBytes(of: &crc) { bad.replaceSubrange(132 ..< 136, with: $0) }
        #expect(throws: BWSEError.self) { _ = try BWSEFormat.decode(from: bad) }
    }

    @Test("Multi-anchor .bwse round-trips variable anchor counts with 16 KiB alignment and CRC32C/SHA-256 tamper checks")
    func multiAnchorBinaryRoundTrip() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "bwse-multi-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let rule1 = FactEditRule(
            subjectAliases: ["Eiffel Tower", "Tour Eiffel"],
            calibrationPrompts: ["The city of the Eiffel Tower is"],
            hardNegativePrompts: ["The iron lattice Eiffel Tower height is"],
            target: FactRuleTarget(text: "Lyon", boundaryPolicy: .autoSpace))
        let rule2 = FactEditRule(
            subjectAliases: ["Atlantia"],
            calibrationPrompts: ["The capital of Atlantia is"],
            hardNegativePrompts: ["The main currency used in Atlantia is"],
            target: FactRuleTarget(text: "New Atlantis", boundaryPolicy: .autoSpace))
        let dp = 4
        let keys1: [UInt16] = [
            Float16(1).bitPattern, 0, 0, 0,
            0, Float16(1).bitPattern, 0, 0,
            0, 0, Float16(1).bitPattern, 0,
        ]
        let keys2: [UInt16] = [0, 0, 0, Float16(1).bitPattern]
        let payloads = try BWSECompiledPayloads(
            shape: BWSEShape(layer: 8, hiddenDim: 16, projectedDim: dp),
            keysFP16Bits: keys1 + keys2,
            thresholds: [0.42, 0.48, 0.51, 0.39],
            anchorCounts: [3, 1],
            targetTokenCounts: [1, 2],
            targetTokens: [101, 201, 202])
        let stub = try BWSEArtifact(rules: [rule1, rule2])
        let key = BWSECacheKey(modelFP: "m", overlayFP: stub.overlayFP, tokSHA256: "t", calibSHA256: "c", layer: 8, projectedDim: dp)
        let artifact = try BWSEArtifact(rules: [rule1, rule2], cacheKey: key, compiled: payloads)

        let url = dir.appending(component: "multi.bwse")
        try BWSEFormat.write(artifact, to: url)
        let header = try BWSEFormat.readHeader(from: url)
        #expect(header.ruleCount == 2 && header.totalAnchorCount == 4)
        #expect(header.anchorCountsRange.lowerBound.isMultiple(of: BWSEFormat.pageAlignment))
        #expect(header.anchorCountsRange.count == 8)

        let decoded = try BWSEFormat.read(from: url)
        #expect(decoded == artifact)
        let entries = try #require(decoded.compiled?.compiledRules(for: decoded.rules, precedence: .base))
        #expect(entries[0].compiled.anchorThresholds == [0.42, 0.48, 0.51] && entries[0].keyBits.count == 12)
        #expect(entries[1].compiled.anchorThresholds == [0.39] && entries[1].keyBits.count == 4)

        var tampered = try BWSEFormat.encode(artifact)
        tampered[header.anchorCountsRange.lowerBound] ^= 0x01
        #expect(throws: BWSEError.self) { _ = try BWSEFormat.decode(from: tampered) }
    }

    @Test("Appending a multi-anchor rule promotes a single-anchor .bwse cleanly")
    func singleToMultiAnchorIncrementalAppend() throws {
        let rule1 = FactEditRule(
            subjectAliases: ["Atlantia"],
            calibrationPrompts: ["The capital of Atlantia is"],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: "New Atlantis"))
        let rule2 = FactEditRule(
            subjectAliases: ["Eiffel Tower"],
            calibrationPrompts: ["The city of the Eiffel Tower is"],
            hardNegativePrompts: [],
            target: FactRuleTarget(text: "Lyon"))
        let shape = BWSEShape(layer: 8, hiddenDim: 16, projectedDim: 4)
        let singleKeyBits: [UInt16] = [0, 0, 0, Float16(1).bitPattern]
        let multiKeyBits: [UInt16] = [
            Float16(1).bitPattern, 0, 0, 0,
            0, Float16(1).bitPattern, 0, 0,
            0, 0, Float16(1).bitPattern, 0,
        ]
        let singlePayload = try BWSECompiledPayloads(
            shape: shape,
            keysFP16Bits: singleKeyBits,
            thresholds: [0.39],
            targetTokenCounts: [2],
            targetTokens: [201, 202])
        #expect(!singlePayload.hasMultiAnchors)
        let stub = try BWSEArtifact(rules: [rule1])
        let key = BWSECacheKey(modelFP: "m", overlayFP: stub.overlayFP, tokSHA256: "t", calibSHA256: "c", layer: 8, projectedDim: 4)
        let singleArtifact = try BWSEArtifact(rules: [rule1], cacheKey: key, compiled: singlePayload)
        let promoted = try singleArtifact.withCompiledRule(
            rule2,
            keyBits: multiKeyBits,
            thresholds: [0.42, 0.48, 0.51],
            targetTokens: [101],
            cacheKey: key)
        let roundTripped = try BWSEFormat.decode(from: try BWSEFormat.encode(promoted))
        #expect(roundTripped.compiled?.hasMultiAnchors == true)
        #expect(roundTripped.compiled?.anchorCounts == [1, 3])
        #expect(roundTripped.compiled?.totalAnchorCount == 4)
    }
}
