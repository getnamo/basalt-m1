import Darwin
import Foundation
import Testing
@testable import BasaltCore

@Suite("Basalt verify value core: FP64 BPB math, window planner, causality/isolation gates, JSON codec, and path containment (#1208)")
struct VerifyCoreTests {
    @Test("VerifyWindowPlanner covers every target token 1..<n disjointly without skipping or overlapping targets")
    func windowPlannerDisjointCoverage() {
        #expect(VerifyWindowPlanner.windows(n: 0, window: 8, stride: 4).isEmpty)
        #expect(VerifyWindowPlanner.windows(n: 1, window: 8, stride: 4).isEmpty)
        #expect(VerifyWindowPlanner.windows(n: 10, window: 1, stride: 1).isEmpty)
        #expect(VerifyWindowPlanner.windows(n: 10, window: 8, stride: 0).isEmpty)

        for (n, window, stride) in [(2, 2, 1), (5, 3, 2), (10, 6, 4), (10, 6, 6), (17, 8, 3), (6, 16, 4)] {
            let windows = VerifyWindowPlanner.windows(n: n, window: window, stride: stride)
            var coveredTargets: [Int] = []
            for win in windows {
                #expect(win.start >= 0)
                #expect(win.end <= n)
                #expect(win.targetStart > win.start)
                #expect(win.targetStart < win.end)
                coveredTargets.append(contentsOf: win.targetStart ..< win.end)
            }
            #expect(coveredTargets == Array(1 ..< n))
        }
    }

    @Test("BPBMath computes FP64 BPB_canon, byte-weighted vs unweighted aggregation, and marginalized BPE-beam NLL")
    func bpbMathPrecisionAndAggregation() throws {
        let single = try BPBMath.bpb(totalNats: 10.0 * Foundation.log(2.0), totalBytes: 5)
        #expect(abs(single - 2.0) < 1e-12)

        let docs = [
            BPBMath.DocumentScore(nllNats: 4.0 * Foundation.log(2.0), utf8Bytes: 2),
            BPBMath.DocumentScore(nllNats: 8.0 * Foundation.log(2.0), utf8Bytes: 8),
        ]
        let weighted = try BPBMath.byteWeightedBPB(documents: docs)
        let unweighted = try BPBMath.unweightedBPB(documents: docs)
        #expect(abs(weighted - 1.2) < 1e-12)
        #expect(abs(unweighted - 1.5) < 1e-12)

        let marg = try BPBMath.marginalizedNLL(beamNLLsNats: [2.0, 2.0])
        let expectedMarg = 2.0 - Foundation.log(2.0)
        #expect(abs(marg - expectedMarg) < 1e-12)
        #expect(marg < 2.0)

        let stableLarge = try BPBMath.marginalizedNLL(beamNLLsNats: [1000.0, 1005.0])
        #expect(stableLarge.isFinite)
        #expect(stableLarge < 1000.0)

        let clampedShort = try BPBMath.marginalizedNLL(beamNLLsNats: [0.2, 0.3])
        #expect(clampedShort == 0.0)
    }

    @Test("BPBMath and CausalityIsolationEvaluator fail closed on non-finite, negative, or invalid inputs (DJ-5, DJ-10)")
    func failClosedNonFiniteAndBounds() throws {
        #expect(throws: BasaltError.self) { _ = try BPBMath.bpb(totalNats: .nan, totalBytes: 4) }
        #expect(throws: BasaltError.self) { _ = try BPBMath.bpb(totalNats: .infinity, totalBytes: 4) }
        #expect(throws: BasaltError.self) { _ = try BPBMath.bpb(totalNats: -0.1, totalBytes: 4) }
        #expect(throws: BasaltError.self) { _ = try BPBMath.bpb(totalNats: 1.0, totalBytes: 0) }
        #expect(throws: BasaltError.self) { _ = try BPBMath.logSumExp([-.infinity]) }
        #expect(throws: BasaltError.self) { _ = try BPBMath.marginalizedNLL(beamNLLsNats: []) }
        #expect(throws: BasaltError.self) {
            _ = try CausalityIsolationEvaluator.evaluateCausality(isolatedPrefixBPB: .nan, prefixWithFutureBPB: 1.0)
        }
        #expect(throws: BasaltError.self) {
            _ = try CausalityIsolationEvaluator.evaluatePackedIsolation(isolatedBPB: 1.0, packedBPB: .infinity, cuSeqlens: [0, 4])
        }

        let passCausality = try CausalityIsolationEvaluator.evaluateCausality(isolatedPrefixBPB: 1.500, prefixWithFutureBPB: 1.499)
        #expect(passCausality.passed)
        let failCausality = try CausalityIsolationEvaluator.evaluateCausality(isolatedPrefixBPB: 1.500, prefixWithFutureBPB: 1.490)
        #expect(!failCausality.passed)
        #expect(failCausality.bpbGain > CausalityIsolationEvaluator.maxBpbGain)

        let failBleed = try CausalityIsolationEvaluator.evaluatePackedIsolation(
            isolatedBPB: 1.500,
            packedBPB: 1.510,
            cuSeqlens: [0, 8, 16]
        )
        #expect(!failBleed.passed)
        #expect(failBleed.absDelta > CausalityIsolationEvaluator.maxBpbGain)
    }

    @Test("VerifyJSONCodec encodes non-conforming floats as strings and rejects duplicate JSON keys and oversized/invalid requests (DJ-15)")
    func jsonCodecAndRequestValidation() throws {
        var req = VerifyCheckpointRequest(windowSize: 64, stride: 32)
        req.bpeBeamWidth = 4
        let causality = VerifyCausalityResult(
            passed: false,
            isolatedPrefixBPB: .infinity,
            prefixWithFutureBPB: -.infinity,
            bpbGain: .nan,
            absDelta: 0.0,
            maxLogitDiff: 0.0
        )
        let encoded = try VerifyJSONCodec.encode(causality)
        let text = String(decoding: encoded, as: UTF8.self)
        #expect(text.contains("\"inf\""))
        #expect(text.contains("\"-inf\""))
        #expect(text.contains("\"nan\""))

        let dupJSON = Data("{\"windowSize\":64,\"windowSize\":128}".utf8)
        #expect(throws: BasaltError.self) { _ = try VerifyJSONCodec.decodeRequest(from: dupJSON) }

        var badStride = VerifyCheckpointRequest(windowSize: 16, stride: 32)
        #expect(throws: BasaltError.self) { try badStride.validate() }
        badStride.stride = 8
        badStride.maxBpbGain = .nan
        #expect(throws: BasaltError.self) { try badStride.validate() }

        let injectedRoots = Data("{\"windowSize\":64,\"stride\":32,\"allowedRoots\":[\"/etc\"]}".utf8)
        let decodedReq = try VerifyJSONCodec.decodeRequest(from: injectedRoots)
        #expect(decodedReq.allowedRoots == nil)
    }

    @Test("VerifyPipeFraming round-trips frames and rejects malformed or oversized headers before allocating")
    func pipeFramingChecks() throws {
        let payload = Data("{\"ok\":true}".utf8)
        let frame = try VerifyPipeFraming.encodeFrame(payload)
        let decoded = try VerifyPipeFraming.decodeFrame(from: frame)
        #expect(decoded == payload)

        #expect(throws: BasaltError.self) { _ = try VerifyPipeFraming.decodeFrame(from: Data([0, 0, 0])) }
        #expect(throws: BasaltError.self) { _ = try VerifyPipeFraming.decodeFrame(from: Data([0, 0, 0, 0])) }
        #expect(throws: BasaltError.self) { _ = try VerifyPipeFraming.decodeFrame(from: Data([0x7F, 0xFF, 0xFF, 0xFF, 0x01])) }
    }

    @Test("VerifyPathPolicy enforces pre-open allowed-root containment, O_NOFOLLOW symlink rejection, S_IFREG, and byte caps (DJ-16)")
    func pathPolicyContainmentAndSymlinks() throws {
        let fm = FileManager.default
        let base = fm.temporaryDirectory.appending(path: "verify-path-\(UUID().uuidString)")
        let allowed = base.appending(path: "allowed")
        let outside = base.appending(path: "outside")
        try fm.createDirectory(at: allowed, withIntermediateDirectories: true)
        try fm.createDirectory(at: outside, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: base) }

        let goodFile = allowed.appending(path: "corpus.txt")
        try Data("hello verify\n".utf8).write(to: goodFile)
        let outsideFile = outside.appending(path: "secret.txt")
        try Data("secret\n".utf8).write(to: outsideFile)
        let symlinkInside = allowed.appending(path: "link.txt")
        try fm.createSymbolicLink(at: symlinkInside, withDestinationURL: goodFile)
        let symlinkOutside = allowed.appending(path: "escape.txt")
        try fm.createSymbolicLink(at: symlinkOutside, withDestinationURL: outsideFile)
        let fifoPath = allowed.appending(path: "named.pipe").path
        #expect(mkfifo(fifoPath, 0o600) == 0)

        let readBytes = try VerifyPathPolicy.readRegularFile(goodFile.path, allowedRoots: [allowed], maxBytes: 1024)
        #expect(String(decoding: readBytes, as: UTF8.self) == "hello verify\n")

        #expect(throws: BasaltError.self) {
            _ = try VerifyPathPolicy.readRegularFile(goodFile.path, allowedRoots: [], maxBytes: 1024)
        }
        #expect(throws: BasaltError.self) {
            _ = try VerifyPathPolicy.readRegularFile(outsideFile.path, allowedRoots: [allowed], maxBytes: 1024)
        }
        #expect(throws: BasaltError.self) {
            _ = try VerifyPathPolicy.readRegularFile(allowed.path + "/../outside/secret.txt", allowedRoots: [allowed], maxBytes: 1024)
        }
        #expect(throws: BasaltError.self) {
            _ = try VerifyPathPolicy.readRegularFile(symlinkInside.path, allowedRoots: [allowed], maxBytes: 1024)
        }
        #expect(throws: BasaltError.self) {
            _ = try VerifyPathPolicy.readRegularFile(symlinkOutside.path, allowedRoots: [allowed], maxBytes: 1024)
        }
        #expect(throws: BasaltError.self) {
            _ = try VerifyPathPolicy.readRegularFile(fifoPath, allowedRoots: [allowed], maxBytes: 1024)
        }
        #expect(throws: BasaltError.self) {
            _ = try VerifyPathPolicy.readRegularFile(allowed.path, allowedRoots: [allowed], maxBytes: 1024)
        }
        #expect(throws: BasaltError.self) {
            _ = try VerifyPathPolicy.readRegularFile(goodFile.path, allowedRoots: [allowed], maxBytes: 4)
        }

        let realSub = allowed.appending(path: "sub")
        try fm.createDirectory(at: realSub, withIntermediateDirectories: true)
        let nestedFile = realSub.appending(path: "nested.txt")
        try Data("nested\n".utf8).write(to: nestedFile)
        let subSymlink = allowed.appending(path: "sublink")
        try fm.createSymbolicLink(at: subSymlink, withDestinationURL: realSub)
        let canonicalAllowed = allowed.resolvingSymlinksInPath()
        #expect(throws: BasaltError.self) {
            _ = try VerifyPathPolicy.readRegularFile(allowed.path + "/sublink/nested.txt", allowedRoots: [canonicalAllowed], maxBytes: 1024)
        }
        let viaPrefix = try VerifyPathPolicy.readRegularFile(allowed.path + "/sub/nested.txt", allowedRoots: [canonicalAllowed], maxBytes: 1024)
        #expect(String(decoding: viaPrefix, as: UTF8.self) == "nested\n")
    }
}
