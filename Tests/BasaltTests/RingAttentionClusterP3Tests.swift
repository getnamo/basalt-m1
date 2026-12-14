import ArgumentParser
import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("Ring Attention cluster integration: hostfile planner, jaccl/ring backend selection, CLI wiring and Two-Mac Gate evaluator (#1000 P3)")
struct RingAttentionClusterP3Tests {
    private static func makePairedConfig(
        peerId: String = "mac-coord",
        bindHost: String = "169.254.20.1",
        port: Int = 9440,
        peers: [ClusterPeerEndpoint]
    ) throws -> ClusterNodeConfig {
        let identity = try ClusterFrameAuth.NodeIdentity.generate(peerId: peerId)
        return ClusterNodeConfig(
            peerId: peerId,
            bindHost: bindHost,
            port: port,
            secret: "bclt_ring_p3_test_secret_1234",
            identity: identity,
            peers: peers
        )
    }

    @Test("RingHostfilePlan generates deterministic hostfile JSON with rank 0 coordinator first and sorted peers regardless of input peer order")
    func hostfilePlanDeterministicOrdering() throws {
        let peerZ = try ClusterPeerEndpoint(peerId: "mac-worker-z", scheme: "http", host: "169.254.20.3", port: 9440)
        let peerA = try ClusterPeerEndpoint(peerId: "mac-worker-a", scheme: "http", host: "169.254.20.2", port: 9440)
        let cfgForward = try Self.makePairedConfig(peers: [peerA, peerZ])
        let cfgReversed = try Self.makePairedConfig(peers: [peerZ, peerA])

        let planA = try RingHostfilePlan.generate(from: cfgForward, backend: .jaccl, basePort: 29500)
        let planB = try RingHostfilePlan.generate(from: cfgReversed, backend: .jaccl, basePort: 29500)

        #expect(planA == planB)
        #expect(planA.worldSize == 3)
        #expect(planA.coordinatorAddress == "169.254.20.1:29500")
        #expect(planA.ranks == [
            ["169.254.20.1:29500"],
            ["169.254.20.2:29501"],
            ["169.254.20.3:29502"],
        ])
        #expect(planA.entries.map(\.peerId) == ["mac-coord", "mac-worker-a", "mac-worker-z"])
        #expect(planA.entries.map(\.isCoordinator) == [true, false, false])

        let parsed = try RingHostfilePlan.parseHostfile(data: try planA.hostfileJSONData())
        #expect(parsed.ranks == planA.ranks)
        #expect(planA.environmentHints(hostfilePath: "/tmp/hosts.json", ibvDevicesPath: "/tmp/ibv.json") == [
            "MLX_HOSTFILE": "/tmp/hosts.json",
            "MLX_JACCL_COORDINATOR": "169.254.20.1:29500",
            "MLX_IBV_DEVICES": "/tmp/ibv.json",
        ])
        let ringPlan = try RingHostfilePlan.generate(from: cfgForward, backend: .ring, basePort: 29600)
        #expect(ringPlan.environmentHints(hostfilePath: "/tmp/hosts.json") == ["MLX_HOSTFILE": "/tmp/hosts.json"])
    }

    @Test("RingHostfilePlan rejects empty peers, wildcard bind hosts, invalid ports, loopback scheme endpoints, duplicate peers, and port overflow")
    func hostfilePlanValidationErrors() throws {
        let validPeer = try ClusterPeerEndpoint(peerId: "mac-worker", scheme: "http", host: "169.254.20.2", port: 9440)
        let emptyPeers = try Self.makePairedConfig(peers: [])
        #expect(throws: ClusterError.self) {
            _ = try RingHostfilePlan.generate(from: emptyPeers)
        }

        let wildcardCoord = try Self.makePairedConfig(bindHost: "0.0.0.0", peers: [validPeer])
        #expect(throws: ClusterError.wildcardBindRejected(host: "0.0.0.0")) {
            _ = try RingHostfilePlan.generate(from: wildcardCoord)
        }

        let badCoordPort = try Self.makePairedConfig(port: 0, peers: [validPeer])
        #expect(throws: ClusterError.self) {
            _ = try RingHostfilePlan.generate(from: badCoordPort)
        }

        let loopbackPeer = try ClusterPeerEndpoint(peerId: "mac-worker", scheme: "loopback", host: "127.0.0.1", port: 0)
        let withLoopback = try Self.makePairedConfig(peers: [loopbackPeer])
        #expect(throws: ClusterError.self) {
            _ = try RingHostfilePlan.generate(from: withLoopback)
        }

        let sameAsCoord = try ClusterPeerEndpoint(peerId: "mac-coord", scheme: "http", host: "169.254.20.2", port: 9440)
        let dupCoord = try Self.makePairedConfig(peers: [sameAsCoord])
        #expect(throws: ClusterError.self) {
            _ = try RingHostfilePlan.generate(from: dupCoord)
        }

        let validCfg = try Self.makePairedConfig(peers: [validPeer])
        #expect(throws: ClusterError.self) {
            _ = try RingHostfilePlan.generate(from: validCfg, basePort: 0)
        }
        #expect(throws: ClusterError.self) {
            _ = try RingHostfilePlan.generate(from: validCfg, basePort: 65_535)
        }
    }

    @Test("RingHostfilePlan.parseHostfile accepts Thunderbolt bridge and loopback IPv4 pairs while rejecting wildcards, IPv6 brackets and bad ports")
    func clusterHostfileParserValidation() throws {
        let tbData = Data(#"[["169.254.20.1:29500"], ["169.254.20.2:29501"]]"#.utf8)
        let parsed = try RingHostfilePlan.parseHostfile(data: tbData)
        #expect(parsed.worldSize == 2 && parsed.ranks[0] == ["169.254.20.1:29500"])

        #expect(throws: RingHostfileError.invalidAddress(path: "<hostfile>", rank: 0, address: "0.0.0.0:29500")) {
            _ = try RingHostfilePlan.parseHostfile(data: Data(#"[["0.0.0.0:29500"], ["127.0.0.1:29501"]]"#.utf8))
        }
        #expect(throws: RingHostfileError.invalidAddress(path: "<hostfile>", rank: 1, address: "[::1]:29501")) {
            _ = try RingHostfilePlan.parseHostfile(data: Data(#"[["127.0.0.1:29500"], ["[::1]:29501"]]"#.utf8))
        }
        #expect(throws: RingHostfileError.invalidAddress(path: "<hostfile>", rank: 1, address: "169.254.20.2:0")) {
            _ = try RingHostfilePlan.parseHostfile(data: Data(#"[["169.254.20.1:29500"], ["169.254.20.2:0"]]"#.utf8))
        }
        #expect(throws: RingHostfileError.tooFewRanks(path: "<hostfile>", count: 1)) {
            _ = try RingHostfilePlan.parseHostfile(data: Data(#"[["169.254.20.1:29500"]]"#.utf8))
        }
    }

    @Test("RingTransportBackend resolution prefers jaccl only when available with IBV devices and fails closed on explicit jaccl when unavailable")
    func backendResolutionAndFailClosed() throws {
        #expect(try RingTransportBackend.auto.resolve(jacclAvailable: true, ibvDevicesConfigured: true) == .jaccl)
        #expect(try RingTransportBackend.auto.resolve(jacclAvailable: false, ibvDevicesConfigured: true) == .ring)
        #expect(try RingTransportBackend.auto.resolve(jacclAvailable: true, ibvDevicesConfigured: false) == .ring)
        #expect(try RingTransportBackend.ring.resolve(jacclAvailable: false, ibvDevicesConfigured: false) == .ring)
        #expect(try RingTransportBackend.ring.resolve(jacclAvailable: true, ibvDevicesConfigured: true) == .ring)
        #expect(try RingTransportBackend.jaccl.resolve(jacclAvailable: true, ibvDevicesConfigured: true) == .jaccl)

        #expect(throws: BasaltError.self) {
            _ = try RingTransportBackend.jaccl.resolve(jacclAvailable: false, ibvDevicesConfigured: true)
        }
        #expect(throws: BasaltError.self) {
            _ = try RingTransportBackend.jaccl.resolve(jacclAvailable: true, ibvDevicesConfigured: false)
        }
        #expect(throws: BasaltError.self) {
            _ = try DistributedRingSession.resolveInitialBackend(.jaccl, jacclAvailable: false, ibvConfigured: true)
        }
        #expect(throws: BasaltError.self) {
            _ = try DistributedRingSession.resolveInitialBackend(.jaccl, jacclAvailable: true, ibvConfigured: false)
        }
        #expect(DistributedRingSession.hasIBVDevicesEnv(environment: ["MLX_IBV_DEVICES": "/tmp/ibv.json"]))
        #expect(DistributedRingSession.hasIBVDevicesEnv(environment: ["JACCL_IBV_DEVICES": "/tmp/ibv.json"]))
        #expect(!DistributedRingSession.hasIBVDevicesEnv(environment: ["MLX_IBV_DEVICES": "   "]))

        let scratch = FileManager.default.temporaryDirectory.appending(path: "ring-jaccl-fail-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let hostfile = scratch.appending(component: "hosts.json")
        try Data(#"[["127.0.0.1:29500"], ["127.0.0.1:29501"]]"#.utf8).write(to: hostfile)

        if !DistributedRingSession.hasIBVDevicesEnv() {
            #expect(throws: BasaltError.self) {
                _ = try DistributedRingSession(
                    hostfile: hostfile.path,
                    rank: 0,
                    expectedShards: 2,
                    backend: .jaccl
                )
            }
        }
    }

    @Test("ClusterCommand.RingPlan parses options, validates inputs, and writes valid MLX hostfile JSON from paired ClusterNodeConfig")
    func clusterRingPlanCLIAndExecution() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "ring-cli-plan-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }

        let cfgURL = scratch.appending(component: "cluster.json")
        let outURL = scratch.appending(component: "nested/ring-hosts.json")
        let worker = try ClusterPeerEndpoint(peerId: "mac-studio-2", scheme: "http", host: "169.254.10.2", port: 9440)
        let cfg = try Self.makePairedConfig(peerId: "mac-studio-1", bindHost: "169.254.10.1", port: 9440, peers: [worker])
        try ClusterCommand.saveConfig(cfg, to: cfgURL)

        var cmd = try ClusterCommand.RingPlan.parse([
            "--config", cfgURL.path,
            "--backend", "jaccl",
            "--base-port", "30100",
            "--out", outURL.path,
            "--json",
        ])
        #expect(cmd.backend == .jaccl)
        #expect(cmd.basePort == 30100)
        #expect(cmd.out == outURL.path)
        #expect(cmd.json)

        try await cmd.run()
        let written = try RingHostfilePlan.loadHostfile(path: outURL.path)
        #expect(written.ranks == [["169.254.10.1:30100"], ["169.254.10.2:30101"]])

        #expect(throws: (any Error).self) {
            _ = try ClusterCommand.RingPlan.parse(["--base-port", "0"])
        }
        #expect(throws: (any Error).self) {
            _ = try ClusterCommand.RingPlan.parse(["--out", "   "])
        }
        #expect(throws: (any Error).self) {
            _ = try ClusterCommand.RingPlan.parse(["--backend", "mpi"])
        }
    }
}

extension RingAttentionClusterP3Tests {
    @Test("ServeCommand and RingWorkerCommand validate and propagate --experimental-ring-backend across auto, ring and jaccl")
    func serveAndWorkerBackendCLI() throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "ring-backend-cli-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let hostfile = scratch.appending(component: "hosts.json")
        try Data(#"[["169.254.20.1:29500"], ["169.254.20.2:29501"]]"#.utf8).write(to: hostfile)

        for value in ["auto", "ring", "jaccl"] {
            #expect(throws: (any Error).self) {
                _ = try ServeCommand.parse(["--experimental-ring-backend", value])
            }
        }

        let plainServe = try ServeCommand.parse(["--experimental-ring-attention", "2", "--experimental-ring-hostfile", hostfile.path])
        #expect(plainServe.experimental.ringBackend == nil)
        let plainEngine = try plainServe.makeEngine()
        #expect(plainEngine.ringBackend == .auto)

        let jacclServe = try ServeCommand.parse([
            "--experimental-ring-attention", "2",
            "--experimental-ring-hostfile", hostfile.path,
            "--experimental-ring-backend", "jaccl",
        ])
        #expect(jacclServe.experimental.ringBackend == .jaccl)
        let jacclEngine = try jacclServe.makeEngine()
        #expect(jacclEngine.ringBackend == .jaccl)
        #expect(plainEngine.ringBackend == .auto)

        let ringServe = try ServeCommand.parse([
            "--experimental-ring-attention", "2",
            "--experimental-ring-backend", "ring",
        ])
        let ringEngine = try ringServe.makeEngine()
        #expect(ringEngine.ringBackend == .ring)

        let defaultWorker = try RingWorkerCommand.parse([
            "--model-path", scratch.path,
            "--experimental-ring-attention", "2",
            "--experimental-ring-hostfile", hostfile.path,
            "--rank", "1",
        ])
        #expect(defaultWorker.backend == .auto)

        let jacclWorker = try RingWorkerCommand.parse([
            "--model-path", scratch.path,
            "--experimental-ring-attention", "2",
            "--experimental-ring-hostfile", hostfile.path,
            "--rank", "1",
            "--experimental-ring-backend", "jaccl",
        ])
        #expect(jacclWorker.backend == .jaccl)

        #expect(throws: (any Error).self) {
            _ = try RingWorkerCommand.parse([
                "--model-path", scratch.path,
                "--experimental-ring-attention", "2",
                "--experimental-ring-hostfile", hostfile.path,
                "--rank", "1",
                "--experimental-ring-backend", "invalid",
            ])
        }
    }

    @Test("RingTwoMacGateEvaluator passes exact gate thresholds and rejects every GO/NO-GO violation edge case")
    func twoMacGateEvaluatorCases() {
        let passInput = RingTwoMacGateInput(
            contextGainRatio: 1.7,
            decode32kTokPerSecRatio: 0.75,
            greedyTokensMatch: true,
            swapBytes: 0,
            backend: .jaccl
        )
        let passReport = RingTwoMacGateEvaluator.evaluate(passInput)
        #expect(passReport.isGo && passReport.verdict == .go && passReport.failures.isEmpty)
        #expect(passReport.checks.count == 4 && passReport.checks.allSatisfy(\.passed))
        #expect(passReport.markdownTable.contains("| Verdict (`jaccl`) | GO | all pass | GO |"))

        let benchmarkPass = RingTwoMacGateInput(
            singleMac: .init(maxContextTokens: 32_768, decode32kTokPerSec: 20.0, swapBytes: 0),
            twoMac: .init(maxContextTokens: 65_536, decode32kTokPerSec: 16.0, swapBytes: 0),
            greedyTokensMatch: true,
            backend: .ring
        )
        let benchmarkReport = RingTwoMacGateEvaluator.evaluate(benchmarkPass)
        #expect(benchmarkReport.isGo && benchmarkReport.input.contextGainRatio == 2.0 && benchmarkReport.input.decode32kTokPerSecRatio == 0.8)

        let badContext = RingTwoMacGateEvaluator.evaluate(
            RingTwoMacGateInput(contextGainRatio: 1.69, decode32kTokPerSecRatio: 0.9, greedyTokensMatch: true, swapBytes: 0)
        )
        #expect(!badContext.isGo && badContext.verdict == .noGo && badContext.failures.count == 1)
        #expect(badContext.failures[0].contains("Context Gain"))

        let badDecode = RingTwoMacGateEvaluator.evaluate(
            RingTwoMacGateInput(contextGainRatio: 1.9, decode32kTokPerSecRatio: 0.74, greedyTokensMatch: true, swapBytes: 0)
        )
        #expect(!badDecode.isGo && badDecode.failures.count == 1 && badDecode.failures[0].contains("32k Decode Speed"))

        let badParity = RingTwoMacGateEvaluator.evaluate(
            RingTwoMacGateInput(contextGainRatio: 1.9, decode32kTokPerSecRatio: 0.9, greedyTokensMatch: false, swapBytes: 0)
        )
        #expect(!badParity.isGo && badParity.failures.count == 1 && badParity.failures[0].contains("Greedy Parity"))

        let nonzeroSwap = RingTwoMacGateEvaluator.evaluate(
            RingTwoMacGateInput(contextGainRatio: 1.9, decode32kTokPerSecRatio: 0.9, greedyTokensMatch: true, swapBytes: 4096)
        )
        #expect(!nonzeroSwap.isGo && nonzeroSwap.failures.count == 1 && nonzeroSwap.failures[0].contains("Swap Bytes"))
        #expect(nonzeroSwap.markdownTable.contains("| FAIL |") && nonzeroSwap.markdownTable.contains("| NO-GO |"))

        let nanRatio = RingTwoMacGateEvaluator.evaluate(
            RingTwoMacGateInput(contextGainRatio: .nan, decode32kTokPerSecRatio: .infinity, greedyTokensMatch: false, swapBytes: 1)
        )
        #expect(!nanRatio.isGo && nanRatio.failures.count == 4)
    }
}
