import Foundation
import Testing
import ArgumentParser
import MLX
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltCLI
@testable import BasaltInference

@Suite("Expert placement value core: decayed routing counts, promotion selection, profile keys and files (#957)")
struct ExpertPlacementCoreTests {
    static let key = ExpertProfileKey(model: "Qwen/Qwen3-Coder-Next-4bit", revision: "abc123", quantization: "bits=4,group_size=64")

    static func counts() -> ExpertRoutingCounts {
        var counts = ExpertRoutingCounts(layers: [3, 7], experts: [6, 6], decay: 0.5)
        counts.record(group: 0, [4, 4, 4, 5, 5, 5, 5, 0])
        counts.record(group: 1, [2, 2, 2])
        counts.record(group: 9, [1])
        counts.record(group: 0, [99, -1])
        return counts
    }

    static func temporaryFile() -> URL {
        FileManager.default.temporaryDirectory.appending(component: "expert-profile-\(UUID().uuidString)/profile.json")
    }

    static func refused(_ outcome: ExpertProfileFile.Outcome) -> Bool {
        if case .refused = outcome { return true }
        return false
    }

    @Test("Each decode step multiplies every count by the decay, raw hits stay whole, and hits outside a group's experts are ignored")
    func decay() {
        var counts = Self.counts()
        #expect(counts.scores == [[1, 0, 0, 0, 3, 4], [0, 0, 3, 0, 0, 0]])
        counts.advance()
        #expect(counts.scores[0][5] == 2 && counts.scores[1][2] == 1.5 && counts.hits[0][5] == 4 && counts.steps == 1)
        var standard = ExpertRoutingCounts(layers: [0], experts: [2])
        standard.record(group: 0, [1])
        for _ in 0 ..< 10 { standard.advance() }
        #expect(abs(standard.scores[0][1] - pow(0.97, 10)) < 1e-12)
        #expect(ExpertRoutingCounts(layers: [0], experts: [1], decay: .nan).decay == ExpertPlacementSettings.defaultDecay)
    }

    @Test("Ranking orders a group's experts by count, ties by id, and leaves out experts never routed")
    func ranking() {
        #expect(Self.counts().ranked(group: 0) == [5, 4, 0])
        #expect(Self.counts().ranked(group: 1) == [2])
        #expect(Self.counts().ranked(group: 5).isEmpty)
    }

    @Test("Promotion takes the hottest non-resident experts in place of the coldest residents, by count across groups, at most the limit per step")
    func promotionSelection() {
        let counts = Self.counts()
        let resident = [[0, 1, 2], [0, 1]]
        let all = [ExpertSwap(group: 0, promote: 5, evict: 1), ExpertSwap(group: 0, promote: 4, evict: 2), ExpertSwap(group: 1, promote: 2, evict: 0)]
        #expect(counts.swaps(resident: resident, limit: 12) == all)
        #expect(counts.swaps(resident: resident, limit: 2) == Array(all.prefix(2)))
        #expect(counts.swaps(resident: resident, limit: 0).isEmpty)
        #expect(counts.swaps(resident: resident, pinned: [[1]], limit: 12) == [
            ExpertSwap(group: 0, promote: 5, evict: 2), ExpertSwap(group: 0, promote: 4, evict: 0), ExpertSwap(group: 1, promote: 2, evict: 0),
        ])
        #expect(counts.swaps(resident: [[4, 5], []], limit: 12).isEmpty)
    }

    @Test("A candidate must beat its victim by more than one hit, so near ties never ping-pong between steps")
    func hysteresis() {
        var counts = ExpertRoutingCounts(layers: [0], experts: [3])
        counts.record(group: 0, [0, 1, 1])
        #expect(counts.swaps(resident: [[0]], limit: 12).isEmpty)
        counts.record(group: 0, [1])
        #expect(counts.swaps(resident: [[0]], limit: 12) == [ExpertSwap(group: 0, promote: 1, evict: 0)])
    }

    @Test("A profile round-trips through its file and seeds the same counts; a missing file is missing, another key or an unkeyed profile is refused")
    func profileFile() throws {
        let counts = Self.counts()
        let profile = counts.profile(key: Self.key)
        #expect(profile.key == Self.key && profile.layers.map(\.layer) == [3, 7] && profile.totalTokens == counts.steps)
        let url = Self.temporaryFile()
        defer { try? FileManager.default.removeItem(at: url.deletingLastPathComponent()) }
        #expect(ExpertProfileFile.load(url, key: Self.key) == .missing)
        try ExpertProfileFile.save(profile, to: url)
        #expect(ExpertProfileFile.load(url, key: Self.key) == .loaded(profile))
        var seeded = ExpertRoutingCounts(layers: [3, 7], experts: [6, 6], decay: 0.5)
        seeded.seed(from: profile)
        #expect(seeded.scores == counts.scores && seeded.hits == counts.hits)
        var other = Self.key
        other.quantization = "bits=8,group_size=64"
        #expect(Self.refused(ExpertProfileFile.load(url, key: other)))
        try Data(#"{"version":1,"model_id":"Qwen/Qwen3-Coder-Next-4bit","total_tokens":1,"layers":[]}"#.utf8).write(to: url)
        #expect(Self.refused(ExpertProfileFile.load(url, key: Self.key)))
        try Data("not json".utf8).write(to: url)
        #expect(Self.refused(ExpertProfileFile.load(url, key: Self.key)))
    }

    @Test("The key is the repo id, the snapshot revision and the scalar quantization settings; auto keeps the file beside the cache entry, outside the verified snapshot")
    func keyFromDirectory() {
        let snapshot = URL(fileURLWithPath: "/Users/me/.cache/huggingface/hub/models--Qwen--Qwen3-Coder-Next-4bit/snapshots/abc123")
        let config: [String: Any] = ["quantization": ["group_size": 64, "bits": 4, "model.layers.0.mlp.gate": ["bits": 8]] as [String: Any]]
        #expect(ExpertProfileKey(modelDirectory: snapshot, config: config) == Self.key)
        #expect(ExpertProfileKey(modelDirectory: URL(fileURLWithPath: "/models/Local-MoE"), config: nil)
            == ExpertProfileKey(model: "Local-MoE", revision: "local", quantization: "none"))
        let local = ExpertProfileKey(model: "Local-MoE", revision: "local", quantization: "none")
        let auto = ExpertPlacementSettings(profile: "auto")
        #expect(auto.profileURL(modelDirectory: URL(fileURLWithPath: "/models/Local-MoE"), key: local).path == "/models/Local-MoE.basalt-expert-profile-local-none.json")
        #expect(auto.profileURL(modelDirectory: snapshot.appending(component: "4bit"), key: Self.key).path
            == "/Users/me/.cache/huggingface/hub/models--Qwen--Qwen3-Coder-Next-4bit/basalt-expert-profile-abc123-bits_4_group_size_64.json")
        #expect(ExpertPlacementSettings(profile: "/tmp/p.json").profileURL(modelDirectory: snapshot, key: Self.key).path == "/tmp/p.json")
    }

    @Test("Replacing a resident expert reuses its slot; a victim that is not resident or a promotion that already is changes nothing")
    func slotReplace() throws {
        var table = ExpertSlotTable(slots: 2)
        let placed = table.place([1, 2])
        _ = try #require(placed)
        let replaced = table.replace(1, with: 5)
        #expect(replaced == ExpertSlotTable.Load(expert: 5, slot: 0))
        #expect(table.slot(of: 1) == nil && table.slot(of: 5) == 0 && Set(table.residents) == [5, 2])
        let (absent, present) = (table.replace(9, with: 6), table.replace(2, with: 5))
        #expect(absent == nil && present == nil && Set(table.residents) == [5, 2])
    }

    @Test("serve --expert-profile turns placement on with the tuned defaults; its tuning flags need it and are range-checked")
    func options() throws {
        #expect(try ExpertPlacementOptions.parse([]).settings == nil)
        #expect(try ExpertPlacementOptions.parse(["--expert-profile", "auto"]).settings == ExpertPlacementSettings(profile: "auto"))
        let tuned = try ExpertPlacementOptions.parse([
            "--expert-profile", "/tmp/p.json", "--expert-swaps-per-step", "4", "--expert-count-decay", "0.9", "--expert-profile-save-minutes", "1",
        ]).settings
        #expect(tuned == ExpertPlacementSettings(profile: "/tmp/p.json", decay: 0.9, swapsPerStep: 4, saveInterval: .seconds(60)))
        let saveEvery = try ExpertPlacementOptions.parse([
            "--expert-profile", "/tmp/p.json", "--expert-profile-save-every", "2.5",
        ]).settings
        #expect(saveEvery == ExpertPlacementSettings(profile: "/tmp/p.json", saveInterval: .seconds(150)))
        for arguments in [
            ["--expert-swaps-per-step", "4"], ["--expert-profile-save-every", "2"],
            ["--expert-profile", "   "], ["--expert-profile", "auto", "--expert-count-decay", "0"],
            ["--expert-profile", "auto", "--expert-swaps-per-step", "-1"], ["--expert-profile", "auto", "--expert-profile-save-minutes", "0"],
        ] {
            #expect(throws: (any Error).self, "\(arguments)") { try ExpertPlacementOptions.parse(arguments) }
        }
    }

    @Test("Atomic save sets 0o700 on created directories and 0o600 on profile files without leaving temp files or clobbering existing parent permissions")
    func profileFilePermissions() throws {
        let profile = Self.counts().profile(key: Self.key)
        let url = Self.temporaryFile()
        let directory = url.deletingLastPathComponent()
        defer { try? FileManager.default.removeItem(at: directory) }
        try ExpertProfileFile.save(profile, to: url)
        let dirMode = (try FileManager.default.attributesOfItem(atPath: directory.path)[.posixPermissions] as? NSNumber)?.intValue
        let fileMode = (try FileManager.default.attributesOfItem(atPath: url.path)[.posixPermissions] as? NSNumber)?.intValue
        #expect(dirMode == 0o700 && fileMode == 0o600)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: directory.path)
        try ExpertProfileFile.save(profile, to: url)
        let keptDirMode = (try FileManager.default.attributesOfItem(atPath: directory.path)[.posixPermissions] as? NSNumber)?.intValue
        let updatedFileMode = (try FileManager.default.attributesOfItem(atPath: url.path)[.posixPermissions] as? NSNumber)?.intValue
        let siblings = try FileManager.default.contentsOfDirectory(atPath: directory.path)
        #expect(keptDirMode == 0o755 && updatedFileMode == 0o600 && siblings == [url.lastPathComponent])
    }

    @Test("Symlinked extensionless blobs load cleanly, while broken symlinks, directories, mismatched revisions and duplicate experts are refused")
    func symlinkAndStrictValidation() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "expert-profile-sym-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let blob = root.appending(component: "blobs/sha256blob")
        let link = root.appending(component: "profile.json")
        let broken = root.appending(component: "broken.json")
        let profile = Self.counts().profile(key: Self.key)
        try ExpertProfileFile.save(profile, to: blob)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: blob)
        try FileManager.default.createSymbolicLink(atPath: broken.path, withDestinationPath: "blobs/missing")
        #expect(ExpertProfileFile.load(link, key: Self.key) == .loaded(profile))
        #expect(Self.refused(ExpertProfileFile.load(broken, key: Self.key)))
        #expect(Self.refused(ExpertProfileFile.load(root, key: Self.key)))
        var wrongRev = Self.key
        wrongRev.revision = "def456"
        #expect(Self.refused(ExpertProfileFile.load(link, key: wrongRev)))
        let dupJSON = #"{"version":1,"model_id":"Qwen/Qwen3-Coder-Next-4bit","revision":"abc123","quantization":"bits=4,group_size=64","total_tokens":2,"layers":[{"layer":0,"ranked_experts":[{"expert":1,"count":2,"decayed_score":2},{"expert":1,"count":1,"decayed_score":1}]}]}"#
        try Data(dupJSON.utf8).write(to: blob)
        #expect(Self.refused(ExpertProfileFile.load(link, key: Self.key)))
        let decoded = try JSONDecoder().decode(ExpertPlacementStats.self, from: Data(#"{"steps":2,"swaps":1,"swaps_per_step":0.5,"hit_rate":0.75,"profile_loaded":true,"profile_warmed":4}"#.utf8))
        #expect(decoded.profileLoaded && !decoded.profileSaved && decoded.hitRate == 0.75)
    }

    @Test("Tie breaking is deterministic across equal scores and duplicate residents never produce duplicate victim evictions")
    func tieBreakingDeterminism() {
        var counts = ExpertRoutingCounts(layers: [0, 1], experts: [5, 5], decay: 0.97)
        counts.record(group: 0, [3, 3, 3, 2, 2, 2])
        counts.record(group: 1, [4, 4, 4, 1, 1, 1])
        #expect(counts.ranked(group: 0) == [2, 3])
        #expect(counts.ranked(group: 1) == [1, 4])
        let swaps = counts.swaps(resident: [[0, 0, 1], [0, 2]], limit: 3)
        #expect(swaps == [
            ExpertSwap(group: 0, promote: 2, evict: 0),
            ExpertSwap(group: 0, promote: 3, evict: 1),
            ExpertSwap(group: 1, promote: 1, evict: 0),
        ])
    }
}

@Suite("Expert profile keeper: periodic saves on an injected clock and a final save on drain (#957)", .timeLimit(.minutes(1)))
struct ExpertProfileKeeperTests {
    @Test("The keeper saves after each interval of its clock and once more on finish, which also stops the timer for good")
    func timerAndDrain() async throws {
        let url = ExpertPlacementCoreTests.temporaryFile()
        defer { try? FileManager.default.removeItem(at: url.deletingLastPathComponent()) }
        let clock = SteppingClock()
        let profile = ExpertPlacementCoreTests.counts().profile(key: ExpertPlacementCoreTests.key)
        let (signals, signal) = AsyncStream.makeStream(of: Void.self)
        let keeper = ExpertProfileKeeper(url: url, interval: .seconds(600), sleep: { try await clock.sleep(for: $0) }) {
            signal.yield()
            return profile
        }
        await keeper.start()
        while clock.pendingWaiters == 0 { await Task.yield() }
        #expect(!FileManager.default.fileExists(atPath: url.path))
        clock.advance(by: .seconds(600))
        var iterator = signals.makeAsyncIterator()
        _ = await iterator.next()
        #expect(await keeper.finish())
        #expect(await keeper.saves == 2)
        #expect(clock.pendingWaiters == 0)
        #expect(ExpertProfileFile.load(url, key: ExpertPlacementCoreTests.key) == .loaded(profile))
        await keeper.start()
        #expect(clock.pendingWaiters == 0)
    }

    @Test("A keeper that never ticked still writes its profile on drain, and one with nothing to snapshot writes nothing")
    func drainWithoutTimer() async {
        let url = ExpertPlacementCoreTests.temporaryFile()
        defer { try? FileManager.default.removeItem(at: url.deletingLastPathComponent()) }
        let profile = ExpertPlacementCoreTests.counts().profile(key: ExpertPlacementCoreTests.key)
        #expect(await ExpertProfileKeeper(url: url, interval: .seconds(600)) { nil }.finish() == false)
        #expect(!FileManager.default.fileExists(atPath: url.path))
        #expect(await ExpertProfileKeeper(url: url, interval: .seconds(600)) { profile }.finish())
        #expect(ExpertProfileFile.load(url, key: ExpertPlacementCoreTests.key) == .loaded(profile))
    }

    @Test("Drain save completes under a cancelled caller task via cancellation shield and is idempotent on repeated finish calls")
    func cancelledTaskStillSavesOnDrain() async throws {
        let url = ExpertPlacementCoreTests.temporaryFile()
        defer { try? FileManager.default.removeItem(at: url.deletingLastPathComponent()) }
        let profile = ExpertPlacementCoreTests.counts().profile(key: ExpertPlacementCoreTests.key)
        let keeper = ExpertProfileKeeper(url: url, interval: .seconds(600)) {
            guard !Task.isCancelled else { return nil }
            return profile
        }
        let saved = await Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return await keeper.finish()
        }.value
        let hasSaved = await keeper.hasSaved
        let firstSaves = await keeper.saves
        let repeatFinished = await keeper.finish()
        let secondSaves = await keeper.saves
        #expect(saved && hasSaved && firstSaves == 1)
        #expect(repeatFinished && secondSaves == 1)
        #expect(ExpertProfileFile.load(url, key: ExpertPlacementCoreTests.key) == .loaded(profile))
    }

    @Test("Concurrent finish callers both await the in-flight drain save and observe true after disk write completes")
    func concurrentFinishAwaitsInFlightDrain() async throws {
        let url = ExpertPlacementCoreTests.temporaryFile()
        defer { try? FileManager.default.removeItem(at: url.deletingLastPathComponent()) }
        let profile = ExpertPlacementCoreTests.counts().profile(key: ExpertPlacementCoreTests.key)
        let (entered, markEntered) = AsyncStream.makeStream(of: Void.self)
        let (gate, releaseGate) = AsyncStream.makeStream(of: Void.self)
        let keeper = ExpertProfileKeeper(url: url, interval: .seconds(600)) {
            markEntered.yield()
            var it = gate.makeAsyncIterator()
            _ = await it.next()
            return profile
        }
        async let first = keeper.finish()
        var enteredIt = entered.makeAsyncIterator()
        _ = await enteredIt.next()
        async let second = keeper.finish()
        releaseGate.yield()
        let (r1, r2) = await (first, second)
        #expect(r1 && r2)
        #expect(await keeper.saves == 1)
        #expect(ExpertProfileFile.load(url, key: ExpertPlacementCoreTests.key) == .loaded(profile))
    }
}

@Suite("Expert placement on a streamed tiny Qwen3-Next MoE: promotion and a pre-warmed profile never change greedy output (#957)", .serialized)
struct ExpertPlacementStreamingTests {
    enum Placement: Sendable {
        case off, learned, profile(ExpertRoutingProfile)
    }

    struct Run: Sendable {
        var tokens: [Int]
        var logits: [Float]
        var stats: ExpertPlacementStats?
        var profile: ExpertRoutingProfile?
    }

    static func greedy(_ context: ModelContext, steps: Int) throws -> (tokens: [Int], logits: [Float]) {
        let cache = try context.model.newCache(parameters: nil)
        var logits = context.model(MLXArray(ExpertStreamingParityTests.prompt.map(Int32.init)).reshaped(1, -1), cache: cache)
        var tokens = [logits[0, -1].argMax().item(Int.self)]
        for _ in 0 ..< steps {
            logits = context.model(MLXArray([Int32(tokens[tokens.count - 1])]).reshaped(1, 1), cache: cache)
            tokens.append(logits[0, -1].argMax().item(Int.self))
        }
        return (tokens, logits[0, -1].asType(.float32).asArray(Float.self))
    }

    static func run(_ directory: URL, cache: ByteCount, _ placement: Placement) async throws -> Run {
        let container = try await ExpertStreamingParityTests.streamed(directory, cache: cache)
        return try await container.perform { context in
            let store = try #require(ExpertStreamingLoader.store(in: context.model))
            switch placement {
            case .off: break
            case .learned: _ = store.enablePlacement(decay: 0.97, swapsPerStep: 12, profile: nil)
            case .profile(let profile):
                let warmed = store.enablePlacement(decay: 0.97, swapsPerStep: 12, profile: profile)
                #expect(warmed == 0 || store.skipsNextWarmStart, "the first prefill after a profile pre-warm must not evict the profile slots")
            }
            let out = try Self.greedy(context, steps: 23)
            return Run(tokens: out.tokens, logits: out.logits, stats: store.placementStats, profile: store.placementProfile(key: ExpertPlacementCoreTests.key))
        }
    }

    static func skewed(_ learned: ExpertRoutingProfile) -> ExpertRoutingProfile {
        var profile = learned
        profile.layers = learned.layers.map { layer in
            ExpertRoutingProfile.LayerProfile(layer: layer.layer, rankedExperts: (8 ..< 16).map {
                ExpertRoutingProfile.RankedExpert(expert: $0, count: 50, decayedScore: 50)
            })
        }
        return profile
    }

    @Test("Greedy tokens and last logits are bitwise equal with placement off, with learned promotion, and with a skewed profile that forces swaps")
    func placementNeverChangesOutput() async throws {
        let directory = try ExpertStreamingParityTests.source("qwen3_next")
        defer { ExpertStreamingParityTests.removeGenerated(directory) }
        let full = try await ExpertStreamingParityTests.streamed(directory, cache: ByteCount(1 << 30))
        let total = try #require(await full.perform { ExpertStreamingLoader.store(in: $0.model)?.expertBytes })
        let off = try await Self.run(directory, cache: total / 2, .off)
        let learned = try await Self.run(directory, cache: total / 2, .learned)
        let warmed = try await Self.run(directory, cache: total / 2, .profile(Self.skewed(try #require(learned.profile))))
        #expect(off.stats == nil && off.profile == nil)
        #expect(learned.tokens == off.tokens && learned.logits == off.logits)
        #expect(warmed.tokens == off.tokens && warmed.logits == off.logits)
        let learnedStats = try #require(learned.stats)
        #expect(learnedStats.steps == 23 && !learnedStats.profileLoaded && learned.profile?.layers.count == 4)
        let warmedStats = try #require(warmed.stats)
        #expect(warmedStats.profileLoaded && warmedStats.profileWarmed > 0 && warmedStats.swaps > 0 && warmedStats.swapsPerStep <= 12)
    }

    @Test("Tiny MoE fixtures (lfm2_moe and qwen3_moe) stay bitwise equal with placement off, counting-only, learned promotion and pre-warmed profile",
          arguments: ["lfm2_moe", "qwen3_moe"])
    func tinyMoEFamiliesParity(family: String) async throws {
        let directory = try ExpertStreamingParityTests.source(family)
        defer { ExpertStreamingParityTests.removeGenerated(directory) }
        let full = try await ExpertStreamingParityTests.streamed(directory, cache: ByteCount(1 << 30))
        let total = try #require(await full.perform { ExpertStreamingLoader.store(in: $0.model)?.expertBytes })
        let off = try await Self.run(directory, cache: total / 2, .off)
        let learned = try await Self.run(directory, cache: total / 2, .learned)
        let warmed = try await Self.run(directory, cache: total / 2, .profile(try #require(learned.profile)))
        let countingOnly = try await ExpertStreamingParityTests.streamed(directory, cache: total / 2).perform { context -> (tokens: [Int], stats: ExpertPlacementStats?) in
            let store = try #require(ExpertStreamingLoader.store(in: context.model))
            _ = store.enablePlacement(decay: 0.97, swapsPerStep: 0, profile: nil)
            let out = try Self.greedy(context, steps: 23)
            return (out.tokens, store.placementStats)
        }
        #expect(learned.tokens == off.tokens && learned.logits == off.logits)
        #expect(warmed.tokens == off.tokens && warmed.logits == off.logits)
        #expect(countingOnly.tokens == off.tokens)
        let countingStats = try #require(countingOnly.stats)
        #expect(countingStats.steps == 23 && countingStats.swaps == 0 && countingStats.swapsPerStep == 0)
        let warmedStats = try #require(warmed.stats)
        #expect(warmedStats.profileLoaded && warmedStats.profileWarmed > 0 && warmedStats.hitRate >= 0 && warmedStats.swapsPerStep <= 12)
    }

    @Test("The engine saves the learned profile on drain, the next launch pre-warms from it, and a profile for another revision is refused")
    func engineSavesOnDrainAndPrewarms() async throws {
        let directory = try ExpertStreamingParityTests.source("qwen3_next")
        let url = ExpertPlacementCoreTests.temporaryFile()
        defer {
            ExpertStreamingParityTests.removeGenerated(directory)
            try? FileManager.default.removeItem(at: url.deletingLastPathComponent())
        }
        let configuration = EngineConfiguration(expertPlacement: ExpertPlacementSettings(profile: url.path))
        func launch() async throws -> (MLXInferenceEngine, ModelContainer) {
            let engine = MLXInferenceEngine(configuration)
            let container = try await ExpertStreamingParityTests.streamed(directory, cache: ByteCount(1 << 30))
            await engine.record(.loadStarted(path: directory.path))
            await engine.attach(container, facts: ModelFacts(), epoch: await engine.modelEpoch)
            await engine.startExpertPlacement(container, directory: directory, epoch: await engine.modelEpoch)
            return (engine, container)
        }
        let (first, container) = try await launch()
        let beforeDrain = try #require(await first.expertTelemetry?.placement)
        #expect(!beforeDrain.profileLoaded && !beforeDrain.profileSaved)
        _ = try await container.perform { context in try Self.greedy(context, steps: 7) }
        await first.persistExpertProfile()
        let afterDrain = try #require(await first.expertTelemetry?.placement)
        #expect(afterDrain.profileSaved && afterDrain.hitRate >= 0 && afterDrain.swapsPerStep <= 12)
        let savedMode = (try FileManager.default.attributesOfItem(atPath: url.path)[.posixPermissions] as? NSNumber)?.intValue
        #expect(savedMode == 0o600)
        let key = ExpertProfileKey(modelDirectory: directory, config: ModelCache.config(at: directory))
        guard case .loaded(let saved) = ExpertProfileFile.load(url, key: key) else {
            Issue.record("no profile was saved on drain")
            return
        }
        #expect(saved.totalTokens == 7 && saved.layers.count == 4)
        let (second, _) = try await launch()
        let reloaded = try #require(await second.expertTelemetry?.placement)
        #expect(reloaded.profileLoaded && reloaded.profileWarmed > 0 && !reloaded.profileSaved)
        await second.persistExpertProfile()
        var foreign = saved
        foreign.revision = "other"
        try ExpertProfileFile.save(foreign, to: url)
        let (third, _) = try await launch()
        #expect(await third.expertTelemetry?.placement?.profileLoaded == false)
        await third.persistExpertProfile()
    }

    @Test("A late persistExpertProfile completion from a prior model epoch never marks a newly attached model as saved")
    func stalePersistDoesNotPolluteNewEpoch() async throws {
        let directory = try ExpertStreamingParityTests.source("qwen3_next")
        let url = ExpertPlacementCoreTests.temporaryFile()
        defer {
            ExpertStreamingParityTests.removeGenerated(directory)
            try? FileManager.default.removeItem(at: url.deletingLastPathComponent())
        }
        let engine = MLXInferenceEngine(EngineConfiguration(expertPlacement: ExpertPlacementSettings(profile: url.path)))
        let first = try await ExpertStreamingParityTests.streamed(directory, cache: ByteCount(1 << 30))
        let second = try await ExpertStreamingParityTests.streamed(directory, cache: ByteCount(1 << 30))
        await engine.record(.loadStarted(path: directory.path))
        await engine.attach(first, facts: ModelFacts(), epoch: await engine.modelEpoch)
        let (entered, markEntered) = AsyncStream.makeStream(of: Void.self)
        let (gate, releaseGate) = AsyncStream.makeStream(of: Void.self)
        let profile = ExpertPlacementCoreTests.counts().profile(key: ExpertPlacementCoreTests.key)
        await engine.installTestKeeper(ExpertProfileKeeper(url: url, interval: .seconds(600)) {
            markEntered.yield()
            var it = gate.makeAsyncIterator()
            _ = await it.next()
            return profile
        })
        let persistTask = Task { await engine.persistExpertProfile() }
        var enteredIt = entered.makeAsyncIterator()
        _ = await enteredIt.next()
        await engine.record(.loadStarted(path: directory.path))
        await engine.attach(second, facts: ModelFacts(), epoch: await engine.modelEpoch)
        await engine.startExpertPlacement(second, directory: directory, epoch: await engine.modelEpoch)
        releaseGate.yield()
        await persistTask.value
        let telemetry = try #require(await engine.expertTelemetry?.placement)
        #expect(!telemetry.profileSaved)
        await engine.persistExpertProfile()
    }
}

private extension MLXInferenceEngine {
    func installTestKeeper(_ keeper: ExpertProfileKeeper) {
        expertProfiles = (keeper, false)
    }
}
