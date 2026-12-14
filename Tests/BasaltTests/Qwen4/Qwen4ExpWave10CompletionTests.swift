@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

@Suite("Qwen4Exp Wave 10 completion: Q2_0 (#546), ExpertPack + WiredArena, HC LayerRouter, NGram Prefetch, Edge0 Loader, and MTP (#639, #643)", .serialized)
struct Qwen4ExpWave10CompletionTests {
    @Test("Q2_0 block geometry, CPU dequant, IQMetalKernels, and GSQRCOExpertMetal match stock gatherMM within tolerance (#228)")
    func q20KernelAndSwitchParity() throws {
        #expect(GGMLType.q2_0.rawValue == 42)
        #expect(GGMLType.q2_0.block == (elements: 64, bytes: 18))
        #expect(IQBlockDescriptor.descriptor(for: .q2_0)?.quantFormat == .q2_0)
        #expect(GSQRCOBlockEncoder.encodableTypes.contains(.q2_0))
        #expect(IQMetalKernels.supports(.q2_0))

        let (experts, outDims, inDims) = (4, 32, 128)
        let weights = GSQRCOExpertKernelTests.deterministicWeights(experts: experts, outputs: outDims, inputs: inDims, scale: 0.25)
        let (packed, spec) = try GSQRCOExpertEncoder.encodeExperts(weights, type: .q2_0)
        let dequant = try GSQRCOExpertEncoder.dequantizeExperts(packed, spec: spec, dtype: .float32)

        for rows in [1, 4] {
            let x = GSQRCOExpertKernelTests.deterministicInput(shape: [rows, inDims])
            let indices = MLXArray((0 ..< rows).map { Int32($0 % experts) }, [rows, 1])
            let actual = GSQRCOExpertMetal.gatherMatmul(x, packed: packed, indices: indices, spec: spec)
            let expected = GSQRCOExpertKernelTests.stockGatherMM(x, denseWeights: dequant, indices: indices)
            eval(actual, expected)
            #expect(GSQRCOExpertKernelTests.maxAbsError(actual, expected) < 1e-3)

            let expert0Bytes = packed[0].asArray(UInt8.self)
            let expert0 = GGUFKernelTests.packed(expert0Bytes, rows: outDims)
            let mv = rows == 1
                ? IQMetalKernels.matvec(x, expert0, type: .q2_0)
                : IQMetalKernels.smallM(x, expert0, type: .q2_0)
            let mvRef = matmul(x, dequant[0].T)
            eval(mv, mvRef)
            #expect(GSQRCOExpertKernelTests.maxAbsError(mv, mvRef) < 1e-3)
        }
    }

    @Test("QuantizationTarget q2_0 (#546) round-trips Dense -> GGUF Q2_0 -> GGUFNativeLoader -> Dense BF16 cleanly")
    func q20UniversalConverterRoundTrip() async throws {
        let parsed = try QuantizationTarget.parse("q2_0")
        #expect(parsed == .ggufQ2_0)
        #expect(try QuantizationTarget.parse("gguf:q2_0") == .ggufQ2_0)
        #expect(parsed.specString == "q2_0")
        #expect(QuantizationRecipe.rtn.supports(target: .ggufQ2_0))

        let root = FileManager.default.temporaryDirectory.appending(path: "q20-conv-\(UUID().uuidString)")
        let denseSrc = root.appending(component: "dense")
        let q20Dir = root.appending(component: "q20")
        let backDir = root.appending(component: "dense-back")
        try FileManager.default.createDirectory(at: denseSrc, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let model = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        eval(Array(flat.values))
        try MLX.save(arrays: flat, url: denseSrc.appending(component: "model.safetensors"))
        try Data(TinyModel.Family.qwen4Exp.config.utf8).write(to: denseSrc.appending(component: "config.json"))
        try Self.writeMinimalTokenizer(to: denseSrc)

        let reqToQ20 = ModelConversionRequest(source: denseSrc.path, outputId: "local/q20", target: .ggufQ2_0, stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(
            request: reqToQ20,
            sourceURL: denseSrc,
            outputURL: q20Dir
        ) { _ in }
        let entries = try #require(GGUFNativeLoader.entries(in: q20Dir))
        #expect(entries.values.contains { $0.type == GGMLType.q2_0.name })

        let installed = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel
        try GGUFNativeLoader.install(entries, in: installed)
        let q20Weights = try MLX.loadArrays(url: q20Dir.appending(component: "model.safetensors"))
        try installed.update(parameters: ModuleParameters.unflattened(q20Weights), verify: [.all])
        installed.invalidateCompiledTraces()
        eval(installed)

        let prompt = MLXArray([Int32(3), Int32(9), Int32(15)]).reshaped(1, 3)
        let q20Logits = installed(prompt, cache: nil)
        eval(q20Logits)
        let q20Finite = q20Logits.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
        #expect(q20Finite)

        let detectedQ20 = try UniversalSourceReader.detect(at: q20Dir)
        #expect(detectedQ20.format == "gguf-native:q2_0")

        let reqBack = ModelConversionRequest(source: q20Dir.path, outputId: "local/dense-back", target: .denseBF16, stream: false)
        let resBack = try await UniversalModelConverter.convertToDirectory(
            request: reqBack,
            sourceURL: q20Dir,
            outputURL: backDir
        ) { _ in }
        #expect(resBack.shards >= 1 && resBack.bytesAfter > 0)
        let backWeights = try MLX.loadArrays(url: backDir.appending(component: "model.safetensors"))
        #expect(!backWeights.isEmpty)
        #expect(backWeights.values.allSatisfy { $0.dtype != .uint8 && $0.dtype != .uint32 })
    }

    @Test("ExpertPackWriter writes 16KiB-aligned model.experts, skips >=96GB hosts, and ExpertStore pack AIO matches safetensors (#639 P3/P4)")
    func expertPackAndStoreParity() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "expert-pack-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let baseline = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel
        let streamed = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel
        let flat = Dictionary(uniqueKeysWithValues: baseline.parameters().flattened())
        eval(Array(flat.values))
        let shardURL = dir.appending(component: "model.safetensors")
        try MLX.save(arrays: flat, url: shardURL)
        try Data(TinyModel.Family.qwen4Exp.config.utf8).write(to: dir.appending(component: "config.json"))

        let skipOutcome = try await ExpertPackWriter.write(
            from: dir,
            totalRAMBytes: ByteCount(96) * 1_073_741_824
        )
        #expect(skipOutcome == .skippedHighRAM(ramBytes: ByteCount(96) * 1_073_741_824))

        let writeOutcome = try await ExpertPackWriter.write(
            from: dir,
            totalRAMBytes: ByteCount(24) * 1_073_741_824
        )
        guard case .written(let packURL, let bytes, let layers, let expertsPerLayer) = writeOutcome else {
            Issue.record("expected .written outcome, got \(writeOutcome)")
            return
        }
        #expect(packURL.lastPathComponent == ExpertPackWriter.defaultFilename)
        #expect(layers > 0 && expertsPerLayer > 0 && bytes > 0)

        let packData = try Data(contentsOf: packURL)
        let header = try FixedRecordExpertPackHeader.decodeHeader(from: packData, fileSize: bytes)
        #expect(header.recordStrideBytes.isMultiple(of: 16_384))

        let shard = try SafetensorsShard(url: shardURL)
        let plan = try ExpertPlan(model: streamed, shards: [shard], quantization: nil)
        let view = try ExpertStreamingLoader.residentView(of: dir, shards: [shard], plan: plan)
        defer { try? FileManager.default.removeItem(at: view) }

        let residentWeights = try MLX.loadArrays(url: view.appending(component: "model.safetensors"))
        streamed.update(parameters: ModuleParameters.unflattened(residentWeights))
        let store = try ExpertStore(files: [shardURL], layouts: plan.layouts, capacity: ByteCount(2) * 1_048_576)
        _ = store.attachExpertPack(in: dir)
        store.attachRouters(in: streamed)
        try ExpertStreamingLoader.install(store, in: streamed)
        streamed.invalidateCompiledTraces()
        eval(streamed)

        let prompt = [2, 5, 11, 17, 29]
        let refTokens = try LookupFixture.baseline(baseline, prompt: prompt, maxTokens: 8)
        let packTokens = try LookupFixture.baseline(streamed, prompt: prompt, maxTokens: 8)
        expectTokenSequence(refTokens, packTokens)
    }
}

extension Qwen4ExpWave10CompletionTests {
    @Test("LayerRouter predicts HC experts cleanly and NGramRowStore reads Q8_0 GGUF + step prefetch matches lookup (#639)")
    func hcLayerRouterAndNGramQ80PrefetchParity() throws {
        let model = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        let resolved = LayerRouter.resolve(
            parent: "model.layers.0.mlp.switch_mlp",
            modules: modules,
            parameters: flat
        )
        let router = try #require(resolved.router)
        #expect(router.expectsHyperInput)

        let cfg = model.configuration
        let hyper = MLXRandom.normal([1, 1, cfg.base.hcCount * cfg.base.hiddenSize], dtype: .float32)
        let predicted = try #require(router.scores(hyper))
        let mixed = model.model.layers[0].mlpHyperConnection.mix(hyper).mixed
        let moe = try #require(model.model.layers[0].mlp as? Qwen4ExpSparseMoeBlock)
        let direct = moe.gate(mixed)
        eval(predicted, direct)
        #expect(abs(predicted - direct).max().item(Float.self) < 1e-5)

        let dir = FileManager.default.temporaryDirectory.appending(path: "ngram-q80-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let (rows, width) = (16, 64)
        let source = (0 ..< (rows * width)).map { Float($0 % 29) * 0.03 - 0.4 }
        let encoded = GSQRCOBlockEncoder.encodeMatrix(source, rows: rows, columns: width, type: .q8_0)
        let ggufURL = dir.appending(component: "ple-q8_0.gguf")
        try Self.writeMinimalGGUF(
            to: ggufURL,
            tensorName: "per_layer_token_embd.weight",
            type: .q8_0,
            dims: [width, rows],
            payload: Data(encoded)
        )

        let store = try NGramRowStore(pleGGUF: ggufURL)
        defer { store.close() }
        let indices = [0, 3, 7, 3, 15]
        let directLookup = try store.lookup(indices)
        let flight = try store.startPrefetch(indices)
        let prefetched = try store.consumePrefetch(try #require(flight))
        eval(directLookup, prefetched)
        #expect(abs(directLookup.asType(.float32) - prefetched.asType(.float32)).max().item(Float.self) == 0)

        try store.prefetch(tokenIDs: [1, 4, 9], ngramSize: 2)
        #expect(store.index.totalRows == 16)
    }

    @Test("Edge0PackReader.loadContainer loads synthetic qwen4_edge pack end-to-end and Compose qwen4ExpProfiles resolves all 8 tiers (#643, #639)")
    func edge0ContainerLoaderAndComposeCatalog() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "edge0-loader-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let baseJSON = TinyModel.Family.qwen4ExpLatent.config
            .replacingOccurrences(of: "\"latent_size\": 32", with: "\"latent_size\": 256")
            .replacingOccurrences(of: "\"model_type\": \"qwen4_exp_latent\"", with: "\"model_type\": \"qwen4_edge\"")
        let seedModel = try Qwen4ExpModel(configurationData: Data(baseJSON.utf8))
        _ = try Edge0SyntheticPackFixture.makeSyntheticPack(directory: dir, denseFormat: 8, model: seedModel)
        try Data(baseJSON.utf8).write(to: dir.appending(component: "config.json"))
        try Self.writeMinimalTokenizer(to: dir)

        let container = try #require(await Edge0PackReader.loadContainer(from: dir, streaming: true))
        let isQwen4Exp = await container.perform { context in
            let logits = context.model(MLXArray([Int32(0), Int32(1)]).reshaped(1, 2), cache: nil)
            eval(logits)
            return context.model is Qwen4ExpModel
                && ExpertStreamingLoader.isStreamingModel(context.model)
                && logits.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
        }
        #expect(isQwen4Exp)

        let tiers = ComposeProfileCatalog.qwen4ExpProfiles
        #expect(tiers.count == 8)
        #expect(Set(tiers.map(\.tier)) == [.gb24, .gb36, .gb48, .gb64, .gb96, .gb128, .gb192, .gb256])
        for profile in tiers {
            #expect(ComposeProfileCatalog.v22YAML[profile.id] != nil)
        }
    }
}

extension Qwen4ExpWave10CompletionTests {
    @Test("Qwen4ExpMTPDraftModel, Qwen4GDNCache/Qwen4QSACache speculative round rewind, and MTPSidecar load match plain greedy decode (#639 P6)")
    func qwen4ExpMTPRoundRewindAndSidecar() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "qwen4exp-mtp-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        #expect(ModelCapabilities.of(modelType: "qwen4_exp")?.allows(.mtp) == true)
        #expect(ModelCapabilities.of(modelType: "qwen4_edge")?.allows(.mtp) == true)

        let target = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel
        let drafter = Qwen4ExpMTPDraftModel(target.configuration)
        let mtpFlat = Dictionary(uniqueKeysWithValues: drafter.parameters().flattened())
        eval(Array(mtpFlat.values))
        try MLX.save(arrays: mtpFlat, url: dir.appending(component: "mtp.safetensors"))

        let loaded = try #require(try MTPSidecar.loadWithSource(directory: dir, target: target))
        #expect(loaded.source.lastPathComponent == "mtp.safetensors")

        let prompt: [Int32] = [3, 12, 27, 8]
        let (tok0, tok1) = try verifyKVCacheRoundRewind(target: target, prompt: prompt)
        try verifyMTPSidecarDraftAndCommit(target: target, drafter: loaded.drafter, prompt: prompt, tok0: tok0, tok1: tok1)
    }

    private func verifyKVCacheRoundRewind(target: Qwen4ExpModel, prompt: [Int32]) throws -> (Int32, Int32) {
        let refCache = try target.newCache(parameters: nil)
        let prefixLogits = target(LMInput.Text(tokens: MLXArray(prompt)[.newAxis]), cache: refCache, state: nil)
        let tok0 = argMax(prefixLogits.logits[0, -1].asType(.float32), axis: -1).item(Int32.self)
        let step1 = target(LMInput.Text(tokens: MLXArray([tok0])[.newAxis]), cache: refCache, state: nil)
        let tok1 = argMax(step1.logits[0, -1].asType(.float32), axis: -1).item(Int32.self)
        eval(refCache.map { $0.state }.joined())

        let rewindCache = try target.newCache(parameters: nil)
        let storage = KVCacheStorage(rewindCache)
        #expect(rewindCache.allSatisfy { $0.isTrimmable(after: 4) })
        _ = target(LMInput.Text(tokens: MLXArray(prompt)[.newAxis]), cache: rewindCache, state: nil)
        storage.commitProcessedTokens(prompt.count)
        let round = try #require(storage.beginRound(maximumPositions: 4))
        _ = target(LMInput.Text(tokens: MLXArray([tok0, tok1, Int32(5), Int32(6)])[.newAxis]), cache: round.caches, state: nil)
        storage.commit(round, retaining: 1)
        eval(rewindCache.map { $0.state }.joined())

        for (lhsLayer, rhsLayer) in zip(refCache, rewindCache) {
            #expect(lhsLayer.offset == rhsLayer.offset)
            for (a, b) in zip(lhsLayer.state, rhsLayer.state) {
                eval(a, b)
                #expect(abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self) < 1e-5)
            }
        }
        let nextRef = target(LMInput.Text(tokens: MLXArray([tok1])[.newAxis]), cache: refCache, state: nil).logits
        let nextRew = target(LMInput.Text(tokens: MLXArray([tok1])[.newAxis]), cache: rewindCache, state: nil).logits
        eval(nextRef, nextRew)
        #expect(abs(nextRef.asType(.float32) - nextRew.asType(.float32)).max().item(Float.self) < 1e-5)
        return (tok0, tok1)
    }

    private func verifyMTPSidecarDraftAndCommit(
        target: Qwen4ExpModel, drafter: any MTPDrafterModel, prompt: [Int32], tok0: Int32, tok1: Int32
    ) throws {
        let targetCache = try target.newCache(parameters: nil)
        var emitState = LMOutput.State()
        emitState[mtpEmitFlagKey] = true
        let prefillOut = target(LMInput.Text(tokens: MLXArray(prompt)[.newAxis]), cache: targetCache, state: emitState)
        let hidden = try #require(prefillOut.state?[mtpLastHiddenStatesKey])
        let stateful = try #require(drafter as? any StatefulMTPDrafterModel)
        var draftState = stateful.makeState(parameters: nil)
        stateful.prepareDrafterState(
            target: target,
            input: MTPPrefillInput(promptTokens: MLXArray(prompt), targetHidden: hidden, firstBonus: MLXArray([tok0])),
            state: &draftState,
            sampler: ArgMaxSampler()
        )
        let drafted = stateful.draftBlock(
            target: target,
            input: MTPDraftInput(
                lastToken: MLXArray([tok0]),
                lastHidden: hidden[0..., (-1)..., 0...],
                sharedKV: [:],
                queryOffset: draftState.nextPosition,
                blockSize: 4
            ),
            state: &draftState,
            sampler: ArgMaxSampler()
        )
        eval(drafted)
        #expect(drafted.dim(1) == 3)

        stateful.commitDrafterState(
            target: target,
            input: MTPCommitInput(
                targetHidden: hidden[0..., 0 ..< 2, 0...],
                draftTokens: drafted,
                acceptedCount: 1,
                finalToken: MLXArray([tok1])
            ),
            state: &draftState,
            sampler: ArgMaxSampler()
        )
        #expect(draftState.proposalAppended == 0)
    }

    fileprivate static func writeMinimalGGUF(
        to url: URL,
        tensorName: String,
        type: GGMLType,
        dims: [Int],
        payload: Data
    ) throws {
        var out = Data()
        func appendLE<T: FixedWidthInteger>(_ v: T) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { out.append(contentsOf: $0) }
        }
        func appendString(_ s: String) {
            let bytes = Data(s.utf8)
            appendLE(UInt64(bytes.count))
            out.append(bytes)
        }
        appendLE(GGUFFile.magic)
        appendLE(UInt32(3))
        appendLE(UInt64(1))
        appendLE(UInt64(0))
        appendString(tensorName)
        appendLE(UInt32(dims.count))
        for d in dims { appendLE(UInt64(d)) }
        appendLE(type.rawValue)
        appendLE(UInt64(0))
        let align = 32
        let pad = (align - (out.count % align)) % align
        out.append(Data(repeating: 0, count: pad))
        out.append(payload)
        try out.write(to: url)
    }

    fileprivate static func writeMinimalTokenizer(to directory: URL) throws {
        try Data(#"{"tokenizer_class": "LlamaTokenizerFast", "legacy": false}"#.utf8)
            .write(to: directory.appending(component: "tokenizer_config.json"))
        try Data(#"{"model": {"type": "BPE", "vocab": {"<unk>": 0, "a": 1, "b": 2, "ab": 3, " ": 4}, "merges": ["a b"], "unk_token": "<unk>"}, "added_tokens": []}"#.utf8)
            .write(to: directory.appending(component: "tokenizer.json"))
    }
}

extension Qwen4ExpWave10CompletionTests {
    @Test("PackPrefetchFlight skips negative slots and out-of-range payload entries without corrupting slots")
    func packPrefetchSkipsNegativeSlotsAndMissingPayloads() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "pack-flight-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let model = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        eval(Array(flat.values))
        let shardURL = dir.appending(component: "model.safetensors")
        try MLX.save(arrays: flat, url: shardURL)
        try Data(TinyModel.Family.qwen4Exp.config.utf8).write(to: dir.appending(component: "config.json"))
        _ = try await ExpertPackWriter.write(from: dir, totalRAMBytes: ByteCount(24) * 1_073_741_824)

        let shard = try SafetensorsShard(url: shardURL)
        let plan = try ExpertPlan(model: model, shards: [shard], quantization: nil)
        let store = try ExpertStore(files: [shardURL], layouts: plan.layouts, capacity: ByteCount(2) * 1_048_576)
        #expect(store.attachExpertPack(in: dir))
        let pack = try #require(store.packSource)
        let targets = try #require(pack.targetsByGroup[0])
        var perModule: [Int: [Int]] = [:]
        for target in targets { perModule[target.module] = [-1, -1] }
        let flight = PackPrefetchFlight(pack: pack, group: 0, experts: [0, 999_999], slotsByModule: perModule, targets: targets)
        #expect(flight.finish(into: &store.modules, layouts: store.layouts) == .zero)

        let oobFlight = PackPrefetchFlight(pack: pack, group: 0, experts: [999_999], slotsByModule: [targets[0].module: [0]], targets: targets)
        #expect(oobFlight.finish(into: &store.modules, layouts: store.layouts) == .zero)
    }

    @Test("MTPPrefix preserves Qwen4QSACache and Qwen4ExpModel conforms to SpeculativeCacheRewindModel")
    func mtpPrefixPreservesQwen4QSACacheAndRewindConformance() throws {
        let model = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel
        #expect((model as any SpeculativeCacheRewindModel).maximumNativeTargetCacheRewind == 16)

        let qsa = Qwen4QSACache(compressRatio: 2)
        _ = qsa.update(keys: MLXArray.ones([1, 2, 3, 4]), values: MLXArray.ones([1, 2, 3, 4]))
        _ = qsa.appendIndexerStates(
            keys: MLXArray.ones([1, 3, 4]),
            cos: MLXArray.ones([1, 3, 2]),
            sin: MLXArray.ones([1, 3, 2])
        ) { blocks, _, _ in blocks.mean(axis: 2) }
        let state = MTPDrafterState(cache: [qsa], nextPosition: 3, carryHidden: MLXArray.ones([1, 1, 8]))
        let prefix = try #require(MTPPrefix(state))
        let restored = prefix.state
        let restoredQSA = try #require(restored.cache.first as? Qwen4QSACache)
        #expect(restoredQSA.compressRatio == 2 && restoredQSA.offset == 3)
        #expect(restoredQSA.compressedKeys?.shape == qsa.compressedKeys?.shape)
        #expect(restoredQSA.tailKeys?.shape == qsa.tailKeys?.shape)
    }

    @Test("Qwen4ExpTextModel tracks PLE previous-token window across 1-token decode and speculative trim")
    func qwen4ExpTextModelPLEWindowAcrossDecodeAndTrim() throws {
        let trigramJSON = TinyModel.Family.qwen4Exp.config.replacingOccurrences(of: "\"ple_ngram_size\": 1", with: "\"ple_ngram_size\": 3")
        let model = try Qwen4ExpModel(configurationData: Data(trigramJSON.utf8))
        let prompt: [Int32] = [3, 12, 27, 8]
        let step1: Int32 = 19
        let step2: Int32 = 41
        let full = model(MLXArray(prompt + [step1, step2]).reshaped(1, 6), cache: nil)

        let cache = try model.newCache(parameters: nil)
        _ = model(MLXArray(prompt).reshaped(1, 4), cache: cache)
        let dec1 = model(MLXArray([step1]).reshaped(1, 1), cache: cache)
        let dec2 = model(MLXArray([step2]).reshaped(1, 1), cache: cache)
        eval(full, dec1, dec2)
        #expect(abs(full[0..., 4 ..< 5, 0...].asType(.float32) - dec1.asType(.float32)).max().item(Float.self) < 1e-5)
        #expect(abs(full[0..., 5 ..< 6, 0...].asType(.float32) - dec2.asType(.float32)).max().item(Float.self) < 1e-5)

        let specCache = try model.newCache(parameters: nil)
        _ = model(MLXArray(prompt).reshaped(1, 4), cache: specCache)
        _ = model(MLXArray([step1, Int32(55), Int32(77)]).reshaped(1, 3), cache: specCache)
        for layer in specCache { #expect(layer.trim(2) == 2) }
        let postTrim = model(MLXArray([step2]).reshaped(1, 1), cache: specCache)
        eval(postTrim)
        #expect(abs(full[0..., 5 ..< 6, 0...].asType(.float32) - postTrim.asType(.float32)).max().item(Float.self) < 1e-5)
    }
}

extension Qwen4ExpWave10CompletionTests {
    @Test("GSQRCOConverter.quantizeFixedGGUF preserves nvfp4 global_scale on QuantizedSwitchLinear")
    func gsqrcoQ20PreservesSwitchGlobalScale() throws {
        let model = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel
        let sw = SwitchLinear(inputDims: 64, outputDims: 64, numExperts: 8, bias: false)
        let gs = MLXArray([Float](repeating: 4.0, count: 8), [8])
        let qsw = QuantizedSwitchLinear(sw, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: gs)
        let moe = try #require(model.model.layers[0].mlp as? Qwen4ExpSparseMoeBlock)
        moe.switchMLP.update(modules: ModuleChildren.unflattened([("up_proj", qsw)]))
        eval(moe)

        let qParams = Dictionary(uniqueKeysWithValues: qsw.parameters().flattened())
        let expected = UniversalSourceReader.dequantizeSwitchLinear(
            qsw, weight: qParams["weight"]!, scales: qParams["scales"]!, biases: nil, dtype: .float32)
        try GSQRCOConverter.quantizeFixedGGUF(model, type: .q2_0)
        let encoded = try #require(
            model.namedModules().first { $0.0 == "model.layers.0.mlp.switch_mlp.up_proj" }?.1 as? GSQRCOSwitchLinear
        )
        let x = MLXRandom.normal([1, 1, 64], dtype: .float32)
        let idx = MLXArray([Int32(0), Int32(1)]).reshaped(1, 1, 2)
        let got = encoded(x, idx)
        let ref = matmul(x.expandedDimensions(axis: -2), expected.take(idx, axis: 0).swappedAxes(-1, -2)).squeezed(axis: -2)
        eval(got, ref)
        let scaleRatio = abs(got).mean().item(Float.self) / max(1e-6, abs(ref).mean().item(Float.self))
        #expect(scaleRatio > 0.3 && scaleRatio < 3.0)
    }

    @Test("NGramRowStore closed guards, 0o600 shard permissions, concurrent scheduler finish, and GGUFNativeLoader bias rejection")
    func ngramAndGGUFNativeGuards() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "ngram-guards-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let ggufURL = dir.appending(component: "ple.gguf")
        let payload = Data(GSQRCOBlockEncoder.encodeMatrix([Float](repeating: 0.25, count: 8 * 64), rows: 8, columns: 64, type: .q8_0))
        try Self.writeMinimalGGUF(to: ggufURL, tensorName: "per_layer_token_embd.weight", type: .q8_0, dims: [64, 8], payload: payload)
        let store = try NGramRowStore(pleGGUF: ggufURL)
        let flight = try #require(try store.startPrefetch([0, 1]))
        store.close()
        #expect(throws: BasaltError.self) { _ = try store.startPrefetch([0]) }
        #expect(throws: BasaltError.self) { _ = try store.consumePrefetch(flight) }

        let srcShard = dir.appending(component: "src.safetensors")
        let dstShard = dir.appending(component: "dst.safetensors")
        try MLX.save(arrays: ["weight": MLXArray.ones([4, 4], dtype: .float32)], url: srcShard)
        try FileManager.default.setAttributes([.posixPermissions: 0o444], ofItemAtPath: srcShard.path)
        _ = try NGramRowStore.writeResidentShardDroppingPLE(from: srcShard, to: dstShard)
        let perms = try FileManager.default.attributesOfItem(atPath: dstShard.path)[.posixPermissions] as? Int
        #expect(perms == 0o600)

        let finishCalls = TestCounter()
        let scheduler = NGramPrefetchScheduler(onFinish: {
            await finishCalls.increment()
        }) { row in [UInt8(row & 0xff)] }
        async let f1: Void = scheduler.finish()
        async let f2: Void = scheduler.finish()
        _ = await (f1, f2)
        #expect(await finishCalls.value == 1)

        let biasedModel = Qwen4MLP(hiddenSize: 64, intermediateSize: 128)
        biasedModel.update(modules: ModuleChildren.unflattened([("gate_proj", Linear(64, 128, bias: true))]))
        #expect(throws: BasaltError.self) {
            try GGUFNativeLoader.install(["gate_proj": GGUFNativeLoader.Entry(type: "q2_0")], in: biasedModel)
        }
    }
}

private actor TestCounter {
    var value = 0
    func increment() { value += 1 }
}
