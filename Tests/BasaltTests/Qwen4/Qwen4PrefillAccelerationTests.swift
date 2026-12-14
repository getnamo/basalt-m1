@testable import BasaltCore
@testable import BasaltInference
import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Qwen4 Prefill Span Coalescing, Slot Prewarm & Fork Threshold", .serialized)
struct Qwen4PrefillSlotAndSpanTests {
    @Test("ExpertReader.InFlight coalesces > 16 small-gap scattered slices with exact byte fidelity")
    func inFlightGapCoalescedSpanFidelity() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "expert-inflight-span-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let totalBytes = 400_000
        let payload = Data((0 ..< totalBytes).map { UInt8(($0 * 29 + 7) & 0xFF) })
        let fileURL = dir.appending(path: "shard.bin")
        try payload.write(to: fileURL)

        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }
        let fd = handle.fileDescriptor

        let sliceCount = 24
        let sliceBytes = 4096
        let strideBytes = 8_192
        var buffers: [UnsafeMutableRawPointer] = []
        var requests: [ExpertReader.Request] = []
        for idx in (0 ..< sliceCount).reversed() {
            let buf = UnsafeMutableRawPointer.allocate(byteCount: sliceBytes, alignment: 16)
            buffers.append(buf)
            requests.append(ExpertReader.Request(
                descriptor: fd,
                offset: Int64(idx * strideBytes + 512),
                destination: buf,
                count: sliceBytes
            ))
        }
        defer { for buf in buffers { buf.deallocate() } }

        let spans = ExpertReader.buildSpanBatches(requests.span)
        #expect(spans.count == 1 && spans[0].targets.count == sliceCount)
        for idx in spans.indices { spans[idx].bounce?.deallocate() }

        let sparseRequests = (0 ..< 4).map { idx in
            ExpertReader.Request(
                descriptor: fd,
                offset: Int64(idx * 65_536 + 512),
                destination: buffers[idx],
                count: 256
            )
        }
        let sparseSpans = ExpertReader.buildSpanBatches(sparseRequests.span)
        #expect(sparseSpans.count == 4)
        for idx in sparseSpans.indices { sparseSpans[idx].bounce?.deallocate() }

        let flight = ExpertReader.InFlight(requests)
        flight.finish()

        for (reqIdx, req) in requests.enumerated() {
            let off = Int(req.offset)
            let expected = payload.subdata(in: off ..< (off + sliceBytes))
            #expect(Data(bytes: buffers[reqIdx], count: sliceBytes) == expected)
        }
    }

    @Test("ExpertStore.prewarmSequential fills empty slots sequentially, resets stats, and preserves logits parity")
    func prewarmSequentialFillsSlotsAndPreservesParity() async throws {
        let dir = try ExpertStreamingParityTests.source("qwen3_next")
        defer { ExpertStreamingParityTests.removeGenerated(dir) }

        let cold = try #require(await ExpertStreamingLoader.loadContainer(
            from: dir, streaming: ExpertStreaming(cacheBytes: ByteCount(1 << 28)), kvBytes: .zero, tokenizerLoader: ByteTokenizerLoader()
        ))
        let warmed = try #require(await ExpertStreamingLoader.loadContainer(
            from: dir, streaming: ExpertStreaming(cacheBytes: ByteCount(1 << 28)), kvBytes: .zero, tokenizerLoader: ByteTokenizerLoader()
        ))

        let promptIDs: [Int32] = [3, 9, 14, 21, 5, 11]
        let ref = await cold.perform { context -> [Float] in
            let out = context.model(MLXArray(promptIDs).reshaped(1, promptIDs.count), cache: nil).asType(.float32)
            eval(out)
            return out.asArray(Float.self)
        }
        let warmResult = await warmed.perform { context -> (filled: Int, stats: ExpertCacheStats, logits: [Float]) in
            let store = ExpertStreamingLoader.store(in: context.model)!
            let filled = store.prewarmSequential()
            let preStats = store.stats
            #expect(preStats.bytesRead == .zero && preStats.misses == 0 && preStats.hits == 0)
            let out = context.model(MLXArray(promptIDs).reshaped(1, promptIDs.count), cache: nil).asType(.float32)
            eval(out)
            return (filled, preStats, out.asArray(Float.self))
        }
        #expect(warmResult.filled > 0)
        let maxDiff = zip(ref, warmResult.logits).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        #expect(maxDiff < 1e-4)
    }

    @Test("Hybrid fork threshold skips tiny < 32-token shared prefixes while preserving >= 32-token forks")
    func hybridForkThresholdSkipsTinyPrefix() async throws {
        let engine = try await TinyHybrid.engine(promptCacheBytes: 1 << 30)
        _ = try await engine.generate(request: GenerationRequest(
            prompt: "ABCDEFGHIJKLMNOP QQQ111", maxTokens: 1, temperature: 0).withCacheKey("fork-thresh"))
        _ = try await engine.generate(request: GenerationRequest(
            prompt: "ABCDEFGHIJKLMNOP RRR222", maxTokens: 1, temperature: 0).withCacheKey("fork-thresh"))
        let tinyThird = try await engine.generate(request: GenerationRequest(
            prompt: "ABCDEFGHIJKLMNOP SSS333", maxTokens: 1, temperature: 0).withCacheKey("fork-thresh"))
        #expect(tinyThird.cachedPromptTokens == 0)

        let sharedLong = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
        try #require(sharedLong.count >= HybridPrefixSnapshot.minForkTokens)
        _ = try await engine.generate(request: GenerationRequest(
            prompt: sharedLong + " AAA111", maxTokens: 1, temperature: 0).withCacheKey("fork-long"))
        _ = try await engine.generate(request: GenerationRequest(
            prompt: sharedLong + " BBB222", maxTokens: 1, temperature: 0).withCacheKey("fork-long"))
        let longThird = try await engine.generate(request: GenerationRequest(
            prompt: sharedLong + " CCC333", maxTokens: 1, temperature: 0).withCacheKey("fork-long"))
        #expect(longThird.cachedPromptTokens >= HybridPrefixSnapshot.minForkTokens)
    }
}

@Suite("Qwen4 Prefill Resident 2D PreScale Streaming Parity", .serialized)
struct Qwen4PrefillMACaQPreScaleTests {
    final class PreScaleHost: Module, LanguageModel {
        @ModuleInfo(key: "gate_proj") var gateProj: SwitchLinear
        init(experts: Int, outputs: Int, inputs: Int) {
            self._gateProj.wrappedValue = SwitchLinear(inputDims: inputs, outputDims: outputs, numExperts: experts, bias: false)
            super.init()
        }
        func prepare(_ input: LMInput, cache: [any KVCache], state: LMOutput.State?, prefill: PrefillParameters) throws -> PrepareResult {
            .tokens(input.text)
        }
        func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
            LMOutput(logits: input.tokens)
        }
        func newCache(parameters: GenerateParameters?) throws -> [any KVCache] { [] }
    }

    private func makePreScaleFixture(
        experts: Int, outputs: Int, inputs: Int, blockSize: Int, spec: MACaQLayerSpec, shardURL: URL
    ) throws -> (host: PreScaleHost, installed: MACaQSwitchLinear) {
        let (denseW, preScale) = withRandomState(MLXRandom.RandomState(seed: 6431)) {
            (
                MLXRandom.normal([experts, outputs, inputs], scale: 0.2).asType(.float32),
                (MLXArray.ones([experts, inputs], dtype: .float32) + MLXRandom.uniform(low: -0.25, high: 0.25, [experts, inputs])).asType(.bfloat16)
            )
        }
        var packedW: [MLXArray] = [], packedS: [MLXArray] = [], packedB: [MLXArray] = []
        for e in 0 ..< experts {
            let scaled = denseW[e] / preScale[e].asType(.float32).expandedDimensions(axis: 0)
            let rot = MACaQMath.rotateBlocks(scaled, blockSize: blockSize).asType(.bfloat16)
            let q = MLX.quantized(rot, groupSize: spec.groupSize, bits: spec.bits, mode: spec.quantizationMode)
            packedW.append(q.wq)
            packedS.append(q.scales)
            packedB.append(try #require(q.biases))
        }
        let (wq, scales, biases) = (MLX.stacked(packedW), MLX.stacked(packedS), MLX.stacked(packedB))
        let host = PreScaleHost(experts: experts, outputs: outputs, inputs: inputs)
        try MACaQNativeLoader.install(["gate_proj": spec], in: host)
        let installed = try #require(host.namedModules().first(where: { $0.0 == "gate_proj" })?.1 as? MACaQSwitchLinear)
        installed.update(parameters: ModuleParameters.unflattened([
            ("weight", wq), ("scales", scales), ("biases", biases), ("pre_scale", preScale),
        ]))
        var flat: [String: MLXArray] = [
            "gate_proj.weight": wq, "gate_proj.scales": scales, "gate_proj.biases": biases, "gate_proj.pre_scale": preScale,
        ]
        eval(Array(flat.values))
        try MLX.save(arrays: flat, url: shardURL)
        flat.removeAll()
        return (host, installed)
    }

    @Test("Resident 2D per-expert pre_scale (<= 8 KB) matches MACaQSwitchLinear reference across slot hits, sorted permutation, and overflow")
    func residentPerExpertPreScaleStreamingParity() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "macaq-resident-prescale-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let (experts, outputs, inputs, blockSize) = (4, 64, 64, 64)
        let spec = MACaQLayerSpec(bits: 3, groupSize: 64, mode: .affine, hadamardBlock: blockSize)
        let shardURL = dir.appending(path: "model.safetensors")
        let (host, installed) = try makePreScaleFixture(
            experts: experts, outputs: outputs, inputs: inputs, blockSize: blockSize, spec: spec, shardURL: shardURL)

        let x = withRandomState(MLXRandom.RandomState(seed: 6432)) {
            MLXRandom.normal([6, inputs], scale: 0.4).asType(.bfloat16)
        }
        let xExpanded = MLX.expandedDimensions(x, axes: [-2, -3])
        let idxFull = MLXArray([Int32(3), 1, 0, 2, 1, 3])
        let expectedFull = installed(xExpanded, idxFull, sortedIndices: false).asType(.float32)

        let plan = try ExpertPlan(model: host, shards: [try SafetensorsShard(url: shardURL)], quantization: nil)
        #expect(plan.layouts.count == 1 && plan.layouts[0].macaq?.preScale == nil)
        #expect(plan.macaqShared["gate_proj"]?.preScale?.ndim == 2)

        let store = try ExpertStore(files: [shardURL], layouts: plan.layouts, capacity: plan.layouts[0].expertBytes * 2)
        try ExpertStreamingLoader.install(store, in: host, macaqShared: plan.macaqShared)
        let streamed = try #require(host.namedModules().first(where: { $0.0 == "gate_proj" })?.1 as? MACaQStreamedSwitchLinear)
        #expect(streamed.sharedPreScale?.ndim == 2)
        #expect(!host.parameters().flattened().contains { $0.0.contains("sharedPreScale") })

        let gotOverflow = streamed(xExpanded, idxFull, sortedIndices: false).asType(.float32)
        let sortedX = MLX.expandedDimensions(MLX.tiled(x[0 ..< 4], repetitions: [4, 1]), axes: [-2, -3])
        let sortedIdx = MLXArray(Array(repeating: Int32(1), count: 8) + Array(repeating: Int32(2), count: 8))
        let gotSorted = streamed(sortedX, sortedIdx, sortedIndices: true).asType(.float32)
        let expSorted = installed(sortedX, sortedIdx, sortedIndices: true).asType(.float32)
        eval(expectedFull, gotOverflow, gotSorted, expSorted)

        #expect(MLX.abs(gotOverflow - expectedFull).max().item(Float.self) <= 1e-3)
        #expect(MLX.abs(gotSorted - expSorted).max().item(Float.self) <= 1e-3)
    }
}

@Suite("Qwen4 Prefill LastRow Prepare & Sibling Sort Plan", .serialized)
struct Qwen4PrefillSortAndPrepareTests {
    @Test("Qwen4ExpModel.prepare honors lastRowLogitsOnly and skips GDN rewind checkpoints during prefill while preserving speculative rewind")
    func qwen4ExpPrepareLastRowLogitsAndSuppressRewindCheckpoints() throws {
        let model = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let tokens = MLXArray([Int32](1 ... 10))
        let refCache = try model.newCache(parameters: nil)
        let refOut = model(LMInput.Text(tokens: tokens.reshaped(1, 10)), cache: refCache, state: nil)
        let refLast = refOut.logits[0..., (-1)..., 0...].asType(.float32)

        let prepCache = try model.newCache(parameters: nil)
        var params = PrefillParameters()
        params.stepSize = 4
        params.chunking = .remainder
        params.lastRowLogitsOnly = true
        let head = try model.prepare(LMInput(tokens: tokens[0 ..< 3]), cache: prepCache, state: nil, prefill: params)
        guard case .logits = head else {
            Issue.record("expected .logits from lastRowLogitsOnly head")
            return
        }
        let gdnInPrep = prepCache.compactMap { $0 as? Qwen4GDNCache }
        #expect(!gdnInPrep.isEmpty)
        #expect(gdnInPrep.allSatisfy { !$0.hasCheckpoints && !$0.suppressMultiStepCheckpoints })

        let tail = try model.prepare(LMInput(tokens: tokens[3 ..< 10]), cache: prepCache, state: nil, prefill: params)
        guard case .logits(let tailOut) = tail else {
            Issue.record("expected .logits from chunked lastRowLogitsOnly tail")
            return
        }
        #expect(gdnInPrep.allSatisfy { !$0.hasCheckpoints && !$0.suppressMultiStepCheckpoints })
        #expect(tailOut.logits.shape == [1, 1, refLast.dim(-1)])
        let gotLast = tailOut.logits.asType(.float32)
        eval(refLast, gotLast)
        let diff = MLX.abs(gotLast - refLast).max().item(Float.self)
        #expect(diff <= 1e-4)

        for (lhs, rhs) in zip(prepCache, refCache) {
            for (a, b) in zip(lhs.innerState(), rhs.innerState()) {
                eval(a, b)
                let stateDiff = MLX.abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
                #expect(stateDiff <= 1e-4)
            }
        }

        let specOut = model(LMInput.Text(tokens: MLXArray([Int32](11 ... 13)).reshaped(1, 3)), cache: prepCache, state: nil)
        eval(specOut.logits)
        #expect(gdnInPrep.allSatisfy { $0.hasCheckpoints && $0.trim(2) == 2 })
    }

    @Test("Sibling sorted slot permutation caches plan from up_proj through down_proj and clears at layer exit")
    func siblingCachedSlotSortPlanMatchesAndClearsAtExit() throws {
        final class PairHost: Module, LanguageModel {
            @ModuleInfo(key: "mlp") var mlp: MLP
            final class MLP: Module {
                @ModuleInfo(key: "switch_mlp") var switchMLP: PairSwitch
                init(experts: Int, outputs: Int, inputs: Int) {
                    self._switchMLP.wrappedValue = PairSwitch(experts: experts, outputs: outputs, inputs: inputs)
                    super.init()
                }
            }
            final class PairSwitch: Module {
                @ModuleInfo(key: "up_proj") var upProj: SwitchLinear
                @ModuleInfo(key: "down_proj") var downProj: SwitchLinear
                init(experts: Int, outputs: Int, inputs: Int) {
                    self._upProj.wrappedValue = SwitchLinear(inputDims: inputs, outputDims: outputs, numExperts: experts, bias: false)
                    self._downProj.wrappedValue = SwitchLinear(inputDims: inputs, outputDims: outputs, numExperts: experts, bias: false)
                    super.init()
                }
            }
            init(experts: Int, outputs: Int, inputs: Int) {
                self._mlp.wrappedValue = MLP(experts: experts, outputs: outputs, inputs: inputs)
                super.init()
            }
            func prepare(_ input: LMInput, cache: [any KVCache], state: LMOutput.State?, prefill: PrefillParameters) throws -> PrepareResult {
                .tokens(input.text)
            }
            func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
                LMOutput(logits: input.tokens)
            }
            func newCache(parameters: GenerateParameters?) throws -> [any KVCache] { [] }
        }

        let dir = FileManager.default.temporaryDirectory.appending(path: "sibling-sort-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let (experts, outputs, inputs) = (2, 16, 16)
        let host = PairHost(experts: experts, outputs: outputs, inputs: inputs)
        let wUp = withRandomState(MLXRandom.RandomState(seed: 7101)) { MLXRandom.normal([experts, outputs, inputs], scale: 0.25).asType(.bfloat16) }
        let wDown = withRandomState(MLXRandom.RandomState(seed: 7102)) { MLXRandom.normal([experts, outputs, inputs], scale: 0.25).asType(.bfloat16) }
        host.mlp.switchMLP.upProj.update(parameters: ModuleParameters.unflattened([("weight", wUp)]))
        host.mlp.switchMLP.downProj.update(parameters: ModuleParameters.unflattened([("weight", wDown)]))

        let x = withRandomState(MLXRandom.RandomState(seed: 7103)) {
            MLX.expandedDimensions(MLXRandom.normal([8, inputs], scale: 0.4).asType(.bfloat16), axis: -2)
        }
        let idx = MLXArray([Int32](repeating: 0, count: 4) + [Int32](repeating: 1, count: 4))
        let expUp = host.mlp.switchMLP.upProj(x, idx, sortedIndices: true).asType(.float32)
        let expDown = host.mlp.switchMLP.downProj(expUp.asType(.bfloat16), idx, sortedIndices: true).asType(.float32)

        var flat: [String: MLXArray] = [
            "mlp.switch_mlp.up_proj.weight": wUp,
            "mlp.switch_mlp.down_proj.weight": wDown,
        ]
        eval(Array(flat.values))
        let shardURL = dir.appending(path: "model.safetensors")
        try MLX.save(arrays: flat, url: shardURL)

        let plan = try ExpertPlan(model: host, shards: [try SafetensorsShard(url: shardURL)], quantization: nil)
        let store = try ExpertStore(files: [shardURL], layouts: plan.layouts, capacity: plan.layouts[0].expertBytes * 4)
        try ExpertStreamingLoader.install(store, in: host)
        #expect(store.groups.count == 1)

        for eid in [Int32(1), Int32(0)] {
            let warmIdx = MLXArray([eid])
            let warmUp = host.mlp.switchMLP.upProj(x[0 ..< 1], warmIdx, sortedIndices: false)
            let warmDown = host.mlp.switchMLP.downProj(warmUp, warmIdx, sortedIndices: false)
            eval(warmUp, warmDown)
        }

        let gotUp = host.mlp.switchMLP.upProj(x, idx, sortedIndices: true).asType(.float32)
        #expect(store.groups[0].cachedSort != nil)
        let gotDown = host.mlp.switchMLP.downProj(gotUp.asType(.bfloat16), idx, sortedIndices: true).asType(.float32)
        #expect(store.groups[0].cachedSort == nil)

        eval(expUp, gotUp, expDown, gotDown)
        #expect(MLX.abs(gotUp - expUp).max().item(Float.self) <= 1e-3)
        #expect(MLX.abs(gotDown - expDown).max().item(Float.self) <= 1e-3)
        flat.removeAll()
    }
}
