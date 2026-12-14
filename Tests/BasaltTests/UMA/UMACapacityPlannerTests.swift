@testable import BasaltCore
@testable import BasaltInference
import Foundation
import Testing

private struct StubPlatformMemoryQuery: PlatformMemoryQuery {
    let snapshot: PlatformMemorySnapshot

    func queryMemory() -> PlatformMemorySnapshot {
        snapshot
    }
}

private struct DenseSpecConfig {
    var layers: Int
    var dModel: Int
    var nHeads: Int
    var nKV: Int
    var headDim: Int
    var intermediateSize: Int
    var vocabSize: Int = 32_000
    var bits: Int = 4
    var groupSize: Int = 64
    var hasScales: Bool = true
    var hasBiases: Bool = true
    var tieEmbeddings: Bool = false
}

private enum UMATestSpecs {
    static let gib: Int64 = 1_073_741_824

    static func ios8GBProfile(availableBytes: Int64 = 5 * gib, workingSetBytes: Int64 = 6 * gib) -> HardwareProfile {
        let query = StubPlatformMemoryQuery(
            snapshot: PlatformMemorySnapshot(
                platform: .iOS,
                gpu: UMAGPUInfo(chipModel: "A18 Pro", gpuName: "Apple A18 Pro GPU", gpuArchitecture: "applegpu_g17p", gpuCoreCount: 6),
                memory: UMAMemoryReading(physicalMemoryBytes: 8 * gib, recommendedWorkingSetBytes: workingSetBytes, availableMemoryBytes: availableBytes)
            )
        )
        return HardwareProfile.current(using: query)
    }

    static func mac24GBProfile(availableBytes: Int64 = 20 * gib, workingSetBytes: Int64 = 18 * gib) -> HardwareProfile {
        let vm = MachVMSnapshot(
            swapins: 0, swapouts: 0, compressorPageCount: 1024,
            pageSizeBytes: 16_384, physFootprintBytes: 256 * 1_048_576, compressedBytes: 16 * 1_048_576
        )
        let query = StubPlatformMemoryQuery(
            snapshot: PlatformMemorySnapshot(
                platform: .macOS,
                gpu: UMAGPUInfo(chipModel: "Apple M4 Pro", gpuName: "Apple M4 Pro", gpuArchitecture: "applegpu_g16s", gpuCoreCount: 20),
                memory: UMAMemoryReading(physicalMemoryBytes: 24 * gib, recommendedWorkingSetBytes: workingSetBytes, availableMemoryBytes: availableBytes, vmSnapshot: vm)
            )
        )
        return HardwareProfile.current(using: query)
    }

    static func denseGQA(_ cfg: DenseSpecConfig) -> InferredModelSpec {
        let dims = ModelDimensionsSpec(
            vocabSize: cfg.vocabSize, dModel: cfg.dModel, numLayers: cfg.layers,
            intermediateSize: cfg.intermediateSize,
            limits: ModelLimitsSpec(maxPositionEmbeddings: 32_768, tieWordEmbeddings: cfg.tieEmbeddings)
        )
        let emb = EmbeddingsAndHeadSpec(hasTokenEmbeddings: true, hasLMHead: !cfg.tieEmbeddings, hasFinalNorm: true)
        let backbone = ArchitectureBackbone(dimensions: dims, embeddingsAndHead: emb, norms: ModelNormProfile(primaryNorm: .rmsNorm))
        let attn = AttentionSpec(
            variant: cfg.nHeads == cfg.nKV ? .mha : .gqa,
            projectionLayout: .splitQKV,
            geometry: AttentionGeometry(dModel: cfg.dModel, nHeads: cfg.nHeads, nKV: cfg.nKV, headDim: cfg.headDim),
            layerIndices: Array(0 ..< cfg.layers)
        )
        let mlp = MLPSpec(variant: .swiglu, layout: .splitGateUpDown, intermediateSize: cfg.intermediateSize, layerIndices: Array(0 ..< cfg.layers))
        let schedule = (0 ..< cfg.layers).map { idx in
            LayerArchitectureSpec(
                layerIndex: idx,
                components: LayerComponentKinds(mixerKind: .attention, attentionVariant: attn.variant, mlpVariant: .swiglu),
                capabilities: LayerCapabilities(headDim: cfg.headDim)
            )
        }
        let quant = QuantizationMetadataHint(
            primaryScheme: .affine, detectedSchemes: [.affine],
            flags: QuantizationMetadataHint.Flags(hasScales: cfg.hasScales, hasBiases: cfg.hasBiases),
            details: QuantizationMetadataHint.Details(bits: cfg.bits, groupSize: cfg.groupSize)
        )
        return InferredModelSpec(
            backbone: backbone,
            components: ArchitectureComponents(attention: attn, mlp: mlp, layerSchedule: schedule),
            quantization: quant,
            outcome: ArchitectureInspectionOutcome(confidence: 1.0, resolvedExecutionPath: .composedNative)
        )
    }

    static func moeSpec(numExperts: Int, topK: Int = 2, sharedExperts: Int = 1) -> InferredModelSpec {
        let layers = 4
        let dModel = 512
        let dims = ModelDimensionsSpec(vocabSize: 4096, dModel: dModel, numLayers: layers)
        let backbone = ArchitectureBackbone(
            dimensions: dims,
            embeddingsAndHead: EmbeddingsAndHeadSpec(hasTokenEmbeddings: true, hasLMHead: true, hasFinalNorm: true),
            norms: ModelNormProfile(primaryNorm: .rmsNorm)
        )
        let attn = AttentionSpec(
            variant: .gqa, projectionLayout: .splitQKV,
            geometry: AttentionGeometry(dModel: dModel, nHeads: 8, nKV: 2, headDim: 64),
            layerIndices: Array(0 ..< layers)
        )
        let moe = MoESpec(
            routingKind: sharedExperts > 0 ? .sparsePlusShared : .sparse,
            expertLayout: .packed3DExperts,
            details: MoERoutingDetails(numExperts: numExperts, numExpertsPerToken: topK, numSharedExperts: sharedExperts, moeIntermediateSize: 256),
            layerIndices: Array(0 ..< layers)
        )
        let schedule = (0 ..< layers).map { idx in
            LayerArchitectureSpec(
                layerIndex: idx,
                components: LayerComponentKinds(mixerKind: .attention, attentionVariant: .gqa, mlpVariant: .swiglu),
                capabilities: LayerCapabilities(isMoE: true, headDim: 64)
            )
        }
        return InferredModelSpec(
            backbone: backbone,
            components: ArchitectureComponents(attention: attn, moe: moe, layerSchedule: schedule),
            outcome: ArchitectureInspectionOutcome(confidence: 1.0, resolvedExecutionPath: .composedNative)
        )
    }

    static func hybridGatedDeltaSpec(layers: Int = 4, dModel: Int = 512) -> InferredModelSpec {
        let dims = ModelDimensionsSpec(vocabSize: 4096, dModel: dModel, numLayers: layers, intermediateSize: 1024)
        let backbone = ArchitectureBackbone(
            dimensions: dims,
            embeddingsAndHead: EmbeddingsAndHeadSpec(hasTokenEmbeddings: true, hasLMHead: true, hasFinalNorm: true),
            norms: ModelNormProfile(primaryNorm: .rmsNorm)
        )
        let fullIndices = (0 ..< layers).filter { ($0 + 1) % 4 == 0 }
        let recIndices = (0 ..< layers).filter { ($0 + 1) % 4 != 0 }
        let attn = AttentionSpec(
            variant: .gqa, projectionLayout: .splitQKV,
            geometry: AttentionGeometry(dModel: dModel, nHeads: 8, nKV: 2, headDim: 64),
            layerIndices: fullIndices
        )
        let rec = RecurrenceSpec(
            kind: .gatedDeltaNet,
            dimensions: RecurrenceDimensions(numKeyHeads: 4, numValueHeads: 8, keyHeadDim: 64, valueHeadDim: 64, convKernelSize: 4),
            layerIndices: recIndices
        )
        let mlp = MLPSpec(variant: .swiglu, layout: .splitGateUpDown, intermediateSize: 1024, layerIndices: Array(0 ..< layers))
        let schedule = (0 ..< layers).map { idx in
            let isFull = fullIndices.contains(idx)
            return LayerArchitectureSpec(
                layerIndex: idx,
                components: LayerComponentKinds(
                    mixerKind: isFull ? .attention : .recurrence,
                    attentionVariant: isFull ? .gqa : nil,
                    recurrenceKind: isFull ? nil : .gatedDeltaNet,
                    mlpVariant: .swiglu
                ),
                capabilities: LayerCapabilities(headDim: isFull ? 64 : nil)
            )
        }
        return InferredModelSpec(
            backbone: backbone,
            components: ArchitectureComponents(attention: attn, recurrence: rec, mlp: mlp, layerSchedule: schedule),
            outcome: ArchitectureInspectionOutcome(confidence: 1.0, resolvedExecutionPath: .composedNative)
        )
    }

    static func mlaSpec(layers: Int = 2, kvLoraRank: Int = 128, ropeDim: Int = 64) -> InferredModelSpec {
        let dModel = 512
        let dims = ModelDimensionsSpec(vocabSize: 4096, dModel: dModel, numLayers: layers, intermediateSize: 1024)
        let backbone = ArchitectureBackbone(
            dimensions: dims,
            embeddingsAndHead: EmbeddingsAndHeadSpec(hasTokenEmbeddings: true, hasLMHead: true, hasFinalNorm: true),
            norms: ModelNormProfile(primaryNorm: .rmsNorm)
        )
        let attn = AttentionSpec(
            variant: .mla, projectionLayout: .latentMLA,
            geometry: AttentionGeometry(dModel: dModel, nHeads: 8, nKV: 8, headDim: 64),
            features: AttentionFeatures(mlaDims: MLADimensions(kvLoraRank: kvLoraRank, qLoraRank: 96, qkNopeHeadDim: 64, qkRopeHeadDim: ropeDim, vHeadDim: 64)),
            layerIndices: Array(0 ..< layers)
        )
        let mlp = MLPSpec(variant: .swiglu, layout: .splitGateUpDown, intermediateSize: 1024, layerIndices: Array(0 ..< layers))
        let schedule = (0 ..< layers).map { idx in
            LayerArchitectureSpec(
                layerIndex: idx,
                components: LayerComponentKinds(mixerKind: .attention, attentionVariant: .mla, mlpVariant: .swiglu),
                capabilities: LayerCapabilities(headDim: 64)
            )
        }
        return InferredModelSpec(
            backbone: backbone,
            components: ArchitectureComponents(attention: attn, mlp: mlp, layerSchedule: schedule),
            outcome: ArchitectureInspectionOutcome(confidence: 1.0, resolvedExecutionPath: .composedNative)
        )
    }

    static func slidingAndSharedSpec() -> InferredModelSpec {
        let dims = ModelDimensionsSpec(vocabSize: 4096, dModel: 256, numLayers: 4, intermediateSize: 512)
        let backbone = ArchitectureBackbone(
            dimensions: dims,
            embeddingsAndHead: EmbeddingsAndHeadSpec(hasTokenEmbeddings: true, hasLMHead: true, hasFinalNorm: true),
            norms: ModelNormProfile(primaryNorm: .rmsNorm)
        )
        let sliding = SlidingWindowPattern(windowSize: 512, stridePattern: 4, globalLayerIndices: [3], slidingLayerIndices: [0, 1, 2], isInterleaved: true)
        let attn = AttentionSpec(
            variant: .gqa, projectionLayout: .splitQKV,
            geometry: AttentionGeometry(dModel: 256, nHeads: 4, nKV: 2, headDim: 64),
            features: AttentionFeatures(slidingWindow: sliding),
            layerIndices: [0, 1, 2, 3]
        )
        let mlp = MLPSpec(variant: .swiglu, layout: .splitGateUpDown, intermediateSize: 512, layerIndices: [0, 1, 2, 3])
        let schedule = [
            LayerArchitectureSpec(layerIndex: 0, components: LayerComponentKinds(mixerKind: .attention, attentionVariant: .gqa, mlpVariant: .swiglu), capabilities: LayerCapabilities(isSlidingWindow: true, headDim: 64)),
            LayerArchitectureSpec(layerIndex: 1, components: LayerComponentKinds(mixerKind: .attention, attentionVariant: .gqa, mlpVariant: .swiglu), capabilities: LayerCapabilities(isSlidingWindow: true, headDim: 64)),
            LayerArchitectureSpec(layerIndex: 2, components: LayerComponentKinds(mixerKind: .attention, attentionVariant: .gqa, mlpVariant: .swiglu), capabilities: LayerCapabilities(isSlidingWindow: true, isKVShared: true, headDim: 64)),
            LayerArchitectureSpec(layerIndex: 3, components: LayerComponentKinds(mixerKind: .attention, attentionVariant: .gqa, mlpVariant: .swiglu), capabilities: LayerCapabilities(isSlidingWindow: false, headDim: 64)),
        ]
        return InferredModelSpec(
            backbone: backbone,
            components: ArchitectureComponents(attention: attn, mlp: mlp, layerSchedule: schedule),
            outcome: ArchitectureInspectionOutcome(confidence: 1.0, resolvedExecutionPath: .composedNative)
        )
    }
}

@Suite("HardwareProfile and UMACapacityPlanner footprint calculation (#1220)")
struct UMACapacityPlannerTests {
    @Test("HardwareProfile resolves canonical AppleSiliconChip bandwidth, safety factors, and working set bounds")
    func hardwareProfileResolution() {
        let ios = UMATestSpecs.ios8GBProfile(availableBytes: 5 * UMATestSpecs.gib, workingSetBytes: 6 * UMATestSpecs.gib)
        #expect(ios.platform == .iOS && ios.safetyFactor == 0.75)
        #expect(ios.chip == nil && ios.memoryBandwidthGBs == nil)
        #expect(ios.gammaBudgetBytes == Int64(Double(5 * UMATestSpecs.gib) * 0.75))
        #expect(ios.effectiveBudgetBytes == ios.gammaBudgetBytes)

        let mac = UMATestSpecs.mac24GBProfile(availableBytes: 20 * UMATestSpecs.gib, workingSetBytes: 18 * UMATestSpecs.gib)
        #expect(mac.platform == .macOS && mac.safetyFactor == 0.85)
        #expect(mac.chip?.generation == 4 && mac.chip?.tier == .pro)
        #expect(mac.memoryBandwidthGBs == 273)
        #expect(mac.gammaBudgetBytes == 17 * UMATestSpecs.gib)
        #expect(mac.effectiveBudgetBytes == 17 * UMATestSpecs.gib)
        #expect(mac.vmSnapshot?.compressorBytes == 1024 * 16_384)

        let tightWorkingSet = UMATestSpecs.mac24GBProfile(availableBytes: 22 * UMATestSpecs.gib, workingSetBytes: 16 * UMATestSpecs.gib)
        #expect(tightWorkingSet.effectiveBudgetBytes == 16 * UMATestSpecs.gib)

        let binnedMax = HardwareProfile(
            platform: .macOS,
            gpu: UMAGPUInfo(chipModel: "M4 Max", gpuCoreCount: 32),
            memory: UMAMemoryReading(physicalMemoryBytes: 36 * UMATestSpecs.gib, recommendedWorkingSetBytes: 27 * UMATestSpecs.gib, availableMemoryBytes: 30 * UMATestSpecs.gib)
        )
        #expect(binnedMax.memoryBandwidthGBs == 410)
    }

    @Test("UMACapacityPlanner matches analytical weight, KV, activation, and overhead byte budgets for dense GQA")
    func analyticalVsSyntheticDenseBudgetMatch() {
        let spec = UMATestSpecs.denseGQA(DenseSpecConfig(layers: 4, dModel: 256, nHeads: 4, nKV: 2, headDim: 64, intermediateSize: 512, vocabSize: 1024))
        let hardware = UMATestSpecs.mac24GBProfile()
        var request = UMACapacityRequest(maxContextLength: 2048, kvPrecision: .q8, prefillChunkSize: 256, batchSlots: 1)
        request.metalOverheadOverrideBytes = 4_194_304
        let plan = UMACapacityPlanner.plan(spec: spec, hardware: hardware, request: request)

        let embedAndHead: Int64 = 2 * 1024 * 256 + 256
        let perLayer: Int64 = 2 * 256 + (256 * 256) + (2 * 256 * 128) + (256 * 256) + (3 * 256 * 512)
        let expectedWeights = Int64((Double(embedAndHead + 4 * perLayer) * 4.5 / 8.0).rounded(.up))
        let q8BytesPerElem = KVCacheGeometry.bytesPerElement(kvBits: 8, groupSize: 64)
        let expectedKV = Int64((Double(4 * 2 * 2 * 64 * 2048) * q8BytesPerElem).rounded(.up))
        let expectedAct: Int64 = 4 * 256 * 256 * 2 + 256 * (4 + 4) * 64 * 2 + 256 * 4 * 256 * 4 + 3 * 256 * 512 * 2 + 256 * 1024 * 2

        #expect(plan.fits && plan.effectiveWeightBits == 4.5)
        #expect(plan.weightsBytes == expectedWeights)
        #expect(plan.attentionKVBytes == expectedKV && plan.recurrentStateBytes == 0 && plan.kvPoolBytes == expectedKV)
        #expect(plan.activationsBytes == expectedAct && plan.metalOverheadBytes == 4_194_304)
        #expect(plan.totalRequiredBytes == expectedWeights + expectedKV + expectedAct + 4_194_304)
    }

    @Test("MoE weights scale with total experts while chunked prefill activations scale only with active top-K experts")
    func moeWeightVsActivationScaling() {
        let hardware = UMATestSpecs.mac24GBProfile()
        let request = UMACapacityRequest(maxContextLength: 1024, prefillChunkSize: 128)
        let plan8 = UMACapacityPlanner.plan(spec: UMATestSpecs.moeSpec(numExperts: 8), hardware: hardware, request: request)
        let plan16 = UMACapacityPlanner.plan(spec: UMATestSpecs.moeSpec(numExperts: 16), hardware: hardware, request: request)

        #expect(plan16.weightsBytes > plan8.weightsBytes)
        #expect(plan16.activationsBytes == plan8.activationsBytes)
        #expect(plan16.kvPoolBytes == plan8.kvPoolBytes)
    }

    @Test("Hybrid GatedDeltaNet, MLA, and sliding-window KV-shared topologies model recurrent and bounded KV footprints")
    func hybridMlaAndSlidingWindowKVSpecifics() {
        let hardware = UMATestSpecs.mac24GBProfile()
        let hybrid = UMATestSpecs.hybridGatedDeltaSpec()
        let plan2k = UMACapacityPlanner.plan(spec: hybrid, hardware: hardware, request: UMACapacityRequest(maxContextLength: 2048))
        let plan4k = UMACapacityPlanner.plan(spec: hybrid, hardware: hardware, request: UMACapacityRequest(maxContextLength: 4096))

        let expectedRecLayer: Int64 = (4 - 1) * (2 * 4 * 64 + 8 * 64) * 2 + (8 * 64 * 64) * 4
        #expect(plan2k.recurrentStateBytes == 3 * expectedRecLayer)
        #expect(plan4k.recurrentStateBytes == plan2k.recurrentStateBytes)
        #expect(plan4k.attentionKVBytes == 2 * plan2k.attentionKVBytes)

        let mlaPlan = UMACapacityPlanner.plan(spec: UMATestSpecs.mlaSpec(), hardware: hardware, request: UMACapacityRequest(maxContextLength: 1024))
        #expect(mlaPlan.attentionKVBytes == 2 * 1024 * (128 + 64) * 2)

        let sliding = UMATestSpecs.slidingAndSharedSpec()
        let slide512 = UMACapacityPlanner.plan(spec: sliding, hardware: hardware, request: UMACapacityRequest(maxContextLength: 512))
        let slide4096 = UMACapacityPlanner.plan(spec: sliding, hardware: hardware, request: UMACapacityRequest(maxContextLength: 4096))
        let perTokenLayer = Int64(2 * 2 * 64 * 2)
        #expect(slide512.attentionKVBytes == 3 * 512 * perTokenLayer)
        #expect(slide4096.attentionKVBytes == (2 * 512 + 4096) * perTokenLayer)
    }

    @Test("8 GB iOS (gamma = 0.75) admits 3B 4-bit and refuses 7B 4-bit with exact boundary check")
    func ios8GBAdmissionAndExactBoundary() {
        let ios = UMATestSpecs.ios8GBProfile(availableBytes: 5 * UMATestSpecs.gib, workingSetBytes: 6 * UMATestSpecs.gib)
        let small3B = UMATestSpecs.denseGQA(DenseSpecConfig(layers: 28, dModel: 2048, nHeads: 16, nKV: 2, headDim: 128, intermediateSize: 11_008, vocabSize: 151_936))
        let medium7B = UMATestSpecs.denseGQA(DenseSpecConfig(layers: 32, dModel: 4096, nHeads: 32, nKV: 8, headDim: 128, intermediateSize: 14_336, vocabSize: 128_256))
        let req = UMACapacityRequest(maxContextLength: 4096, kvPrecision: .q8, prefillChunkSize: 512)

        let ios3B = UMACapacityPlanner.plan(spec: small3B, hardware: ios, request: req)
        let ios7B = UMACapacityPlanner.plan(spec: medium7B, hardware: ios, request: req)
        #expect(ios3B.fits && !ios7B.fits)
        #expect(ios7B.refusalReason?.contains("ios") == true && ios7B.refusalReason?.contains("0.75") == true)

        let tiny = UMATestSpecs.denseGQA(DenseSpecConfig(layers: 2, dModel: 128, nHeads: 4, nKV: 2, headDim: 32, intermediateSize: 256, vocabSize: 512))
        var zeroReq = UMACapacityRequest(maxContextLength: 512, prefillChunkSize: 64)
        zeroReq.metalOverheadOverrideBytes = 0
        let baseline = UMACapacityPlanner.plan(spec: tiny, hardware: ios, request: zeroReq)
        var exactReq = zeroReq
        exactReq.metalOverheadOverrideBytes = baseline.headroomBytes
        var overReq = zeroReq
        overReq.metalOverheadOverrideBytes = baseline.headroomBytes + 1
        let exact = UMACapacityPlanner.plan(spec: tiny, hardware: ios, request: exactReq)
        let over = UMACapacityPlanner.plan(spec: tiny, hardware: ios, request: overReq)
        #expect(exact.fits && exact.headroomBytes == 0)
        #expect(!over.fits && over.headroomBytes == -1)
    }

    @Test("24 GB macOS (gamma = 0.85) admits 7B 4-bit and refuses 32B 4-bit")
    func mac24GBAdmissionAndRefusal() {
        let mac = UMATestSpecs.mac24GBProfile(availableBytes: 20 * UMATestSpecs.gib, workingSetBytes: 18 * UMATestSpecs.gib)
        let medium7B = UMATestSpecs.denseGQA(DenseSpecConfig(layers: 32, dModel: 4096, nHeads: 32, nKV: 8, headDim: 128, intermediateSize: 14_336, vocabSize: 128_256))
        let large32B = UMATestSpecs.denseGQA(DenseSpecConfig(layers: 64, dModel: 5120, nHeads: 40, nKV: 8, headDim: 128, intermediateSize: 27_648, vocabSize: 152_064))
        let req = UMACapacityRequest(maxContextLength: 4096, kvPrecision: .q8, prefillChunkSize: 512)

        let mac7B = UMACapacityPlanner.plan(spec: medium7B, hardware: mac, request: req)
        let mac32B = UMACapacityPlanner.plan(spec: large32B, hardware: mac, request: req)
        #expect(mac7B.fits && !mac32B.fits)
        #expect(mac32B.refusalReason?.contains("macos") == true && mac32B.refusalReason?.contains("0.85") == true)
    }
}

@Suite("MemoryGovernor reservations, TieredKV/KVarN ceilings, and Codable determinism (#1220)")
struct MemoryGovernorTests {
    @Test("TieredKV L0/L1 pools and KVarN tile caps propagate cleanly through MemoryGovernor helpers")
    func tieredKVAndKVarNCeilingPropagation() throws {
        let mac = UMATestSpecs.mac24GBProfile()
        let spec = UMATestSpecs.hybridGatedDeltaSpec()
        let request = UMACapacityRequest(
            maxContextLength: 4096, kvPrecision: .kvarnQJL, prefillChunkSize: 256,
            l2DiskCapacityBytes: 8 * UMATestSpecs.gib
        )
        let plan = UMACapacityPlanner.plan(spec: spec, hardware: mac, request: request)
        #expect(plan.fits)
        #expect(plan.poolCaps.l0CapacityBytes + plan.poolCaps.l1CapacityBytes == plan.kvPoolBytes)
        #expect(plan.poolCaps.l0CapacityBytes >= plan.recurrentStateBytes)
        #expect(plan.poolCaps.kvarnTileCap == 4096 / KVarNKVCache.tileTokens)
        #expect(plan.poolCaps.kvarnMaxTokens == 4096)

        let ceilings = try MemoryGovernor.cacheCeilings(from: plan)
        try ceilings.tieredKVConfig.validate()
        #expect(ceilings.tieredKVConfig.l0CapacityBytes == plan.poolCaps.l0CapacityBytes)
        #expect(ceilings.tieredKVConfig.l1CapacityBytes == plan.poolCaps.l1CapacityBytes)
        #expect(ceilings.tieredKVConfig.l2CapacityBytes == 8 * UMATestSpecs.gib)
        #expect(ceilings.promptCacheBudgetBytes.rawValue == plan.kvPoolBytes)
        #expect(ceilings.kvarnTileTokens == KVarNKVCache.tileTokens)
        #expect(ceilings.kvarnTileCap == plan.poolCaps.kvarnTileCap)
        #expect(ceilings.kvPrecisionDescription == "kvarn-qjl")
        #expect(try MemoryGovernor.configureTieredKV(from: plan).config == ceilings.tieredKVConfig)
    }

    @Test("MemoryGovernor tracks reservations, enforces consuming release, and guards async refresh with epochs")
    func memoryGovernorReservationsAndEpochs() async throws {
        let spec = UMATestSpecs.denseGQA(DenseSpecConfig(layers: 4, dModel: 256, nHeads: 4, nKV: 2, headDim: 64, intermediateSize: 512, vocabSize: 1024))
        var req = UMACapacityRequest(maxContextLength: 1024, prefillChunkSize: 128)
        req.metalOverheadOverrideBytes = 1_048_576
        let probePlan = UMACapacityPlanner.plan(spec: spec, hardware: UMATestSpecs.ios8GBProfile(), request: req)
        let tightAvail = Int64((Double(probePlan.totalRequiredBytes + probePlan.totalRequiredBytes / 2) / 0.75).rounded(.down))
        let tightIOS = UMATestSpecs.ios8GBProfile(availableBytes: tightAvail, workingSetBytes: tightAvail)
        let governor = MemoryGovernor(hardwareProfile: tightIOS)

        let lease1 = try await governor.admitAndReserve(modelId: "model-a", spec: spec, request: req)
        let reserved1 = await governor.reservedBytes
        #expect(lease1.epoch == 1 && reserved1 == lease1.reservedBytes)
        await #expect(throws: UMAGovernorError.self) {
            _ = try await governor.admitAndReserve(modelId: "model-b", spec: spec, request: req)
        }

        let staleRefresh = await governor.refreshHardwareProfile {
            _ = await governor.releaseAll()
            return tightIOS
        }
        let reservedAfterRefresh = await governor.reservedBytes
        #expect(!staleRefresh && reservedAfterRefresh == 0)

        let lease2 = try await governor.admitAndReserve(modelId: "model-b", spec: spec, request: req)
        let ceilings = try await governor.cacheCeilings(for: lease2)
        #expect(ceilings.prefillChunkTokens == 128)
        let token2 = lease2.token
        #expect(await governor.release(lease2))
        let releasedAgain = await governor.release(token: token2)
        #expect(!releasedAgain)
    }

    @Test("MemoryGovernor withReservation cleans up on errors and rejects invalid or exotic specs")
    func memoryGovernorCleanupAndRefusals() async throws {
        let spec = UMATestSpecs.denseGQA(DenseSpecConfig(layers: 4, dModel: 256, nHeads: 4, nKV: 2, headDim: 64, intermediateSize: 512, vocabSize: 1024))
        var req = UMACapacityRequest(maxContextLength: 1024, prefillChunkSize: 128)
        req.metalOverheadOverrideBytes = 1_048_576
        let governor = MemoryGovernor(hardwareProfile: UMATestSpecs.mac24GBProfile())

        let scopedBytes = try await governor.withReservation(modelId: "model-c", spec: spec, request: req) { $0.totalRequiredBytes }
        let afterScope = await governor.reservedBytes
        #expect(scopedBytes > 0 && afterScope == 0)

        struct ScopeAbort: Error {}
        await #expect(throws: ScopeAbort.self) {
            _ = try await governor.withReservation(modelId: "model-d", spec: spec, request: req) { _ in throw ScopeAbort() }
        }
        #expect(await governor.reservedBytes == 0)

        await #expect(throws: UMAGovernorError.invalidConfiguration(reason: "modelId must not be empty")) {
            _ = try await governor.admitAndReserve(modelId: "   ", spec: spec, request: req)
        }
        let exotic = InferredModelSpec(
            backbone: spec.backbone, components: spec.components,
            outcome: ArchitectureInspectionOutcome(confidence: 0.5, unmappedTensors: ["bad"], resolvedExecutionPath: .exoticIRFallbackRequired)
        )
        do {
            _ = try await governor.admitAndReserve(modelId: "exotic", spec: exotic, request: req)
            Issue.record("Expected exotic IR spec to be rejected")
        } catch {
            #expect(error.asBasaltError.httpStatus == 400)
        }
        await governor.reset()
        #expect(await governor.generation == 1)
    }

    @Test("HardwareProfile, UMACapacityPlan, UMACacheCeilings, and MemoryGovernorSnapshot round-trip deterministically via Codable")
    func deterministicCodablePlans() async throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let decoder = JSONDecoder()

        let hardware = UMATestSpecs.mac24GBProfile()
        let spec = UMATestSpecs.hybridGatedDeltaSpec()
        let request = UMACapacityRequest(maxContextLength: 2048, kvPrecision: .k8v4, prefillChunkSize: 256)

        let plan1 = UMACapacityPlanner.plan(spec: spec, hardware: hardware, request: request)
        let plan2 = UMACapacityPlanner.plan(spec: spec, hardware: hardware, request: request)
        #expect(plan1 == plan2)

        let planData1 = try encoder.encode(plan1)
        #expect(planData1 == (try encoder.encode(plan2)))
        #expect(try decoder.decode(UMACapacityPlan.self, from: planData1) == plan1)

        let ceilings = try MemoryGovernor.cacheCeilings(from: plan1)
        #expect(try decoder.decode(UMACacheCeilings.self, from: try encoder.encode(ceilings)) == ceilings)

        let governor = MemoryGovernor(hardwareProfile: hardware)
        let lease = try await governor.admitAndReserve(modelId: "hybrid-test", spec: spec, request: request)
        let snap = await governor.snapshot
        #expect(try decoder.decode(MemoryGovernorSnapshot.self, from: try encoder.encode(snap)) == snap)
        #expect(await governor.release(lease))
    }
}
