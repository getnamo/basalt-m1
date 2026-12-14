import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation
import BasaltSpeech

extension MACaQActivationMode: ExpressibleByArgument {}
extension RingTransportBackend: ExpressibleByArgument {}

struct ExperimentalServeOptions: ParsableArguments {
    @Flag(
        name: .customLong("experimental-zero-copy-body"),
        help: "Wrap each collected REST request body in Data without copying it, in the JSON nesting check and the chat pipeline. Measured on Gemma 4 26B-A4B with 1-8 images at the 32 MB limit: process footprint peak 70-95 MB lower, MLX peak unchanged, TTFT no better (#345)"
    )
    var zeroCopyBody = false

    @Flag(
        name: .customLong("experimental-smallm-kernel"),
        help: "Run 5-16 row forwards (speculative-lookup and MTP verify windows, batched decode) of 4-bit affine linear layers through basalt's simdgroup-matrix kernel, which decodes each weight once for all rows via 0x6400 FP16 bit-unpack, 128-bit uint4 loads, and simdgroup_half8x8 MMA; rows outside 5-16 stay on stock quantizedMatmul (#208, #1145). Same as BASALT_SMALLM_KERNEL=1"
    )
    var smallMKernel = false

    @Flag(
        name: .customLong("experimental-q3-kernel"),
        help: "Run one-row (decode) forwards of MACaQ 3-bit affine layers, dense and MoE experts, through basalt's 3-bit kernel, which reads packed weights as 16-bit words and drops MLX's K % 512 gate for its fast path. On M4 Pro: 17408x5120 dense 173-177 us vs 181-184 for MLX, gpt-oss expert projections 77-82 vs 81-92 us (within run-to-run noise); results match MLX within bf16 rounding (#653). Same as BASALT_Q3_KERNEL=1"
    )
    var q3Kernel = false

    @Flag(
        name: .customLong("experimental-learned-levels-kernel"),
        help: "Run MACaQ 4-bit learned 16-level layers (dense and MoE experts with a .levels table) through basalt's fused LUT Metal kernels (qmv, 8-row tiled qmm, gatherMatmul) instead of dequantized matmul (#929). Same as BASALT_LEARNED_LEVELS_KERNEL=1"
    )
    var learnedLevelsKernel = false

    @Flag(
        name: .customLong("experimental-vector-codebook-kernel"),
        help: "Run MACaQ 4D vector-codebook layers (dense and MoE experts with a .codebook table) through basalt's fused gather-qmv/gather-qmm Metal kernels instead of dequantized matmul (#929). Same as BASALT_VECTOR_CODEBOOK_KERNEL=1"
    )
    var vectorCodebookKernel = false

    @Flag(
        name: .customLong("experimental-ple-on-disk"),
        help: "Keep the per-layer token table of Gemma 4 E2B/E4B (embed_tokens_per_layer, larger than the transformer weights) in its safetensors shards and read only the rows of each forward's tokens with pread, as llama.cpp's lazy tensor read does; the dry-run fit check stops counting the table as resident. Unquantized and affine-quantized tables; models without the table load as usual (#940). A failed disk read stops the server, as expert streaming does"
    )
    var pleOnDisk = false

    @Flag(
        name: .customLong("experimental-kv-shared-row"),
        help: "On Gemma 4 12B, 26B-A4B and 31B (attention_k_eq_v), store each global-layer KV head as one 640-value row [rotated keys | unrotated values | rotated values] instead of 512 keys + 512 values: 0.625x global-layer KV bytes, with the k_norm weight folded into the queries and stock SDPA over two views of the row (#645). With uniform --kv-bits (2-8 or auto) the row itself is quantized, 0.625x the stock quantized global-layer KV (#938). Not with --kv-bits k8v4/turbo/polar/kvarn/gaugerope, --kv-zones, --kv-head-split, --quest-top-k or --attention-backend"
    )
    var kvSharedRow = false

    @Flag(
        name: .customLong("experimental-kv-unrotated-key"),
        help: "On Gemma 4 12B, 26B-A4B and 31B (attention_k_eq_v), store each global-layer KV head as its 512 unrotated values only and rebuild the keys (k_norm weight, then p-RoPE on the rotated quarter) from them on every attention read: 0.5x global-layer KV bytes, plain MLX ops, no fused kernel yet, so decode recomputes every cached key per step (#938). Not with --experimental-kv-shared-row, --kv-bits, --kv-zones, --kv-head-split, --quest-top-k or --attention-backend"
    )
    var kvUnrotatedKey = false

    @Option(
        name: [.customLong("experimental-ring-attention"), .customLong("experimental-ring-kv")],
        help: "Ring Attention (#1000): keep the KV of each full-attention layer in this many sequence shards (1-64) and merge per-shard partial attention with an exact online softmax instead of one attention pass over the whole cache. Without --experimental-ring-hostfile all shards live in this process; with a hostfile each rank owns 1/S of every full-attention KV cache and exchanges partials over MLX ring allGather. Works on dense, hybrid (Qwen 3.5/3.6/3.8) and non-KV-shared Gemma 4 (12B, 26B-A4B, 31B); KV-shared Gemma 4 (E2B, E4B) and MLA latent caches keep the stock cache. Does not combine with --kv-bits, --kv-zones, --kv-head-split, --quest-top-k, --attention-backend, the Gemma 4 K=V row flags or --mtp (--experimental-ring-kv is kept as an alias)"
    )
    var ringAttention: Int?

    @Option(
        name: .customLong("experimental-ring-hostfile"),
        help: "Ring Attention phase 2 (#1000): path to an MLX ring JSON hostfile ([[host:port], ...]) with one entry per shard; rank 0 serves requests and coordinates workers started with basalt ring-worker. Requires --experimental-ring-attention >= 2 and --max-concurrent 1"
    )
    var ringHostfile: String?

    @Option(
        name: .customLong("experimental-ring-backend"),
        help: "Ring Attention phase 3 (#1000): distributed backend for hostfile runs: auto (prefer jaccl Thunderbolt RDMA when available and MLX_IBV_DEVICES is configured, otherwise ring), ring, or jaccl (fail closed when unavailable)"
    )
    var ringBackend: RingTransportBackend?

    @Flag(
        name: .customLong("experimental-paged-kv"),
        help: "Lease a cached prompt prefix to a request as shared 256-token KV blocks of the prompt-cache tree instead of copying it into the request's own cache; the request copies only the block it appends into and gathers its blocks with stock concatenation on every step, a reference path without a paged-attention kernel (#999). Full-attention layers only: sliding-window and recurrent layers keep their own cache. A paged request decodes outside the batch, without speculative lookup or grammar jump-forward. Not with --kv-bits, --kv-zones, --kv-head-split, --quest-top-k, --attention-backend, --experimental-kv-shared-row, --experimental-kv-unrotated-key, --mtp, --speculative-lookup, --cache-blend or --prompt-cache-mb 0"
    )
    var pagedKV = false

    @Flag(
        name: .customLong("expert-routing-telemetry"),
        help: "Record per-layer MoE routing telemetry on resident models (~1.9% decode overhead on Gemma-4-26B-A4B; UntracedModule decode cost on resident Qwen3.5/3.6 MoE has not yet been measured; off by default)"
    )
    var expertRoutingTelemetry = false

    @Flag(
        name: [.customLong("speech-analyzer"), .customLong("experimental-speech-analyzer")],
        help: "Serve /v1/audio/transcriptions, the basalt_transcribe MCP tool and audio in /v1/pipeline through macOS SpeechAnalyzer on the Neural Engine when the loaded model has no audio encoder (and, for /v1/pipeline, no --pipeline-audio-model is set). The first request for a language may install its system speech assets (#222, #226, #230); --experimental-speech-analyzer is kept as an alias"
    )
    var speechAnalyzer = false

    @Option(
        name: .customLong("image-fallback"),
        help: "ocr: when the loaded model takes no images, read each image of a chat request with Apple's on-device Vision OCR and send its Markdown as a text block ([image N, OCR]) instead of refusing the request; responses say so in the X-Basalt-Image-Fallback header and, when not streamed, a basalt field (#403). Off by default until its quality is measured"
    )
    var imageFallback: ImageFallback?

    @Option(
        name: .customLong("image-token-budget"),
        help: "Gemma 4 vision: soft tokens per image for requests that set neither image_token_budget nor image_url.detail: 70, 140, 280, 560 or 1120 (default: the checkpoint's max_soft_tokens, 280 on the released models). Low budgets suit captions and classification, high ones documents and OCR; other models ignore it (#942)"
    )
    var imageTokenBudget: Int?

    @Option(
        name: [.customLong("ane-vision-tower"), .customLong("experimental-ane-vision-tower")],
        help: "Run PaddleOCR-VL's vision encoder on the Neural Engine from a Core AI tower bundle (metadata.json + tower.aimodel, fixed patch-count buckets), specialized when the model loads and tracked in ~/.basalt/cache/coreai-vision/ (#224, #226, #400); images whose patch grid fits no bucket stay on the GPU tower. Build the bundle with swift scripts/paddle_tower_export.swift <snapshot> <out>; --experimental-ane-vision-tower is kept as an alias"
    )
    var aneVisionTower: String?

    @Option(
        name: .customLong("telemetry-confidence-every"),
        help: "Measure per-token confidence (top-token probability, entropy, top-two margin) on every Nth generation and add it to /api/v1/stats and /api/v1/metrics; 0 measures only requests that ask for it. Costs one GPU sync per measured token (#450)"
    )
    var telemetryConfidenceEvery = 0

    @Option(
        name: .customLong("experimental-macaq-activations"),
        help: "Experimental (#547): fused MACaQ activation microscaling mode inside the prologue-MMA Metal kernel: w4a16 (default), w4a8 (dynamic FP8 E4M3) or w4a4 (dynamic OCP MXFP4)"
    )
    var macaqActivations: MACaQActivationMode = .fp16

    @Option(
        name: .customLong("experimental-loop-exit"),
        help: "Experimental (#820): end a one-token decode step of a looped model early and fill the skipped passes' caches from the last pass. Ouro exits once its trained exit gate's cumulative probability reaches this fraction (0-1). Inkling 2 exits after a core pass whose residual changed by less than this fraction from the previous pass; its released checkpoints were not trained to exit, so there it trades quality for speed. Huginn-0125 exits after a core step whose latent state changed by less than this fraction of its norm"
    )
    var loopExit: Float?

    @Option(
        name: .customLong("experimental-reasoning-loop-threshold"),
        help: "Experimental (#923): force the reasoning closing transition when the sliding-window reasoning 4-gram repetition rate reaches this fraction in (0, 1] after warmup (default: off)"
    )
    var reasoningLoopThreshold: Double?

    @Option(
        name: .customLong("experimental-reasoning-repetition-penalty"),
        help: "Experimental (#923): multiplicative repetition penalty in (1, 2] applied only inside the thinking frame (e.g. 1.05-1.15) and reset on </think> so final answer tokens stay untouched (default: off)"
    )
    var reasoningRepetitionPenalty: Double?

    @Flag(
        name: .customLong("experimental-dllm"),
        help: "Experimental (#819): decode masked-diffusion language models (model_type llada) with Fast-dLLM: blocks of 32 tokens unmasked in parallel above 0.9 confidence over a dual prompt/suffix KV cache. Such models are refused without this flag; other models decode as usual"
    )
    var dllm = false

    @Flag(
        name: .customLong("experimental-dflash"),
        help: "Draft 8-16 tokens in one parallel block-diffusion forward pass conditioned on target hidden states (DFlash) and verify losslessly against the target model (#574). Off by default until real-model speedup is measured"
    )
    var dflash = false

    @Flag(
        name: .customLong("experimental-wsc-adapter"),
        help: "Enable Mode B co-trained sparse .bwst residual embedding adapters (#1038). Adapters of type wsc_residual are refused without this flag"
    )
    var wscAdapter = false

    func applyKernelEnvironment(_ set: (String, String) -> Void = { setenv($0, $1, 1) }) {
        if macaqActivations != .fp16 { set("BASALT_MACAQ_ACTIVATIONS", macaqActivations.rawValue) }
        if let loopExit { set("BASALT_LOOP_EXIT", String(loopExit)) }
    }

    func validate() throws {
        if let loopExit, !(loopExit > 0 && loopExit < 1) { throw ValidationError("--experimental-loop-exit takes a fraction between 0 and 1, got \(loopExit)") }
        if let threshold = reasoningLoopThreshold, !ReasoningTelemetryMath.isValidReasoningLoopThreshold(threshold) {
            throw ValidationError("--experimental-reasoning-loop-threshold takes a fraction in (0, 1], got \(threshold)")
        }
        if let penalty = reasoningRepetitionPenalty, !ReasoningTelemetryMath.isValidReasoningRepetitionPenalty(penalty) {
            throw ValidationError("--experimental-reasoning-repetition-penalty takes a value in (1, 2], got \(penalty)")
        }
        if telemetryConfidenceEvery < 0 { throw ValidationError("--telemetry-confidence-every takes 0 or a positive count, got \(telemetryConfidenceEvery)") }
        if let imageTokenBudget, !ImageTokenBudget.supported.contains(imageTokenBudget) {
            throw ValidationError("--image-token-budget takes one of \(ImageTokenBudget.supportedList), got \(imageTokenBudget)")
        }
        if dllm, dflash {
            throw ValidationError("--experimental-dllm and --experimental-dflash cannot be combined: Fast-dLLM decodes a diffusion language model directly while DFlash drafts for an autoregressive target")
        }
        if dflash {
            throw ValidationError("--experimental-dflash is not wired to the engine yet (#574): generation would run on the standard decode path")
        }
        if let aneVisionTower, !CoreAIVisionTower.isBundle(URL(fileURLWithPath: aneVisionTower)) {
            throw ValidationError("--ane-vision-tower \(aneVisionTower) is not a Core AI vision tower bundle (metadata.json and tower.aimodel)")
        }
    }

    enum ImageFallback: String, ExpressibleByArgument {
        case ocr
    }

    func attachMediaFallbacks(to orchestrator: some ModelOrchestrating) async {
        if speechAnalyzer { await orchestrator.setSpeechFallback(SpeechAnalyzerTranscriber()) }
        await orchestrator.setDocumentTranscriber(VisionDocumentTranscriber(), imageFallback: imageFallback == .ocr)
        await orchestrator.telemetry.sampleConfidence(every: telemetryConfidenceEvery)
    }
}
