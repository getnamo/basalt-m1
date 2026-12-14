import ArgumentParser
import BasaltInference

struct SpeculativeOptions: ParsableArguments {
    @Flag(
        name: .customLong("speculative-lookup"),
        help: "Draft up to 16 tokens per step by matching the last 3-5 tokens against the prompt and output, verified in one forward pass (faster when the answer copies its context, slower on free prose; greedy output can differ at floating-point near-ties; attention-only models and dense recurrent hybrids such as Qwen3.5 or Nemotron-H, without --kv-bits)"
    )
    var speculativeLookup = false

    @Flag(
        name: .customLong("speculative-recycling"),
        help: "With speculative lookup on, draft up to 6 tokens from the model's own argmax successors (Token Recycling) when no n-gram matches; measured neutral to 1.2x over lookup alone on reasoning-style text, no gain on prose"
    )
    var speculativeRecycling = false

    @Flag(
        name: .customLong("mtp"),
        help: "Draft with the model's multi-token-prediction head (mtp.safetensors sidecars, e.g. MTPLX packs of Qwen3.5/3.8 and Bonsai 2, or in-shard mtp.* / language_model.mtp.* tensors with per-layer mixed-precision quantization, e.g. Slonik-27B oQ/PV-MACaQ packs; Gemma 4 drafts with a separate checkpoint, see --mtp-model), verified in one forward pass and exact at any temperature (greedy drafts, the target samples every token); requests without JSON constraints, speculative lookup, --kv-bits or --kv-zones and prompts up to 8192 tokens (prefilled in one forward; a follow-up turn reuses the stored prefix from the prompt cache and prefills only the new tail)"
    )
    var mtp = false

    @Option(
        name: .customLong("mtp-block"),
        help: "With --mtp, the largest verify round: one token the target already chose plus up to N-1 drafted by the MTP head. Qwen-style heads start at one drafted token, grow by one after four fully accepted rounds and drop back to one on a rejection; block drafters such as Inkling 2 DSpark pick each round's depth from their acceptance so far (default 4, or the block drafter's own block; Qwen3.5-family targets rewind up to 7 drafted tokens, others clamp to their limit; 2 drafts one token every round)"
    )
    var mtpBlock: Int?

    @Flag(
        name: .customLong("experimental-mtp-draft-head"),
        help: "With --mtp, draft through a 4-bit copy of the target's lm_head when that head is wider than 4 bits (fp16/bf16/8-bit targets; about 0.2 GB on 27B); verification keeps the original head, so output is unchanged and only acceptance can move"
    )
    var mtpDraftHead = false

    @Option(
        name: .customLong("experimental-mtp-draft-experts"),
        help: "With --mtp on MoE models (e.g. Qwen3.6-35B-A3B, AliceAI), prune the MTP draft layer's active routed experts per token to this count (typically 5 or 6); target verification stays exact"
    )
    var mtpDraftExperts: Int?

    @Option(
        name: .customLong("mtp-model"),
        help: "With --mtp on a Gemma 4 target, the drafter checkpoint: a repo id in the local cache or a directory (Google's google/gemma-4-{E2B,E4B,12B,26B-A4B,31B}-it-assistant, model_type gemma4_assistant or gemma4_unified_assistant). Without it basalt scans the local cache (config.json only) for an assistant whose backbone width, head dims and counts, vocab and sliding window fit the target, preferring <target repo>-assistant, then google/gemma-4-*-it-assistant, moves to the next when one fails to load, and decodes plainly, with a warning naming the repo to download, when none fits. The drafter's weights count in the memory fit. Gemma 4 targets loaded as VLMs (gemma4, gemma4_unified) only; other targets ignore it with a warning. Greedy drafts, so output is unchanged"
    )
    var mtpModel: String?

    @Flag(
        name: .customLong("grammar-jump-forward"),
        help: "Feed XGrammar-forced spans in one forward pass during constrained decoding (opt-in; JSON schema and forced tool calls)"
    )
    var grammarJumpForward = false

    mutating func validate() throws {
        if let experts = mtpDraftExperts, experts < 1 {
            throw ValidationError("--experimental-mtp-draft-experts must be at least 1")
        }
    }

    func configure(_ configuration: inout EngineConfiguration) {
        (configuration.speculativeLookup, configuration.speculativeRecycling) = (speculativeLookup, speculativeRecycling)
        (configuration.mtp, configuration.mtpBlockSize, configuration.mtpDraftHead) = (mtp, mtpBlock, mtpDraftHead)
        configuration.mtpDraftExperts = mtpDraftExperts
        configuration.mtpModel = mtpModel
        configuration.grammarJumpForward = grammarJumpForward
    }
}
