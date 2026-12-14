import ArgumentParser

struct ThinkingOptions: ParsableArguments {
    @Flag(
        name: .customLong("experimental-adaptive-thinking-budget"),
        help: "Give a request that sets neither thinking_budget nor reasoning_effort a thinking budget from a difficulty estimate of its last user message (keywords, length, tools): easy 512 tokens, medium 2048, hard uncapped. On /v1/chat/completions max_tokens bounds the answer only and thinking has its own budget (thinking_budget, default 8192), so hard gets that default there (#908). Unmeasured heuristic (#41); off by default"
    )
    var experimentalAdaptiveThinkingBudget = false
}
