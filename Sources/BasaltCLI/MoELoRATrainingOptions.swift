import ArgumentParser
import BasaltCore

struct MoELoRATrainingOptions: ParsableArguments {
    @Option(name: .customLong("moe-experts"), help: "Number of MoE-LoRA experts in 2...32 (default 4)")
    var moeExperts: Int?

    @Option(name: .customLong("moe-top-k"), help: "Active MoE-LoRA experts routed per token (default min(2, experts))")
    var moeTopK: Int?

    @Flag(name: .customLong("moe-shared-a"), inversion: .prefixedNo, help: "Share LoRA A projection across experts (HydraLoRA, default true)")
    var moeSharedA: Bool?

    @Option(name: .customLong("moe-load-balance-weight"), help: "Switch-style router load-balance loss weight >= 0 (default 0.01)")
    var moeLoadBalanceWeight: Float?

    var hasImpliedMoE: Bool {
        moeExperts != nil || moeTopK != nil || moeSharedA != nil || moeLoadBalanceWeight != nil
    }

    func validate(adapterMethod: String?) throws {
        if hasImpliedMoE, let adapterMethod, adapterMethod != "moe-lora", adapterMethod != "moe_lora" {
            throw ValidationError("--moe-experts, --moe-top-k, --moe-shared-a and --moe-load-balance-weight apply to moe-lora only")
        }
        if let moeExperts, !(2 ... 32).contains(moeExperts) {
            throw ValidationError("--moe-experts must be in 2...32")
        }
        if let moeTopK {
            let experts = moeExperts ?? 4
            guard (1 ... experts).contains(moeTopK) else {
                throw ValidationError("--moe-top-k must be in 1...\(experts)")
            }
        }
        if let weight = moeLoadBalanceWeight, (!weight.isFinite || weight < 0) {
            throw ValidationError("--moe-load-balance-weight must be finite and >= 0")
        }
    }

    func buildConfig(rank: Int, scale: Float) throws -> MoELoRAConfig {
        let experts = moeExperts ?? 4
        let topK = moeTopK ?? min(2, experts)
        let config = MoELoRAConfig(
            rank: rank,
            numExperts: experts,
            topK: topK,
            sharedA: moeSharedA ?? true,
            scale: scale,
            loadBalanceWeight: moeLoadBalanceWeight ?? 0.01
        )
        do {
            try config.validate(prefix: "moe_lora")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        return config
    }
}
