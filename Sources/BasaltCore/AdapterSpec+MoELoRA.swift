import Foundation

extension AdapterMethod {
    public func matchingMoELoRA(
        template: MoELoRAConfig,
        projections: [(inputDim: Int, outputDim: Int)]
    ) throws(BasaltError) -> AdapterMethod {
        try validate(prefix: "adapter")
        let valid = try Self.validatedProjections(projections)
        let budget = parameterCount(projections: valid)
        let gateCost = valid.reduce(0) { $0 + $1.inputDim * template.numExperts }
        let aMult = template.sharedA ? 1 : template.numExperts
        let perRankCost = max(1, valid.reduce(0) { $0 + aMult * $1.inputDim + template.numExperts * $1.outputDim })
        let remaining = max(0, budget - gateCost)
        let matchedRank = min(Self.allowedRanks.upperBound, max(1, (remaining + perRankCost / 2) / perRankCost))
        var config = template
        config.rank = matchedRank
        let candidate = AdapterMethod.moeLoRA(config)
        try candidate.validate(prefix: "adapter")
        return candidate
    }
}
