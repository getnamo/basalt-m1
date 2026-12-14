import Foundation

extension AdapterMethod {
    public func matchingPHM(
        hypercomplexDim: Int,
        sharedBasis: Bool = true,
        inputDim: Int,
        outputDim: Int,
        layerCount: Int = 1
    ) throws(BasaltError) -> AdapterMethod {
        guard layerCount > 0 else {
            throw .invalidRequestStructure(details: "adapter: layerCount (\(layerCount)) must be positive")
        }
        let projections = Array(repeating: (inputDim: inputDim, outputDim: outputDim), count: layerCount)
        return try matchingPHM(hypercomplexDim: hypercomplexDim, sharedBasis: sharedBasis, scale: scale, projections: projections)
    }

    public func matchingPHM(
        hypercomplexDim: Int,
        sharedBasis: Bool = true,
        scale targetScale: Float? = nil,
        projections: [(inputDim: Int, outputDim: Int)]
    ) throws(BasaltError) -> AdapterMethod {
        try validate(prefix: "adapter")
        let valid = try Self.validatedProjections(projections)
        let budget = parameterCount(projections: valid)
        let basisCube = hypercomplexDim * hypercomplexDim * hypercomplexDim
        let basisCost = sharedBasis ? basisCube : valid.count * basisCube
        let perRankCost = max(1, valid.reduce(0) { $0 + $1.inputDim + $1.outputDim })
        let remaining = max(0, budget - basisCost)
        let matchedRank = min(Self.allowedRanks.upperBound, max(1, (remaining + perRankCost / 2) / perRankCost))
        let candidate = AdapterMethod.phm(
            hypercomplexDim: hypercomplexDim,
            factorRank: matchedRank,
            sharedBasis: sharedBasis,
            scale: targetScale ?? scale
        )
        for proj in valid {
            try candidate.validate(inputDim: proj.inputDim, outputDim: proj.outputDim, prefix: "adapter")
        }
        return candidate
    }

    public func matchingOFT(
        parameterization: OrthogonalParameterization = .cayley,
        blockShared: Bool = false,
        projections: [(inputDim: Int, outputDim: Int)]
    ) throws(BasaltError) -> AdapterMethod {
        try validate(prefix: "adapter")
        let valid = try Self.validatedProjections(projections)
        let budget = parameterCount(projections: valid)
        let candidates = Self.allowedBlockSizes.filter { b in
            valid.allSatisfy { $0.inputDim.isMultiple(of: b) }
        }
        guard let bestBlock = candidates.min(by: { lhs, rhs in
            let lhsGap = abs(AdapterMethod.oft(blockSize: lhs, parameterization: parameterization, blockShared: blockShared).parameterCount(projections: valid) - budget)
            let rhsGap = abs(AdapterMethod.oft(blockSize: rhs, parameterization: parameterization, blockShared: blockShared).parameterCount(projections: valid) - budget)
            return lhsGap == rhsGap ? lhs < rhs : lhsGap < rhsGap
        }) else {
            throw .invalidRequestStructure(details: "adapter: no OFT blockSize in \(Self.allowedBlockSizes) divides all target input dimensions")
        }
        let candidate = AdapterMethod.oft(blockSize: bestBlock, parameterization: parameterization, blockShared: blockShared)
        for proj in valid {
            try candidate.validate(inputDim: proj.inputDim, outputDim: proj.outputDim, prefix: "adapter")
        }
        return candidate
    }

    public func matchingOFT(
        parameterization: OrthogonalParameterization = .cayley,
        blockShared: Bool = false,
        inputDim: Int,
        outputDim: Int,
        layerCount: Int = 1
    ) throws(BasaltError) -> AdapterMethod {
        guard layerCount > 0 else {
            throw .invalidRequestStructure(details: "adapter: layerCount (\(layerCount)) must be positive")
        }
        let projections = Array(repeating: (inputDim: inputDim, outputDim: outputDim), count: layerCount)
        return try matchingOFT(parameterization: parameterization, blockShared: blockShared, projections: projections)
    }

    public func matchingLoRA(
        scale targetScale: Float? = nil,
        projections: [(inputDim: Int, outputDim: Int)]
    ) throws(BasaltError) -> AdapterMethod {
        try validate(prefix: "adapter")
        let valid = try Self.validatedProjections(projections)
        let budget = parameterCount(projections: valid)
        let perRankCost = max(1, valid.reduce(0) { $0 + $1.inputDim + $1.outputDim })
        let matchedRank = min(Self.allowedRanks.upperBound, max(1, (budget + perRankCost / 2) / perRankCost))
        let candidate = AdapterMethod.lora(rank: matchedRank, scale: targetScale ?? scale)
        try candidate.validate(prefix: "adapter")
        return candidate
    }

    public func matchingBudget(
        to family: AdapterFamily,
        projections: [(inputDim: Int, outputDim: Int)]
    ) throws(BasaltError) -> AdapterMethod {
        switch family {
        case .lora(let targetScale):
            return try matchingLoRA(scale: targetScale, projections: projections)
        case .dora(let targetScale):
            return try matchingDoRA(scale: targetScale, projections: projections)
        case .qalora(let groupSize, let targetScale):
            return try matchingQALoRA(groupSize: groupSize, scale: targetScale, projections: projections)
        case .adalora(let targetAverageRank, let targetScale):
            return try matchingAdaLoRA(targetAverageRank: targetAverageRank, scale: targetScale, projections: projections)
        case .phm(let hypercomplexDim, let sharedBasis, let targetScale):
            return try matchingPHM(hypercomplexDim: hypercomplexDim, sharedBasis: sharedBasis, scale: targetScale, projections: projections)
        case .oft(let parameterization, let blockShared):
            return try matchingOFT(parameterization: parameterization, blockShared: blockShared, projections: projections)
        case .moeLoRA(let numExperts, let topK, let sharedA, let targetScale, let loadBalanceWeight):
            let template = MoELoRAConfig(
                rank: 1,
                numExperts: numExperts,
                topK: topK,
                sharedA: sharedA,
                scale: targetScale,
                loadBalanceWeight: loadBalanceWeight
            )
            return try matchingMoELoRA(template: template, projections: projections)
        case .ia3:
            return try matchingIA3(projections: projections)
        case .softPrompt(let variant, let reparamHiddenDim):
            return try matchingSoftPrompt(variant: variant, reparamHiddenDim: reparamHiddenDim, projections: projections)
        case .bottleneck(let variant, let scaling):
            return try matchingBottleneck(variant: variant, scaling: scaling, projections: projections)
        }
    }

    public func matchingBudget(
        to family: AdapterFamily,
        inputDim: Int,
        outputDim: Int,
        layerCount: Int = 1
    ) throws(BasaltError) -> AdapterMethod {
        guard layerCount > 0 else {
            throw .invalidRequestStructure(details: "adapter: layerCount (\(layerCount)) must be positive")
        }
        let projections = Array(repeating: (inputDim: inputDim, outputDim: outputDim), count: layerCount)
        return try matchingBudget(to: family, projections: projections)
    }

    static func validatedProjections(
        _ projections: [(inputDim: Int, outputDim: Int)]
    ) throws(BasaltError) -> [(inputDim: Int, outputDim: Int)] {
        guard !projections.isEmpty, projections.allSatisfy({ $0.inputDim > 0 && $0.outputDim > 0 }) else {
            throw .invalidRequestStructure(details: "adapter: projections must be non-empty with positive dimensions")
        }
        return projections
    }
}

extension AdapterMethod {
    public func matchingDoRA(
        scale targetScale: Float? = nil,
        projections: [(inputDim: Int, outputDim: Int)]
    ) throws(BasaltError) -> AdapterMethod {
        try validate(prefix: "adapter")
        let valid = try Self.validatedProjections(projections)
        let budget = parameterCount(projections: valid)
        let magnitudeCost = valid.reduce(0) { $0 + $1.outputDim }
        let perRankCost = max(1, valid.reduce(0) { $0 + $1.inputDim + $1.outputDim })
        let remaining = max(0, budget - magnitudeCost)
        let matchedRank = min(Self.allowedRanks.upperBound, max(1, (remaining + perRankCost / 2) / perRankCost))
        let candidate = AdapterMethod.dora(rank: matchedRank, scale: targetScale ?? scale)
        try candidate.validate(prefix: "adapter")
        return candidate
    }

    public func matchingQALoRA(
        groupSize: Int = 64,
        scale targetScale: Float? = nil,
        projections: [(inputDim: Int, outputDim: Int)]
    ) throws(BasaltError) -> AdapterMethod {
        try validate(prefix: "adapter")
        let valid = try Self.validatedProjections(projections)
        let budget = parameterCount(projections: valid)
        let perRankCost = max(1, valid.reduce(0) { $0 + ($1.inputDim / max(1, groupSize)) + $1.outputDim })
        let matchedRank = min(Self.allowedRanks.upperBound, max(1, (budget + perRankCost / 2) / perRankCost))
        let candidate = AdapterMethod.qalora(rank: matchedRank, groupSize: groupSize, scale: targetScale ?? scale)
        for proj in valid {
            try candidate.validate(inputDim: proj.inputDim, outputDim: proj.outputDim, prefix: "adapter")
        }
        return candidate
    }

    public func matchingAdaLoRA(
        targetAverageRank: Int,
        scale targetScale: Float? = nil,
        projections: [(inputDim: Int, outputDim: Int)]
    ) throws(BasaltError) -> AdapterMethod {
        try validate(prefix: "adapter")
        let valid = try Self.validatedProjections(projections)
        let budget = parameterCount(projections: valid)
        let perRankCost = max(1, valid.reduce(0) { $0 + $1.inputDim + $1.outputDim + 1 })
        let lowerBound = max(1, targetAverageRank)
        let matchedInitRank = min(Self.allowedRanks.upperBound, max(lowerBound, (budget + perRankCost / 2) / perRankCost))
        let candidate = AdapterMethod.adalora(
            initRank: matchedInitRank,
            targetAverageRank: targetAverageRank,
            scale: targetScale ?? scale
        )
        try candidate.validate(prefix: "adapter")
        return candidate
    }
}
