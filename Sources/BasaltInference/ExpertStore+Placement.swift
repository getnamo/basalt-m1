import Foundation
import BasaltCore

extension ExpertStore {
    func enablePlacement(decay: Double, swapsPerStep: Int, profile: ExpertRoutingProfile?) -> Int {
        let counts = ExpertRoutingCounts(layers: groups.map(\.layer), experts: groups.map { layouts[$0.entry].numExperts }, decay: decay)
        placement = ExpertPlacement(counts: counts, swapsPerStep: swapsPerStep)
        guard let profile else { return 0 }
        placement?.counts.seed(from: profile)
        placement?.stats.profileLoaded = true
        let warmed = prewarm()
        placement?.stats.profileWarmed = warmed
        if warmed > 0 { skipsNextWarmStart = true }
        return warmed
    }

    func placementProfile(key: ExpertProfileKey) -> ExpertRoutingProfile? {
        placement?.counts.profile(key: key)
    }

    var placementStats: ExpertPlacementStats? {
        placementStats(profileSaved: false)
    }

    func placementStats(profileSaved: Bool) -> ExpertPlacementStats? {
        placement?.stats.reported(hitRate: stats.hitRate, profileSaved: profileSaved)
    }

    func observeDecode(group: Int, routed: [Int]) {
        guard placement != nil else { return }
        if group == 0 { promoteBetweenSteps(pinned: Set(routed)) }
        placement?.counts.record(group: group, routed)
    }

    private func prewarm() -> Int {
        guard let counts = placement?.counts else { return 0 }
        var loadRequests: [ExpertReader.Request] = []
        var warmed = 0
        for state in groups {
            let ranked = counts.ranked(group: state.group)
            guard !ranked.isEmpty else { continue }
            for member in state.modules {
                let placed = modules[member].table.warm(ranked)
                loadRequests += requests(module: member, placed.loads)
                warmed += placed.loads.count
                stats.evictions += placed.evictions
            }
        }
        ExpertReader.read(loadRequests)
        stats.warmed += warmed
        return warmed
    }

    func prewarmSequential() -> Int {
        var loadRequests: [ExpertReader.Request] = []
        var warmed = 0
        for state in groups {
            let cap = modules[state.entry].table.capacity
            let numExperts = layouts[state.entry].numExperts
            guard cap > 0, numExperts > 0, modules[state.entry].table.residents.isEmpty else { continue }
            if let arena = state.arena { loadRequests += arena.warm(self, ranked: nil) }
            let ranked = Array(0 ..< min(cap, numExperts))
            for member in state.modules {
                let loads = modules[member].table.fillEmpty(ranked)
                guard !loads.isEmpty else { continue }
                loadRequests += requests(module: member, loads)
                warmed += loads.count
            }
        }
        guard !loadRequests.isEmpty else { return 0 }
        ExpertReader.read(loadRequests)
        resetStats()
        return warmed
    }

    private func promoteBetweenSteps(pinned: Set<Int>) {
        placement?.counts.advance()
        self.placement?.stats.steps += 1
        guard let placement, placement.swapsPerStep > 0 else { return }
        let resident = groups.map { modules[$0.entry].table.residents }
        let swaps = placement.counts.swaps(resident: resident, pinned: [pinned], limit: placement.swapsPerStep)
        var batches = [[ExpertReader.Request]](repeating: [], count: groups.count)
        var done = 0
        for swap in swaps {
            groups[swap.group].inFlight.take()?.finish()
            let before = batches[swap.group].count
            for member in groups[swap.group].modules {
                guard let load = modules[member].table.replace(swap.evict, with: swap.promote) else { continue }
                batches[swap.group] += requests(module: member, [load])
                stats.evictions += 1
            }
            if batches[swap.group].count > before { done += 1 }
        }
        for (group, batch) in batches.enumerated() where !batch.isEmpty {
            groups[group].inFlight = ExpertReader.InFlight(batch)
        }
        self.placement?.stats.swaps += done
    }
}
