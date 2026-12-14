import Foundation
import MLXLMCommon
import BasaltCore

extension MLXInferenceEngine {
    func startExpertPlacement(_ container: ModelContainer, directory: URL, epoch: ModelEpoch) async {
        guard let settings = configuration.expertPlacement else {
            await prewarmSequentialSlots(container, epoch: epoch)
            return
        }
        let key = ExpertProfileKey(modelDirectory: directory, config: ModelCache.config(at: directory))
        let url = settings.profileURL(modelDirectory: directory, key: key)
        let profile = loadExpertProfile(url, key: key)
        let started = ContinuousClock.now
        let warmed = await container.performEvaluating(nonSendable: ()) { context, _ in
            guard let store = ExpertStreamingLoader.store(in: context.model) else { return Int?.none }
            let fromProfile = store.enablePlacement(
                decay: settings.decay, swapsPerStep: settings.swapsPerStep, profile: profile)
            return fromProfile > 0 ? fromProfile : store.prewarmSequential()
        }
        guard epoch == modelEpoch else { return }
        guard let warmed else {
            logger.info("--expert-profile: \(directory.lastPathComponent) loads resident, so there is no expert cache to place")
            return
        }
        if profile != nil {
            logger.info(String(
                format: "--expert-profile: pre-warmed %d expert slots in hot order from %@ in %.2f s",
                warmed, url.path, (ContinuousClock.now - started).inSeconds))
        } else if warmed > 0 {
            logger.info(String(
                format: "Expert streaming: pre-warmed %d expert slots sequentially in %.2f s",
                warmed, (ContinuousClock.now - started).inSeconds))
        }
        if let previous = expertProfiles.keeper {
            expertProfiles.keeper = nil
            await withTaskCancellationShield { _ = await previous.finish() }
            guard epoch == modelEpoch else { return }
        }
        expertProfiles.saved = false
        let keeper = ExpertProfileKeeper(url: url, interval: settings.saveInterval) { [container] in
            await container.performEvaluating(nonSendable: ()) { context, _ in
                ExpertStreamingLoader.store(in: context.model)?.placementProfile(key: key)
            }
        }
        expertProfiles.keeper = keeper
        await keeper.start()
        guard epoch == modelEpoch else {
            if expertProfiles.keeper === keeper { expertProfiles.keeper = nil }
            await withTaskCancellationShield { _ = await keeper.finish() }
            return
        }
    }

    public func persistExpertProfile() async {
        guard let keeper = expertProfiles.keeper else { return }
        let epoch = modelEpoch
        expertProfiles.keeper = nil
        let saved = await withTaskCancellationShield { await keeper.finish() }
        guard saved else { return }
        if epoch == modelEpoch { expertProfiles.saved = true }
        logger.info("--expert-profile: saved the routing profile to \(keeper.url.path)")
    }

    private func loadExpertProfile(_ url: URL, key: ExpertProfileKey) -> ExpertRoutingProfile? {
        switch ExpertProfileFile.load(url, key: key) {
        case .missing:
            logger.info("--expert-profile: no profile at \(url.path) yet; the expert cache starts cold and the profile is written on drain")
            return nil
        case .refused(let reason):
            logger.warn("--expert-profile: ignoring \(url.path): \(reason)")
            return nil
        case .loaded(let profile):
            return profile
        }
    }

    private func prewarmSequentialSlots(_ container: ModelContainer, epoch: ModelEpoch) async {
        let started = ContinuousClock.now
        let warmed = await container.performEvaluating(nonSendable: ()) { context, _ in
            ExpertStreamingLoader.store(in: context.model)?.prewarmSequential() ?? 0
        }
        guard epoch == modelEpoch, warmed > 0 else { return }
        logger.info(String(
            format: "Expert streaming: pre-warmed %d expert slots sequentially in %.2f s",
            warmed, (ContinuousClock.now - started).inSeconds))
    }
}
