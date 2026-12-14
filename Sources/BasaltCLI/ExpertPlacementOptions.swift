import ArgumentParser
import BasaltCore

struct ExpertPlacementOptions: ParsableArguments {
    @Option(
        name: [.customLong("expert-profile"), .customLong("dump-routing")],
        help: "With expert streaming: count router hits per (layer, expert) with a per-decode-step decay, promote the hottest non-resident experts between decode steps, and keep the counts in this JSON file (`auto`: basalt-expert-profile-<revision>-<quantization>.json beside the model's Hugging Face cache entry, outside the verified snapshot, or beside a local model folder). A profile saved for the same model, revision and quantization pre-warms the expert cache in hot order before the first token; any other is ignored with a warning (#957)"
    )
    var profile: String?

    @Option(
        name: [.customLong("expert-profile-save-minutes"), .customLong("expert-profile-save-every")],
        help: "With --expert-profile: minutes between profile saves (default 10); the profile is also saved on unload and shutdown"
    )
    var saveMinutes: Double?

    @Option(
        name: .customLong("expert-swaps-per-step"),
        help: "With --expert-profile: most experts promoted into the cache between two decode steps (default 12; 0 counts and saves without promoting)"
    )
    var swapsPerStep: Int?

    @Option(
        name: .customLong("expert-count-decay"),
        help: "With --expert-profile: factor each routing count is multiplied by per decode step, in (0, 1] (default 0.97)"
    )
    var decay: Double?

    var settings: ExpertPlacementSettings? {
        profile.map {
            ExpertPlacementSettings(
                profile: $0, decay: decay ?? ExpertPlacementSettings.defaultDecay,
                swapsPerStep: swapsPerStep ?? ExpertPlacementSettings.defaultSwapsPerStep,
                saveInterval: saveMinutes.map { Duration.seconds($0 * 60) } ?? ExpertPlacementSettings.defaultSaveInterval)
        }
    }

    func validate() throws {
        guard let profile else {
            guard saveMinutes == nil, swapsPerStep == nil, decay == nil else {
                throw ValidationError("--expert-profile-save-minutes, --expert-profile-save-every, --expert-swaps-per-step and --expert-count-decay need --expert-profile")
            }
            return
        }
        guard profile.contains(where: { !$0.isWhitespace }) else {
            throw ValidationError("--expert-profile needs a path or auto")
        }
        if let saveMinutes, !(saveMinutes > 0 && saveMinutes.isFinite) {
            throw ValidationError("--expert-profile-save-minutes must be positive, got \(saveMinutes)")
        }
        if let swapsPerStep, !(0 ... 4096).contains(swapsPerStep) {
            throw ValidationError("--expert-swaps-per-step must be in [0, 4096], got \(swapsPerStep)")
        }
        if let decay, !(decay > 0 && decay <= 1) {
            throw ValidationError("--expert-count-decay must be in (0, 1], got \(decay)")
        }
    }
}
