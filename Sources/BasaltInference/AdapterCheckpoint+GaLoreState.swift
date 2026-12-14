import BasaltCore
import Foundation

extension AdapterCheckpoint {
    static func galoreMismatch(
        optimizer: [String: [Int]],
        trainable: [String: [Int]],
        config: GaLoreConfig
    ) -> String? {
        var matrixTrainable: [String: [Int]] = [:]
        var fallbackTrainable: [String: [Int]] = [:]
        for (key, shape) in trainable {
            if GaLoreMath.isEligible(shape: shape, config: config) {
                matrixTrainable[key] = shape
            } else {
                fallbackTrainable[key] = shape
            }
        }
        let galoreState = optimizer.filter { $0.key.hasPrefix("states.0.") }
        let fallbackState = optimizer.filter { $0.key.hasPrefix("states.1.") }
        let message = "its optimizer state does not match GaLore/AdamW buffers for each weight"
        guard galoreState.count + fallbackState.count == optimizer.count else { return message }
        var matchedKeys = 0
        for (key, shape) in matrixTrainable {
            guard let count = validateGaLoreEntry(
                key: key,
                shape: shape,
                galoreState: galoreState,
                config: config
            ) else {
                return message
            }
            matchedKeys += count
        }
        guard matchedKeys == galoreState.count else { return message }
        if fallbackTrainable.isEmpty {
            return fallbackState.isEmpty ? nil : message
        }
        return adamMismatch(optimizer: fallbackState, trainable: fallbackTrainable, prefix: "states.1.") == nil
            ? nil
            : message
    }

    private static func validateGaLoreEntry(
        key: String,
        shape: [Int],
        galoreState: [String: [Int]],
        config: GaLoreConfig
    ) -> Int? {
        let prefix = "states.0.\(key)."
        let entries = galoreState.filter { $0.key.hasPrefix(prefix) }
        var suffixes: [String: [Int]] = [:]
        for (fullKey, value) in entries {
            suffixes[String(fullKey.dropFirst(prefix.count))] = value
        }
        guard let stepShape = suffixes["step"], stepShape.reduce(1, *) == 1,
              suffixes["dims"] == [3],
              let mData = suffixes["m_data"],
              let vData = suffixes["v_data"],
              mData == vData else {
            return nil
        }
        guard momentsValid(suffixes: suffixes, shape: shape, mData: mData, config: config),
              projectorValid(suffixes: suffixes, shape: shape, config: config) else {
            return nil
        }
        return entries.count
    }

    private static func momentsValid(
        suffixes: [String: [Int]],
        shape: [Int],
        mData: [Int],
        config: GaLoreConfig
    ) -> Bool {
        let isQuant8 = config.stateBits == 8
        if isQuant8 {
            guard let mScales = suffixes["m_scales"],
                  let vScales = suffixes["v_scales"],
                  let mGlobal = suffixes["m_global"],
                  let vGlobal = suffixes["v_global"],
                  mScales == vScales,
                  mGlobal.reduce(1, *) == 1,
                  vGlobal.reduce(1, *) == 1 else {
                return false
            }
        } else if suffixes["m_scales"] != nil || suffixes["m_global"] != nil
            || suffixes["v_scales"] != nil || suffixes["v_global"] != nil {
            return false
        }
        guard !config.adaptiveRank else { return mData.count == 2 }
        let canonical = GaLoreMath.canonicalShape(rows: shape[0], cols: shape[1])
        let rEff = min(config.rank, canonical.mEff)
        if !isQuant8 {
            return mData == [rEff, canonical.nEff]
        }
        let numGroups = (rEff * canonical.nEff + GaLoreConfig.momentQuantGroupSize - 1)
            / GaLoreConfig.momentQuantGroupSize
        return mData == [numGroups, GaLoreConfig.momentQuantGroupSize]
            && suffixes["m_scales"] == [numGroups, 1]
    }

    private static func projectorValid(
        suffixes: [String: [Int]],
        shape: [Int],
        config: GaLoreConfig
    ) -> Bool {
        guard let pWq = suffixes["p_wq"] else {
            return suffixes["p_scales"] == nil && suffixes["p_biases"] == nil
        }
        guard (suffixes["p_scales"] != nil) == (suffixes["p_biases"] != nil) else { return false }
        guard !config.adaptiveRank else { return pWq.count == 2 }
        let canonical = GaLoreMath.canonicalShape(rows: shape[0], cols: shape[1])
        let rEff = min(config.rank, canonical.mEff)
        if GaLoreMath.isProjectorPackedQuantized(
            mEff: canonical.mEff,
            rEff: rEff,
            bits: config.projectorBits
        ) {
            return pWq.count == 2 && suffixes["p_scales"] != nil && suffixes["p_biases"] != nil
        }
        return pWq == [canonical.mEff, rEff]
            && suffixes["p_scales"] == nil
            && suffixes["p_biases"] == nil
    }
}
