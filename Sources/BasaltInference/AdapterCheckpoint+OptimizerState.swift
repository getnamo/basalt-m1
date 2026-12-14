import BasaltCore
import Foundation

extension AdapterCheckpoint {
    static func mismatch(
        weights: [String: [Int]],
        optimizer: [String: [Int]],
        trainable: [String: [Int]],
        kind: TrainingOptimizerKind = .adamw,
        soapMaxPrecondDim: Int = TrainingOptimizerOptions.defaultSOAPMaxPrecondDim,
        loraPlusRatio: Float = LoRAPlusMath.defaultRatio
    ) -> String? {
        var options = TrainingOptimizerOptions(kind: kind)
        options.soapMaxPrecondDim = soapMaxPrecondDim
        options.loraPlusRatio = loraPlusRatio
        return mismatch(weights: weights, optimizer: optimizer, trainable: trainable, options: options)
    }

    static func mismatch(
        weights: [String: [Int]],
        optimizer: [String: [Int]],
        trainable: [String: [Int]],
        options: TrainingOptimizerOptions
    ) -> String? {
        guard weights == trainable else {
            let foreign = Set(weights.keys).subtracting(trainable.keys).sorted().prefix(3)
            let kindLabel = trainable.keys.contains { $0.hasSuffix(".weight") } ? "trainable weights" : "LoRA weights"
            return foreign.isEmpty
                ? "its weights miss keys or have other shapes"
                : "it holds keys that are not \(kindLabel) of this run: \(foreign.joined(separator: ", "))"
        }
        guard !optimizer.isEmpty else { return nil }
        if optimizer.keys.contains(where: { $0.hasPrefix("states.2.") }) {
            return nil
        }
        let ratio = options.loraPlusRatio
        if ratio != LoRAPlusMath.defaultRatio, ratio.isFinite, ratio > 0 {
            return loraPlusMismatch(optimizer: optimizer, trainable: trainable, options: options)
        }
        return singleOptimizerMismatch(optimizer: optimizer, trainable: trainable, options: options)
    }

    private static func loraPlusMismatch(
        optimizer: [String: [Int]],
        trainable: [String: [Int]],
        options: TrainingOptimizerOptions
    ) -> String? {
        let fastPrefix = "states.0."
        let slowPrefix = "states.1."
        var fastState: [String: [Int]] = [:]
        var slowState: [String: [Int]] = [:]
        for (key, shape) in optimizer {
            if key.hasPrefix(fastPrefix) {
                fastState[String(key.dropFirst(fastPrefix.count))] = shape
            } else if key.hasPrefix(slowPrefix) {
                slowState[String(key.dropFirst(slowPrefix.count))] = shape
            } else {
                return "its LoRA+ optimizer state must partition under states.0.* and states.1.*"
            }
        }
        let fastTrainable = trainable.filter { LoRAPlusMath.isFastGroupParameter(key: $0.key) }
        let slowTrainable = trainable.filter { !LoRAPlusMath.isFastGroupParameter(key: $0.key) }
        if let fastProblem = partitionMismatch(state: fastState, trainable: fastTrainable, options: options) {
            return fastProblem
        }
        return partitionMismatch(state: slowState, trainable: slowTrainable, options: options)
    }

    private static func partitionMismatch(
        state: [String: [Int]],
        trainable: [String: [Int]],
        options: TrainingOptimizerOptions
    ) -> String? {
        if trainable.isEmpty {
            return state.isEmpty ? nil : "its LoRA+ optimizer state has entries for an empty parameter partition"
        }
        return singleOptimizerMismatch(optimizer: state, trainable: trainable, options: options)
    }
}

extension AdapterCheckpoint {
    private static func singleOptimizerMismatch(
        optimizer: [String: [Int]],
        trainable: [String: [Int]],
        options: TrainingOptimizerOptions
    ) -> String? {
        switch options.kind {
        case .adamw:
            adamMismatch(optimizer: optimizer, trainable: trainable, prefix: "")
        case .muon, .muonclip:
            muonMismatch(optimizer: optimizer, trainable: trainable)
        case .soap:
            soapMismatch(optimizer: optimizer, trainable: trainable, maxPrecondDim: options.soapMaxPrecondDim)
        case .galore, .qgalore:
            galoreMismatch(optimizer: optimizer, trainable: trainable, config: options.effectiveGaLoreConfig)
        }
    }

    static func adamMismatch(
        optimizer: [String: [Int]],
        trainable: [String: [Int]],
        prefix: String
    ) -> String? {
        let moments = Dictionary(uniqueKeysWithValues: trainable.flatMap { key, shape in
            [("\(prefix)\(key).m", shape), ("\(prefix)\(key).v", shape)]
        })
        let steps = optimizer.filter { $0.key.hasSuffix(".step") }
        let expectedSteps = Set(trainable.keys.map { "\(prefix)\($0).step" })
        guard optimizer.filter({ !$0.key.hasSuffix(".step") }) == moments,
              Set(steps.keys) == expectedSteps,
              steps.values.allSatisfy({ $0.reduce(1, *) == 1 }) else {
            return "its optimizer state is not Adam's m, v and step for each weight"
        }
        return nil
    }

    private static func muonMismatch(optimizer: [String: [Int]], trainable: [String: [Int]]) -> String? {
        var expectedMatrix: [String: [Int]] = [:]
        var fallbackTrainable: [String: [Int]] = [:]
        for (key, shape) in trainable {
            if TrainingOptimizerFactory.isMatrixShape(shape) {
                expectedMatrix["states.0.\(key)"] = shape
            } else {
                fallbackTrainable[key] = shape
            }
        }
        let matrixState = optimizer.filter { $0.key.hasPrefix("states.0.") }
        let fallbackState = optimizer.filter { $0.key.hasPrefix("states.1.") }
        let message = "its optimizer state does not match Muon/AdamW buffers for each weight"
        guard matrixState.count + fallbackState.count == optimizer.count, matrixState == expectedMatrix else {
            return message
        }
        if fallbackTrainable.isEmpty {
            return fallbackState.isEmpty ? nil : message
        }
        return adamMismatch(optimizer: fallbackState, trainable: fallbackTrainable, prefix: "states.1.") == nil ? nil : message
    }

    private static func soapMismatch(
        optimizer: [String: [Int]],
        trainable: [String: [Int]],
        maxPrecondDim: Int
    ) -> String? {
        var expectedSOAP: [String: [Int]] = [:]
        var expectedSteps: Set<String> = []
        var fallbackTrainable: [String: [Int]] = [:]
        for (key, shape) in trainable {
            if MatrixOptimizerMath.isSOAPEligible(shape: shape, maxPrecondDim: maxPrecondDim) {
                let plan = MatrixOptimizerMath.soapAxisPlan(rows: shape[0], cols: shape[1], maxPrecondDim: maxPrecondDim)
                expectedSOAP["states.0.\(key).m"] = shape
                expectedSOAP["states.0.\(key).v"] = shape
                expectedSteps.insert("states.0.\(key).step")
                if plan.useLeft {
                    expectedSOAP["states.0.\(key).l"] = [shape[0], shape[0]]
                    expectedSOAP["states.0.\(key).qL"] = [shape[0], shape[0]]
                }
                if plan.useRight {
                    expectedSOAP["states.0.\(key).r"] = [shape[1], shape[1]]
                    expectedSOAP["states.0.\(key).qR"] = [shape[1], shape[1]]
                }
            } else {
                fallbackTrainable[key] = shape
            }
        }
        let soapState = optimizer.filter { $0.key.hasPrefix("states.0.") }
        let fallbackState = optimizer.filter { $0.key.hasPrefix("states.1.") }
        let message = "its optimizer state does not match SOAP/AdamW buffers for each weight"
        guard soapState.count + fallbackState.count == optimizer.count else { return message }
        let soapSteps = soapState.filter { $0.key.hasSuffix(".step") }
        guard soapState.filter({ !$0.key.hasSuffix(".step") }) == expectedSOAP,
              Set(soapSteps.keys) == expectedSteps,
              soapSteps.values.allSatisfy({ $0.reduce(1, *) == 1 }) else { return message }
        if fallbackTrainable.isEmpty {
            return fallbackState.isEmpty ? nil : message
        }
        return adamMismatch(optimizer: fallbackState, trainable: fallbackTrainable, prefix: "states.1.") == nil ? nil : message
    }
}
