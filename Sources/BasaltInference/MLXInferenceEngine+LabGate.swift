import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

extension MLXInferenceEngine {
    static let gateTokens = 32
    static let targetTokens = 16

    public func gate(_ request: GateRequest) async throws(BasaltError) -> GateReport {
        guard let container else { throw .inferenceHardwareFailure(reason: "MLX engine not initialized — call load() first") }
        try Self.validate(request)
        let live = modelFacts.deltas.filter { !$0.value.slice.isEmpty || $0.value.pack != nil || !$0.value.baseTensors.isEmpty }
        let family = (modelDescription.isEmpty ? nil : URL(fileURLWithPath: modelDescription)).flatMap(ModelCache.config(at:))?["model_type"] as? String
        return try await Self.labRun(container, "the quality gate") { context in try Self.gate(request, context: context, live: live, family: family) }
    }

    public func applyAdapter(_ source: AdapterSource, gate request: GateRequest?) async throws(BasaltError) -> AdapterVerdict {
        guard let container else { throw .inferenceHardwareFailure(reason: "MLX engine not initialized — call load() first") }
        if let request { try Self.validate(request) }
        let key = Self.describe(source)
        try checkAdapterSlotAvailable(key)
        let epoch = modelEpoch
        let rankOne = rankOneRecord(for: source, gate: request)
        record(.learned(epoch) { $0.deltas[key] = AppliedDelta() })
        let attached: (modules: [String], baseTensors: [SavedBaseTensor])
        let allowExperimentalWSC = configuration.experimentalWSCAdapter
        do throws(BasaltError) {
            attached = try await Self.labRun(container, "the adapter") { context in
                try Self.attachAdapterDelta(source, to: context.model, allowExperimentalWSC: allowExperimentalWSC)
            }
        } catch {
            record(.learned(epoch) { $0.deltas[key] = nil })
            throw error
        }
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceHardwareFailure(reason: "the model was replaced while the adapter was applied; nothing is applied")
        }
        let info = register(nil, description: key, lifetime: request == nil ? OverlayRegistry.defaultLifetime : nil)
        weightsChanged { $0.deltas[key] = AppliedDelta(info: info, modules: attached.modules, baseTensors: attached.baseTensors, rankOne: rankOne) }
        scheduleUndo(of: info)
        guard let request else { return AdapterVerdict(overlay: info, report: nil) }
        return try await verdict(on: info, key: key, request)
    }

    private func checkAdapterSlotAvailable(_ key: String) throws(BasaltError) {
        guard modelFacts.deltas[key] == nil else {
            throw .invalidRequestStructure(details: "adapter_apply: \(key) is already applied; undo it first")
        }
        guard !modelFacts.deltas.values.contains(where: { $0.pack != nil }) else {
            throw .invalidRequestStructure(details: "adapter_apply: cannot apply an adapter while a tensor_pack overlay is active; undo the pack first")
        }
    }

    private func verdict(on info: OverlayInfo, key: String, _ request: GateRequest) async throws(BasaltError) -> AdapterVerdict {
        let report: GateReport
        do throws(BasaltError) {
            report = try await gate(request)
        } catch {
            try? await undo(info.id)
            throw error
        }
        guard modelFacts.deltas[key]?.info?.id == info.id else {
            throw .inferenceError("the adapter was undone or the model replaced while the gate ran; nothing is kept")
        }
        guard report.passed else {
            try await undo(info.id)
            return AdapterVerdict(overlay: nil, report: report)
        }
        return AdapterVerdict(overlay: info, report: report)
    }

    static func validate(_ request: GateRequest) throws(BasaltError) {
        guard request.maxKL.isFinite, request.maxKL >= 0, request.maxPerplexityRise.isFinite, request.maxPerplexityRise >= 0 else {
            throw .invalidRequestStructure(details: "gate: maxKL and maxPerplexityRise must be finite and at least 0")
        }
        guard request.target.allSatisfy({ !$0.expected.isEmpty }) else {
            throw .invalidRequestStructure(details: "gate: every target needs a non-empty expected answer")
        }
    }

    static func describe(_ source: AdapterSource) -> String {
        switch source {
        case .directory(let path): "adapter \(path)"
        case .rankOne(let module, _, _, let scale): "rank-1 adapter on \(module) × \(scale)"
        }
    }
}

extension MLXInferenceEngine {
    static func gateCompare(
        _ request: GateRequest,
        baseline: any LanguageModel,
        edited: any LanguageModel,
        tokenizer: any MLXLMCommon.Tokenizer,
        stopTokenIds: Set<Int>,
        family: String? = nil
    ) throws -> GateReport {
        let pristine = try ModelProbe.facts(model: baseline, tokenizer: tokenizer, stopTokenIds: stopTokenIds)
        let current = try ModelProbe.facts(model: edited, tokenizer: tokenizer, stopTokenIds: stopTokenIds)
        let rowSpec = CompareRowEvalSpec(
            maxTokens: gateTokens,
            stops: stopTokenIds,
            decode: { tokens in tokenizer.decode(tokenIds: tokens.filter { !stopTokenIds.contains($0) }, skipSpecialTokens: true) }
        )
        let rows = try request.heldOut.map { prompt in
            let ids = ModelProbe.encoded(prompt, tokenizer)
            return try compareModelsRow(prompt: prompt, ids: ids, baseline: baseline, edited: edited, rowSpec: rowSpec)
        }
        let targets = try request.target.map { target in
            let answer = try ModelProbe.known(target.prompt, expected: target.expected.lowercased(), model: edited, tokenizer: tokenizer, tokens: targetTokens)
            let hit: Float = ModelProbe.answer(answer) == nil ? 1 : 0
            return GateCheck(
                name: "target \(target.prompt) -> \(target.expected)",
                passed: hit == 1,
                value: hit,
                limit: 1,
                satisfaction: Double(hit)
            )
        }
        let checks = probeChecks(current, pristine: pristine, family: family, rise: request.maxPerplexityRise)
            + heldOutChecks(rows, request)
            + targets
        let sanitizedRows = rows.map(finite)
        return GateReport(checks: checks, compare: sanitizedRows.isEmpty ? nil : CompareReport(rows: sanitizedRows))
    }

    struct CompareRowEvalSpec {
        let maxTokens: Int
        let stops: Set<Int>
        let decode: ([Int]) -> String
    }

    static func compareModelsRow(
        prompt: String,
        ids: [Int],
        baseline: any LanguageModel,
        edited: any LanguageModel,
        rowSpec: CompareRowEvalSpec
    ) throws -> CompareRow {
        guard !ids.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "an empty prompt has no next token to compare")
        }
        let baseTokens = try greedy(ids, model: baseline, probe: nil, maxTokens: rowSpec.maxTokens, stops: rowSpec.stops)
        let baseLogP = try logProbabilities(ids + baseTokens, from: ids.count - 1, model: baseline, probe: nil)
        let editedTokens = try greedy(ids, model: edited, probe: nil, maxTokens: rowSpec.maxTokens, stops: rowSpec.stops)
        let editedLogP = try logProbabilities(ids + baseTokens, from: ids.count - 1, model: edited, probe: nil)
        let (kl, meanFR, maxFR) = LogitDrift.tensors(logP: baseLogP, logQ: editedLogP)
        let targets = MLXArray(baseTokens)[0..., .newAxis]
        let basePerplexity = exp(-takeAlong(baseLogP, targets, axis: -1).mean())
        let editedPerplexity = exp(-takeAlong(editedLogP, targets, axis: -1).mean())
        eval(kl, meanFR, maxFR, basePerplexity, editedPerplexity)
        var row = CompareRow(
            prompt: prompt,
            baselineText: rowSpec.decode(baseTokens),
            overlayText: rowSpec.decode(editedTokens),
            klDivergence: kl.item(Float.self),
            baselinePerplexity: basePerplexity.item(Float.self),
            overlayPerplexity: editedPerplexity.item(Float.self)
        )
        row.fisherRaoDistance = meanFR.item(Float.self)
        row.maxFisherRaoDistance = maxFR.item(Float.self)
        return row
    }

    static func gate(_ request: GateRequest, context: ModelContext, live: [String: AppliedDelta], family: String?) throws -> GateReport {
        let pristine = try lifted(live, in: context.model) { try ModelProbe.facts(context) }
        let current = try ModelProbe.facts(context)
        let rows = try request.heldOut.map { try compareRow($0, context: context, maxTokens: gateTokens, pristine: live) { nil } }
        let targets = try request.target.map { target in
            let answer = try ModelProbe.known(target.prompt, expected: target.expected.lowercased(), context: context, tokens: targetTokens)
            let hit: Float = ModelProbe.answer(answer) == nil ? 1 : 0
            return GateCheck(
                name: "target \(target.prompt) -> \(target.expected)",
                passed: hit == 1,
                value: hit,
                limit: 1,
                satisfaction: Double(hit)
            )
        }
        let checks = probeChecks(current, pristine: pristine, family: family, rise: request.maxPerplexityRise) + heldOutChecks(rows, request) + targets
        let sanitizedRows = rows.map(finite)
        return GateReport(checks: checks, compare: sanitizedRows.isEmpty ? nil : CompareReport(rows: sanitizedRows))
    }

    static func probeChecks(_ current: ModelProbe.Facts, pristine: ModelProbe.Facts, family: String?, rise: Float) -> [GateCheck] {
        let ceiling = ModelProbe.perplexityCeiling(family: family)
        let limit = pristine.perplexity.isFinite ? max(ceiling, pristine.perplexity * (1 + rise)) : ceiling
        let ideal = pristine.perplexity.isFinite ? min(Double(pristine.perplexity), Double(limit)) : 0.0
        let perplexitySatisfaction = ClauseMargin.upperCeiling(actual: Double(current.perplexity), limit: Double(limit), ideal: ideal)
        let perplexity = GateCheck(
            name: "probe perplexity",
            passed: current.perplexity <= limit,
            value: finite(current.perplexity),
            limit: limit,
            satisfaction: perplexitySatisfaction
        )
        let answers = zip(current.answers, pristine.answers).map { now, before in
            let held: Float = ModelProbe.answer(now) == nil ? 1 : 0
            let had: Float = ModelProbe.answer(before) == nil ? 1 : 0
            return GateCheck(
                name: "probe known answer \(now.expected)",
                passed: held >= had,
                value: held,
                limit: had,
                satisfaction: had <= 0 ? 1.0 : Double(held)
            )
        }
        return [perplexity] + answers
    }
}

extension MLXInferenceEngine {
    static func heldOutChecks(_ rows: [CompareRow], _ request: GateRequest) -> [GateCheck] {
        guard !rows.isEmpty else { return [] }
        let count = Float(rows.count)
        let kl = rows.map(\.klDivergence).reduce(0, +) / count
        let rise = rows.map { $0.overlayPerplexity / $0.baselinePerplexity - 1 }.reduce(0, +) / count
        let klSatisfaction = ClauseMargin.upperCeiling(actual: Double(kl), limit: Double(request.maxKL), ideal: 0.0)
        let riseSatisfaction = ClauseMargin.upperCeiling(actual: Double(rise), limit: Double(request.maxPerplexityRise), ideal: 0.0)
        return [
            GateCheck(
                name: "held-out mean KL",
                passed: kl <= request.maxKL,
                value: finite(kl),
                limit: request.maxKL,
                satisfaction: klSatisfaction
            ),
            GateCheck(
                name: "held-out perplexity rise",
                passed: rise <= request.maxPerplexityRise,
                value: finite(rise),
                limit: request.maxPerplexityRise,
                satisfaction: riseSatisfaction
            ),
        ]
    }

    static func finite(_ value: Float) -> Float { value.isFinite ? value : .greatestFiniteMagnitude }

    static func finite(_ row: CompareRow) -> CompareRow {
        var row = row
        row.klDivergence = finite(row.klDivergence)
        row.fisherRaoDistance = finite(row.fisherRaoDistance)
        row.maxFisherRaoDistance = finite(row.maxFisherRaoDistance)
        row.baselinePerplexity = finite(row.baselinePerplexity)
        row.overlayPerplexity = finite(row.overlayPerplexity)
        return row
    }

    static func lifted<T>(_ deltas: [String: AppliedDelta], in model: Module, _ body: () throws -> T) throws -> T {
        var restore: [String: AppliedDelta] = [:]
        model.setLoRAEnabled(false)
        model.invalidateCompiledTraces()
        defer {
            for (name, applied) in restore { try? Self.restore(applied, of: name, in: model) }
            model.setLoRAEnabled(true)
            model.invalidateCompiledTraces()
        }
        for (name, applied) in deltas { restore[name] = try swapped(applied, of: name, in: model) }
        return try body()
    }

    static func swapped(_ applied: AppliedDelta, of name: String, in model: Module) throws(BasaltError) -> AppliedDelta {
        if let pack = applied.pack {
            let (_, current) = try TensorPacker.linear(name, in: model)
            try pack.restore(in: model)
            return AppliedDelta(pack: PackedLayer(path: pack.path, layer: current))
        }
        if !applied.baseTensors.isEmpty {
            let current = snapshotBaseTensors(keys: applied.baseTensors.map(\.name), in: model)
            try restoreBaseTensors(applied.baseTensors, in: model)
            return AppliedDelta(baseTensors: current)
        }
        let tensor = try writableTensor(name, in: model)
        let indices: [any MLXArrayIndex] = applied.slice
        var current = applied
        current.original = tensor[indices].asType(.float32).asArray(Float.self)
        try restore(applied, of: name, in: model)
        return current
    }
}

extension MLXInferenceEngine {
    static func attachAdapterDelta(
        _ source: AdapterSource,
        to model: any LanguageModel,
        allowExperimentalWSC: Bool = false
    ) throws(BasaltError) -> (modules: [String], baseTensors: [SavedBaseTensor]) {
        switch source {
        case .rankOne(let module, let input, let output, let scale):
            return (try attachRankOne(module, input: input, output: output, scale: scale, to: model), [])
        case .directory(let path):
            let url = URL(fileURLWithPath: path)
            let saved = snapshotDirectoryBaseTensors(url, in: model)
            do {
                let modules = try attachDirectory(url, to: model, allowExperimentalWSC: allowExperimentalWSC)
                return (modules, saved)
            } catch {
                try? restoreBaseTensors(saved, in: model)
                throw error
            }
        }
    }

    static func snapshotDirectoryBaseTensors(_ directory: URL, in model: Module) -> [SavedBaseTensor] {
        var keys = Set<String>()
        for filename in ["adapters.safetensors", LongLoRAAdapterContainer.extraWeightsFile, FullRankDeltaAdapterContainer.deltasFile] {
            let fileURL = directory.appending(component: filename)
            guard FileManager.default.fileExists(atPath: fileURL.path),
                  let arrays = try? MLX.loadArrays(url: fileURL) else { continue }
            let allowed = QKClipController.allowedAdapterBaseKeys(in: model)
            if filename == LongLoRAAdapterContainer.extraWeightsFile || filename == FullRankDeltaAdapterContainer.deltasFile {
                keys.formUnion(arrays.keys)
            } else {
                keys.formUnion(arrays.keys.filter { allowed.contains($0) })
            }
        }
        return snapshotBaseTensors(keys: keys.sorted(), in: model)
    }

    static func attach(_ source: AdapterSource, to model: any LanguageModel) throws(BasaltError) -> [String] {
        switch source {
        case .directory(let path): try attachDirectory(URL(fileURLWithPath: path), to: model)
        case .rankOne(let module, let input, let output, let scale): try attachRankOne(module, input: input, output: output, scale: scale, to: model)
        }
    }

    static func attachRankOne(_ path: String, input: [Float], output: [Float], scale: Float, to model: any LanguageModel) throws(BasaltError) -> [String] {
        func refused(_ reason: String) -> BasaltError { .invalidRequestStructure(details: "adapter_apply on \(path): \(reason)") }
        guard let linear = model.namedModules().first(where: { $0.0 == path })?.1 as? Linear, restorable(linear) else {
            throw refused("not a plain Linear or QuantizedLinear layer without an adapter; model_tensors lists the layers (the tensor name without .weight)")
        }
        let (outputs, inputs) = linear.shape
        guard input.count == inputs, output.count == outputs else {
            throw refused("input needs \(inputs) values and output \(outputs), got \(input.count) and \(output.count)")
        }
        guard scale.isFinite, input.allSatisfy(\.isFinite), output.allSatisfy(\.isFinite) else { throw refused("input, output and scale must be finite") }
        let lora = withRandomState(MLXRandom.RandomState(seed: 0)) {
            LoRALinear.from(linear: linear, rank: 1, scale: scale)
        }
        lora.update(parameters: ModuleParameters.unflattened(["lora_a": MLXArray(input, [inputs, 1]), "lora_b": MLXArray(output, [1, outputs])]))
        try replace(path, with: lora, in: model)
        settle(model)
        return [path]
    }

    static func attachDirectory(
        _ directory: URL,
        to model: any LanguageModel,
        baseContext: PEFTBaseContext = PEFTBaseContext(),
        allowExperimentalWSC: Bool = false
    ) throws(BasaltError) -> [String] {
        try attachAnyAdapterDirectory(
            directory, to: model, baseContext: baseContext, allowExperimentalWSC: allowExperimentalWSC)
    }

    static func loraContainer(
        at directory: URL,
        for model: Module,
        baseContext: PEFTBaseContext = PEFTBaseContext(),
        _ refused: (String) -> BasaltError
    ) throws(BasaltError) -> LoRAContainer {
        if PEFTLoRAReader.isPEFT(directory) {
            do throws(PEFTLoRAReader.Refused) {
                return try PEFTLoRAReader.container(at: directory, for: model, baseContext: baseContext)
            } catch {
                throw refused(error.reason)
            }
        }
        do {
            return try LoRAContainer.from(directory: directory)
        } catch {
            throw refused("not an mlx-lm adapter directory (adapter_config.json and adapters.safetensors) nor a PEFT one (adapter_model.safetensors): \(briefly(error))")
        }
    }

    static func attachContainer(
        _ adapter: LoRAContainer,
        to model: any LanguageModel,
        _ refused: (String) -> BasaltError
    ) throws(BasaltError) -> [String] {
        guard model is LoRAModel else { throw refused("the \(type(of: model)) architecture takes no LoRA adapter") }
        guard loraModules(of: model).isEmpty else { throw refused("another adapter is applied; undo it first") }
        try checkShapes(adapter, in: model, refused)
        if ExtendedLoRAContainer.needsExtendedWrapper(in: model, adapter: adapter) {
            do {
                try ExtendedLoRAContainer.apply(
                    configuration: adapter.configuration,
                    parameters: adapter.parameters,
                    to: model
                )
            } catch {
                throw refused(briefly(error))
            }
            let modules = loraModules(of: model)
            guard !modules.isEmpty else { throw refused("it matches no linear layer of this model") }
            return modules
        }
        let plain = Dictionary(model.namedModules().map { ($0.0, restorable($0.1)) }, uniquingKeysWith: { first, _ in first })
        let loaded = Result { try model.load(adapter: adapter) }
        let modules = loraModules(of: model)
        if case .failure(let error) = loaded {
            try detach(modules, from: model)
            throw refused(briefly(error))
        }
        guard modules.allSatisfy({ plain[$0] == true }) else {
            try detach(modules, from: model)
            throw refused("it wraps a layer that is not a plain Linear or QuantizedLinear, which undo could not restore exactly")
        }
        guard !modules.isEmpty else { throw refused("it matches no linear layer of this model") }
        return modules
    }
}

extension MLXInferenceEngine {
    static func checkShapes(_ adapter: LoRAContainer, in model: Module, _ refused: (String) -> BasaltError) throws(BasaltError) {
        let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        let params = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        let allowedBase = QKClipController.allowedAdapterBaseKeys(in: model)
        let rank = adapter.configuration.loraParameters.rank
        let isPlainLoRA = adapter.configuration.fineTuneType == .lora
        for (key, value) in adapter.parameters.flattened() {
            let ownerPath = key.split(separator: ".").dropLast().joined(separator: ".")
            if key.hasSuffix(".lora_a") || key.hasSuffix(".lora_b") || key.hasSuffix(".m") {
                let allowed = (key.hasSuffix(".m") || !isPlainLoRA) ? Self.restorable : Self.restorableForLoRA
                guard let linear = modules[ownerPath] as? Linear, allowed(linear) else {
                    throw refused("\(key) belongs to no linear layer of this model")
                }
                let (outputs, inputs) = linear.shape
                let expected = key.hasSuffix(".lora_a") ? [inputs, rank] : key.hasSuffix(".lora_b") ? [rank, outputs] : [outputs]
                guard value.shape == expected else { throw refused("\(key) has shape \(value.shape), the layer needs \(expected)") }
            } else {
                guard allowedBase.contains(key), let existing = params[key], let owner = modules[ownerPath], !(owner is Quantized),
                      writableDeltaTypes.contains(existing.dtype) else {
                    throw refused("\(key) belongs to no linear layer of this model")
                }
                guard value.shape == existing.shape else {
                    throw refused("\(key) has shape \(value.shape), the layer needs \(existing.shape)")
                }
            }
        }
    }

    static func loraModules(of model: Module) -> [String] {
        model.namedModules().filter { $0.1 is LoRALayer }.map(\.0)
    }

    static func detach(_ paths: [String], from model: Module) throws(BasaltError) {
        for path in paths {
            guard let lora = resolveModule(at: path, in: model) as? LoRALayer else { continue }
            try replace(path, with: lora.reverted(), in: model)
        }
        settle(model)
    }

    static func resolveModule(at path: String, in root: Module) -> Module? {
        guard !path.isEmpty else { return root }
        var current: NestedItem<String, Module> = .value(root)
        for segment in path.split(separator: ".") {
            let key = String(segment)
            switch current {
            case .value(let module):
                guard let next = module.children()[key] else { return nil }
                current = next
            case .dictionary(let dict):
                guard let next = dict[key] else { return nil }
                current = next
            case .array(let items):
                guard let idx = Int(key), items.indices.contains(idx) else { return nil }
                current = items[idx]
            case .none:
                return nil
            }
        }
        guard case .value(let resolved) = current else { return nil }
        return resolved
    }

    static func replace(_ path: String, with module: Module, in model: Module) throws(BasaltError) {
        var parts = path.split(separator: ".").map(String.init)
        guard let key = parts.popLast(),
              let parent = resolveModule(at: parts.joined(separator: "."), in: model) else {
            throw .invalidRequestStructure(details: "adapter: \(path) has no parent module to hold a replacement")
        }
        do {
            try parent.update(modules: ModuleChildren.unflattened([(key, module)]), verify: .noUnusedKeys)
            model.invalidateCompiledTraces()
            settle(model)
        } catch {
            throw .inferenceError("adapter: \(path) could not be swapped: \(briefly(error))")
        }
    }

    static func restorable(_ module: Module) -> Bool {
        [ObjectIdentifier(Linear.self), ObjectIdentifier(QuantizedLinear.self)].contains(ObjectIdentifier(type(of: module)))
    }
}

extension MLXInferenceEngine {
    static func restorable(_ module: Module, allowGlobalScale: Bool) -> Bool {
        if !allowGlobalScale, (module as? QuantizedLinear)?.globalScale != nil { return false }
        return restorable(module)
    }

    static func restorableForLoRA(_ module: Module) -> Bool {
        let kind = ObjectIdentifier(type(of: module))
        return kind == ObjectIdentifier(Linear.self)
            || kind == ObjectIdentifier(QuantizedLinear.self)
            || kind == ObjectIdentifier(NF4Linear.self)
            || kind == ObjectIdentifier(Raon1GlobalScaledLinear.self)
    }

    static func settle(_ model: Module) {
        model.invalidateCompiledTraces()
        do {
            try (model as? any LanguageModel)?.prepare()
        } catch {
            BasaltLogger(module: "MLXInferenceEngine").warn("The model did not rebuild its derived state after an adapter change: \(briefly(error))")
        }
    }
}
