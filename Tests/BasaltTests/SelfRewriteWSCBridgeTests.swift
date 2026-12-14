import BasaltCore
import BasaltDKECore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

private final class SpyDownProjection: Linear {
    var callCount = 0

    init(wrapping: Linear) {
        super.init(weight: wrapping.weight, bias: wrapping.bias)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        callCount += 1
        return super.callAsFunction(x)
    }
}

private final class CapturingProbe: ForwardProbe {
    let filter: Set<Int>?
    var captures: [Int: MLXArray] = [:]

    init(filter: Set<Int>? = nil) {
        self.filter = filter
    }

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        if let filter, !filter.contains(layer) {
            return hidden
        }
        captures[layer] = hidden
        return hidden
    }

    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func expertMask(layer: Int) -> MLXArray? { nil }
    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {}
}

private actor BridgeScriptedEditor: EditSessionEditor {
    let editorLabel = "bridge-scripted"
    private var turns: [EditEditorTurn]
    private var index = 0

    init(_ turns: [EditEditorTurn]) {
        self.turns = turns
    }

    func nextTurn(
        transcript: [EditSessionTranscriptEntry],
        remainingBudget: SelfRewriteBudget
    ) async throws -> EditEditorTurn {
        guard index < turns.count else {
            return EditEditorTurn(rationale: "done", action: .withdraw(rationale: "eof"))
        }
        defer { index += 1 }
        return turns[index]
    }
}

@Suite("Self-Rewriting v3 WSC & DKE Bridge Tests (#1074)", .serialized)
struct SelfRewriteWSCBridgeTests {
    private static func encode(_ text: String) -> [Int] {
        ByteTokenizer().encode(text: text, addSpecialTokens: false) + [ByteTokenizer.endOfUserTurn]
    }

    private static func decode(_ tokens: [Int]) -> String {
        ByteTokenizer().decode(tokenIds: tokens)
    }

    private static func child(_ module: Module, _ key: String) -> Module? {
        if case .value(let found) = module.children()[key] {
            return found
        }
        return nil
    }

    private static func installSpyOnLayer3MLP(in model: any LanguageModel) throws -> SpyDownProjection {
        let blocks = LeJEPABackbone.transformerBlocks(of: model)
        try #require(blocks.count == 4)
        let layer3 = blocks[3]
        guard let mlp = child(layer3, "mlp"),
              let downProj = child(mlp, "down_proj") as? Linear
        else {
            Issue.record("Expected layer 3 mlp.down_proj Linear")
            throw WeightCopyError.invalidOperation("missing layer 3 mlp.down_proj")
        }
        let spy = SpyDownProjection(wrapping: downProj)
        try mlp.update(modules: ModuleChildren(values: ["down_proj": .value(spy)]), verify: [])
        return spy
    }

    private static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    private static func fullProbeCapture(model: any LanguageModel, tokens: [Int32]) -> [Int: MLXArray] {
        let probe = CapturingProbe()
        let input = MLXArray(tokens)[.newAxis]
        let logits = withBasaltForwardProbe(probe) {
            model(LMInput.Text(tokens: input), cache: nil, state: nil).logits
        }
        eval(logits)
        for value in probe.captures.values {
            eval(value)
        }
        return probe.captures
    }

    private static func assertPartialParityAndSkip(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let spy = try installSpyOnLayer3MLP(in: model)
        let partialCapable = try #require(model as? any PartialForwardCapable)
        let tokens: [Int32] = [11, 22, 33, 44, 55, 66]
        let input = MLXArray(tokens)[.newAxis]

        let partial = try partialCapable.partialForwardHiddenStates(tokens: input, throughLayer: 2)
        for value in partial.values {
            eval(value)
        }
        #expect(spy.callCount == 0)
        #expect(Set(partial.keys) == [0, 1, 2])

        let readReports = Gemma4SessionInspector.readHidden(
            model: model,
            tokensPerText: [tokens],
            layers: [0, 1, 2],
            mode: .meanAnswer
        )
        #expect(readReports.map(\.layer) == [0, 1, 2])
        #expect(spy.callCount == 0)

        let posHidden = try SelfRewriteDiagnosticOps.hiddenSummaryVector(
            text: "alpha beta gamma",
            layer: 2,
            aggregation: .lastToken,
            model: model,
            encode: encode
        )
        let negHidden = try SelfRewriteDiagnosticOps.hiddenSummaryVector(
            text: "delta epsilon zeta",
            layer: 2,
            aggregation: .meanTokens,
            model: model,
            encode: encode
        )
        #expect(posHidden.shape == [64])
        #expect(negHidden.shape == [64])
        #expect(spy.callCount == 0)

        let full = fullProbeCapture(model: model, tokens: tokens)
        #expect(spy.callCount > 0)
        for layerIdx in 0 ... 2 {
            let pLayer = try #require(partial[layerIdx])
            let fLayer = try #require(full[layerIdx])
            #expect(pLayer.shape == fLayer.shape)
            #expect(maxAbsDiff(pLayer, fLayer) < 1e-4)
        }
        let fullTokenVec = fullProbeCapture(model: model, tokens: encode("alpha beta gamma").map(Int32.init))[2]!
        let expectedLast = fullTokenVec[0, fullTokenVec.dim(1) - 1, 0...].asType(.float32)
        eval(expectedLast)
        #expect(maxAbsDiff(posHidden, expectedLast) < 1e-4)

        let countBeforeFallback = spy.callCount
        let upperReports = Gemma4SessionInspector.readHidden(
            model: model,
            tokensPerText: [tokens],
            layers: [3],
            mode: .lastK(2)
        )
        #expect(upperReports.map(\.layer) == [3])
        #expect(spy.callCount > countBeforeFallback)
    }

    private static func makeAnchorVector(dim: Int, weights: [(Int, Float)]) -> [Float] {
        var vec = [Float](repeating: 0, count: dim)
        for (idx, val) in weights where idx >= 0 && idx < dim {
            vec[idx] = val
        }
        return vec
    }

    private static func calibrateTinyModel(_ model: any LanguageModel, layer: Int, projectedDim: Int) throws -> DKECalibArtifact {
        let tokenizer = ByteTokenizer()
        let batches = [
            MLXArray([Int32](1 ... 40), [1, 40]),
            MLXArray([Int32](41 ... 80), [1, 40]),
            MLXArray([Int32](81 ... 120), [1, 40]),
        ]
        var cfg = WhiteningCalibrationConfig(layer: layer, projectedDim: projectedDim, minTokens: 16, negBankSize: 32, batchTokens: 40)
        cfg.relativeFloor = 1e-3
        cfg.absoluteFloor = 1e-6
        let (artifact, _) = try WhiteningCalibrator.calibrate(
            model: model,
            tokenizer: tokenizer,
            tokenBatches: batches,
            config: cfg
        )
        return artifact
    }

    private static func makeSessionDependencies(
        calArtifact: DKECalibArtifact,
        rule: FactEditRule,
        ruleVector: [Float],
        useProtection: Bool,
        localityGate: any SelfRewriteLocalityGate
    ) throws -> (SelfRewriteSessionConfig, PairedDatasetSplit, PairedEvaluationSpec, EditSessionEditor) {
        let budget = try SelfRewriteBudget(
            maxForwardPasses: 20,
            maxToolCalls: 12,
            maxReservedTests: 2,
            maxEditApplies: 4,
            maxCloudUSD: 1.0
        )
        let protection = useProtection
            ? try SelfRewriteSubspaceProtection.fromDKECalib(calArtifact)
            : nil
        let cfg = SelfRewriteSessionConfig(
            sessionId: "wsc-bridge-\(UUID().uuidString.prefix(6))",
            targetScope: .textBackboneOnly,
            maxAlpha: 5.0,
            budget: budget
        )
        .withSubspaceProtection(protection)
        .withLocalityGate(localityGate)

        let split = PairedDatasetSplit(
            practice: [PairedProblem(id: "p1", prompt: "2+2", expectedAnswer: "4")],
            reserved: [PairedProblem(id: "r1", prompt: "3+3", expectedAnswer: "6")]
        )
        let evalSpec = PairedEvaluationSpec(
            encode: encode,
            decode: decode,
            grader: MathAnswerGrader(),
            config: PairedTestRunConfig(seeds: [1], maxTokens: 2, temperature: 0.0, stopTokenIds: [ByteTokenizer.endOfUserTurn], budgetCost: 1)
        )
        let program = EditProgram(
            sessionId: cfg.sessionId,
            ops: [.rank1Damp(module: "model.layers.2.mlp.down_proj", vectorKey: "u_vec", alpha: 5.0)]
        ).withPolicy(maxAlpha: 5.0)
        let editor = BridgeScriptedEditor([
            EditEditorTurn(rationale: "register vector", action: .registerConstant(key: "u_vec", values: ruleVector, shape: [ruleVector.count])),
            EditEditorTurn(rationale: "apply damp", action: .applyEdit(program)),
            EditEditorTurn(rationale: "run reserved", action: .pairedReserved(seeds: [1])),
            EditEditorTurn(rationale: "submit", action: .submit(rationale: "verified"))
        ])
        return (cfg, split, evalSpec, editor)
    }

    @Test("PartialForwardCapable matches full forward on Qwen3.5 within 1e-4 and skips layers > l*")
    func qwen35PartialForwardParityAndLayerSkip() throws {
        try Self.assertPartialParityAndSkip(family: .qwen35)
    }

    @Test("PartialForwardCapable matches full forward on Gemma4 MoE (KV-shared + PLE) within 1e-4 and skips layers > l*")
    func gemma4MoePartialForwardParityAndLayerSkip() throws {
        try Self.assertPartialParityAndSkip(family: .gemma4Moe)
    }
}

extension SelfRewriteWSCBridgeTests {
    @Test("Orthogonalized rank1Damp preserves CognitiveNullspace residual projections on Qwen3.5 and Gemma4 MoE")
    func orthogonalizedRank1DampPreservesCognitiveNullspace() throws {
        for family in [TinyModel.Family.qwen35, TinyModel.Family.gemma4Moe] {
            let base = try TinyModel.make(family)
            var copy = try WeightCopy.makeSync(from: base)
            let dim = 64
            let a0 = Self.makeAnchorVector(dim: dim, weights: [(0, 1.0), (1, 0.5)])
            let a1 = Self.makeAnchorVector(dim: dim, weights: [(2, 1.0), (3, -0.5)])
            let nullspace = try CognitiveNullspace.from(anchors: [a0, a1])
            copy.subspaceProtection = SelfRewriteSubspaceProtection(defaultNullspace: nullspace)

            let modulePath = "model.layers.2.mlp.down_proj"
            let rawU = Self.makeAnchorVector(dim: dim, weights: [(0, 0.8), (2, 0.4), (5, 0.6)])
            let program = EditProgram(sessionId: "null-\(family)", ops: [.rank1Damp(module: modulePath, vectorKey: "u", alpha: 0.75)])
            try copy.apply(program, tensors: ["u": MLXArray(rawU, [dim])], verifying: base)

            let edited = try copy.model
            let baseBlocks = LeJEPABackbone.transformerBlocks(of: base)
            let editBlocks = LeJEPABackbone.transformerBlocks(of: edited)
            let baseMLP = try #require(Self.child(baseBlocks[2], "mlp"))
            let editMLP = try #require(Self.child(editBlocks[2], "mlp"))
            let baseProj = try #require(Self.child(baseMLP, "down_proj") as? UnaryLayer)
            let editProj = try #require(Self.child(editMLP, "down_proj") as? UnaryLayer)
            let probeInput = MLXArray((0 ..< 128).map { Float(($0 % 11) - 5) * 0.2 }, [1, 128])
            let baseOut = baseProj(probeInput)
            let editOut = editProj(probeInput)
            let delta = (editOut - baseOut).asType(.float32).flattened()
            eval(delta)
            let deltaArr = delta.asArray(Float.self)
            let protectedLeak = nullspace.maxProjectionMagnitude(deltaArr)
            #expect(protectedLeak < 1e-5)

            let collinear = Self.makeAnchorVector(dim: dim, weights: [(0, 1.0), (1, 0.5)])
            let failProgram = EditProgram(sessionId: "fail", ops: [.rank1Damp(module: modulePath, vectorKey: "u_bad", alpha: 0.5)])
            #expect(throws: WeightCopyError.self) {
                try copy.apply(failProgram, tensors: ["u_bad": MLXArray(collinear, [dim])], verifying: base)
            }
        }
    }

    @Test("Orthogonalized rank1Damp protects DKECalibArtifact whitened principal directions")
    func orthogonalizedRank1DampPreservesDKECalibSubspace() throws {
        let base = try TinyModel.make(.qwen35)
        let artifact = try Self.calibrateTinyModel(base, layer: 2, projectedDim: 8)

        let tmpURL = FileManager.default.temporaryDirectory.appending(path: "bridge-calib-\(UUID().uuidString).dke-calib")
        defer { try? FileManager.default.removeItem(at: tmpURL) }
        try DKECalibFormat.encode(artifact).write(to: tmpURL)
        let protection = try SelfRewriteSubspaceProtection.fromDKECalibURL(tmpURL)

        var copy = try WeightCopy.makeSync(from: base)
        copy.subspaceProtection = protection

        let dim = artifact.hiddenDim
        var rawU = Array(artifact.wWhit[0 ..< dim])
        let maxW = rawU.map(abs).max() ?? 1.0
        rawU[dim - 1] += maxW * 0.5
        let modulePath = "model.layers.2.mlp.down_proj"
        let program = EditProgram(sessionId: "dke-subspace", ops: [.rank1Damp(module: modulePath, vectorKey: "u", alpha: 1.0)])
        try copy.apply(program, tensors: ["u": MLXArray(rawU, [dim])], verifying: base)

        let edited = try copy.model
        let baseMLP = try #require(Self.child(LeJEPABackbone.transformerBlocks(of: base)[2], "mlp"))
        let editMLP = try #require(Self.child(LeJEPABackbone.transformerBlocks(of: edited)[2], "mlp"))
        let baseDown = try #require(Self.child(baseMLP, "down_proj") as? UnaryLayer)
        let editDown = try #require(Self.child(editMLP, "down_proj") as? UnaryLayer)

        let x = MLXArray((0 ..< 128).map { Float(($0 % 7) - 3) * 0.25 }, [1, 128])
        let delta = (editDown(x) - baseDown(x)).asType(.float32).flattened()
        eval(delta)
        let deltaArr = delta.asArray(Float.self)
        let transform = WhiteningCalibrator.transform(for: artifact)
        let zeroDeltaWhitened = transform.project([Float](repeating: 0, count: dim))
        let editDeltaWhitened = transform.project(deltaArr)
        let maxWhitenedDiff = zip(zeroDeltaWhitened, editDeltaWhitened).map { abs($0 - $1) }.max() ?? 0
        #expect(maxWhitenedDiff < 1e-4)

        for row in 0 ..< artifact.projectedDim {
            let rowSlice = Array(artifact.wWhit[(row * dim) ..< ((row + 1) * dim)])
            let norm = rowSlice.reduce(0.0) { $0 + Double($1) * Double($1) }.squareRoot()
            let dot = zip(rowSlice, deltaArr).reduce(0.0) { $0 + (Double($1.0) / norm) * Double($1.1) }
            #expect(abs(dot) < 1e-5)
        }
    }
}

extension SelfRewriteWSCBridgeTests {
    @Test("FactEditRule locality gate passes protected orthogonalized edit")
    func syntheticFactEditLocalityGatePassesProtectedEdit() async throws {
        let model = try TinyModel.make(.qwen35)
        let artifact = try Self.calibrateTinyModel(model, layer: 2, projectedDim: 8)
        let rule = FactEditRule(
            subjectAliases: ["Xanadu"],
            calibrationPrompts: ["The capital of Xanadu is"],
            hardNegativePrompts: ["The currency of Xanadu is"],
            target: FactRuleTarget(text: " Eluria")
        )
        let localityGate = FactEditLocalityGate(rules: [rule], calibArtifact: artifact, scoreShiftLimit: 1e-3)

        let dim = artifact.hiddenDim
        var vector = Array(artifact.wWhit[0 ..< dim])
        let scale = max(vector.map(abs).max() ?? 1.0, 1e-4)
        vector[dim - 1] += scale * 0.5

        let passDeps = try Self.makeSessionDependencies(
            calArtifact: artifact,
            rule: rule,
            ruleVector: vector,
            useProtection: true,
            localityGate: localityGate
        )
        let passResult = try await SelfRewriteSessionDriver.run(
            config: passDeps.0,
            split: passDeps.1,
            evalSpec: passDeps.2,
            editor: passDeps.3,
            original: model
        )
        if case .submitted = passResult.phase {
        } else {
            Issue.record("expected submitted phase, got \(passResult.phase)")
        }
        #expect(passResult.gatePassed == true)

        var checkCopy = try WeightCopy.makeSync(from: model)
        checkCopy.subspaceProtection = passDeps.0.subspaceProtection
        let directProgram = EditProgram(
            sessionId: "direct-check",
            ops: [.rank1Damp(module: "model.layers.2.mlp.down_proj", vectorKey: "u_vec", alpha: 5.0)]
        ).withPolicy(maxAlpha: 5.0)
        try checkCopy.apply(directProgram, tensors: ["u_vec": MLXArray(vector, [vector.count])], verifying: model)
        let rawReport = try SelfRewriteSessionDriver.runConfiguredQualityGateChecks(
            config: passDeps.0,
            original: model,
            copy: checkCopy,
            evalSpec: passDeps.2
        )
        let directReport = try #require(rawReport)
        #expect(directReport.passed)
        let localityCheck = try #require(directReport.checks.first { $0.name == "dke_locality" })
        #expect(localityCheck.passed)
        #expect(localityCheck.value < 1e-4)
        try checkCopy.release(verifying: model)
    }

    private static func expectWithdrawnSubmission(
        _ deps: (SelfRewriteSessionConfig, PairedDatasetSplit, PairedEvaluationSpec, EditSessionEditor),
        original: any LanguageModel
    ) async throws {
        let result = try await SelfRewriteSessionDriver.run(
            config: deps.0,
            split: deps.1,
            evalSpec: deps.2,
            editor: deps.3,
            original: original
        )
        if case .withdrawn = result.phase {
        } else {
            Issue.record("expected withdrawn phase when locality gate blocks submit, got \(result.phase)")
        }
        #expect(result.submittedProgram == nil)
        #expect(result.gatePassed == false)
    }

    @Test("FactEditRule and closure locality gates block distorting edits on submit")
    func syntheticFactEditLocalityGateBlocksDistortingEdits() async throws {
        let model = try TinyModel.make(.qwen35)
        let artifact = try Self.calibrateTinyModel(model, layer: 2, projectedDim: 8)
        let rule = FactEditRule(
            subjectAliases: ["Xanadu"],
            calibrationPrompts: ["The capital of Xanadu is"],
            hardNegativePrompts: ["The currency of Xanadu is"],
            target: FactRuleTarget(text: " Eluria")
        )
        let localityGate = FactEditLocalityGate(rules: [rule], calibArtifact: artifact, scoreShiftLimit: 1e-3)
        let dim = artifact.hiddenDim
        let badVector = Array(artifact.wWhit[0 ..< dim])

        let failDeps = try Self.makeSessionDependencies(
            calArtifact: artifact,
            rule: rule,
            ruleVector: badVector,
            useProtection: false,
            localityGate: localityGate
        )
        try await Self.expectWithdrawnSubmission(failDeps, original: model)

        let closureGate = ClosureSelfRewriteLocalityGate { _, _, _ in
            SelfRewriteLocalityCheckResult(
                name: "bwse_locality",
                passed: false,
                value: 0.42,
                limit: 0.10,
                detail: "synthetic bwse regression"
            )
        }
        var okVector = badVector
        let scale = max(okVector.map(abs).max() ?? 1.0, 1e-4)
        okVector[dim - 1] += scale * 0.5
        let closureDeps = try Self.makeSessionDependencies(
            calArtifact: artifact,
            rule: rule,
            ruleVector: okVector,
            useProtection: true,
            localityGate: closureGate
        )
        try await Self.expectWithdrawnSubmission(closureDeps, original: model)
    }
}
