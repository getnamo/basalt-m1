import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

private struct Qwen36S1Row: Sendable {
    let layer: Int
    let groups: Int
    let metrics: GroupLatentMetrics

    var line: String {
        String(
            format: "%d | %d | %.4f | %.4f | %.4f | %.2fx",
            layer, groups,
            metrics.inputEnergyRetained, metrics.outputEnergyRetained,
            metrics.relativeFrobeniusError, metrics.parameterCompressionRatio)
    }
}

private enum GroupLatentS1Fixtures {
    static func makeSwitchGLU(
        gate: MLXArray, up: MLXArray, down: MLXArray
    ) throws -> SwitchGLU {
        let glu = SwitchGLU(inputDims: gate.dim(2), hiddenDims: gate.dim(1), numExperts: gate.dim(0), bias: false)
        try glu.update(
            parameters: ModuleParameters.unflattened([
                "gate_proj.weight": gate,
                "up_proj.weight": up,
                "down_proj.weight": down,
            ]),
            verify: .all)
        eval(glu)
        return glu
    }

    static func makePlantedWeights(
        experts: Int, hidden: Int, intermediate: Int, groups: Int, rank: Int
    ) -> (gate: MLXArray, up: MLXArray, down: MLXArray) {
        let perGroup = experts / groups
        var (gates, ups, downs) = ([MLXArray](), [MLXArray](), [MLXArray]())
        for _ in 0 ..< groups {
            let inBasis = MLXRandom.normal([rank, hidden])
            let outBasis = MLXRandom.normal([hidden, rank])
            for _ in 0 ..< perGroup {
                let g = matmul(MLXRandom.normal([intermediate, rank]), inBasis)
                    + MLXRandom.normal([intermediate, hidden]) * Float(0.02)
                let u = matmul(MLXRandom.normal([intermediate, rank]), inBasis)
                    + MLXRandom.normal([intermediate, hidden]) * Float(0.02)
                let dw = matmul(outBasis, MLXRandom.normal([rank, intermediate]))
                    + MLXRandom.normal([hidden, intermediate]) * Float(0.02)
                gates.append(g)
                ups.append(u)
                downs.append(dw)
            }
        }
        let (gAll, uAll, dAll) = (stacked(gates, axis: 0), stacked(ups, axis: 0), stacked(downs, axis: 0))
        eval(gAll, uAll, dAll)
        return (gAll, uAll, dAll)
    }

    static func quantizeSwitchGLU(
        _ glu: SwitchGLU, mode: QuantizationMode, bits: Int, groupSize: Int, globalScale: MLXArray? = nil
    ) throws {
        let children = Dictionary(glu.namedModules(), uniquingKeysWith: { first, _ in first })
        var updates: [(String, Module)] = []
        for key in ["gate_proj", "up_proj", "down_proj"] {
            guard let sw = children[key] as? SwitchLinear else { continue }
            updates.append((key, QuantizedSwitchLinear(sw, groupSize: groupSize, bits: bits, mode: mode, globalScale: globalScale)))
        }
        try glu.update(modules: ModuleChildren.unflattened(updates), verify: .noUnusedKeys)
        eval(glu)
    }

    static func directGramEnergy(
        gate: MLXArray, up: MLXArray, down: MLXArray,
        labels: [Int], rank: Int, expertWeights: [Float]
    ) -> (input: Float, output: Float) {
        let (experts, d) = (gate.dim(0), gate.dim(2))
        let groups = (labels.max() ?? 0) + 1
        var (keptIn, totalIn, keptOut, totalOut) = (Float(0), Float(0), Float(0), Float(0))
        for g in 0 ..< groups {
            var cIn = MLXArray.zeros([d, d], dtype: .float32)
            var cOut = MLXArray.zeros([d, d], dtype: .float32)
            for e in 0 ..< experts where labels[e] == g {
                let w = expertWeights[e]
                let (ge, ue, de) = (gate[e].asType(.float32), up[e].asType(.float32), down[e].asType(.float32))
                cIn = cIn + (matmul(ge.T, ge) + matmul(ue.T, ue)) * w
                cOut = cOut + matmul(de, de.T) * w
            }
            let inVals = MLXLinalg.eigvalsh((cIn + cIn.T) * Float(0.5), stream: .cpu).asArray(Float.self).map { max($0, Float(0)) }
            let outVals = MLXLinalg.eigvalsh((cOut + cOut.T) * Float(0.5), stream: .cpu).asArray(Float.self).map { max($0, Float(0)) }
            (keptIn, totalIn) = (keptIn + inVals.suffix(rank).reduce(0, +), totalIn + inVals.reduce(0, +))
            (keptOut, totalOut) = (keptOut + outVals.suffix(rank).reduce(0, +), totalOut + outVals.reduce(0, +))
        }
        return (keptIn / max(totalIn, 1e-12), keptOut / max(totalOut, 1e-12))
    }

    static func recoversPlanted(_ labels: [Int], groups: Int, perGroup: Int) -> Bool {
        let perBlock = (0 ..< groups).map { Set(labels[($0 * perGroup) ..< (($0 + 1) * perGroup)]) }
        return perBlock.allSatisfy { $0.count == 1 } && Set(perBlock.flatMap { $0 }).count == groups
    }

    static func resolveQwen36NVFP4Path(env: [String: String]) -> String? {
        if let explicit = env["BASALT_GROUPLATENT_QWEN36_PATH"], !explicit.isEmpty { return explicit }
        let snapshots = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/huggingface/hub/models--nvidia--Qwen3.6-35B-A3B-NVFP4-mlx/snapshots")
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: snapshots, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]
        ) else { return nil }
        return entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }).first { dir in
            FileManager.default.fileExists(atPath: dir.appendingPathComponent("config.json").path)
        }?.path
    }
}

private enum Qwen36GroupLatentSweep {
    static let groupCounts = [1, 4, 8]

    static func run(_ model: any LanguageModel, maxLayers: Int, log: ModelRunLog) -> [Qwen36S1Row] {
        let root = model as Module
        root.train(false)
        let layers = GroupLatentFactorizer.switchGLUModules(in: root)
            .sorted { (PVTuner.textBlockIndex($0.path) ?? .max) < (PVTuner.textBlockIndex($1.path) ?? .max) }
            .prefix(maxLayers)
        log.record("GROUPLATENT-QWEN36", "layer | G | inEnergy | outEnergy | relFrob | ratio")
        var rows: [Qwen36S1Row] = []
        for (path, switchGLU) in layers {
            let block = PVTuner.textBlockIndex(path) ?? -1
            for groups in groupCounts {
                let config = GroupLatentConfig(
                    groups: groups, latentRatio: 0.5, grouping: .cosineKMeans, seed: UInt64(6440 + max(0, block)))
                guard let layer = GroupLatentFactorizer.factorize(switchGLU: switchGLU, config: config) else { continue }
                let row = Qwen36S1Row(layer: block, groups: groups, metrics: layer.metrics)
                log.record("GROUPLATENT-QWEN36", row.line)
                rows.append(row)
            }
            Memory.clearCache()
        }
        return rows
    }

    static func summarize(_ rows: [Qwen36S1Row], log: ModelRunLog) {
        for groups in groupCounts {
            let groupRows = rows.filter { $0.groups == groups }
            guard !groupRows.isEmpty else { continue }
            let inE = groupRows.map(\.metrics.inputEnergyRetained).sorted()
            let outE = groupRows.map(\.metrics.outputEnergyRetained).sorted()
            let frob = groupRows.map(\.metrics.relativeFrobeniusError).sorted()
            let passing = inE.filter { $0 >= 0.97 }.count
            let mid = groupRows.count / 2
            log.record(
                "GROUPLATENT-QWEN36 summary",
                String(
                    format: "G %d in>=0.97 %d/%d in[%.4f/%.4f/%.4f] out[%.4f/%.4f/%.4f] frob[%.4f/%.4f/%.4f] ratio %.2fx",
                    groups, passing, groupRows.count,
                    inE[0], inE[mid], inE[inE.count - 1],
                    outE[0], outE[mid], outE[outE.count - 1],
                    frob[0], frob[mid], frob[frob.count - 1],
                    groupRows[0].metrics.parameterCompressionRatio))
            if groups == 8 {
                let go = Double(passing) >= 0.9 * Double(groupRows.count)
                log.record("GROUPLATENT-QWEN36 verdict", "\(go ? "GO" : "NO-GO") at G 8 l 0.5d: \(passing)/\(groupRows.count) layers >= 97%")
            }
        }
    }
}

@Suite("Group-latent MoE S1: factorizer parity, monotonicity, NVFP4 extraction, TinyModel qwen35Moe and Qwen3.6-35B-A3B NVFP4 S0/S1 gate (#644)", .serialized)
struct GroupLatentS1ParityTests {
    @Test("Full-rank S1 factorization matches original expert weights, orthonormal bases, and SwitchGLU outputs for G=1 and G=2 across both grouping strategies")
    func fullRankExactParity() throws {
        try withRandomState(MLXRandom.RandomState(seed: 64401)) {
            let (experts, hidden, intermediate) = (4, 32, 16)
            let gate = MLXRandom.normal([experts, intermediate, hidden])
            let up = MLXRandom.normal([experts, intermediate, hidden])
            let down = MLXRandom.normal([experts, hidden, intermediate])
            let switchGLU = try GroupLatentS1Fixtures.makeSwitchGLU(gate: gate, up: up, down: down)
            let xSmall = MLXRandom.normal([4, hidden])
            let idxSmall = MLXArray([Int32(0), 3, 1, 2, 2, 0, 3, 1]).reshaped(4, 2)
            let xLarge = MLXRandom.normal([2, 20, hidden])
            let idxLarge = MLXArray((0 ..< 80).map { Int32($0 % experts) }).reshaped(2, 20, 2)
            let refSmall = switchGLU(xSmall, idxSmall)
            let refLarge = switchGLU(xLarge, idxLarge)
            eval(refSmall, refLarge)

            for groups in [1, 2] {
                for strategy in GroupLatentGroupingStrategy.allCases {
                    let cfg = GroupLatentConfig(groups: groups, latentRatio: 1.0, grouping: strategy, seed: 64401)
                    let layer = GroupLatentFactorizer.factorize(gate: gate, up: up, down: down, config: cfg)
                    #expect(abs(layer.inputEnergyRetained - 1.0) < 1e-4)
                    #expect(abs(layer.outputEnergyRetained - 1.0) < 1e-4)
                    #expect(layer.relativeFrobeniusError < 1e-4)
                    for g in 0 ..< groups {
                        let dOrtho = abs(matmul(layer.inputBases[g], layer.inputBases[g].T) - MLXArray.eye(hidden, dtype: .float32)).max().item(Float.self)
                        let uOrtho = abs(matmul(layer.outputBases[g].T, layer.outputBases[g]) - MLXArray.eye(hidden, dtype: .float32)).max().item(Float.self)
                        #expect(dOrtho < 1e-4 && uOrtho < 1e-4)
                    }
                    let recon = layer.reconstruct()
                    #expect(abs(recon.gate - gate).max().item(Float.self) < 1e-4)
                    #expect(abs(recon.up - up).max().item(Float.self) < 1e-4)
                    #expect(abs(recon.down - down).max().item(Float.self) < 1e-4)
                    let outSmall = layer.forwardFactorized(x: xSmall, indices: idxSmall)
                    let outLarge = GroupLatentSwitchGLU(factorized: layer)(xLarge, idxLarge)
                    eval(outSmall, outLarge)
                    #expect(abs(outSmall - refSmall).max().item(Float.self) / max(abs(refSmall).max().item(Float.self), 1) < 1e-4, "relative error against the reference SwitchGLU output, whose magnitude grows with the unscaled N(0,1) weights")
                    #expect(abs(outLarge - refLarge).max().item(Float.self) / max(abs(refLarge).max().item(Float.self), 1) < 1e-4, "relative error against the reference SwitchGLU output, whose magnitude grows with the unscaled N(0,1) weights")
                    let empty = layer.forwardFactorized(x: MLXArray.zeros([0, hidden], dtype: .float32), indices: MLXArray.zeros([0, 2], dtype: .uint32))
                    #expect(empty.shape == [0, 2, hidden])
                }
            }
            let biased = SwitchGLU(inputDims: hidden, hiddenDims: intermediate, numExperts: experts, bias: true)
            try biased.update(parameters: ModuleParameters.unflattened([
                "gate_proj.bias": MLXRandom.normal([experts, intermediate]),
                "up_proj.bias": MLXRandom.normal([experts, intermediate]),
                "down_proj.bias": MLXRandom.normal([experts, hidden]),
            ]), verify: .noUnusedKeys)
            let biasedLayer = try #require(GroupLatentFactorizer.factorize(
                switchGLU: biased, config: GroupLatentConfig(groups: 2, latentRatio: 1.0, grouping: .contiguous, seed: 64401)))
            let (biasedRef, biasedOut) = (biased(xSmall, idxSmall), biasedLayer.forwardFactorized(x: xSmall, indices: idxSmall))
            eval(biasedRef, biasedOut)
            #expect(abs(biasedOut - biasedRef).max().item(Float.self) < 1e-4)
        }
    }

    @Test("QuantizedSwitchLinear extraction handles affine, mxfp4, and nvfp4 with per-expert global_scale and reproduces quantized SwitchGLU outputs at full rank")
    func quantizedSwitchLinearExtractionParity() throws {
        try withRandomState(MLXRandom.RandomState(seed: 64402)) {
            let (experts, hidden, intermediate) = (4, 64, 32)
            let gate = MLXRandom.normal([experts, intermediate, hidden]) * Float(0.25)
            let up = MLXRandom.normal([experts, intermediate, hidden]) * Float(0.25)
            let down = MLXRandom.normal([experts, hidden, intermediate]) * Float(0.25)
            let x = MLXRandom.normal([6, hidden])
            let indices = MLXArray([Int32(0), 2, 1, 3, 2, 0, 3, 1, 1, 2, 0, 3]).reshaped(6, 2)
            let perExpertGS = MLXArray([0.75, 1.4, 2.25, 0.5] as [Float], [experts]).asType(.float32)

            let cases: [(mode: QuantizationMode, groupSize: Int, globalScale: MLXArray?, tol: Float)] = [
                (.affine, 32, nil, 1e-3),
                (.mxfp4, 32, nil, 1e-3),
                (.nvfp4, 16, perExpertGS, 1e-2),
            ]
            for entry in cases {
                let glu = try GroupLatentS1Fixtures.makeSwitchGLU(gate: gate, up: up, down: down)
                try GroupLatentS1Fixtures.quantizeSwitchGLU(
                    glu, mode: entry.mode, bits: 4, groupSize: entry.groupSize, globalScale: entry.globalScale)
                let children = Dictionary(glu.namedModules(), uniquingKeysWith: { first, _ in first })
                let gateReader = try #require(children["gate_proj"].flatMap(SwitchLinearReader.init(module:)))
                #expect(gateReader.numExperts == experts && gateReader.outputDims == intermediate && gateReader.inputDims == hidden)
                let allDeq = gateReader.dequantizeAll()
                let stackedSingle = stacked((0 ..< experts).map { gateReader.expert($0) }, axis: 0)
                eval(allDeq, stackedSingle)
                #expect(abs(allDeq - stackedSingle).max().item(Float.self) < 1e-5)
                if entry.mode == .nvfp4, let gs = entry.globalScale {
                    let params = Dictionary(uniqueKeysWithValues: try #require(children["gate_proj"]).parameters().flattened())
                    let raw = MLX.dequantized(
                        try #require(params["weight"]), scales: try #require(params["scales"]), biases: nil,
                        groupSize: 16, bits: 4, mode: .nvfp4, dtype: .float32)
                    let expected = raw * (gs / Float(448 * 6)).reshaped(experts, 1, 1)
                    eval(expected)
                    #expect(abs(allDeq - expected).max().item(Float.self) < 1e-5)
                }
                let cfg = GroupLatentConfig(groups: 2, latentRatio: 1.0, grouping: .contiguous, seed: 64402)
                let layer = try #require(GroupLatentFactorizer.factorize(switchGLU: glu, config: cfg))
                let refOut = glu(x, indices)
                let factOut = layer.forwardFactorized(x: x, indices: indices)
                eval(refOut, factOut)
                #expect(abs(factOut - refOut).max().item(Float.self) < entry.tol)
                #expect(layer.relativeFrobeniusError < 1e-4)
            }
        }
    }

    @Test("Energy retention is monotone in G and latent ratio, matches direct Gram eigenvalues, honors router weights, and reports exact parameter compression")
    func energyMonotonicityGramExactnessAndRouterWeights() throws {
        withRandomState(MLXRandom.RandomState(seed: 64403)) {
            let (experts, hidden, intermediate) = (8, 32, 16)
            let gate = MLXRandom.normal([experts, intermediate, hidden])
            let up = MLXRandom.normal([experts, intermediate, hidden])
            let down = MLXRandom.normal([experts, hidden, intermediate])

            let byGroups = [1, 2, 4].map { groups in
                GroupLatentFactorizer.factorize(
                    gate: gate, up: up, down: down,
                    config: GroupLatentConfig(groups: groups, latentRatio: 0.5, grouping: .contiguous, seed: 64403))
            }
            #expect(byGroups[0].inputEnergyRetained <= byGroups[1].inputEnergyRetained + 1e-5)
            #expect(byGroups[1].inputEnergyRetained <= byGroups[2].inputEnergyRetained + 1e-5)
            #expect(byGroups[0].outputEnergyRetained <= byGroups[1].outputEnergyRetained + 1e-5)
            #expect(byGroups[1].outputEnergyRetained <= byGroups[2].outputEnergyRetained + 1e-5)

            let ratios: [Float] = [0.25, 0.5, 0.75, 1.0]
            let byRatio = ratios.map { ratio in
                GroupLatentFactorizer.factorize(
                    gate: gate, up: up, down: down,
                    config: GroupLatentConfig(groups: 2, latentRatio: ratio, grouping: .contiguous, seed: 64403))
            }
            for i in 0 ..< (byRatio.count - 1) {
                #expect(byRatio[i].inputEnergyRetained <= byRatio[i + 1].inputEnergyRetained + 1e-5)
                #expect(byRatio[i].outputEnergyRetained <= byRatio[i + 1].outputEnergyRetained + 1e-5)
            }
            #expect(abs(byRatio[3].inputEnergyRetained - 1.0) < 1e-4)
            #expect(abs(byRatio[3].outputEnergyRetained - 1.0) < 1e-4)

            let routerWeights: [Float] = [4.0, 2.5, 1.5, 0.5, 3.0, 1.0, 0.25, 2.0]
            let weighted = GroupLatentFactorizer.factorize(
                gate: gate, up: up, down: down,
                config: GroupLatentConfig(groups: 2, latentRatio: 0.5, grouping: .contiguous, seed: 64403),
                expertWeights: routerWeights)
            let direct = GroupLatentS1Fixtures.directGramEnergy(
                gate: gate, up: up, down: down, labels: weighted.expertGroups,
                rank: weighted.metrics.latentRank, expertWeights: routerWeights)
            #expect(abs(weighted.inputEnergyRetained - direct.input) < 1e-5)
            #expect(abs(weighted.outputEnergyRetained - direct.output) < 1e-5)

            let heavyFirst = GroupLatentFactorizer.factorize(
                gate: gate, up: up, down: down,
                config: GroupLatentConfig(groups: 1, latentRatio: 0.5, grouping: .contiguous, seed: 64403),
                expertWeights: [1000, 1, 1, 1, 1, 1, 1, 1])
            let unweighted = byGroups[0]
            let errHeavy = abs(heavyFirst.reconstruct().gate[0] - gate[0]).square().sum().item(Float.self)
            let errUnweighted = abs(unweighted.reconstruct().gate[0] - gate[0]).square().sum().item(Float.self)
            #expect(errHeavy < errUnweighted)

            let expectedOrig = 3 * experts * intermediate * hidden
            let expectedFact = 3 * experts * intermediate * 16 + 2 * 2 * 16 * hidden
            #expect(abs(weighted.parameterCompressionRatio - Float(expectedOrig) / Float(expectedFact)) < 1e-5)
        }
    }

    @Test("Cosine k-means recovers planted expert subspaces deterministically, achieves >= 97% energy at 0.5d, and matches reconstructed Frobenius error")
    func cosineKMeansRecoversPlantedSubspaces() throws {
        withRandomState(MLXRandom.RandomState(seed: 64404)) {
            let (experts, hidden, intermediate, groups) = (8, 32, 16, 4)
            let planted = GroupLatentS1Fixtures.makePlantedWeights(
                experts: experts, hidden: hidden, intermediate: intermediate, groups: groups, rank: 8)
            let cfgG4 = GroupLatentConfig(groups: groups, latentRatio: 0.5, grouping: .cosineKMeans, subspaceRank: 8, seed: 64404)
            let first = GroupLatentFactorizer.factorize(gate: planted.gate, up: planted.up, down: planted.down, config: cfgG4)
            let second = GroupLatentFactorizer.factorize(gate: planted.gate, up: planted.up, down: planted.down, config: cfgG4)
            let single = GroupLatentFactorizer.factorize(
                gate: planted.gate, up: planted.up, down: planted.down,
                config: GroupLatentConfig(groups: 1, latentRatio: 0.5, grouping: .cosineKMeans, subspaceRank: 8, seed: 64404))

            #expect(first.expertGroups == second.expertGroups)
            #expect(first.metrics == second.metrics)
            #expect(GroupLatentS1Fixtures.recoversPlanted(first.expertGroups, groups: groups, perGroup: experts / groups))
            #expect(first.inputEnergyRetained >= 0.97 && first.outputEnergyRetained >= 0.97)
            #expect(single.inputEnergyRetained < first.inputEnergyRetained - 0.05)

            let recon = first.reconstruct()
            let errSq = ((recon.gate - planted.gate).square().sum()
                + (recon.up - planted.up).square().sum()
                + (recon.down - planted.down).square().sum()).item(Float.self)
            let refSq = (planted.gate.square().sum() + planted.up.square().sum() + planted.down.square().sum()).item(Float.self)
            #expect(abs(first.relativeFrobeniusError - (errSq / refSq).squareRoot()) < 1e-5)
        }
    }
}

@Suite("Group-latent MoE S1 model integration: TinyModel qwen35Moe parity/compression and opt-in Qwen3.6-35B-A3B NVFP4 S0/S1 gate (#644)", .serialized)
struct GroupLatentS1ModelTests {
    @Test("TinyModel qwen35Moe S1 full-rank matches stock logits and cached decode; ratio=0.5 G=2 yields finite logits, KL divergence, and compression")
    func tinyQwen35MoeEndToEndS1Parity() throws {
        let prompt = MLXArray([Int32(1), 5, 12, 23, 45, 7, 19, 31]).reshaped(1, -1)
        let teacher = try TinyModel.make(.qwen35Moe)
        let teacherLogits = teacher(prompt, cache: nil)
        eval(teacherLogits)

        let fullRank = try TinyModel.make(.qwen35Moe)
        let fullReport = try GroupLatentFactorizer.factorizeModel(
            fullRank as Module, config: GroupLatentConfig(groups: 2, latentRatio: 1.0, grouping: .cosineKMeans, seed: 64405))
        #expect(fullReport.count == 4)
        #expect(fullReport.values.allSatisfy { $0.relativeFrobeniusError < 1e-4 })
        let fullLogits = fullRank(prompt, cache: nil)
        eval(fullLogits)
        let fullDiff = abs(fullLogits - teacherLogits).max().item(Float.self)
        #expect(fullDiff < 1e-3, "qwen35Moe full-rank maxDiff=\(fullDiff)")
        #expect(fullLogits.argMax(axis: -1).asArray(Int32.self) == teacherLogits.argMax(axis: -1).asArray(Int32.self))

        let tCache = try teacher.newCache(parameters: nil)
        let fCache = try fullRank.newCache(parameters: nil)
        eval(teacher(prompt[0..., 0 ..< 6], cache: tCache), fullRank(prompt[0..., 0 ..< 6], cache: fCache))
        for step in 6 ..< 8 {
            let slice = prompt[0..., step ..< (step + 1)]
            let tStep = teacher(slice, cache: tCache)
            let fStep = fullRank(slice, cache: fCache)
            eval(tStep, fStep)
            #expect(abs(fStep - tStep).max().item(Float.self) < 1e-3)
            #expect(fStep.argMax(axis: -1).asArray(Int32.self) == tStep.argMax(axis: -1).asArray(Int32.self))
        }

        let compressed = try TinyModel.make(.qwen35Moe)
        let compReport = try GroupLatentFactorizer.factorizeModel(
            compressed as Module, config: GroupLatentConfig(groups: 2, latentRatio: 0.5, grouping: .cosineKMeans, seed: 64405))
        #expect(compReport.count == 4)
        let compLogits = compressed(prompt, cache: nil)
        eval(compLogits)
        #expect(compLogits.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite })
        let kl = MoERouterWeightedHessian.cascadeRouterKL(teacherLogits: teacherLogits, studentLogits: compLogits)
        let meanRatio = compReport.values.map(\.parameterCompressionRatio).reduce(0, +) / Float(compReport.count)
        #expect(kl.isFinite && kl >= 0)
        #expect(meanRatio > 1.0)
    }

    @Test(
        "Real-model Qwen3.6-35B-A3B NVFP4 S0/S1 gate measures per-layer energy retention and reconstruction error across G=1,4,8 at l=0.5d",
        .enabled(if: ProcessInfo.processInfo.environment["BASALT_GROUPLATENT_QWEN36_TEST"] == "1")
    )
    func realModelQwen36NVFP4S0S1Gate() async throws {
        let env = ProcessInfo.processInfo.environment
        let path = try #require(GroupLatentS1Fixtures.resolveQwen36NVFP4Path(env: env))
        let maxLayers = env["BASALT_GROUPLATENT_QWEN36_MAX_LAYERS"].flatMap(Int.init) ?? .max
        let log = try await ModelRunLog("grouplatent-qwen36-s0s1", modelPath: path)
        defer { log.releaseGPU() }
        let engine = MLXInferenceEngine(.conversion)
        defer { await withTaskCancellationShield { await engine.unload(); Memory.clearCache() } }
        try await log.step("load") { try await engine.load(modelPath: path) }
        let container = try #require(await engine.container)
        let rows = try await log.step("s0-s1-sweep") {
            await container.perform { context in
                Qwen36GroupLatentSweep.run(context.model, maxLayers: maxLayers, log: log)
            }
        }
        Qwen36GroupLatentSweep.summarize(rows, log: log)
        #expect(!rows.isEmpty)
        #expect(rows.allSatisfy { row in
            let m = row.metrics
            return m.inputEnergyRetained.isFinite && m.inputEnergyRetained >= 0 && m.inputEnergyRetained <= 1.0001
                && m.outputEnergyRetained.isFinite && m.outputEnergyRetained >= 0 && m.outputEnergyRetained <= 1.0001
                && m.relativeFrobeniusError.isFinite && m.relativeFrobeniusError >= 0
                && m.parameterCompressionRatio > 1.0
        })
    }
}
