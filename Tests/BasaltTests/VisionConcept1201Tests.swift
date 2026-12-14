import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Vision Concept & Prototype Networks (#1201)")
struct VisionConcept1201Tests {
    @Test("CBM intervention delta matches exact linear weight times concept shift")
    func cbmInterventionDelta() throws {
        let predictor = ConceptBottleneckPredictor(
            conceptWeights: [[1.0, 0.5, -0.25], [-0.5, 1.0, 0.5], [0.25, -0.5, 1.5]],
            conceptBias: [0.1, -0.2, 0.05],
            classWeights: [[2.0, -1.5, 0.75], [-1.0, 3.0, 1.25]],
            classBias: [0.3, -0.4],
            rectified: false
        )
        let features = [0.8, -0.4, 1.2]
        let base = try predictor.predict(features: features)
        #expect(base.additivityError < 1e-12)
        let targetConcept = 1
        let overrideValue = 2.5
        let res = try predictor.interventionDelta(features: features, interventions: [targetConcept: overrideValue])
        let dc = overrideValue - res.baseline.concepts[targetConcept]
        #expect(abs(res.deltaLogits[0] - predictor.classWeights[0][targetConcept] * dc) < 1e-12)
        #expect(abs(res.deltaLogits[1] - predictor.classWeights[1][targetConcept] * dc) < 1e-12)
        #expect(res.intervened.additivityError < 1e-12)
    }

    @Test("ProtoPNet and PIP-Net satisfy non-negativity and exact additivity")
    func protopnetAndPipnetNonNegativityAndAdditivity() throws {
        let patches = [[1.0, 0.0, 0.5], [0.2, 0.9, -0.3], [-0.4, 0.3, 1.1]]
        let protos = [[0.9, 0.1, 0.4], [0.1, 0.8, -0.2]]
        let protoWeights = [[1.5, -0.5], [-0.25, 2.0]]
        let protoBias = [0.1, -0.2]
        let protoOut = try ProtoPNetScorer(prototypes: protos, classWeights: protoWeights, classBias: protoBias).score(patches: patches)
        #expect(protoOut.prototypeScores.allSatisfy { $0 >= 0.0 })
        #expect(protoOut.additivityError < 1e-12)
        for k in protoWeights.indices {
            let expected = zip(protoWeights[k], protoOut.prototypeScores).reduce(protoBias[k]) { $0 + $1.0 * $1.1 }
            #expect(abs(protoOut.logits[k] - expected) < 1e-12)
        }

        let pipOut = try PIPNetScorer(prototypes: protos, classWeights: [[1.2, -0.8], [0.4, 1.6]], classBias: [0.05, -0.1]).score(patches: patches)
        #expect(pipOut.prototypePresence.allSatisfy { $0 >= 0.0 && $0 <= 1.0 })
        #expect(pipOut.patchScores.allSatisfy { $0 >= 0.0 })
        #expect(pipOut.additivityError < 1e-12)
        let manualPip0 = 1.2 * pipOut.prototypePresence[0] + 0.0 * pipOut.prototypePresence[1] + 0.05
        #expect(abs(pipOut.logits[0] - manualPip0) < 1e-12)
    }

    @Test("CRAFT NMF multiplicative updates preserve non-negativity and monotone error")
    func craftNmfMonotonicity() throws {
        let activations = [
            [1.2, 0.4, 0.0, 0.8, 0.3],
            [0.1, 1.5, 0.9, 0.2, 0.6],
            [0.7, 0.2, 1.3, 0.5, 0.1],
            [0.3, 1.1, 0.4, 1.4, 0.9],
        ]
        let nmf = CRAFTNMFDecomposition(iterations: 24, seed: 42)
        let fact = try nmf.factorize(activations: activations, rank: 2)
        #expect(fact.reconstructionErrors.count == 25)
        for row in fact.patchConcepts { #expect(row.allSatisfy { $0 >= 0.0 && $0.isFinite }) }
        for row in fact.conceptBasis { #expect(row.allSatisfy { $0 >= 0.0 && $0.isFinite }) }
        for step in 1 ..< fact.reconstructionErrors.count {
            #expect(fact.reconstructionErrors[step] <= fact.reconstructionErrors[step - 1] + 1e-12)
        }
        #expect(fact.reconstructionErrors.last! < fact.reconstructionErrors.first!)
        let projected = try nmf.project(activations: activations, basis: fact.conceptBasis)
        #expect(projected.count == activations.count)
        for row in projected { #expect(row.allSatisfy { $0 >= 0.0 && $0.isFinite }) }
    }

    @Test("QPM and CHiQPM achieve orthogonality < 1e-12 and exact quadratic additivity")
    func qpmOrthogonalityAndHierarchy() throws {
        let rawBasis = [
            [1.0, 0.3, -0.2, 0.4, 0.1, 0.0],
            [0.2, 1.1, 0.5, -0.3, 0.2, 0.1],
            [-0.1, 0.4, 1.2, 0.2, -0.3, 0.5],
            [0.3, -0.2, 0.1, 1.0, 0.4, -0.2],
        ]
        let basis = try QPMScorer.orthonormalize(rawBasis)
        #expect(QPMScorer.orthogonalityError(basis) < 1e-12)
        let linW = [[1.0, -0.5, 0.75, 0.25], [-0.4, 1.2, 0.3, -0.8]]
        let quadW = [[0.5, 0.25, -0.1, 0.6], [0.2, -0.3, 0.4, 0.5]]
        let grpW = [[0.3, -0.2], [0.1, 0.4]]
        let bias = [0.15, -0.25]
        let scorer = QPMScorer(
            basis: basis,
            linearWeights: linW,
            quadraticWeights: quadW,
            classBias: bias,
            hierarchy: QPMScorer.Hierarchy(groups: [[0, 1], [2, 3]], weights: grpW),
            sparsityK: 3
        )
        let patches = [
            [0.9, 0.2, -0.1, 0.5, 0.1, 0.2],
            [0.4, 0.8, 0.6, 0.1, 0.3, -0.1],
        ]
        let out = try scorer.score(patches: patches)
        #expect(out.orthogonalityError < 1e-12)
        #expect(out.additivityError < 1e-12)
        #expect(out.conceptActivations.filter { $0 != 0.0 }.count <= 3)
        let expected0 = zip(linW[0], out.conceptActivations).reduce(bias[0]) { $0 + $1.0 * $1.1 }
            + zip(quadW[0], out.quadraticScores).reduce(0.0) { $0 + $1.0 * $1.1 }
            + zip(grpW[0], out.groupScores).reduce(0.0) { $0 + $1.0 * $1.1 }
        #expect(abs(out.logits[0] - expected0) < 1e-12)
    }

    @Test("Sum-of-Parts achieves exact weighted sum additivity < 1e-12 and computes deletion AUC")
    func sumOfPartsExactWeightedSumAndDeletionAUC() throws {
        let patches = [
            [1.0, 0.2, -0.1, 0.5],
            [0.3, 0.9, 0.4, -0.2],
            [-0.2, 0.4, 1.1, 0.3],
            [0.5, -0.1, 0.2, 0.8],
        ]
        let groupMasks = [
            [2.0, 1.0, 0.0, 0.0],
            [0.0, 0.5, 1.5, 1.0],
        ]
        let groupWeights = [0.65, 0.35]
        let classWeights = [[1.2, -0.4, 0.8, 0.3], [-0.5, 1.4, 0.2, 0.9]]
        let classBias = [0.25, -0.15]
        let agg = SumOfPartsAggregator(groupMasks: groupMasks, groupWeights: groupWeights, classWeights: classWeights, classBias: classBias)
        let out = try agg.aggregate(patches: patches)
        #expect(out.additivityError < 1e-12)
        for k in classWeights.indices {
            let expected = zip(groupWeights, out.groupLogits[k]).reduce(classBias[k]) { $0 + $1.0 * $1.1 }
            #expect(abs(out.logits[k] - expected) < 1e-12)
        }
        let topClass = out.logits[0] >= out.logits[1] ? 0 : 1
        let patchSum = out.patchScores.reduce(classBias[topClass], +)
        #expect(abs(out.logits[topClass] - patchSum) < 1e-12)

        let del = try SumOfPartsAggregator.deletionCurve(patchScores: out.patchScores, steps: 4) { mask in
            patches.indices.reduce(0.0) { acc, idx in
                mask[idx] ? acc + out.patchScores[idx] : acc
            }
        }
        #expect(del.curve.count == 5)
        let auc = try #require(del.auc)
        #expect(auc.isFinite)
        #expect(del.curve.first?.fraction == 0.0)
        #expect(del.curve.last?.fraction == 1.0)
        #expect(abs((del.curve.last?.score ?? 1.0)) < 1e-12)
    }

    @Test("SigLIP-2 tiny fixture runs all 7 interpretable vision concept heads", arguments: VisionConceptHeadKind.allCases)
    func siglip2TinyFixtureHeads(_ head: VisionConceptHeadKind) async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "siglip2-1201-\(head.rawValue)-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        _ = try SigLIP2ParityFixture.create(at: dir, naFlex: true)
        let png = try VisionParityReference.solidPNG(width: 8, height: 8, rgb: (0.8, 0.25, 0.4))
        let image = try ImageInput(data: png.data, mime: "image/png")
        let service = try await EmbeddingService(embeddingModel: (id: "siglip2-tiny", directory: dir), rerankModel: nil)
        var req = VisionConceptRequest(
            image: image,
            head: head,
            concepts: ["a", "b", "c", "ab"],
            classLabels: ["a", "b"],
            interventions: head == .cbm ? [0: 1.5] : [:]
        )
        req.gridRows = 2
        req.gridCols = 2
        req.numPrototypes = 4
        req.numGroups = 2
        req.sparsityK = 2
        req.nmfIterations = 8
        req.curveSteps = 4
        let report = try await service.explainVisionConcepts(req)
        #expect(report.head == head)
        #expect(report.additivityError < 1e-12)
        #expect(report.patchHeatmap.count == 2)
        #expect(report.patchHeatmap[0].count == 2)
        #expect(report.logits.count == 2)
        #expect(report.logits.allSatisfy { $0.isFinite })
        #expect(report.deletionCurve.count == 5)
        #expect(report.deletionAUC != nil)
        if head == .qpm || head == .chiqpm {
            let ortho = try #require(report.orthogonalityError)
            #expect(ortho < 1e-12)
        }
        if head == .craft {
            let errs = try #require(report.reconstructionErrors)
            #expect(errs.count == 9)
        }
        if head == .cbm {
            let delta = try #require(report.interventionDelta)
            #expect(delta.count == 2)
        }
    }
}
