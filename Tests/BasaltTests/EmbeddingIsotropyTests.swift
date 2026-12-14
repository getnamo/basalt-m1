import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Isotropy of an embedding set: effective rank and the Epps-Pulley statistic SIGReg optimises (#930)", .serialized)
struct EmbeddingIsotropyTests {
    @Test("An isotropic Gaussian set has a higher effective rank and a lower Epps-Pulley statistic than a rank-4 set of the same shape")
    func gaussianBeatsRankDeficient() throws {
        let gaussian = MLXRandom.normal([512, 32], dtype: .float32, key: MLXRandom.key(1))
        let mixing = MLXRandom.normal([4, 32], dtype: .float32, key: MLXRandom.key(2))
        let deficient = MLX.matmul(MLXRandom.normal([512, 4], dtype: .float32, key: MLXRandom.key(3)), mixing)
        let isotropic = try EmbeddingIsotropy.measure(gaussian, sliceCount: 256)
        let collapsed = try EmbeddingIsotropy.measure(deficient, sliceCount: 256)
        #expect(isotropic.count == 512 && isotropic.dimensions == 32 && isotropic.eppsPulleyRows == 512)
        #expect(isotropic.effectiveRank > 28 && isotropic.effectiveRank <= 32, "\(isotropic)")
        #expect(collapsed.effectiveRank < 6, "\(collapsed)")
        #expect(isotropic.eppsPulley.isFinite && isotropic.eppsPulley < collapsed.eppsPulley, "\(isotropic) against \(collapsed)")
    }

    @Test("The statistic is the loss's own SIGReg value on the centred set scaled to unit mean variance, and does not change with the embedding scale")
    func sharesTheLossPath() throws {
        let embeddings = MLXRandom.normal([256, 16], dtype: .float32, key: MLXRandom.key(4)) * Float(0.05) + Float(3)
        let centered = embeddings - embeddings.mean(axis: 0, keepDims: true)
        let variance = (centered * centered).mean().item(Float.self)
        let expected = LeJEPALoss(sliceCount: 64).sigRegLoss(centered / variance.squareRoot(), seed: 9).item(Float.self)
        let measured = try EmbeddingIsotropy.measure(embeddings, sliceCount: 64, seed: 9)
        let rescaled = try EmbeddingIsotropy.measure(embeddings * Float(40), sliceCount: 64, seed: 9)
        #expect(abs(measured.eppsPulley - Double(expected)) < 1e-3 * Double(max(expected, 1)), "\(measured.eppsPulley) against \(expected)")
        #expect(abs(measured.eppsPulley - rescaled.eppsPulley) < 1e-3 * max(measured.eppsPulley, 1))
        #expect(abs(measured.effectiveRank - rescaled.effectiveRank) < 1e-3)
    }

    @Test("A single row and a constant set are refused")
    func refusesDegenerateSets() {
        #expect(throws: BasaltError.self) { try EmbeddingIsotropy.measure(MLXArray.zeros([1, 8], type: Float.self)) }
        #expect(throws: BasaltError.self) { try EmbeddingIsotropy.measure(MLXArray.ones([16, 8], type: Float.self)) }
    }
}
