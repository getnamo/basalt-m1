import BasaltEnvs
import Foundation
import MLX
import MLXNN

public final class PolygamesRelativeCoordinateEncoder: Module {
    @ModuleInfo(key: "fc1") public var fc1: Linear
    @ModuleInfo(key: "fc2") public var fc2: Linear
    @ParameterInfo(key: "residual_scale") public var residualScale: MLXArray

    public let dimensions: Int

    public init(dimensions: Int) {
        self.dimensions = dimensions
        let hidden = max(16, dimensions / 2)
        _fc1.wrappedValue = Linear(4, hidden)
        _fc2.wrappedValue = Linear(hidden, dimensions)
        _residualScale.wrappedValue = MLXArray([Float(0.25)])
        super.init()
    }

    public func callAsFunction(relativeCoordinates: MLXArray) -> MLXArray {
        let h = silu(fc1(relativeCoordinates.asType(.float32)))
        return fc2(h) * residualScale
    }

    public func encode(
        tokens: MLXArray,
        relativeCoordinates: [Float],
        conditionEncoder: SolverConditionEncoder
    ) -> MLXArray {
        let seqLen = tokens.dim(1)
        let coordTensor = MLXArray(relativeCoordinates).reshaped(1, seqLen, 4)
        let geomBias = self(relativeCoordinates: coordTensor)
        var h = conditionEncoder.tokenEmbed(tokens).asType(.float32) + conditionEncoder.posEmbed[0..., 0 ..< seqLen, 0...] + geomBias
        for block in conditionEncoder.blocks {
            h = block(h)
        }
        return SolverMath.rmsNorm0(MLX.mean(SolverMath.rmsNorm0(h), axis: 1))
    }
}
