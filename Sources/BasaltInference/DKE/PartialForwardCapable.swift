import MLX
import MLXLMCommon

public protocol PartialForwardCapable: AnyObject {
    func partialForwardHiddenStates(
        tokens: MLXArray,
        throughLayer maxLayerIndex: Int
    ) throws -> [Int: MLXArray]
}
