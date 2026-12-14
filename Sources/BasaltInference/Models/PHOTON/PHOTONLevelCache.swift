import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public final class PHOTONLevelCache: KVCache {
    public let numLayers: Int
    public let chunkFactor: Int
    public let maxDecoderSpan: Int
    public private(set) var encoderReleased = false
    public var offset = 0
    private var slots: [MLXArray?]
    private var pendingSlotIndices: [Int]?
    private var compactSlotsCount: Int?

    private enum ExtraSlot {
        static let encoderChunkBuffer = 0
        static let decoderReconstructionBuffer = 1
        static let activeLatent = 2
        static let lastDecoderOutput = 3
        static let lastEncoderOutput = 4
        static let count = 5
    }

    public init(configuration: PHOTONConfiguration, levelIndex: Int) {
        self.numLayers = configuration.numLayers
        self.chunkFactor = configuration.chunkFactors[levelIndex]
        self.maxDecoderSpan = configuration.conditioningLengths[levelIndex] + configuration.chunkFactors[levelIndex]
        self.slots = Array(repeating: nil, count: 4 * configuration.numLayers + ExtraSlot.count)
    }

    init(numLayers: Int, chunkFactor: Int, maxDecoderSpan: Int) {
        self.numLayers = numLayers
        self.chunkFactor = chunkFactor
        self.maxDecoderSpan = maxDecoderSpan
        self.slots = Array(repeating: nil, count: 4 * numLayers + ExtraSlot.count)
    }

    public subscript(index: Int) -> MLXArray? {
        get { slots[index] }
        set { slots[index] = newValue }
    }

    public var maxSize: Int? { nil }
    public var isTrimmable: Bool { false }
    public func isTrimmable(after positions: Int) -> Bool { false }
    public func innerState() -> [MLXArray] { slots.compactMap { $0 } }

    public var state: [MLXArray] {
        get { innerState() }
        set {
            slots = Array(repeating: nil, count: slots.count)
            if let indices = pendingSlotIndices, indices.count == newValue.count {
                assignSlots(values: newValue, indices: indices)
                pendingSlotIndices = nil
                compactSlotsCount = nil
            } else {
                for idx in 0 ..< min(slots.count, newValue.count) {
                    slots[idx] = newValue[idx]
                }
                compactSlotsCount = newValue.count
            }
        }
    }

    public var metaState: [String] {
        get {
            let indices = slots.enumerated()
                .compactMap { $0.element == nil ? nil : String($0.offset) }
                .joined(separator: ",")
            return [String(offset), encoderReleased ? "1" : "0", indices]
        }
        set {
            if let first = newValue.first, let stored = Int(first) {
                offset = max(0, stored)
            }
            if newValue.count > 1 {
                encoderReleased = newValue[1] == "1"
            }
            if newValue.count > 2 {
                restoreSlotIndices(newValue[2].split(separator: ",").compactMap { Int($0) })
            }
        }
    }

    public var encoderKVPositions: Int { self[0]?.dim(2) ?? 0 }
    public var decoderWindowPositions: Int { self[2 * numLayers]?.dim(2) ?? 0 }
    public var encoderKVBytes: Int64 { sumSlotBytes(0 ..< (2 * numLayers)) }
    public var decoderKVBytes: Int64 { sumSlotBytes((2 * numLayers) ..< (4 * numLayers)) }
    public var scratchBytes: Int64 { sumSlotBytes((4 * numLayers) ..< (4 * numLayers + ExtraSlot.count)) }

    public var activeLatent: MLXArray? {
        get { self[4 * numLayers + ExtraSlot.activeLatent] }
        set { self[4 * numLayers + ExtraSlot.activeLatent] = newValue }
    }

    public var lastDecoderOutput: MLXArray? {
        get { self[4 * numLayers + ExtraSlot.lastDecoderOutput] }
        set { self[4 * numLayers + ExtraSlot.lastDecoderOutput] = newValue }
    }

    public var lastEncoderOutput: MLXArray? {
        get { self[4 * numLayers + ExtraSlot.lastEncoderOutput] }
        set { self[4 * numLayers + ExtraSlot.lastEncoderOutput] = newValue }
    }

    public var bufferedEncoderCount: Int {
        self[4 * numLayers + ExtraSlot.encoderChunkBuffer]?.dim(1) ?? 0
    }

    public var bufferedDecoderReconstructionCount: Int {
        self[4 * numLayers + ExtraSlot.decoderReconstructionBuffer]?.dim(1) ?? 0
    }

    public func releaseEncoderState() {
        for slot in 0 ..< (2 * numLayers) {
            self[slot] = nil
        }
        self[4 * numLayers + ExtraSlot.encoderChunkBuffer] = nil
        self[4 * numLayers + ExtraSlot.lastEncoderOutput] = nil
        encoderReleased = true
    }

    public func resetDecoder() {
        for slot in (2 * numLayers) ..< (4 * numLayers) {
            self[slot] = nil
        }
    }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        (keys, values)
    }

    @discardableResult
    public func trim(_ n: Int) -> Int { 0 }

    public func makeMask(
        n: Int,
        windowSize: Int?,
        returnArray: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if n == 1 { return .none }
        if returnArray || (windowSize != nil && n > windowSize!) {
            return .array(createCausalMask(n: n, offset: offset, windowSize: windowSize))
        }
        return .causal
    }

    public func copy() -> any KVCache {
        let copied = PHOTONLevelCache(
            numLayers: numLayers,
            chunkFactor: chunkFactor,
            maxDecoderSpan: maxDecoderSpan
        )
        copied.slots = slots.map { $0.map { $0 + MLXArray(Float(0)).asType($0.dtype) } }
        copied.offset = offset
        copied.encoderReleased = encoderReleased
        return copied
    }
}

extension PHOTONLevelCache {
    func encoderCaches() -> [KVCache] {
        (0 ..< numLayers).map { PHOTONSlotKVCache(owner: self, layerIndex: $0, isDecoder: false) }
    }

    func decoderCaches() -> [KVCache] {
        (0 ..< numLayers).map { PHOTONSlotKVCache(owner: self, layerIndex: $0, isDecoder: true) }
    }

    func layerKVLength(layerIndex: Int, isDecoder: Bool) -> Int {
        let kSlot = (isDecoder ? 2 * numLayers : 0) + layerIndex
        return self[kSlot]?.dim(2) ?? 0
    }

    func appendLayerKV(
        layerIndex: Int,
        isDecoder: Bool,
        keys: MLXArray,
        values: MLXArray
    ) -> (MLXArray, MLXArray) {
        let kSlot = (isDecoder ? 2 * numLayers : 0) + layerIndex
        let vSlot = kSlot + numLayers
        let nextK = self[kSlot].map { concatenated([$0, keys], axis: 2) } ?? keys
        let nextV = self[vSlot].map { concatenated([$0, values], axis: 2) } ?? values
        if isDecoder {
            precondition(
                nextK.dim(2) <= maxDecoderSpan,
                "PHOTON decoder cache length \(nextK.dim(2)) exceeds bound \(maxDecoderSpan)"
            )
        }
        self[kSlot] = nextK
        self[vSlot] = nextV
        return (nextK, nextV)
    }

    func appendEncoderBuffer(_ tensor: MLXArray) {
        let slot = 4 * numLayers + ExtraSlot.encoderChunkBuffer
        self[slot] = self[slot].map { concatenated([$0, tensor], axis: 1) } ?? tensor
    }

    func takeEncoderBuffer() -> MLXArray? {
        let slot = 4 * numLayers + ExtraSlot.encoderChunkBuffer
        let value = self[slot]
        self[slot] = nil
        return value
    }

    func appendDecoderReconstruction(_ tensor: MLXArray) {
        let slot = 4 * numLayers + ExtraSlot.decoderReconstructionBuffer
        self[slot] = self[slot].map { concatenated([$0, tensor], axis: 1) } ?? tensor
    }

    func takeDecoderReconstruction() -> MLXArray? {
        let slot = 4 * numLayers + ExtraSlot.decoderReconstructionBuffer
        let value = self[slot]
        self[slot] = nil
        return value
    }

    private func assignSlots(values: [MLXArray], indices: [Int]) {
        for (slotIdx, array) in zip(indices, values) where slotIdx >= 0 && slotIdx < slots.count {
            slots[slotIdx] = array
        }
    }

    private func restoreSlotIndices(_ indices: [Int]) {
        if let compactCount = compactSlotsCount, indices.count == compactCount {
            let packed = (0 ..< compactCount).compactMap { slots[$0] }
            slots = Array(repeating: nil, count: slots.count)
            assignSlots(values: packed, indices: indices)
            compactSlotsCount = nil
            pendingSlotIndices = nil
        } else {
            pendingSlotIndices = indices
        }
    }

    private func sumSlotBytes(_ range: Range<Int>) -> Int64 {
        var total: Int64 = 0
        for idx in range {
            if let arr = self[idx] {
                total += Int64(arr.nbytes)
            }
        }
        return total
    }
}
