import Foundation
import MLX
import MLXLMCommon

final class Inkling2WindowKVCache: KVCache {
    let window: Int
    private var keys: MLXArray?
    private var values: MLXArray?
    private(set) var offset = 0
    private(set) var firstPosition = 0

    init(window: Int) {
        self.window = window
    }

    var maxSize: Int? { window }
    var isTrimmable: Bool { firstPosition == 0 }

    func isTrimmable(after positions: Int) -> Bool { positions >= 0 }

    func innerState() -> [MLXArray] { [keys, values].compactMap { $0 } }

    var state: [MLXArray] {
        get { [keys, values].compactMap { $0 } }
        set {
            guard newValue.count == 2 else {
                (keys, values, firstPosition, lastKeyStart) = (nil, nil, 0, 0)
                return
            }
            (keys, values) = (newValue[0], newValue[1])
            firstPosition = max(0, offset - newValue[0].dim(2))
            lastKeyStart = firstPosition
        }
    }

    var metaState: [String] {
        get { [String(offset), String(firstPosition)] }
        set {
            guard newValue.count == 2, let stored = Int(newValue[0]), let first = Int(newValue[1]) else { return }
            (offset, firstPosition, lastKeyStart) = (stored, first, first)
        }
    }

    func update(keys newKeys: MLXArray, values newValues: MLXArray) -> (MLXArray, MLXArray) {
        let length = newKeys.dim(2)
        if let keys, let values {
            self.keys = concatenated([keys, newKeys], axis: 2)
            self.values = concatenated([values, newValues], axis: 2)
        } else {
            (keys, values) = (newKeys, newValues)
        }
        offset += length
        let held = self.keys!.dim(2)
        let needed = window - 1 + length
        let start = max(0, held - needed)
        let visibleKeys = self.keys![0..., 0..., start..., 0...]
        let visibleValues = self.values![0..., 0..., start..., 0...]
        let keyStart = firstPosition + start
        if held > 2 * window + length {
            let keep = max(0, held - (window - 1 + length))
            self.keys = self.keys![0..., 0..., keep..., 0...] + 0
            self.values = self.values![0..., 0..., keep..., 0...] + 0
            firstPosition += keep
        }
        lastKeyStart = keyStart
        return (visibleKeys, visibleValues)
    }

    private(set) var lastKeyStart = 0

    func trim(_ n: Int) -> Int {
        guard n > 0, let keys, let values else { return 0 }
        let removable = firstPosition == 0 ? min(n, keys.dim(2)) : min(n, max(0, keys.dim(2) - (window - 1)))
        let remaining = keys.dim(2) - removable
        if remaining == 0 {
            self.keys = nil
            self.values = nil
            lastKeyStart = firstPosition
        } else {
            self.keys = keys[0..., 0..., ..<remaining, 0...]
            self.values = values[0..., 0..., ..<remaining, 0...]
        }
        offset -= removable
        return removable
    }

    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        n > 1 ? .causal : .none
    }

    func copy() -> any KVCache {
        let copied = Inkling2WindowKVCache(window: window)
        (copied.keys, copied.values, copied.offset, copied.firstPosition, copied.lastKeyStart) = (keys, values, offset, firstPosition, lastKeyStart)
        return copied
    }
}
