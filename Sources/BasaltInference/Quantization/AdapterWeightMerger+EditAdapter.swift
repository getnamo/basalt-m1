import BasaltCore
import Foundation
import MLX

enum EditMergeOp {
    case rank1Damp(unitU: MLXArray, alpha: Float)
    case rank1(output: MLXArray, input: MLXArray, scale: Float)
    case shift(start: Int, count: Int, values: MLXArray)
    case clip(factor: Float)
    case rows(rowIndices: [Int], replacement: MLXArray)

    func apply(to array: MLXArray, key: String) throws(WeightConverter.Failure) -> MLXArray {
        var current = array.asType(.float32)
        switch self {
        case .rank1Damp(let unitU, let alpha):
            current = try applyRank1Damp(current, unitU: unitU, alpha: alpha, key: key)
        case .rank1(let output, let input, let scale):
            current = try applyRank1(current, output: output, input: input, scale: scale, key: key)
        case .shift(let start, let count, let values):
            current = try applyShift(current, start: start, count: count, values: values, key: key)
        case .clip(let factor):
            current = try applyClip(current, factor: factor, key: key)
        case .rows(let rowIndices, let replacement):
            current = try applyRows(current, rowIndices: rowIndices, replacement: replacement, key: key)
        }
        eval(current)
        return current.asType(array.dtype)
    }

    private func applyRank1Damp(
        _ matrix: MLXArray,
        unitU: MLXArray,
        alpha: Float,
        key: String
    ) throws(WeightConverter.Failure) -> MLXArray {
        guard matrix.ndim == 2 else {
            throw .malformed("edit adapter \(key): expected 2D weight matrix, got \(matrix.shape)")
        }
        let rows = matrix.dim(0)
        guard unitU.size == rows else {
            throw .malformed("edit adapter \(key): rank1_damp vector size \(unitU.size) != \(rows)")
        }
        let uCol = unitU.reshaped(rows, 1)
        let uRow = unitU.reshaped(1, rows)
        return matrix - MLXArray(alpha) * matmul(uCol, matmul(uRow, matrix))
    }

    private func applyRank1(
        _ matrix: MLXArray,
        output: MLXArray,
        input: MLXArray,
        scale: Float,
        key: String
    ) throws(WeightConverter.Failure) -> MLXArray {
        guard matrix.ndim == 2 else {
            throw .malformed("edit adapter \(key): expected 2D weight matrix, got \(matrix.shape)")
        }
        let (rows, cols) = (matrix.dim(0), matrix.dim(1))
        guard output.size == rows, input.size == cols else {
            throw .malformed("edit adapter \(key): rank1 shapes [\(output.size)], [\(input.size)] incompatible with [\(rows), \(cols)]")
        }
        return matrix + MLXArray(scale) * matmul(output.reshaped(rows, 1), input.reshaped(1, cols))
    }

    private func applyShift(
        _ target: MLXArray,
        start: Int,
        count: Int,
        values: MLXArray,
        key: String
    ) throws(WeightConverter.Failure) -> MLXArray {
        guard start >= 0, count > 0, start <= Int.max - count, start + count <= target.size else {
            throw .malformed("edit adapter \(key): invalid shift slice [\(start)..<\(start + count)) for size \(target.size)")
        }
        let flatVals = values.asType(.float32).flattened()
        guard flatVals.size == count || flatVals.size == 1 else {
            throw .malformed("edit adapter \(key): shift expects \(count) or 1 values, got \(flatVals.size)")
        }
        let flatTarget = target.flattened()
        let delta = flatVals.size == 1 ? MLXArray.full([count], values: flatVals[0]) : flatVals
        let end = start + count
        var segments: [MLXArray] = []
        if start > 0 { segments.append(flatTarget[0 ..< start]) }
        segments.append(flatTarget[start ..< end] + delta)
        if end < target.size { segments.append(flatTarget[end ..< target.size]) }
        return (segments.count == 1 ? segments[0] : concatenated(segments, axis: 0)).reshaped(target.shape)
    }

    private func applyClip(
        _ target: MLXArray,
        factor: Float,
        key: String
    ) throws(WeightConverter.Failure) -> MLXArray {
        guard target.size > 0 else {
            throw .malformed("edit adapter \(key): cannot clip empty tensor")
        }
        let absSorted = sorted(abs(target).flattened())
        let count = absSorted.size
        let median = count % 2 == 1
            ? absSorted[count / 2]
            : (absSorted[count / 2 - 1] + absSorted[count / 2]) * Float(0.5)
        let bound = maximum(median * factor, MLXArray(Float(0)))
        return MLX.clip(target, min: -bound, max: bound)
    }

    private func applyRows(
        _ matrix: MLXArray,
        rowIndices: [Int],
        replacement: MLXArray,
        key: String
    ) throws(WeightConverter.Failure) -> MLXArray {
        guard matrix.ndim == 2 else {
            throw .malformed("edit adapter \(key): rows requires 2D matrix, got \(matrix.shape)")
        }
        let (rows, cols) = (matrix.dim(0), matrix.dim(1))
        guard rowIndices.allSatisfy({ $0 >= 0 && $0 < rows }) else {
            throw .malformed("edit adapter \(key): row index out of bounds 0..<\(rows)")
        }
        guard replacement.size == rowIndices.count * cols else {
            throw .malformed("edit adapter \(key): rows values size \(replacement.size) != \(rowIndices.count * cols)")
        }
        let edited = contiguous(matrix) + MLXArray(Float(0))
        edited[MLXArray(rowIndices.map(Int32.init))] = replacement.asType(.float32).reshaped(rowIndices.count, cols)
        return edited
    }
}

struct EditAdapterMergePayload {
    let weightOps: [String: [EditMergeOp]]
    let tensorOps: [String: [EditMergeOp]]

    static func apply(_ ops: [EditMergeOp], to array: MLXArray, key: String) throws(WeightConverter.Failure) -> MLXArray {
        var current = array
        for op in ops {
            current = try op.apply(to: current, key: key)
        }
        return current
    }

    private struct CollectContext {
        let adapter: EditAdapter
        let keys: [String: URL]
        let tensorShapes: [String: [Int]]
        var scope: EditTargetScope { adapter.program.targetScope ?? .textBackboneOnly }
    }

    static func load(directory: URL, keys: [String: URL]) throws(WeightConverter.Failure) -> EditAdapterMergePayload {
        let adapter: EditAdapter
        do {
            adapter = try EditAdapter.from(directory: directory)
        } catch {
            throw .malformed("edit adapter at \(directory.path) is invalid: \(error.localizedDescription)")
        }
        guard adapter.program.approval == .approved else {
            throw .refused("edit adapter '\(directory.lastPathComponent)' has approval status '\(adapter.program.approval.rawValue)'; approve explicitly via `basalt selfedit --accept-edit \(directory.path)` before fusing")
        }
        let tensorShapes = loadTensorShapes(from: keys)
        let floatValues = adapter.tensors.mapValues { $0.asType(.float32).asArray(Float.self) }
        try validateProgram(adapter.program, tensorShapes: nil, tensorValues: floatValues, directory: directory)
        var weightOps: [String: [EditMergeOp]] = [:]
        var tensorOps: [String: [EditMergeOp]] = [:]
        var resolvedOps: [EditOp] = []
        resolvedOps.reserveCapacity(adapter.program.ops.count)
        let context = CollectContext(adapter: adapter, keys: keys, tensorShapes: tensorShapes)
        for op in adapter.program.ops {
            let resolved = try collectOp(op, context: context, weightOps: &weightOps, tensorOps: &tensorOps)
            resolvedOps.append(resolved)
        }
        var resolvedProgram = adapter.program
        resolvedProgram.ops = resolvedOps
        try validateProgram(
            resolvedProgram,
            tensorShapes: tensorShapes.isEmpty ? nil : tensorShapes,
            tensorValues: floatValues,
            directory: directory
        )
        return EditAdapterMergePayload(weightOps: weightOps, tensorOps: tensorOps)
    }

    private static func collectOp(
        _ op: EditOp,
        context: CollectContext,
        weightOps: inout [String: [EditMergeOp]],
        tensorOps: inout [String: [EditMergeOp]]
    ) throws(WeightConverter.Failure) -> EditOp {
        switch op {
        case .rank1Damp(let module, let vectorKey, let alpha):
            let base = try matchedBase(module, keys: context.keys)
            try ensureAllowedTarget(base, scope: context.scope)
            let unit = try normalizedUnitVector(key: vectorKey, in: context.adapter, target: module)
            weightOps[base, default: []].append(.rank1Damp(unitU: unit, alpha: alpha))
            return .rank1Damp(module: base, vectorKey: vectorKey, alpha: alpha)
        case .rank1(let module, let outputKey, let inputKey, let scale):
            let base = try matchedBase(module, keys: context.keys)
            try ensureAllowedTarget(base, scope: context.scope)
            let outArr = try requireTensor(outputKey, in: context.adapter)
            let inArr = try requireTensor(inputKey, in: context.adapter)
            weightOps[base, default: []].append(.rank1(output: outArr, input: inArr, scale: scale))
            return .rank1(module: base, outputKey: outputKey, inputKey: inputKey, scale: scale)
        case .shift(let tensor, let start, let count, let valueKey):
            let matched = try matchedTensor(tensor, keys: context.keys)
            try ensureAllowedShift(matched: matched, start: start, count: count, valueKey: valueKey, context: context)
            let vals = try requireTensor(valueKey, in: context.adapter)
            appendShift(matched: matched, start: start, count: count, vals: vals, weightOps: &weightOps, tensorOps: &tensorOps)
            return .shift(tensor: matched, start: start, count: count, valueKey: valueKey)
        case .shiftMatched(let pattern, let start, let count, let valueKey):
            let matchedKeys = context.keys.keys.filter { EditProgramValidator.matchesPattern($0, pattern: pattern) }.sorted()
            guard !matchedKeys.isEmpty else {
                throw .malformed("edit adapter shift_matched pattern '\(pattern)' matched no tensors in source model")
            }
            let vals = try requireTensor(valueKey, in: context.adapter)
            for matched in matchedKeys {
                try ensureAllowedShift(matched: matched, start: start, count: count, valueKey: valueKey, context: context)
                appendShift(matched: matched, start: start, count: count, vals: vals, weightOps: &weightOps, tensorOps: &tensorOps)
            }
            return op
        case .clip(let tensor, let factor):
            let base = try resolveEditableWeightBase(tensor, context: context)
            weightOps[base, default: []].append(.clip(factor: factor))
            return .clip(tensor: "\(base).weight", factor: factor)
        case .rows(let tensor, let rowIndices, let valuesKey):
            let base = try resolveEditableWeightBase(tensor, context: context)
            let repl = try requireTensor(valuesKey, in: context.adapter)
            weightOps[base, default: []].append(.rows(rowIndices: rowIndices, replacement: repl))
            return .rows(tensor: "\(base).weight", rowIndices: rowIndices, valuesKey: valuesKey)
        }
    }

    private static func loadTensorShapes(from keys: [String: URL]) -> [String: [Int]] {
        var shapes: [String: [Int]] = [:]
        var visited: Set<URL> = []
        for rawURL in keys.values {
            let resolvedURL = rawURL.resolvingSymlinksInPath()
            guard visited.insert(resolvedURL).inserted else { continue }
            let size = (try? FileManager.default.attributesOfItem(atPath: resolvedURL.path)[.size] as? Int64) ?? 0
            if case .success(let hdr) = ModelInspector.readSafetensors(at: resolvedURL, fileSize: size) {
                for (key, info) in hdr.tensors {
                    shapes[key] = info.shape
                }
            }
        }
        return shapes
    }

    private static func validateProgram(
        _ program: EditProgram,
        tensorShapes: [String: [Int]]?,
        tensorValues: [String: [Float]],
        directory: URL
    ) throws(WeightConverter.Failure) {
        do {
            try EditProgramValidator.validate(program, tensorShapes: tensorShapes, tensorValues: tensorValues)
        } catch {
            switch error {
            case .forbiddenTarget, .wholeTensorRescale:
                throw .refused("edit adapter '\(directory.lastPathComponent)' refused: \(error.description)")
            default:
                throw .malformed("edit adapter '\(directory.lastPathComponent)' invalid: \(error.description)")
            }
        }
    }

    private static func ensureAllowedTarget(_ target: String, scope: EditTargetScope) throws(WeightConverter.Failure) {
        if let forbidden = EditProgramValidator.forbiddenTargetKind(for: target, scope: scope) {
            throw .refused("edit adapter target '\(target)' is forbidden (\(forbidden.rawValue))")
        }
        if EditProgramValidator.isScaleTensor(target) {
            throw .refused("edit adapter target '\(target)' mutates scale parameters")
        }
    }

    private static func ensureAllowedShift(
        matched: String,
        start: Int,
        count: Int,
        valueKey: String,
        context: CollectContext
    ) throws(WeightConverter.Failure) {
        if let forbidden = EditProgramValidator.forbiddenTargetKind(for: matched, scope: context.scope) {
            throw .refused("edit adapter shift target '\(matched)' is forbidden (\(forbidden.rawValue))")
        }
        let shape = context.tensorShapes[matched]
        let candidate = EditOp.shift(tensor: matched, start: start, count: count, valueKey: valueKey)
        if EditProgramValidator.isScaleTensor(matched), !EditProgramValidator.isPartialExpertScaleShift(candidate, shape: shape) {
            throw .refused("edit adapter shift target '\(matched)' mutates scale parameters")
        }
        if let shape {
            let total = shape.reduce(1, *)
            if start == 0, count == total, (EditProgramValidator.isNormWeight(matched) || (shape.count >= 2 && matched.hasSuffix(".weight"))) {
                throw .refused("edit adapter shift target '\(matched)' rescales the whole tensor")
            }
        }
    }

    private static func resolveEditableWeightBase(
        _ tensor: String,
        context: CollectContext
    ) throws(WeightConverter.Failure) -> String {
        guard tensor.hasSuffix(".weight") else {
            throw .malformed("edit adapter target '\(tensor)' must end with .weight")
        }
        let base = try matchedBase(String(tensor.dropLast(".weight".count)), keys: context.keys)
        let matchedWeight = "\(base).weight"
        try ensureAllowedTarget(matchedWeight, scope: context.scope)
        if EditProgramValidator.isNormWeight(matchedWeight) {
            throw .refused("edit adapter target '\(matchedWeight)' is a norm weight")
        }
        if let shape = context.tensorShapes[matchedWeight], shape.count != 2 {
            throw .malformed("edit adapter target '\(matchedWeight)' requires 2D weight matrix, got \(shape)")
        }
        return base
    }
}

extension EditAdapterMergePayload {
    fileprivate static func appendShift(
        matched: String,
        start: Int,
        count: Int,
        vals: MLXArray,
        weightOps: inout [String: [EditMergeOp]],
        tensorOps: inout [String: [EditMergeOp]]
    ) {
        let entry = EditMergeOp.shift(start: start, count: count, values: vals)
        if matched.hasSuffix(".weight") {
            let base = String(matched.dropLast(".weight".count))
            weightOps[base, default: []].append(entry)
        } else {
            tensorOps[matched, default: []].append(entry)
        }
    }

    fileprivate static func matchedBase(_ module: String, keys: [String: URL]) throws(WeightConverter.Failure) -> String {
        guard let base = LoRAUpdate.matchedWeightBase(module, in: keys) else {
            throw .malformed("edit adapter target '\(module)' matches no linear weight in source model")
        }
        return base
    }

    fileprivate static func matchedTensor(_ tensor: String, keys: [String: URL]) throws(WeightConverter.Failure) -> String {
        guard let matched = LoRAUpdate.matchedKey(tensor, in: keys) else {
            throw .malformed("edit adapter tensor '\(tensor)' matches no tensor in source model")
        }
        return matched
    }

    fileprivate static func requireTensor(_ key: String, in adapter: EditAdapter) throws(WeightConverter.Failure) -> MLXArray {
        guard let stored = adapter.tensors[key] else {
            throw .malformed("edit adapter missing operand tensor '\(key)'")
        }
        return stored.reshaped(stored.shape)
    }

    fileprivate static func normalizedUnitVector(
        key: String,
        in adapter: EditAdapter,
        target: String
    ) throws(WeightConverter.Failure) -> MLXArray {
        let raw = try requireTensor(key, in: adapter).flattened().asType(.float32)
        eval(raw)
        let floats = raw.asArray(Float.self)
        var normSq = 0.0
        for val in floats {
            let d = Double(val)
            normSq += d * d
        }
        let norm = normSq.squareRoot()
        guard norm.isFinite, norm > 0 else {
            throw .malformed("edit adapter \(target): rank1_damp vector '\(key)' has invalid norm \(norm)")
        }
        return raw / Float(norm)
    }
}
