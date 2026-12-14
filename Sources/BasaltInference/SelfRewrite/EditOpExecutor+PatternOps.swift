import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension EditOpExecutor {
    struct ShiftMatchedSpec {
        let pattern: String
        let start: Int
        let count: Int
        let values: MLXArray
        let index: Int
    }

    static func applyShiftMatched(
        _ spec: ShiftMatchedSpec,
        on model: Module,
        context: inout ExecutionContext
    ) throws -> SingleOpOutcome {
        let matches = matchingShiftNames(pattern: spec.pattern, in: model)
        guard !matches.isEmpty else {
            throw EditValidationError.missingTensor(key: spec.pattern)
        }
        var undoEntries: [EditUndoEntry] = []
        var editedShifts = Set<String>()
        var loraModules = Set<String>()
        let savedScales = context.loraScales
        do {
            for name in matches {
                let single = ShiftSpec(
                    tensorName: name,
                    start: spec.start,
                    count: spec.count,
                    values: spec.values,
                    index: spec.index
                )
                let outcome = try applyShift(single, on: model, context: context)
                undoEntries.append(contentsOf: outcome.undoEntries)
                editedShifts.formUnion(outcome.editedShifts)
                loraModules.formUnion(outcome.loraModules)
            }
        } catch {
            try? undo(undoEntries, in: model, loraScales: &context.loraScales)
            context.loraScales = savedScales
            throw error
        }
        return SingleOpOutcome(
            metrics: EditOpMetrics(opIndex: spec.index, target: spec.pattern),
            undoEntries: undoEntries,
            editedShifts: editedShifts,
            editedLayers: [],
            loraModules: loraModules
        )
    }

    private static func matchingShiftNames(pattern: String, in model: Module) -> [String] {
        var seen = Set<String>()
        var names: [String] = []
        for (name, _) in model.parameters().flattened() where seen.insert(name).inserted {
            if EditProgramValidator.matchesPattern(name, pattern: pattern) {
                names.append(name)
            }
        }
        return names.sorted()
    }
}
