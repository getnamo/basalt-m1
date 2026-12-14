import BasaltCore
import Foundation
import MLX
import MLXLMCommon

package enum NVFP4OddGroupPolicy: String, Sendable, Equatable {
    case keepDense
    case refuse
}

package struct OddGroupFinding: Sendable, Equatable {
    package enum Reason: String, Sendable, Equatable {
        case colsNotMultipleOfGroupSize
        case oddGroupCount
        case scaleGroupMismatch
    }

    package let stem: String
    package let cols: Int
    package let groupCount: Int
    package let reason: Reason
}

package struct OddGroupAuditReport: Sendable, Equatable {
    package var findings: [OddGroupFinding] = []
    package var keptDenseStems: [String] = []
    package var isClean: Bool { findings.isEmpty }
    package var hasOddGroups: Bool { !findings.isEmpty }
}

extension ModelOptImporter {
    package static func unpackedColumnCount(for weight: MLXArray) -> Int {
        guard weight.ndim >= 1 else { return 0 }
        return switch weight.dtype {
        case .uint8: weight.dim(-1) * 2
        case .uint32: weight.dim(-1) * 8
        default: weight.dim(-1)
        }
    }

    package static func oddGroupFinding(
        stem: String,
        weight: MLXArray,
        scale: MLXArray,
        groupSize: Int = 16
    ) -> OddGroupFinding? {
        let cols = unpackedColumnCount(for: weight)
        let groups = scale.ndim >= 1 ? scale.dim(-1) : 0
        guard weight.ndim >= 2, cols > 0, cols.isMultiple(of: groupSize) else {
            return OddGroupFinding(stem: stem, cols: cols, groupCount: groups, reason: .colsNotMultipleOfGroupSize)
        }
        let expectedGroups = cols / groupSize
        guard groups == expectedGroups else {
            return OddGroupFinding(stem: stem, cols: cols, groupCount: groups, reason: .scaleGroupMismatch)
        }
        guard groups.isMultiple(of: 2) else {
            return OddGroupFinding(stem: stem, cols: cols, groupCount: groups, reason: .oddGroupCount)
        }
        return nil
    }

    package static func auditOddGroups(in arrays: [String: MLXArray], groupSize: Int = 16) -> OddGroupAuditReport {
        var report = OddGroupAuditReport()
        for key in arrays.keys.sorted() where key.hasSuffix(".weight") {
            let stem = String(key.dropLast(".weight".count))
            guard kind(stem: stem, in: arrays) == .nvfp4,
                  let weight = arrays[key],
                  let scale = arrays[stem + ".weight_scale"],
                  let finding = oddGroupFinding(stem: stem, weight: weight, scale: scale, groupSize: groupSize) else {
                continue
            }
            report.findings.append(finding)
        }
        return report
    }

    static func preferredDenseDType(in arrays: [String: MLXArray]) -> DType {
        for key in arrays.keys.sorted() where !isCompanion(key) {
            guard let array = arrays[key] else { continue }
            if array.dtype == .bfloat16 || array.dtype == .float16 || array.dtype == .float32 {
                return array.dtype
            }
        }
        return .bfloat16
    }

    static func dequantizeNVFP4Dense(
        stem: String,
        arrays: [String: MLXArray],
        groupSize: Int,
        dtype: DType
    ) throws(Refused) -> MLXArray {
        guard let weight = arrays[stem + ".weight"],
              let scale = arrays[stem + ".weight_scale"],
              let scale2 = arrays[stem + ".weight_scale_2"],
              weight.ndim == 2,
              scale.ndim == 2,
              scale.dim(0) == weight.dim(0) else {
            throw Refused(description: "\(stem) has malformed NVFP4 tensors for dense fallback")
        }
        let cols = unpackedColumnCount(for: weight)
        let s2 = scale2.asType(.float32).reshaped([])
        if cols > 0, cols.isMultiple(of: groupSize), scale.dim(-1) == cols / groupSize {
            let packed = weight.dtype == .uint8 ? weight.view(dtype: .uint32) : weight
            guard packed.dtype == .uint32 else {
                throw Refused(description: "\(stem) has unsupported NVFP4 weight dtype \(weight.dtype)")
            }
            let deq = MLX.dequantized(packed, scales: scale.asType(.uint8), biases: nil, groupSize: groupSize, bits: 4, mode: .nvfp4, dtype: .float32)
            return (deq * s2).asType(dtype)
        }
        guard weight.dtype == .uint8, cols > 0, scale.dim(-1) * groupSize >= cols else {
            throw Refused(description: "\(stem) has malformed NVFP4 shape \(weight.shape) / scales \(scale.shape) for group_size \(groupSize)")
        }
        let raw = weight.asType(.uint32)
        let nibbles = stacked([raw & UInt32(0x0F), (raw >> UInt32(4)) & UInt32(0x0F)], axis: -1)
            .reshaped([weight.dim(0), cols])
        let fp4Table = MLXArray([Float(0), 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6])
        let vals = fp4Table.take(nibbles.asType(.int32), axis: 0)
        let expandedScales = repeated(fromFP8(scale.asType(.uint8), dtype: .float32), count: groupSize, axis: -1)[0..., ..<cols]
        return (vals * expandedScales * s2).asType(dtype)
    }

    func convertNVFP4(
        stem: String,
        arrays: [String: MLXArray],
        denseDType: DType,
        summary: inout Summary
    ) throws(Refused) -> [String: MLXArray] {
        let scale = arrays[stem + ".weight_scale"]!
        let scale2 = arrays[stem + ".weight_scale_2"]!
        if let finding = Self.oddGroupFinding(stem: stem, weight: arrays[stem + ".weight"]!, scale: scale, groupSize: groupSize) {
            return try handleOddGroupNVFP4(finding: finding, arrays: arrays, denseDType: denseDType, summary: &summary)
        }
        summary.nvfp4 += 1
        return Self.nvfp4(stem: stem, weight: arrays[stem + ".weight"]!, scale: scale, scale2: scale2)
    }

    func handleOddGroupNVFP4(
        finding: OddGroupFinding,
        arrays: [String: MLXArray],
        denseDType: DType,
        summary: inout Summary
    ) throws(Refused) -> [String: MLXArray] {
        switch oddGroupPolicy {
        case .refuse:
            throw Refused(
                description: "\(finding.stem) has unsafe NVFP4 dimensions (cols=\(finding.cols), groups=\(finding.groupCount), reason=\(finding.reason.rawValue)); refusing under strict odd-group policy (#782)"
            )
        case .keepDense:
            let dense = try Self.dequantizeNVFP4Dense(stem: finding.stem, arrays: arrays, groupSize: groupSize, dtype: denseDType)
            summary.plain += 1
            summary.oddGroupReport.findings.append(finding)
            summary.oddGroupReport.keptDenseStems.append(finding.stem)
            var out = [finding.stem + ".weight": dense]
            out[finding.stem + ".bias"] = arrays[finding.stem + ".bias"]
            return out
        }
    }

    static func keptDensePaths(summary: Summary, model: any LanguageModel) -> Set<String> {
        guard !summary.oddGroupReport.keptDenseStems.isEmpty else { return [] }
        let targets = switchTargets(model)
        var paths: Set<String> = []
        for stem in summary.oddGroupReport.keptDenseStems {
            if let expert = expertKey(stem),
               let layer = expert.prefix.firstMatch(of: /layers\.(\d+)\./)?.1,
               let target = targets["\(layer).\(expert.projection)"] {
                paths.insert(target)
            } else {
                paths.formUnion(MixedBits.loaderNames(stem))
            }
        }
        return paths
    }
}
