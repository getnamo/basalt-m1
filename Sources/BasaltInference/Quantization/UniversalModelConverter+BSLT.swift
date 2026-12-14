import BasaltCore
import CryptoKit
import Foundation
import MLX

extension UniversalModelConverter {
    static func packageDirectoryAsBSLT(
        from stagedDir: URL,
        sourceURL: URL,
        to outputURL: URL,
        request: ModelConversionRequest,
        innerResult: ModelConversionResult,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) throws -> ModelConversionResult {
        onProgress(.init(phase: "packaging_bslt", completed: 4, total: 4, message: "Writing 16 KiB page-aligned .bslt artifact"))
        let arrays = try loadAllStagedArrays(in: stagedDir)
        let sortedNames = arrays.keys.sorted()
        let indexByName = Dictionary(uniqueKeysWithValues: sortedNames.enumerated().map { ($0.element, $0.offset) })
        let configData = try? Data(contentsOf: stagedDir.appending(component: "config.json"))
        let configJSON = configData.flatMap { (try? JSONSerialization.jsonObject(with: $0)) as? [String: Any] } ?? [:]
        let (quantDescriptors, tensorAssignments) = buildQuantDescriptors(
            sortedNames: sortedNames, indexByName: indexByName, arrays: arrays, config: configJSON, request: request)
        var tensorInputs: [BSLTTensorInput] = []
        tensorInputs.reserveCapacity(sortedNames.count)
        for name in sortedNames {
            guard let arr = arrays[name] else { continue }
            let assignment = tensorAssignments[name]
            tensorInputs.append(try BSLTMLXBridge.tensorInput(
                name: name, array: arr,
                flags: assignment?.flags ?? [],
                quantDescriptorIndex: assignment?.quantIndex))
        }
        let tlvs = buildBSLTTLVs(stagedDir: stagedDir, sourceURL: sourceURL, configData: configData, request: request)
        let bsltURL = try prepareBSLTDestination(from: stagedDir, to: outputURL)
        _ = try BSLTWriter.write(to: bsltURL, tlvs: tlvs, tensors: tensorInputs, quantDescriptors: quantDescriptors)
        let fileSize = (try? FileManager.default.attributesOfItem(atPath: bsltURL.path)[.size] as? Int64) ?? innerResult.bytesAfter
        var out = ModelConversionResult(
            outputId: innerResult.outputId,
            bytesBefore: innerResult.bytesBefore,
            bytesAfter: fileSize,
            shards: 1,
            pvTune: innerResult.pvTune,
            audit: innerResult.audit)
        out.qat = innerResult.qat
        out.zeroDequantMergedLayers = innerResult.zeroDequantMergedLayers
        out.adapterInitPath = innerResult.adapterInitPath
        return out
    }

    private static func loadAllStagedArrays(in directory: URL) throws -> [String: MLXArray] {
        var all: [String: MLXArray] = [:]
        for name in UniversalSourceReader.shardNames(in: directory) {
            let loaded = try loadArrays(url: directory.appending(component: name))
            for (k, v) in loaded { all[k] = v }
        }
        return all
    }

    private static func prepareBSLTDestination(from stagedDir: URL, to outputURL: URL) throws -> URL {
        if outputURL.pathExtension.lowercased() == "bslt" {
            return outputURL
        }
        try FileManager.default.createDirectory(at: outputURL, withIntermediateDirectories: true)
        let cfgURL = stagedDir.appending(component: "config.json")
        if FileManager.default.fileExists(atPath: cfgURL.path) {
            let dstCfg = outputURL.appending(component: "config.json")
            if !FileManager.default.fileExists(atPath: dstCfg.path) {
                try FileManager.default.copyItem(at: cfgURL, to: dstCfg)
            }
        }
        try UniversalSourceReader.copyNonWeightSidecars(from: stagedDir, to: outputURL)
        return outputURL.appending(component: "model.bslt")
    }

    private static func buildBSLTTLVs(
        stagedDir: URL, sourceURL: URL, configData: Data?, request: ModelConversionRequest
    ) -> [BSLTTLVEntry] {
        var tlvs: [BSLTTLVEntry] = []
        if let configData {
            tlvs.append(BSLTTLVEntry(type: .modelConfigJSON, value: configData))
        }
        let qSummary: [String: Any] = [
            "target": request.target.specString,
            "recipe": request.recipe ?? QuantizationRecipe.rtn.rawValue,
            "hadamard_block": request.hadamardBlock ?? 0,
            "container_format": ModelContainerFormat.bslt.rawValue,
        ]
        if let qData = try? JSONSerialization.data(withJSONObject: qSummary, options: [.sortedKeys]) {
            tlvs.append(BSLTTLVEntry(type: .quantizationConfigJSON, value: qData))
        }
        let yaml = """
            container: bslt
            quantization:
              target: \(request.target.specString)
              recipe: \(request.recipe ?? QuantizationRecipe.rtn.rawValue)
            """
        tlvs.append(BSLTTLVEntry(type: .defaultYAMLProfile, value: Data(yaml.utf8)))
        if let topology = try? TensorTopologyScanner().scan(directory: stagedDir) {
            let spec = ArchitectureIntrospector().inspect(topology)
            if let specData = try? JSONEncoder().encode(spec) {
                tlvs.append(BSLTTLVEntry(type: .inferredModelSpec, value: specData))
            }
            if spec.requiresExoticIR {
                let irPayload = ["code": ArchitectureDiagnostic.exoticIRCode, "reason": spec.diagnostic?.summary ?? "exotic"]
                if let irData = try? JSONSerialization.data(withJSONObject: irPayload, options: [.sortedKeys]) {
                    tlvs.append(BSLTTLVEntry(type: .declarativeIR, value: irData))
                }
            }
        }
        let lockURL = sourceURL.appending(component: "basalt.lock.json")
        if let lockData = try? Data(contentsOf: lockURL) {
            let digest = SHA256.hash(data: lockData).map { String(format: "%02x", $0) }.joined()
            tlvs.append(BSLTTLVEntry(type: .basaltLockDigest, value: Data("sha256:\(digest)".utf8)))
        }
        return tlvs
    }
}

extension UniversalModelConverter {
    private struct TensorAssignment {
        let quantIndex: UInt32
        var flags: BSLTTensorFlags
    }

    private struct QuantPackContext {
        let indexByName: [String: Int]
        let arrays: [String: MLXArray]
        let config: [String: Any]
        let request: ModelConversionRequest
    }

    private static func buildQuantDescriptors(
        sortedNames: [String],
        indexByName: [String: Int],
        arrays: [String: MLXArray],
        config: [String: Any],
        request: ModelConversionRequest
    ) -> ([BSLTQuantDescriptor], [String: TensorAssignment]) {
        let ctx = QuantPackContext(indexByName: indexByName, arrays: arrays, config: config, request: request)
        var bases: Set<String> = []
        for name in sortedNames {
            bases.insert(layerBasePrefix(for: name))
        }
        var descriptors: [BSLTQuantDescriptor] = []
        var assignments: [String: TensorAssignment] = [:]
        for base in bases.sorted() {
            guard let weightIdx = indexByName["\(base).weight"] ?? indexByName[base] else { continue }
            let weightKey = indexByName["\(base).weight"] != nil ? "\(base).weight" : base
            guard let weightArr = arrays[weightKey] else { continue }
            let resolved = resolveSchemeDescriptor(
                base: base, weightKey: weightKey, weightIndex: weightIdx, weightArray: weightArr, context: ctx)
            let qIdx = UInt32(descriptors.count)
            descriptors.append(resolved.descriptor)
            for (tensorName, flags) in resolved.members {
                assignments[tensorName] = TensorAssignment(quantIndex: qIdx, flags: flags)
            }
        }
        return (descriptors, assignments)
    }

    private static func layerBasePrefix(for name: String) -> String {
        let suffixes = [
            ".weight", ".scales", ".biases", ".global_scale", ".pre_scale",
            ".levels", ".codebook", ".p1", ".p2", ".perm",
            ".givens_pairs", ".givens_angles", ".diag_scale",
        ]
        for s in suffixes where name.hasSuffix(s) {
            return String(name.dropLast(s.count))
        }
        return name
    }

    private static func resolveSchemeDescriptor(
        base: String,
        weightKey: String,
        weightIndex: Int,
        weightArray: MLXArray,
        context: QuantPackContext
    ) -> (descriptor: BSLTQuantDescriptor, members: [(String, BSLTTensorFlags)]) {
        let sIdx = context.indexByName["\(base).scales"].map(UInt64.init)
        let bIdx = context.indexByName["\(base).biases"].map(UInt64.init)
        let isMoE = weightArray.ndim == 3 && weightArray.dim(0) > 1 && (base.contains(".experts") || base.contains(".switch_mlp"))
        let moeStride = isMoE ? UInt64(weightArray.nbytes / max(1, weightArray.dim(0))) : 0
        var members: [(String, BSLTTensorFlags)] = [(weightKey, isMoE ? [.moeExpertPacked] : [])]
        if sIdx != nil { members.append(("\(base).scales", [.scaleOrZeroPoint])) }
        if bIdx != nil { members.append(("\(base).biases", [.scaleOrZeroPoint])) }
        let (scheme, rotA, rotB, subDim, auxDim) = detectLayerSchemeAndRotations(
            base: base, isMoE: isMoE, expertCount: isMoE ? UInt32(weightArray.dim(0)) : 0,
            context: context, members: &members)
        let (bits, groupSize) = inferBitsAndGroup(request: context.request, config: context.config)
        let desc = BSLTQuantDescriptor(
            scheme: scheme, bits: UInt8(clamping: bits),
            parameters: BSLTQuantDescriptor.Parameters(
                hadamardBlock: UInt8(clamping: context.request.hadamardBlock ?? 0),
                groupSize: UInt32(clamping: groupSize), subspaceDim: subDim, auxDim: auxDim),
            bindings: BSLTQuantDescriptor.TensorBindings(
                primaryTensorIndex: UInt64(weightIndex), scaleTensorIndex: sIdx, zeroPointTensorIndex: bIdx,
                rotationATensorIndex: rotA, rotationBTensorIndex: rotB),
            moeExpertStrideBytes: moeStride)
        return (desc, members)
    }

    private static func detectLayerSchemeAndRotations(
        base: String,
        isMoE: Bool,
        expertCount: UInt32,
        context: QuantPackContext,
        members: inout [(String, BSLTTensorFlags)]
    ) -> (BSLTQuantScheme, UInt64?, UInt64?, UInt32, UInt32) {
        let indexByName = context.indexByName
        if let p1 = indexByName["\(base).p1"], let p2 = indexByName["\(base).p2"] {
            members.append(("\(base).p1", [.rotationMatrix]))
            members.append(("\(base).p2", [.rotationMatrix]))
            return (.flatQuant, UInt64(p1), UInt64(p2), 0, expertCount)
        }
        if let perm = indexByName["\(base).perm"] {
            members.append(("\(base).perm", [.rotationMatrix]))
            let ang = indexByName["\(base).givens_angles"]
            if ang != nil { members.append(("\(base).givens_angles", [.rotationMatrix])) }
            if indexByName["\(base).givens_pairs"] != nil { members.append(("\(base).givens_pairs", [.rotationMatrix])) }
            if indexByName["\(base).diag_scale"] != nil { members.append(("\(base).diag_scale", [.rotationMatrix])) }
            let sub = if case .lirQuant(_, _, let k) = context.request.target { UInt32(k) } else { UInt32(128) }
            return (.lirQuant, UInt64(perm), ang.map(UInt64.init), sub, expertCount)
        }
        if let pre = indexByName["\(base).pre_scale"] {
            members.append(("\(base).pre_scale", [.rotationMatrix]))
            if let lv = indexByName["\(base).levels"] {
                members.append(("\(base).levels", [.scaleOrZeroPoint]))
                return (.macaqLearnedLevels, UInt64(pre), UInt64(lv), 0, expertCount)
            }
            if let cb = indexByName["\(base).codebook"] {
                members.append(("\(base).codebook", [.scaleOrZeroPoint]))
                return (.macaqVectorCodebook, UInt64(pre), UInt64(cb), 0, expertCount)
            }
            let s: BSLTQuantScheme = context.request.target == .macaqMXFP4 ? .macaqMXFP4 : .macaqAffine
            return (s, UInt64(pre), nil, 0, expertCount)
        }
        if isMoE { return (.moeExpertPacked, nil, nil, 0, expertCount) }
        return (defaultScheme(for: context.request.target), nil, nil, 0, 0)
    }

    private static func defaultScheme(for target: QuantizationTarget) -> BSLTQuantScheme {
        switch target {
        case .denseBF16, .denseFP16, .gaugeRoPE, .tucker3dGaugeRoPE: .dense
        case .affine, .mixed: .affine
        case .mxfp4: .mxfp4
        case .nvfp4: .nvfp4
        case .nf4: .nf4
        case .macaqAffine, .macaqMoEBudget: .macaqAffine
        case .macaqLearnedLevels: .macaqLearnedLevels
        case .macaqVectorCodebook: .macaqVectorCodebook
        case .macaqMXFP4: .macaqMXFP4
        case .flatQuant: .flatQuant
        case .lirQuant: .lirQuant
        case .qtip, .qtipBudget, .gsqRCO, .ggufQ2_0: .affine
        }
    }

    private static func inferBitsAndGroup(request: ModelConversionRequest, config: [String: Any]) -> (Int, Int) {
        switch request.target {
        case .denseBF16, .denseFP16, .gaugeRoPE, .tucker3dGaugeRoPE: return (16, 0)
        case .affine(let b, let g), .macaqAffine(let b, let g), .flatQuant(let b, let g), .lirQuant(let b, let g, _): return (b, g)
        case .mixed(let lo, _, let g): return (lo, g)
        case .nf4(let g), .macaqLearnedLevels(let g), .macaqVectorCodebook(_, let g): return (4, g)
        case .mxfp4, .macaqMXFP4: return (4, 32)
        case .nvfp4: return (4, 16)
        default:
            let q = (config["quantization"] as? [String: Any]) ?? (config["quantization_config"] as? [String: Any])
            return ((q?["bits"] as? Int) ?? 4, (q?["group_size"] as? Int) ?? 64)
        }
    }
}
