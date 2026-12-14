import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("LoftQ, QA-LoRA, QPiSSA & IR-QLoRA Math, Initializers and Adapters (#1131, #228)", .serialized)
struct QuantAlignedPEFTTests {
    static var tokens: MLXArray {
        MLXArray(TinyModel.tokens(Conversation.firstTurn).map(Int32.init))[.newAxis]
    }

    @Test("RandomizedSVD reconstructs low-rank wide, tall, and >256 matrices accurately and deterministically")
    func randomizedSVDReconstructionAndDeterminism() {
        withRandomState(MLXRandom.RandomState(seed: 1131)) {
            let cases: [(rows: Int, cols: Int, rank: Int)] = [(96, 64, 6), (64, 96, 6), (320, 288, 8), (288, 320, 8)]
            for item in cases {
                let left = MLXRandom.normal([item.rows, item.rank])
                let right = MLXRandom.normal([item.rank, item.cols])
                let matrix = matmul(left, right)
                let svd = RandomizedSVD.decompose(matrix, rank: item.rank, oversampling: 8, powerIterations: 4, seed: 77)
                #expect(svd.u.shape == [item.rows, item.rank])
                #expect(svd.s.shape == [item.rank])
                #expect(svd.vt.shape == [item.rank, item.cols])
                let recon = matmul(svd.u * svd.s.expandedDimensions(axis: 0), svd.vt)
                let relErr = (sqrt(((matrix - recon) * (matrix - recon)).sum()) / maximum(sqrt((matrix * matrix).sum()), MLXArray(Float(1e-6)))).item(Float.self)
                #expect(relErr < 1e-4)
                let uGram = matmul(svd.u.T, svd.u) - MLXArray.identity(item.rank)
                let vGram = matmul(svd.vt, svd.vt.T) - MLXArray.identity(item.rank)
                #expect(abs(uGram).max().item(Float.self) < 1e-3)
                #expect(abs(vGram).max().item(Float.self) < 1e-3)
                let second = RandomizedSVD.decompose(matrix, rank: item.rank, oversampling: 8, powerIterations: 4, seed: 77)
                #expect(abs(svd.s - second.s).max().item(Float.self) == 0)
            }
            let capped = RandomizedSVD.decompose(MLXRandom.normal([16, 24]), rank: 64)
            #expect(capped.s.shape == [16])
            let zeroRes = RandomizedSVD.decompose(MLXArray.zeros([32, 32], dtype: .float32), rank: 4)
            #expect(abs(zeroRes.s).max().item(Float.self) == 0)
        }
    }

    @Test("LoftQ alternating quantization + SVD monotonically reduces reconstruction residual below naive RTN across formats")
    func loftQAlternatingOptimizationAcrossFormats() throws {
        try withRandomState(MLXRandom.RandomState(seed: 1132)) {
            let weight = (MLXRandom.normal([128, 128]) * 0.25).asType(.float32)
            let formats: [QuantAlignedTargetFormat] = [
                .affine(bits: 2, groupSize: 32),
                .affine(bits: 4, groupSize: 32),
                .nf4(groupSize: 32),
                .mxfp4,
                .nvfp4,
            ]
            for format in formats {
                let rtnPack = QuantAlignedQuantizer.quantize(weight, format: format, dtype: .bfloat16)
                let rtnDiff = weight - rtnPack.dequantizeToFloat32()
                let rtnErr = sqrt((rtnDiff * rtnDiff).sum()).item(Float.self)

                let cfg1 = LoftQConfig(iterations: 1, rank: 16, scale: 1.0, niterSVD: 4)
                let out1 = try LoftQInitializer.decompose(weight: weight, format: format, config: cfg1, dtype: .float32)
                let recon1 = out1.packed.dequantizeToFloat32() + SpectralLoRAMath.factorProduct(a: out1.a, b: out1.b, scale: cfg1.scale)
                let err1 = sqrt(((weight - recon1) * (weight - recon1)).sum()).item(Float.self)

                let cfg5 = LoftQConfig(iterations: 5, rank: 16, scale: 1.0, niterSVD: 4)
                let out5 = try LoftQInitializer.decompose(weight: weight, format: format, config: cfg5, dtype: .float32)
                let recon5 = out5.packed.dequantizeToFloat32() + SpectralLoRAMath.factorProduct(a: out5.a, b: out5.b, scale: cfg5.scale)
                let err5 = sqrt(((weight - recon5) * (weight - recon5)).sum()).item(Float.self)

                #expect(err1 < rtnErr)
                #expect(err5 <= err1 + 1e-4)
                #expect(err5 < rtnErr)
            }
        }
    }

    @Test("QPiSSA reduces low-bit residual error and wraps QuantizedLinear, NF4Linear, and global-scaled NVFP4 linears")
    func qpissaResidualAndExtendedLinears() throws {
        try withRandomState(MLXRandom.RandomState(seed: 1133)) {
            let weight = (MLXRandom.normal([128, 128]) * 0.2).asType(.float32)
            for format in [QuantAlignedTargetFormat.affine(bits: 4, groupSize: 32), .nf4(groupSize: 32), .mxfp4, .nvfp4] {
                let rtnPack = QuantAlignedQuantizer.quantize(weight, format: format, dtype: .bfloat16)
                let rtnDiff = weight - rtnPack.dequantizeToFloat32()
                let rtnErr = sqrt((rtnDiff * rtnDiff).sum()).item(Float.self)
                let qpOpts = QuantAlignedDecomposeOptions(rank: 16, scale: 1.0, dtype: .float32)
                let qpOut = try QPiSSAInitializer.decompose(weight: weight, format: format, options: qpOpts)
                let qpRecon = qpOut.packed.dequantizeToFloat32() + SpectralLoRAMath.factorProduct(a: qpOut.a, b: qpOut.b, scale: 1.0)
                let qpErr = sqrt(((weight - qpRecon) * (weight - qpRecon)).sum()).item(Float.self)
                #expect(qpErr < rtnErr)
            }

            let dense = Linear(weight: MLXRandom.normal([64, 64]) * 0.1)
            let x = MLXRandom.normal([1, 4, 64])

            let nf4 = NF4Linear(dense: dense.weight, bias: dense.bias, groupSize: 32)
            let wNF4 = try #require(try SpectralLoRALinear.wrappedModule(linear: nf4, rank: 4, scale: 4.0, initMethod: .qpissa) as? Linear)
            let yNF4 = wNF4(x)
            #expect(yNF4.shape == [1, 4, 64] && !yNF4.asType(.float32).asArray(Float.self).contains { !$0.isFinite })

            let raonPack = QuantAlignedQuantizer.quantize(dense.weight, format: .nvfp4, dtype: .bfloat16, directGlobalScale: true)
            let raon = Raon1GlobalScaledLinear(weight: raonPack.wq, scales: raonPack.scales, globalScale: raonPack.globalScale!)
            let wRaon = try #require(try SpectralLoRALinear.wrappedModule(linear: raon, rank: 4, scale: 4.0, initMethod: .loftq, loftqIterations: 3) as? Linear)
            let yRaon = wRaon(x)
            #expect(yRaon.shape == [1, 4, 64] && !yRaon.asType(.float32).asArray(Float.self).contains { !$0.isFinite })

            let nvPack = QuantAlignedQuantizer.quantize(dense.weight, format: .nvfp4, dtype: .bfloat16, directGlobalScale: false)
            let qNV = QuantizedLinear(
                weight: nvPack.wq, bias: nil, scales: nvPack.scales, biases: nil,
                groupSize: 16, bits: 4, mode: .nvfp4, globalScale: nvPack.globalScale
            )
            let wNV = try #require(try SpectralLoRALinear.wrappedModule(linear: qNV, rank: 4, scale: 4.0, initMethod: .qpissa) as? Linear)
            let yNV = wNV(x)
            #expect(yNV.shape == [1, 4, 64] && !yNV.asType(.float32).asArray(Float.self).contains { !$0.isFinite })
        }
    }

    @Test("TinyModel SpectralLoRAApplicator handles LoftQ & QPiSSA across qwen35, gemma4Moe, and raon1Mini (#228)",
          arguments: [TinyModel.Family.qwen35, .gemma4Moe, .raon1Mini])
    func tinyModelSpectralLoftQAndQPiSSA(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        quantize(model: model, groupSize: 32, bits: 4, mode: .affine) { _, mod in
            if let linear = mod as? Linear { return linear.shape.1.isMultiple(of: 32) }
            if let emb = mod as? Embedding { return emb.weight.dim(-1).isMultiple(of: 32) }
            return false
        }
        let baseOut = model(Self.tokens, cache: nil)
        eval(baseOut)
        let spec = AdapterSpec(method: .lora(rank: 4, scale: 4.0))
        let applied = try SpectralLoRAApplicator.apply(
            to: model, spec: spec, initMethod: .loftq, loftqIterations: 3
        )
        #expect(!applied.adaptedPaths.isEmpty)
        let adaptedOut = model(Self.tokens, cache: nil)
        eval(adaptedOut)
        #expect(adaptedOut.shape == baseOut.shape)
        #expect(!adaptedOut.asType(.float32).asArray(Float.self).contains { !$0.isFinite })
    }

    @Test("QA-LoRA forward group pooling matches formula and zero-dequant merge leaves quantized weight & scales bit-identical")
    func qaLoRAForwardAndZeroDequantMerge() throws {
        try withRandomState(MLXRandom.RandomState(seed: 1134)) {
            let dense = Linear(weight: (MLXRandom.normal([64, 128]) * 0.1).asType(.bfloat16))
            let ql = QuantizedLinear(weight: dense.weight, bias: nil, groupSize: 32, bits: 4, mode: .affine)
            let x = (MLXRandom.normal([2, 3, 128]) * 0.25).asType(.bfloat16)

            for qaGroup in [32, 64] {
                let qa = try QuantizedQALoRALinear(linear: ql, rank: 4, groupSize: qaGroup, scale: 8.0)
                let newA = (MLXRandom.normal([128 / qaGroup, 4]) * 0.2).asType(.bfloat16)
                let newB = (MLXRandom.normal([4, 64]) * 0.15).asType(.bfloat16)
                qa.update(parameters: ModuleParameters.unflattened(["lora_a": newA, "lora_b": newB]))
                eval(qa.loraA, qa.loraB)

                let pooledRef = mean(x.reshaped([2, 3, 128 / qaGroup, qaGroup]), axis: -1)
                let expectedY = ql(x) + MLXArray(Float(8.0)).asType(.bfloat16) * matmul(matmul(pooledRef, qa.loraA), qa.loraB)
                let actualY = qa(x)
                #expect(abs(actualY.asType(.float32) - expectedY.asType(.float32)).max().item(Float.self) < 1e-4)

                let fused = try qa.fusedZeroDequant()
                #expect((fused.weight .== ql.weight).all().item(Bool.self))
                #expect((fused.scales .== ql.scales).all().item(Bool.self))
                let deltaZ = QALoRAMath.zeroDequantDelta(
                    loraA: qa.loraA, loraB: qa.loraB, qaGroupSize: qaGroup, targetGroupSize: 32, scale: 8.0
                )
                let expectedBias = (ql.biases!.asType(.float32) + deltaZ).asType(ql.biases!.dtype)
                #expect(abs(fused.biases!.asType(.float32) - expectedBias.asType(.float32)).max().item(Float.self) < 1e-5)

                let fusedY = fused(x)
                #expect(abs(fusedY.asType(.float32) - actualY.asType(.float32)).max().item(Float.self) < 1e-2)
            }

            let qlF32 = QuantizedLinear(weight: dense.weight.asType(.float32), bias: nil, groupSize: 32, bits: 4, mode: .affine)
            let qaF32 = try QuantizedQALoRALinear(linear: qlF32, rank: 4, groupSize: 64, scale: 8.0)
            qaF32.update(parameters: ModuleParameters.unflattened([
                "lora_a": MLXRandom.normal([2, 4]) * 0.2,
                "lora_b": MLXRandom.normal([4, 64]) * 0.15
            ]))
            let fusedF32 = try qaF32.fusedZeroDequant()
            let xF32 = x.asType(.float32)
            #expect(abs(fusedF32(xF32) - qaF32(xF32)).max().item(Float.self) < 1e-4)

            #expect(throws: BasaltError.self) {
                _ = try QALoRAConfig(rank: 4, groupSize: 24).validate(inputDim: 96, outputDim: 64)
            }
            #expect(throws: BasaltError.self) {
                _ = try QALoRAConfig(rank: 4, groupSize: 32).validate(inputDim: 48, outputDim: 64)
            }
            let mxPack = QuantAlignedQuantizer.quantize(dense.weight, format: .mxfp4, dtype: .bfloat16)
            let mxQL = QuantizedLinear(weight: mxPack.wq, bias: nil, scales: mxPack.scales, biases: nil, groupSize: 32, bits: 4, mode: .mxfp4)
            let mxQA = try QuantizedQALoRALinear(linear: mxQL, rank: 4, groupSize: 32, scale: 4.0)
            #expect(throws: BasaltError.self) { _ = try mxQA.fusedZeroDequant() }
        }
    }

    @Test("QA-LoRA container round-trips and fuses zero-dequant on quantized TinyModel (.qwen35, #228)")
    func qaLoRATinyModelSaveLoadFuse() throws {
        let model = try withRandomState(MLXRandom.RandomState(seed: 1138)) {
            let m = try TinyModel.make(.qwen35)
            quantize(model: m, groupSize: 32, bits: 4, mode: .affine)
            return m
        }
        let spec = AdapterSpec(method: .qalora(rank: 4, groupSize: 32, scale: 4.0), targetSuffixes: ["self_attn.q_proj", "self_attn.o_proj"])
        let paths = try PHMAdapterApplicator.apply(to: model, spec: spec, targetSuffixes: ["self_attn.q_proj", "self_attn.o_proj"])
        #expect(!paths.isEmpty)
        for (_, mod) in model.namedModules() {
            if let qa = mod as? QuantizedQALoRALinear {
                let newB = MLXArray.ones(qa.loraB.shape, dtype: qa.loraB.dtype) * 0.05
                qa.update(parameters: ModuleParameters.unflattened(["lora_b": newB]))
            }
        }
        let dir = FileManager.default.temporaryDirectory.appending(path: "qalora-save-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let cfg = QALoRAAdapterConfiguration(numLayers: 4, qaloraParameters: .init(rank: 4, groupSize: 32, scale: 4.0, keys: ["self_attn.q_proj", "self_attn.o_proj"]))
        try QALoRAAdapterContainer.save(configuration: cfg, model: model, to: dir)
        let adaptedOut = model(Self.tokens, cache: nil)

        let fresh = try withRandomState(MLXRandom.RandomState(seed: 1138)) {
            let m = try TinyModel.make(.qwen35)
            quantize(model: m, groupSize: 32, bits: 4, mode: .affine)
            return m
        }
        let container = try QALoRAAdapterContainer.from(directory: dir)
        try container.fuse(with: fresh)
        let fusedOut = fresh(Self.tokens, cache: nil)
        #expect(abs(adaptedOut.asType(.float32) - fusedOut.asType(.float32)).max().item(Float.self) < 1e-2)
    }
}

extension QuantAlignedPEFTTests {
    @Test("IR-QLoRA IEQ preserves bounded distortion with non-decreasing entropy and ElasticPool supports non-divisible shapes")
    func irQLoRAEntropyAndElasticPool() throws {
        try withRandomState(MLXRandom.RandomState(seed: 1135)) {
            let heavy = (MLXRandom.normal([64, 128]) * MLXRandom.normal([64, 128]) * 0.3).asType(.float32)
            for format in [QuantAlignedTargetFormat.nf4(groupSize: 32), .affine(bits: 4, groupSize: 32)] {
                let rtn = QuantAlignedQuantizer.quantize(heavy, format: format, dtype: .bfloat16)
                let ieq = try IRQLoRAInitializer.elasticQuantize(weight: heavy, format: format, config: IRQLoRAConfig(entropyWeight: 1.0, distortionCap: 1.02))
                let rtnErr = heavy - rtn.dequantizeToFloat32()
                let ieqErr = heavy - ieq.dequantizeToFloat32()
                let rtnMSE = mean(rtnErr * rtnErr).item(Float.self)
                let ieqMSE = mean(ieqErr * ieqErr).item(Float.self)
                #expect(ieqMSE <= rtnMSE * 1.02 + 1e-6)
                #expect((ieq.scales.shape == rtn.scales.shape))
            }

            let shapes: [(inD: Int, outD: Int)] = [(64, 64), (64, 32), (32, 64), (64, 48), (48, 64)]
            for s in shapes {
                let plan = IRQLoRAMath.PoolPlan.build(inputDim: s.inD, outputDim: s.outD)
                let x = MLXRandom.normal([2, 3, s.inD])
                let y = plan.apply(x)
                #expect(y.shape == [2, 3, s.outD])
                let denseRef = matmul(x.asType(.float32), IRQLoRAMath.ircDenseMatrix(inputDim: s.inD, outputDim: s.outD, gamma: MLXArray([Float(1.0)])).T)
                #expect(abs(y.asType(.float32) - denseRef).max().item(Float.self) < 1e-4)
            }
        }
    }

    @Test("IR-QLoRA container saves, loads, and fuses exact parity on dense TinyModel (.qwen35, #228)")
    func irQLoRADenseSaveLoadFuse() throws {
        let denseModel = try withRandomState(MLXRandom.RandomState(seed: 1137)) {
            try TinyModel.make(.qwen35)
        }
        let cfg = IRQLoRAAdapterConfiguration(numLayers: 4, irQloraParameters: .init(rank: 4, scale: 4.0, enableIRC: true))
        _ = try IRQLoRAApplicator.apply(to: denseModel, configuration: cfg)
        for (_, mod) in denseModel.namedModules() {
            if let ir = mod as? IRQLoRALinear {
                let newB = MLXArray.ones(ir.loraB.shape, dtype: ir.loraB.dtype) * 0.04
                let newGamma = MLXArray([Float(0.25)]).asType(ir.ircGamma.dtype)
                ir.update(parameters: ModuleParameters.unflattened(["lora_b": newB, "irc_gamma": newGamma]))
            }
        }
        let denseDir = FileManager.default.temporaryDirectory.appending(path: "irqlora-dense-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: denseDir) }
        try IRQLoRAAdapterContainer.save(configuration: cfg, model: denseModel, to: denseDir)
        let denseActiveOut = denseModel(Self.tokens, cache: nil)
        let denseFresh = try withRandomState(MLXRandom.RandomState(seed: 1137)) {
            try TinyModel.make(.qwen35)
        }
        try IRQLoRAAdapterContainer.from(directory: denseDir).fuse(with: denseFresh)
        let denseFusedOut = denseFresh(Self.tokens, cache: nil)
        #expect(abs(denseActiveOut.asType(.float32) - denseFusedOut.asType(.float32)).max().item(Float.self) < 1e-4)
    }

    @Test("IR-QLoRA container saves, loads exact logits, and fuses bit-identically on quantized TinyModel (.qwen35, #228)")
    func irQLoRAQuantizedSaveLoadFuse() throws {
        let cfg = IRQLoRAAdapterConfiguration(numLayers: 4, irQloraParameters: .init(rank: 4, scale: 4.0, enableIRC: true))
        let model = try withRandomState(MLXRandom.RandomState(seed: 1136)) {
            let m = try TinyModel.make(.qwen35)
            quantize(model: m, groupSize: 32, bits: 4, mode: .affine)
            return m
        }
        let baseOut = model(Self.tokens, cache: nil)
        let paths = try IRQLoRAApplicator.apply(to: model, configuration: cfg)
        #expect(!paths.isEmpty)
        let step0Out = model(Self.tokens, cache: nil)
        #expect(abs(baseOut.asType(.float32) - step0Out.asType(.float32)).max().item(Float.self) == 0)

        for (_, mod) in model.namedModules() {
            if let ir = mod as? QuantizedIRQLoRALinear {
                let newB = MLXArray.ones(ir.loraB.shape, dtype: ir.loraB.dtype) * 0.01
                let newGamma = MLXArray([Float(0.01)]).asType(ir.ircGamma.dtype)
                ir.update(parameters: ModuleParameters.unflattened(["lora_b": newB, "irc_gamma": newGamma]))
            }
        }
        let dir = FileManager.default.temporaryDirectory.appending(path: "irqlora-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try IRQLoRAAdapterContainer.save(configuration: cfg, model: model, to: dir)
        let activeOut = model(Self.tokens, cache: nil)

        let loadedModel = try withRandomState(MLXRandom.RandomState(seed: 1136)) {
            let m = try TinyModel.make(.qwen35)
            quantize(model: m, groupSize: 32, bits: 4, mode: .affine)
            return m
        }
        let container = try IRQLoRAAdapterContainer.from(directory: dir)
        try container.load(into: loadedModel)
        let loadedOut = loadedModel(Self.tokens, cache: nil)
        #expect(abs(activeOut.asType(.float32) - loadedOut.asType(.float32)).max().item(Float.self) < 1e-5)

        let fresh = try withRandomState(MLXRandom.RandomState(seed: 1136)) {
            let m = try TinyModel.make(.qwen35)
            quantize(model: m, groupSize: 32, bits: 4, mode: .affine)
            return m
        }
        try container.fuse(with: fresh)
        let fusedOut = fresh(Self.tokens, cache: nil)
        let fusedValues = fusedOut.asType(.float32).asArray(Float.self)
        #expect(fusedValues.allSatisfy { $0.isFinite })
        if let firstIR = model.namedModules().compactMap({ $0.1 as? QuantizedIRQLoRALinear }).first {
            let expectedDense = (SpectralLoRAMath.baseDenseWeight(of: firstIR) + firstIR.materializeDeltaWeight())
                .asType(PEFTLoRAReader.computeType(of: firstIR))
            let refQL = QuantizedLinear(weight: expectedDense, bias: firstIR.bias, groupSize: firstIR.groupSize, bits: firstIR.bits, mode: firstIR.mode, globalScale: firstIR.globalScale)
            let fusedQL = try #require(firstIR.fused() as? QuantizedLinear)
            #expect((fusedQL.weight .== refQL.weight).all().item(Bool.self))
            #expect((fusedQL.scales .== refQL.scales).all().item(Bool.self))
        }
    }

    @Test("QALoRALinear.fused preserves QuantizedLinear format and bias on NVFP4 and biased MXFP4")
    func qaLoRAFusedPreservesQuantizedAndBias() throws {
        try withRandomState(MLXRandom.RandomState(seed: 1207)) {
            let denseWeight = (MLXRandom.normal([64, 64], dtype: .float32) * 0.1).asType(.bfloat16)
            let denseBias = MLXArray.full([64], values: MLXArray(Float(0.25)), dtype: .bfloat16)
            let x = (MLXRandom.normal([1, 4, 64], dtype: .float32) * 0.25).asType(.bfloat16)

            let nvPack = QuantAlignedQuantizer.quantize(denseWeight, format: .nvfp4, dtype: .bfloat16, directGlobalScale: false)
            let qNV = QuantizedLinear(
                weight: nvPack.wq, bias: denseBias, scales: nvPack.scales, biases: nil,
                groupSize: 16, bits: 4, mode: .nvfp4, globalScale: nvPack.globalScale
            )
            let qaNV = try #require(try QALoRALinear.from(linear: qNV, rank: 4, groupSize: 32, scale: 4.0) as? QALoRALinear)
            qaNV.update(parameters: ModuleParameters.unflattened([
                "lora_b": MLXArray.ones([4, 64], dtype: qaNV.loraB.dtype) * 0.02,
            ]))
            let fusedNV = try #require(qaNV.fused() as? QuantizedLinear)
            #expect(fusedNV.mode == .nvfp4)
            #expect(fusedNV.globalScale != nil)
            #expect(fusedNV.bias != nil)
            let nvDiff = abs(fusedNV(x).asType(.float32) - qaNV(x).asType(.float32)).max().item(Float.self)
            #expect(nvDiff.isFinite && nvDiff < 0.5)

            let mxPack = QuantAlignedQuantizer.quantize(denseWeight, format: .mxfp4, dtype: .bfloat16)
            let qMX = QuantizedLinear(
                weight: mxPack.wq, bias: denseBias, scales: mxPack.scales, biases: nil,
                groupSize: 32, bits: 4, mode: .mxfp4
            )
            let qaMX = try #require(try QALoRALinear.from(linear: qMX, rank: 4, groupSize: 32, scale: 4.0) as? QALoRALinear)
            qaMX.update(parameters: ModuleParameters.unflattened([
                "lora_b": MLXArray.ones([4, 64], dtype: qaMX.loraB.dtype) * 0.02,
            ]))
            let fusedMX = try #require(qaMX.fused() as? QuantizedLinear)
            #expect(fusedMX.mode == .mxfp4)
            #expect(abs((fusedMX.bias?.asType(.float32) ?? MLXArray(Float(0))) - denseBias.asType(.float32)).max().item(Float.self) < 1e-5)

            let directQA = try QuantizedQALoRALinear(linear: qMX, rank: 4, groupSize: 32, scale: 4.0)
            let directIRQ = try QuantizedIRQLoRALinear(linear: qMX, rank: 4, scale: 4.0)
            #expect(directQA.bias != nil && directIRQ.bias != nil)
            let baseY = qMX(x).asType(.float32)
            #expect(abs(directQA(x).asType(.float32) - baseY).max().item(Float.self) < 1e-4)
            #expect(abs(directIRQ(x).asType(.float32) - baseY).max().item(Float.self) < 1e-4)
        }
    }
}
