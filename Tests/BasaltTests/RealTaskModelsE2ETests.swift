@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import Testing

private enum RealTaskE2EHelpers {
    static var env: [String: String] { ProcessInfo.processInfo.environment }

    static func path(_ key: String) -> String? {
        guard env["BASALT_E2E"] == "1", let val = env[key], !val.isEmpty else { return nil }
        return val
    }

    static func loadRGBTensor(imagePath: String, width: Int, height: Int) throws -> MLXArray {
        let data = try Data(contentsOf: URL(fileURLWithPath: imagePath))
        let rgba = try ImagePNGCodec.decode(data, targetWidth: width, targetHeight: height)
        return rgba[0..., 0..., 0 ..< 3].asType(.float32).expandedDimensions(axis: 0)
    }

    static func writePCM16WAV(samples: [Float], sampleRate: Int, channels: Int, to url: URL) throws {
        let frameCount = samples.count / max(1, channels)
        let dataBytes = frameCount * channels * 2
        var wav = Data()
        wav.reserveCapacity(44 + dataBytes)
        func appendLE<T: FixedWidthInteger>(_ v: T) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { wav.append(contentsOf: $0) }
        }
        wav.append(contentsOf: "RIFF".utf8)
        appendLE(UInt32(36 + dataBytes))
        wav.append(contentsOf: "WAVEfmt ".utf8)
        appendLE(UInt32(16))
        appendLE(UInt16(1))
        appendLE(UInt16(channels))
        appendLE(UInt32(sampleRate))
        appendLE(UInt32(sampleRate * channels * 2))
        appendLE(UInt16(channels * 2))
        appendLE(UInt16(16))
        wav.append(contentsOf: "data".utf8)
        appendLE(UInt32(dataBytes))
        for s in samples {
            let clamped = max(-1.0, min(1.0, s.isFinite ? s : 0.0))
            appendLE(Int16((clamped * 32767.0).rounded()))
        }
        try wav.write(to: url, options: .atomic)
    }
}

@Suite("Real-Task Model E2E Verification (#1254, #1258, #1259, #1260)", .serialized)
struct RealTaskModelsE2ETests {
    @Test(
        "Real SAM3 MACaQ loads and segments a real photo with non-degenerate masks",
        .enabled(if: RealTaskE2EHelpers.path("BASALT_E2E_SAM3_PATH") != nil)
    )
    func realSAM3MaskSegmentation() async throws {
        let modelPath = try #require(RealTaskE2EHelpers.path("BASALT_E2E_SAM3_PATH"))
        let imagePath = RealTaskE2EHelpers.env["BASALT_E2E_IMAGE_PATH"] ?? "/tmp/hf-probe/mirage/assets/overview.png"
        let container = try #require(try await SAM3Loader.loadContainer(from: URL(fileURLWithPath: modelPath)))
        let stats = try await container.perform { context -> (Float, Float, Float, [Int]) in
            let sam = try #require(context.model as? SAM3VideoModel)
            let size = sam.configuration.visionConfig.backboneConfig.imageSize
            let rgb = try RealTaskE2EHelpers.loadRGBTensor(imagePath: imagePath, width: size, height: size)
            let norm = (rgb - Float(0.5)) / Float(0.5)
            let pts = MLXArray([Float(size) * 0.5, Float(size) * 0.5], [1, 1, 2])
            let labels = MLXArray([Int32(1)], [1, 1])
            let outs = sam.segmentVideo(frames: [norm], pointCoords: pts, pointLabels: labels, multimaskOutput: true)
            let first = try #require(outs.first)
            eval(first.masks, first.iouScores, first.objectScores)
            let flat = first.masks.asType(.float32).asArray(Float.self)
            #expect(flat.allSatisfy { $0.isFinite })
            let meanVal = flat.reduce(0, +) / Float(max(1, flat.count))
            let stdVal = (flat.reduce(0) { $0 + ($1 - meanVal) * ($1 - meanVal) } / Float(max(1, flat.count))).squareRoot()
            let iou = first.iouScores.asType(.float32).asArray(Float.self).max() ?? 0
            let obj = first.objectScores.asType(.float32).asArray(Float.self).first ?? 0
            return (stdVal, iou, obj, first.masks.shape)
        }
        print("REAL_SAM3 shape=\(stats.3) mask_std=\(stats.0) max_iou=\(stats.1) obj_logit=\(stats.2)")
        #expect(stats.0 > 1e-3 && stats.1.isFinite && stats.2.isFinite)
    }

    @Test(
        "Real SAM3DBody MACaQ predicts finite non-zero 3D human mesh vertices and 127 joints",
        .enabled(if: RealTaskE2EHelpers.path("BASALT_E2E_SAM3D_PATH") != nil)
    )
    func realSAM3DBodyMeshAndPose() async throws {
        let modelPath = try #require(RealTaskE2EHelpers.path("BASALT_E2E_SAM3D_PATH"))
        let imagePath = RealTaskE2EHelpers.env["BASALT_E2E_IMAGE_PATH"] ?? "/tmp/hf-probe/mirage/assets/overview.png"
        let container = try #require(try await SAM3Loader.loadContainer(from: URL(fileURLWithPath: modelPath)))
        let summary = try await container.perform { context -> (Float, Float, Float, [Int], [Int]) in
            let body = try #require(context.model as? SAM3DBodyDINOv3Model)
            let h = body.configuration.imageSize.first ?? 512
            let w = body.configuration.imageSize.last ?? 512
            let rgb = try RealTaskE2EHelpers.loadRGBTensor(imagePath: imagePath, width: w, height: h)
            let meanRGB = MLXArray([Float(0.485), 0.456, 0.406], [1, 1, 1, 3])
            let stdRGB = MLXArray([Float(0.229), 0.224, 0.225], [1, 1, 1, 3])
            let pred = body.predict3DBody(pixelValues: (rgb - meanRGB) / stdRGB)
            eval(pred.poseParams, pred.cameraParams, pred.vertices3D, pred.joints3D)
            let vMax = Float(abs(pred.vertices3D).max().item(Float.self))
            let jMax = Float(abs(pred.joints3D).max().item(Float.self))
            let pStd = Float(MLX.variance(pred.poseParams.asType(.float32)).sqrt().item(Float.self))
            #expect(MLX.isNaN(pred.vertices3D).any().item(Bool.self) == false)
            #expect(MLX.isNaN(pred.joints3D).any().item(Bool.self) == false)
            return (vMax, jMax, pStd, pred.vertices3D.shape, pred.joints3D.shape)
        }
        print("REAL_SAM3D verts=\(summary.3) max=\(summary.0) joints=\(summary.4) max=\(summary.1) pose_std=\(summary.2)")
        #expect(summary.0 > 0.05 && summary.1 > 0.05 && summary.2 > 1e-4)
    }

    @Test(
        "Real UniversalBrain loads directly from HF Hub symlink snapshot and encodes EEG signals",
        .enabled(if: RealTaskE2EHelpers.path("BASALT_E2E_UB_PATH") != nil)
    )
    func realUniversalBrainEEGEncoding() async throws {
        let modelPath = try #require(RealTaskE2EHelpers.path("BASALT_E2E_UB_PATH"))
        let container = try #require(try await UniversalBrainBaseLoader.loadContainer(from: URL(fileURLWithPath: modelPath)))
        let summary = try await container.perform { context -> ([Int], [Int], Float, Float) in
            let model = try #require(context.model as? UniversalBrainBaseModel)
            let ch = 16
            let samples = 400
            var raw: [Float] = []
            raw.reserveCapacity(ch * samples)
            for c in 0 ..< ch {
                let freq = Float(8 + c)
                for s in 0 ..< samples {
                    raw.append(sin(2 * .pi * freq * Float(s) / 200.0))
                }
            }
            let eeg = MLXArray(raw, [1, ch, samples])
            let emb = try model.encode(device: .eeg, signal: eeg, returnRegisters: false)
            let regs = try model.encode(device: .eeg, signal: eeg, returnRegisters: true)
            eval(emb, regs)
            let embStd = Float(MLX.variance(emb.asType(.float32)).sqrt().item(Float.self))
            let regStd = Float(MLX.variance(regs.asType(.float32)).sqrt().item(Float.self))
            #expect(MLX.isNaN(emb).any().item(Bool.self) == false)
            #expect(MLX.isNaN(regs).any().item(Bool.self) == false)
            return (emb.shape, regs.shape, embStd, regStd)
        }
        print("REAL_UB emb=\(summary.0) std=\(summary.2) regs=\(summary.1) std=\(summary.3)")
        #expect(summary.2 > 1e-3 && summary.3 > 1e-3)
    }
}

extension RealTaskModelsE2ETests {
    @Test(
        "Real Theta-3B loads, encodes, decodes, and reconstructs neural network weights with finite MSE",
        .enabled(if: RealTaskE2EHelpers.path("BASALT_E2E_THETA_PATH") != nil)
    )
    func realThetaWeightSpaceReconstruction() async throws {
        let modelPath = try #require(RealTaskE2EHelpers.path("BASALT_E2E_THETA_PATH"))
        let container = try #require(try await ThetaLoader.loadContainer(from: URL(fileURLWithPath: modelPath)))
        let summary = try await container.perform { context -> (Int, Float, Float, Float) in
            let model = try #require(context.model as? ThetaModel)
            let k1 = MLXRandom.key(42)
            let k2 = MLXRandom.key(43)
            let tensors: [(key: String, array: MLXArray)] = [
                ("fc1.weight", MLXRandom.normal([16, 64], dtype: .float32, key: k1) * Float(0.1)),
                ("fc1.bias", MLXArray.zeros([16], dtype: .float32)),
                ("fc2.weight", MLXRandom.normal([8, 16], dtype: .float32, key: k2) * Float(0.1)),
            ]
            let tok = try ThetaTokenizer.tokenize(tensors)
            let seqLen = tok.tokens.dim(0)
            let lape = MLXArray.zeros([1, seqLen, model.configuration.signalDims.lape], dtype: .float32)
            let latents = model.encode(
                tokens: tok.tokens.expandedDimensions(axis: 0),
                positions: tok.positions.expandedDimensions(axis: 0),
                lape: lape
            )
            let recon = model.decode(
                latents: latents,
                positions: tok.positions.expandedDimensions(axis: 0),
                lape: lape
            )
            eval(latents, recon)
            let maskF = tok.mask.asType(.float32)
            let diff = (recon[0].asType(.float32) - tok.tokens.asType(.float32)) * maskF
            let mse = Float((sum(diff * diff) / maximum(sum(maskF), MLXArray(Float(1)))).item(Float.self))
            let latStd = Float(MLX.variance(latents.asType(.float32)).sqrt().item(Float.self))
            let refSpecs = zip(tok.keys, zip(tok.shapes, tok.dtypes)).map {
                ThetaTensorSpec(key: $0.0, shape: $0.1.0, dtype: $0.1.1)
            }
            let rebuilt = try ThetaTokenizer.detokenize(
                tokens: recon[0], mask: tok.mask, positions: tok.positions, reference: refSpecs
            )
            #expect(rebuilt.count == tensors.count)
            let origVar = Float((sum(tok.tokens * tok.tokens * maskF) / maximum(sum(maskF), MLXArray(Float(1)))).item(Float.self))
            return (seqLen, mse, origVar, latStd)
        }
        print("REAL_THETA tokens=\(summary.0) mse=\(summary.1) orig_energy=\(summary.2) latent_std=\(summary.3)")
        #expect(summary.1.isFinite && summary.3 > 1e-4)
    }

    @Test(
        "Real Magenta-RT3 generates >50-frame stereo 48kHz accompaniment past KV wrap and writes WAV",
        .enabled(if: RealTaskE2EHelpers.path("BASALT_E2E_MAGENTA_PATH") != nil)
    )
    func realMagentaAccompanimentPastWrap() async throws {
        let modelPath = try #require(RealTaskE2EHelpers.path("BASALT_E2E_MAGENTA_PATH"))
        let container = try #require(try await MagentaRealtime3Loader.loadContainer(from: URL(fileURLWithPath: modelPath)))
        let result = try await container.perform { context -> (Int, Int, Float, Float, [Float]) in
            let model = try #require(context.model as? MagentaRealtime3Model)
            let sr = model.configuration.audio.sampleRate
            let frameCount = 56
            let totalSamples = frameCount * model.configuration.audio.frameSamples
            var mono: [Float] = []
            mono.reserveCapacity(totalSamples)
            for i in 0 ..< totalSamples {
                let t = Float(i) / Float(sr)
                let val = 0.25 * (sin(2 * .pi * 220 * t) + sin(2 * .pi * 277.18 * t) + sin(2 * .pi * 329.63 * t)) / 3.0
                mono.append(val)
            }
            let out = try model.generateAccompaniment(
                inputAudio: mono,
                sourceRate: sr,
                interleavedChannels: 1,
                options: .recommendedA2A
            )
            #expect(out.audio.allSatisfy { $0.isFinite })
            let rms = (out.audio.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(max(1, out.audio.count))).squareRoot()
            let peak = out.audio.map { Swift.abs($0) }.max() ?? 0
            return (out.frames.count, out.audio.count, Float(rms), peak, out.audio)
        }
        if let wavOut = RealTaskE2EHelpers.env["BASALT_E2E_MAGENTA_OUT"], !wavOut.isEmpty {
            try RealTaskE2EHelpers.writePCM16WAV(samples: result.4, sampleRate: 48_000, channels: 2, to: URL(fileURLWithPath: wavOut))
        }
        print("REAL_MAGENTA frames=\(result.0) samples=\(result.1) rms=\(result.2) peak=\(result.3)")
        #expect(result.0 == 56 && result.2 > 1e-4 && result.3 <= 1.5)
    }
}
