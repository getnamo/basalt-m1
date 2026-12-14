import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXNN
import NIOCore
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("Real-weight Z-Image-Turbo and FLUX strict loading, tokenized encoders, rectified-flow & REST (#824)", .serialized)
struct ImageRealWeightStrictLoadTests {
    @Test("Z-Image-Turbo loads 100% of parameters strictly across single-file, sharded HF symlink, PyTorch NCHW, and multi-component layouts")
    func zImageStrictLoadZeroRandomParameters() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "zimg-strict-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let singleDir = root.appending(component: "single")
        let shardedDir = root.appending(component: "sharded")
        let multiDir = root.appending(component: "multi")
        let blobsDir = root.appending(component: "blobs")

        let (_, expectedCount) = try RealWeightImageFixture.writeZImageFixture(in: singleDir, seed: 71, pytorchConvLayout: false)
        _ = try RealWeightImageFixture.writeZImageFixture(in: shardedDir, seed: 71, pytorchConvLayout: true, sharded: true, blobsDir: blobsDir)
        _ = try RealWeightImageFixture.writeZImageFixture(in: multiDir, seed: 71, pytorchConvLayout: true, multiComponent: true)

        let sSingle = try S3DiTSynthesizer(directory: singleDir, identifier: "Tongyi-MAI/Z-Image-Turbo")
        let sSharded = try S3DiTSynthesizer(directory: shardedDir, identifier: "Tongyi-MAI/Z-Image-Turbo")
        let sMulti = try S3DiTSynthesizer(directory: multiDir, identifier: "Tongyi-MAI/Z-Image-Turbo")

        let rSingle = try #require(sSingle.strictLoadReport)
        let rSharded = try #require(sSharded.strictLoadReport)
        let rMulti = try #require(sMulti.strictLoadReport)
        #expect(rSingle.loadedParameterCount == expectedCount && rSingle.modelParameterCount == expectedCount)
        #expect(rSharded.loadedParameterCount == expectedCount && rSharded.transposedConv2dCount > 0)
        #expect(rMulti.loadedParameterCount == expectedCount && rMulti.componentPaths.count == 3)

        let req = try ImageGenerationRequest(
            model: "Tongyi-MAI/Z-Image-Turbo",
            prompt: "volcanic basalt ocean sunrise",
            dimensions: ImageDimensions(width: 64, height: 64),
            steps: 4,
            config: ImageGenerationConfig(guidanceScale: 2.0, seed: 101)
        )
        let outSingle = try await RealWeightImageFixture.collectCompleted(sSingle, req)
        let outSharded = try await RealWeightImageFixture.collectCompleted(sSharded, req)
        let outMulti = try await RealWeightImageFixture.collectCompleted(sMulti, req)
        #expect(outSingle.imageData == outSharded.imageData)
        #expect(outSingle.imageData == outMulti.imageData)
    }

    @Test("FLUX-class loads 100% of parameters strictly across single-file, sharded HF symlink, PyTorch NCHW, and multi-component CLIP+T5 layouts")
    func fluxStrictLoadZeroRandomParameters() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "flux-strict-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let singleDir = root.appending(component: "single")
        let shardedDir = root.appending(component: "sharded")
        let multiDir = root.appending(component: "multi")
        let blobsDir = root.appending(component: "blobs")

        let (_, expectedCount) = try RealWeightImageFixture.writeFluxFixture(in: singleDir, seed: 83, pytorchConvLayout: false)
        _ = try RealWeightImageFixture.writeFluxFixture(in: shardedDir, seed: 83, pytorchConvLayout: true, sharded: true, blobsDir: blobsDir)
        _ = try RealWeightImageFixture.writeFluxFixture(in: multiDir, seed: 83, pytorchConvLayout: true, multiComponent: true)

        let loadedAny = try await ImageSynthesizerLoader.load(identifier: "black-forest-labs/FLUX.1-schnell", directory: singleDir)
        let fSingle = try #require(loadedAny as? FluxKleinSynthesizer)
        let fSharded = try FluxKleinSynthesizer(directory: shardedDir, identifier: "black-forest-labs/FLUX.1-schnell")
        let fMulti = try FluxKleinSynthesizer(directory: multiDir, identifier: "black-forest-labs/FLUX.1-schnell")

        #expect(fSingle.descriptor.licenseTier == .permissiveCommercial)
        #expect(fSingle.descriptor.generatorBillionParams == 12.0)
        let rSingle = try #require(fSingle.strictLoadReport)
        let rSharded = try #require(fSharded.strictLoadReport)
        let rMulti = try #require(fMulti.strictLoadReport)
        #expect(rSingle.loadedParameterCount == expectedCount && rSingle.modelParameterCount == expectedCount)
        #expect(rSharded.loadedParameterCount == expectedCount && rSharded.transposedConv2dCount > 0)
        #expect(rMulti.loadedParameterCount == expectedCount && rMulti.componentPaths.count == 4)

        let req = try ImageGenerationRequest(
            model: "black-forest-labs/FLUX.1-schnell",
            prompt: "emerald glacier mountain aurora",
            dimensions: ImageDimensions(width: 64, height: 64),
            steps: 4,
            config: ImageGenerationConfig(guidanceScale: 3.5, seed: 202)
        )
        let outSingle = try await RealWeightImageFixture.collectCompleted(fSingle, req)
        let outSharded = try await RealWeightImageFixture.collectCompleted(fSharded, req)
        let outMulti = try await RealWeightImageFixture.collectCompleted(fMulti, req)
        #expect(outSingle.imageData == outSharded.imageData)
        #expect(outSingle.imageData == outMulti.imageData)
    }

    @Test("Strict weight loader rejects empty directory, missing tensor, shape mismatch, extra tensor, and shard traversal")
    func strictLoadRejectsCorruptAndIncompleteCheckpoints() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "img-reject-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        let emptyDir = root.appending(component: "empty")
        try FileManager.default.createDirectory(at: emptyDir, withIntermediateDirectories: true)
        try RealWeightImageFixture.writeJSON(["hidden_size": 48, "num_layers": 2], to: emptyDir.appending(component: "config.json"))
        var caught: BasaltError?
        do { _ = try S3DiTSynthesizer(directory: emptyDir, identifier: "Tongyi-MAI/Z-Image-Turbo") } catch { caught = error }
        RealWeightImageFixture.assertCorruptedError(caught, contains: "missing safetensors")

        caught = nil
        do { _ = try FluxKleinSynthesizer(directory: emptyDir, identifier: "black-forest-labs/FLUX.1-schnell") } catch { caught = error }
        RealWeightImageFixture.assertCorruptedError(caught, contains: "missing safetensors")

        let missingDir = root.appending(component: "missing-key")
        _ = try RealWeightImageFixture.writeZImageFixture(in: missingDir, seed: 91)
        let weightsURL = missingDir.appending(component: "model.safetensors")
        var tensors = try MLX.loadArrays(url: weightsURL)
        tensors.removeValue(forKey: "text_enc.cap_proj.weight")
        try MLX.save(arrays: tensors, url: weightsURL)
        caught = nil
        do { _ = try S3DiTSynthesizer(directory: missingDir, identifier: "Tongyi-MAI/Z-Image-Turbo") } catch { caught = error }
        RealWeightImageFixture.assertCorruptedError(caught, contains: "text_enc.cap_proj.weight")

        let badShapeDir = root.appending(component: "bad-shape")
        _ = try RealWeightImageFixture.writeFluxFixture(in: badShapeDir, seed: 92)
        let fluxWeightsURL = badShapeDir.appending(component: "model.safetensors")
        var fluxTensors = try MLX.loadArrays(url: fluxWeightsURL)
        fluxTensors["vel_head.weight"] = MLXArray.zeros([4, 4], dtype: .float32)
        try MLX.save(arrays: fluxTensors, url: fluxWeightsURL)
        caught = nil
        do { _ = try FluxKleinSynthesizer(directory: badShapeDir, identifier: "black-forest-labs/FLUX.1-schnell") } catch { caught = error }
        RealWeightImageFixture.assertCorruptedError(caught, contains: "shape mismatch")

        let extraDir = root.appending(component: "extra-key")
        _ = try RealWeightImageFixture.writeFluxFixture(in: extraDir, seed: 93)
        let extraURL = extraDir.appending(component: "model.safetensors")
        var extraTensors = try MLX.loadArrays(url: extraURL)
        extraTensors["unexpected.orphan.weight"] = MLXArray.ones([4], dtype: .float32)
        try MLX.save(arrays: extraTensors, url: extraURL)
        caught = nil
        do { _ = try FluxKleinSynthesizer(directory: extraDir, identifier: "black-forest-labs/FLUX.1-schnell") } catch { caught = error }
        RealWeightImageFixture.assertCorruptedError(caught, contains: "unexpected.orphan.weight")

        let traversalDir = root.appending(component: "traversal")
        _ = try RealWeightImageFixture.writeZImageFixture(in: traversalDir, seed: 94)
        try FileManager.default.removeItem(at: traversalDir.appending(component: "model.safetensors"))
        try RealWeightImageFixture.writeJSON(
            ["metadata": [:], "weight_map": ["patch_in.weight": "../escape.safetensors"]],
            to: traversalDir.appending(component: "model.safetensors.index.json")
        )
        caught = nil
        do { _ = try S3DiTSynthesizer(directory: traversalDir, identifier: "Tongyi-MAI/Z-Image-Turbo") } catch { caught = error }
        RealWeightImageFixture.assertCorruptedError(caught, contains: "invalid shard filename")
    }
}

extension ImageRealWeightStrictLoadTests {
    @Test("Real tokenized Qwen3 and CLIP+T5 text encoders handle Unicode safely and deterministically change outputs by prompt and weights")
    func realTokenizedTextEncodersChangeOutputDeterministically() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "img-tok-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let zDir = root.appending(component: "zimage")
        let zMutatedDir = root.appending(component: "zimage-mut")
        let fluxDir = root.appending(component: "flux")

        _ = try RealWeightImageFixture.writeZImageFixture(in: zDir, seed: 111)
        _ = try RealWeightImageFixture.writeZImageFixture(in: zMutatedDir, seed: 111)
        let mutURL = zMutatedDir.appending(component: "model.safetensors")
        var mutTensors = try MLX.loadArrays(url: mutURL)
        mutTensors["text_enc.embed_tokens.weight"] = try #require(mutTensors["text_enc.embed_tokens.weight"]) * Float(-1.5)
        try MLX.save(arrays: mutTensors, url: mutURL)
        _ = try RealWeightImageFixture.writeFluxFixture(in: fluxDir, seed: 121)

        let zSynth = try S3DiTSynthesizer(directory: zDir, identifier: "Tongyi-MAI/Z-Image-Turbo")
        let zMutSynth = try S3DiTSynthesizer(directory: zMutatedDir, identifier: "Tongyi-MAI/Z-Image-Turbo")
        let fSynth = try FluxKleinSynthesizer(directory: fluxDir, identifier: "black-forest-labs/FLUX.1-schnell")

        let zEncA1 = try await zSynth.debugEncodePrompt("volcanic basalt sunrise")
        let zEncA2 = try await zSynth.debugEncodePrompt("volcanic basalt sunrise")
        let zEncB = try await zSynth.debugEncodePrompt("emerald cathedral forest")
        let zEncUnicode = try await zSynth.debugEncodePrompt("İstanbul 🌋 marble statue")
        let zEncMut = try await zMutSynth.debugEncodePrompt("volcanic basalt sunrise")
        #expect(zEncA1.tokenIDs == zEncA2.tokenIDs && zEncA1.pooled == zEncA2.pooled)
        #expect(zEncA1.tokenIDs != zEncB.tokenIDs && zEncA1.pooled != zEncB.pooled)
        #expect(zEncUnicode.pooled.allSatisfy { $0.isFinite })
        #expect(zEncA1.pooled != zEncMut.pooled)

        let fEncA1 = try await fSynth.debugEncodePrompt("crimson lantern desert")
        let fEncA2 = try await fSynth.debugEncodePrompt("crimson lantern desert")
        let fEncB = try await fSynth.debugEncodePrompt("cyberpunk glacier aurora")
        #expect(fEncA1.clipIDs == fEncA2.clipIDs && fEncA1.t5IDs == fEncA2.t5IDs && fEncA1.pooled == fEncA2.pooled)
        #expect(fEncA1.clipIDs != fEncB.clipIDs && fEncA1.t5IDs != fEncB.t5IDs && fEncA1.pooled != fEncB.pooled)

        let cfg = ImageGenerationConfig(guidanceScale: 2.5, seed: 303)
        let reqZA = try ImageGenerationRequest(model: zSynth.modelIdentifier, prompt: "volcanic basalt sunrise", dimensions: ImageDimensions(width: 64, height: 64), steps: 3, config: cfg)
        let reqZB = try ImageGenerationRequest(model: zSynth.modelIdentifier, prompt: "emerald cathedral forest", dimensions: ImageDimensions(width: 64, height: 64), steps: 3, config: cfg)
        let outZA1 = try await RealWeightImageFixture.collectCompleted(zSynth, reqZA)
        let outZA2 = try await RealWeightImageFixture.collectCompleted(zSynth, reqZA)
        let outZB = try await RealWeightImageFixture.collectCompleted(zSynth, reqZB)
        #expect(outZA1.imageData == outZA2.imageData && outZA1.imageData != outZB.imageData)

        let reqFA = try ImageGenerationRequest(model: fSynth.modelIdentifier, prompt: "crimson lantern desert", dimensions: ImageDimensions(width: 64, height: 64), steps: 3, config: cfg)
        let reqFB = try ImageGenerationRequest(model: fSynth.modelIdentifier, prompt: "cyberpunk glacier aurora", dimensions: ImageDimensions(width: 64, height: 64), steps: 3, config: cfg)
        let outFA1 = try await RealWeightImageFixture.collectCompleted(fSynth, reqFA)
        let outFA2 = try await RealWeightImageFixture.collectCompleted(fSynth, reqFA)
        let outFB = try await RealWeightImageFixture.collectCompleted(fSynth, reqFB)
        #expect(outFA1.imageData == outFA2.imageData && outFA1.imageData != outFB.imageData)
    }

    @Test("Rectified-flow schedules and samplers produce finite valid RGB pixels with deterministic seed parity")
    func rectifiedFlowSchedulesAndFiniteRGBOutputs() async throws {
        let zSigmas = RectifiedFlowSchedule.zImageSigmas(steps: 8, shift: 3.0)
        #expect(zSigmas.count == 9 && zSigmas.first == 1.0 && zSigmas.last == 0.0)
        for idx in 0 ..< (zSigmas.count - 1) {
            #expect(zSigmas[idx] > zSigmas[idx + 1])
        }
        #expect(zSigmas[4] > 0.5)

        let muSmall = RectifiedFlowSchedule.fluxMu(imageSeqLen: 256)
        let muLarge = RectifiedFlowSchedule.fluxMu(imageSeqLen: 4_096)
        #expect(abs(muSmall - 0.5) < 1e-4 && abs(muLarge - 1.15) < 1e-4 && muLarge > muSmall)
        let fluxSigmas = RectifiedFlowSchedule.fluxSigmas(steps: 6, imageSeqLen: 4_096)
        #expect(fluxSigmas.count == 7 && fluxSigmas.first == 1.0 && fluxSigmas.last == 0.0)
        for idx in 0 ..< (fluxSigmas.count - 1) {
            #expect(fluxSigmas[idx] > fluxSigmas[idx + 1])
        }

        let root = FileManager.default.temporaryDirectory.appending(path: "img-flow-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let zDir = root.appending(component: "z")
        let fDir = root.appending(component: "f")
        _ = try RealWeightImageFixture.writeZImageFixture(in: zDir, seed: 41)
        _ = try RealWeightImageFixture.writeFluxFixture(in: fDir, seed: 43)

        let zSynth = try S3DiTSynthesizer(directory: zDir, identifier: "Tongyi-MAI/Z-Image-Turbo")
        let fSynth = try FluxKleinSynthesizer(directory: fDir, identifier: "black-forest-labs/FLUX.1-schnell")

        for synth in [zSynth as any ImageSynthesizer, fSynth as any ImageSynthesizer] {
            let req1 = try ImageGenerationRequest(
                model: synth.modelIdentifier, prompt: "basalt ocean aurora",
                dimensions: ImageDimensions(width: 64, height: 64), steps: 4,
                config: ImageGenerationConfig(guidanceScale: 2.0, seed: 555)
            )
            let req2 = try ImageGenerationRequest(
                model: synth.modelIdentifier, prompt: "basalt ocean aurora",
                dimensions: ImageDimensions(width: 64, height: 64), steps: 4,
                config: ImageGenerationConfig(guidanceScale: 2.0, seed: 556)
            )
            let a1 = try await RealWeightImageFixture.collectCompleted(synth, req1)
            let a2 = try await RealWeightImageFixture.collectCompleted(synth, req1)
            let b = try await RealWeightImageFixture.collectCompleted(synth, req2)
            #expect(a1.imageData == a2.imageData && a1.imageData != b.imageData)
            let decoded = try ImagePNGCodec.decodePixels(a1.imageData)
            #expect(decoded.width == 64 && decoded.height == 64)
            #expect(decoded.pixels.allSatisfy { $0.isFinite && $0 >= 0.0 && $0 <= 1.0 })
        }
    }

    @Test("REST /v1/images/generations integrates directly with strict-loaded Z-Image-Turbo and FLUX synthesizers")
    func restGenerationsIntegrationWithStrictLoadedSynthesizers() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "img-rest-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let zDir = root.appending(component: "z")
        let fDir = root.appending(component: "f")
        let store = root.appending(component: "store")
        _ = try RealWeightImageFixture.writeZImageFixture(in: zDir, seed: 61)
        _ = try RealWeightImageFixture.writeFluxFixture(in: fDir, seed: 67)

        let zSynth = try S3DiTSynthesizer(directory: zDir, identifier: "Tongyi-MAI/Z-Image-Turbo")
        let fSynth = try FluxKleinSynthesizer(directory: fDir, identifier: "black-forest-labs/FLUX.1-schnell")
        let routed = RoutedImageSynthesizer(entries: [
            .init(alias: "z-image-turbo", synthesizer: zSynth),
            .init(alias: "flux-schnell", synthesizer: fSynth),
        ])
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine(), telemetry: TelemetryTracker())
        let server = RESTServer(
            orchestrator: orchestrator,
            config: try ServerConfig(modelPath: "org/mock-model"),
            imageSynthesizer: routed,
            imageStoreDirectory: store
        )
        let app = Application(router: server.makeRouter())

        try await app.test(.router) { client in
            for (modelAlias, expectedID) in [
                ("z-image-turbo", "Tongyi-MAI/Z-Image-Turbo"),
                ("flux-schnell", "black-forest-labs/FLUX.1-schnell"),
            ] {
                let body = #"{"model":"\#(modelAlias)","prompt":"volcanic basalt ocean sunrise","size":"64x64","steps":3,"seed":42,"output_format":"png"}"#
                let res = try await client.execute(
                    uri: "/v1/images/generations",
                    method: .post,
                    headers: [.contentType: "application/json"],
                    body: ByteBuffer(string: body)
                ) { ($0.status, $0.headers[ImagesController.modelHeader], Data($0.body.readableBytesView)) }
                #expect(res.0 == .ok && res.1 == expectedID)
                let env = try JSONDecoder().decode(ImagesController.ImagesResponseEnvelope.self, from: res.2)
                let item = try #require(env.data.first)
                #expect(item.width == 64 && item.height == 64 && item.seed == 42 && item.model == expectedID)
                let pngBytes = try #require(Data(base64Encoded: item.b64JSON))
                let decoded = try ImagePNGCodec.decodePixels(pngBytes)
                #expect(decoded.width == 64 && decoded.height == 64)
                #expect(decoded.pixels.allSatisfy { $0.isFinite && $0 >= 0.0 && $0 <= 1.0 })
            }
        }
    }
}
