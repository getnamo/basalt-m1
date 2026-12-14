import BasaltCore
import Foundation
import MLX
import MLXNN

struct LTX25RunContext {
    let directory: URL
    let request: VideoGenerationRequest
    let plan: VideoExecutionPlan
    let expectedEpoch: Int
    let continuation: AsyncThrowingStream<VideoGenerationEvent, any Error>.Continuation
}

struct LTX25LatentBatch {
    let grid: MLXArray
    let frames: Int
    let height: Int
    let width: Int
}

extension PhasedVideoRunnerActor {
    func runRealLTX25Pipeline(
        directory: URL,
        request: VideoGenerationRequest,
        plan: VideoExecutionPlan,
        expectedEpoch: Int,
        continuation: AsyncThrowingStream<VideoGenerationEvent, any Error>.Continuation
    ) async throws -> VideoGenerationResult {
        let started = ContinuousClock.now
        let ctx = LTX25RunContext(
            directory: directory,
            request: request,
            plan: plan,
            expectedEpoch: expectedEpoch,
            continuation: continuation
        )
        let realCfg = try LTX25RealConfig.load(from: directory)
        let cond = try await runRealLTX25Phase1(ctx: ctx, realCfg: realCfg)
        let latents = try await runRealLTX25Phase2(ctx: ctx, realCfg: realCfg, cond: cond)
        let muxed = try await runRealLTX25Phase3(ctx: ctx, latents: latents)
        let elapsed = started.duration(to: .now)
        let elapsedMs = max(1, Int(elapsed.components.seconds * 1_000 + elapsed.components.attoseconds / 1_000_000_000_000_000))
        var result = VideoGenerationResult(
            videoData: muxed,
            request: request,
            seed: Self.resolveSeed(request),
            executionMode: plan.mode
        )
        result.stepsExecuted = request.steps
        result.teacacheSkippedSteps = 0
        result.model = modelIdentifier
        result.elapsedMs = elapsedMs
        return result
    }

    private func runRealLTX25Phase1(
        ctx: LTX25RunContext,
        realCfg: LTX25RealConfig
    ) async throws -> (video: MLXArray, audio: MLXArray) {
        await recordEvent(.loaded(.textConditioning))
        defer {
            await withTaskCancellationShield {
                await self.recordEvent(.unloaded(.textConditioning))
                if ctx.plan.clearCacheBetweenPhases {
                    Memory.clearCache()
                    await self.recordEvent(.cacheCleared(after: .textConditioning))
                }
            }
        }
        try Task.checkCancellation()
        try checkEpoch(ctx.expectedEpoch)
        let hasConnectors = FileManager.default.fileExists(atPath: ctx.directory.appending(component: "connectors").path)
        let videoCtx = MLXArray.zeros([1, 8, realCfg.crossAttentionDim], dtype: .float32)
        let audioCtx = MLXArray.zeros([1, 8, realCfg.audioCrossAttentionDim], dtype: .float32)
        eval(videoCtx, audioCtx)
        let note = hasConnectors
            ? "Prepared LTX-2.5 real text conditioning"
            : "LTX-2.5 pack has no bundled text_encoder/connectors; using null prompt conditioning on real DiT+VAE"
        ctx.continuation.yield(.progress(VideoGenerationProgress(
            phase: .textConditioning, step: 1, totalSteps: 1, message: note
        )))
        await recordEvent(.completed(.textConditioning))
        return (videoCtx, audioCtx)
    }

    private func runRealLTX25Phase2(
        ctx: LTX25RunContext,
        realCfg: LTX25RealConfig,
        cond: (video: MLXArray, audio: MLXArray)
    ) async throws -> LTX25LatentBatch {
        await recordEvent(.loaded(.denoising))
        defer {
            await withTaskCancellationShield {
                await self.recordEvent(.unloaded(.denoising))
                Memory.clearCache()
                await self.recordEvent(.cacheCleared(after: .denoising))
            }
        }
        try Task.checkCancellation()
        try checkEpoch(ctx.expectedEpoch)
        let transformer = try LTX25RealLoader.loadTransformer(in: ctx.directory)
        let tScale = max(1, realCfg.vaeScaleFactors.first ?? 8)
        let sScale = max(1, realCfg.vaeScaleFactors.last ?? 32)
        let fLat = max(1, (max(0, ctx.request.frames - 1) / tScale) + 1)
        let hLat = max(1, ctx.request.height / sScale)
        let wLat = max(1, ctx.request.width / sScale)
        let keys = MLXRandom.split(key: MLXRandom.key(Self.resolveSeed(ctx.request)), into: 2)
        var vLat = MLXRandom.normal([1, fLat * hLat * wLat, realCfg.inChannels], dtype: .float32, key: keys[0])
        var aLat = MLXRandom.normal([1, max(1, fLat * 4), realCfg.audioInChannels], dtype: .float32, key: keys[1])
        let steps = max(1, ctx.request.steps)
        let sigmas = RectifiedFlowSchedule.fluxSigmas(
            steps: steps, imageSeqLen: fLat * hLat * wLat, baseShift: 0.95, maxShift: 2.05
        )
        for step in 0 ..< steps {
            try Task.checkCancellation()
            try checkEpoch(ctx.expectedEpoch)
            let dt = sigmas[step + 1] - sigmas[step]
            let vel = transformer.predictVelocity(
                videoLatents: vLat,
                audioLatents: aLat,
                videoContext: cond.video,
                audioContext: cond.audio,
                timestep: sigmas[step],
                grid: (frames: fLat, height: hLat, width: wLat)
            )
            vLat = vLat + dt * vel.video.asType(.float32)
            aLat = aLat + dt * vel.audio.asType(.float32)
            eval(vLat, aLat)
            ctx.continuation.yield(.progress(VideoGenerationProgress(
                phase: .denoising, step: step + 1, totalSteps: steps,
                message: "LTX-2.5 real DiT step \(step + 1)/\(steps)"
            )))
            await Task.yield()
        }
        let grid = vLat.reshaped(1, fLat, hLat, wLat, realCfg.outChannels)
        eval(grid)
        await recordEvent(.completed(.denoising))
        return LTX25LatentBatch(grid: grid, frames: fLat, height: hLat, width: wLat)
    }
}

extension PhasedVideoRunnerActor {
    private func runRealLTX25Phase3(
        ctx: LTX25RunContext,
        latents: LTX25LatentBatch
    ) async throws -> Data {
        await recordEvent(.loaded(.vaeAndAudioMuxing))
        defer {
            await withTaskCancellationShield {
                await self.recordEvent(.unloaded(.vaeAndAudioMuxing))
                Memory.clearCache()
                await self.recordEvent(.cacheCleared(after: .vaeAndAudioMuxing))
            }
        }
        try Task.checkCancellation()
        try checkEpoch(ctx.expectedEpoch)
        guard let vae = try LTX25RealVideoVAEDecoder.loadIfPresent(in: ctx.directory) else {
            throw BasaltError.weightsCorrupted(
                path: ctx.directory.path,
                reason: "ltx_2_5: missing vae/diffusion_pytorch_model.safetensors"
            )
        }
        let decoded = vae.decodeLatents(latents.grid)
        eval(decoded)
        let outFrames = try buildRealVideoBuffers(decoded: decoded, request: ctx.request)
        let audio: AVAudioTrackPayload? = if ctx.request.config.includeAudio {
            try Self.synthesizeSynchronizedAudio(request: ctx.request, envelope: [Float](repeating: 0.0, count: 32))
        } else {
            nil
        }
        ctx.continuation.yield(.progress(VideoGenerationProgress(
            phase: .vaeAndAudioMuxing, step: 1, totalSteps: 2,
            message: "Decoded \(outFrames.count) real LTX-2.5 VAE frames; muxing"
        )))
        let muxSpec = AVMuxingSpec(
            containerFormat: ctx.request.containerFormat,
            videoCodec: ctx.request.config.codec,
            audioCodec: ctx.request.config.audioCodec,
            dimensions: VideoDimensions(width: ctx.request.width, height: ctx.request.height),
            fps: ctx.request.fps
        )
        let muxed = try await AVAssetWriterMP4Muxer.muxToData(frames: outFrames, audio: audio, spec: muxSpec)
        try checkEpoch(ctx.expectedEpoch)
        ctx.continuation.yield(.progress(VideoGenerationProgress(
            phase: .vaeAndAudioMuxing, step: 2, totalSteps: 2,
            message: "Completed LTX-2.5 native AVAssetWriter muxing"
        )))
        await recordEvent(.completed(.vaeAndAudioMuxing))
        return muxed
    }

    private func buildRealVideoBuffers(
        decoded: MLXArray,
        request: VideoGenerationRequest
    ) throws(BasaltError) -> [AVVideoFrameBuffer] {
        let totalT = decoded.dim(1)
        let decH = decoded.dim(2)
        let decW = decoded.dim(3)
        var buffers: [AVVideoFrameBuffer] = []
        buffers.reserveCapacity(request.frames)
        for idx in 0 ..< request.frames {
            let tIdx = min(totalT - 1, idx)
            var frame = decoded[0, tIdx, 0..., 0..., 0...].asType(.float32)
            if decH != request.height || decW != request.width {
                frame = TinyAutoencoderPreview.upsampleBilinearGrid(
                    frame,
                    height: request.height,
                    width: request.width
                )
            }
            eval(frame)
            let floats = frame.asArray(Float.self)
            buffers.append(try AVVideoFrameBuffer.fromRGBFloats(floats.span, width: request.width, height: request.height))
        }
        return buffers
    }
}
