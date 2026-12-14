import Foundation
import Hummingbird
import HTTPTypes
import BasaltCore

struct AudioDuplexController: Sendable {
    static let duplexPath = "/v1/audio/duplex"
    static let modelsPath = "/v1/audio/duplex/models"
    static let bodyLimit = 8 * 1024 * 1024
    static let maxAudioDurationSeconds = 120
    static let maxOutputDurationSeconds = 120

    private static let logger = BasaltLogger(module: "AudioDuplexController")
    private static let modelHeader = HTTPField.Name("X-Basalt-Duplex-Model")!
    private static let sampleRateHeader = HTTPField.Name("X-Basalt-Duplex-Sample-Rate")!

    let provider: (any DuplexSpeechProvider)?
    var pipelines: PipelineRegistry? = nil

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/audio/duplex", use: duplex)
        group.get("/audio/duplex/models", use: models)
    }

    private func resolveProvider() async -> (any DuplexSpeechProvider)? {
        if let live = await pipelines?.system(ComposeSpec.defaultPipeline)?.duplexSpeech {
            return live
        }
        return provider
    }

    @Sendable
    func models(request: Request, context: BasicRequestContext) async throws -> Response {
        let active = await resolveProvider()
        let items: [DuplexSpeechModelInfo] = if let active { [await active.info] } else { [] }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var buffer = ByteBuffer()
        buffer.writeBytes(try encoder.encode(ModelsEnvelope(models: items)))
        return Response(status: .ok, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: buffer))
    }

    @Sendable
    func duplex(request: Request, context: BasicRequestContext) async throws -> Response {
        let body: ByteBuffer
        do {
            body = try await request.body.collect(upTo: Self.bodyLimit)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            return ProviderErrorResponse.response(
                status: .contentTooLarge,
                message: "a duplex audio request is limited to \(Self.bodyLimit >> 20) MB",
                shape: .openAI
            )
        }
        do {
            let parsed = try Self.parseRequest(Data(body.readableBytesView))
            guard let active = await resolveProvider() else {
                throw BasaltError.invalidRequestStructure(details: "duplex: no full-duplex speech model is configured on this server")
            }
            let info = await active.info
            let outCount = try Self.validateAgainstModel(parsed: parsed, info: info)
            let session = try await active.startSession()
            var sessionTransferred = false
            defer {
                if !sessionTransferred {
                    await withTaskCancellationShield {
                        await session.close()
                    }
                }
            }
            try Task.checkCancellation()
            let frameStream = Self.makeInputStream(
                parsed: parsed,
                targetRate: info.sampleRate,
                frameSamples: info.frameSamples,
                outCount: outCount
            )
            if parsed.streamMode == .sse {
                let response = Self.sseResponse(info: info, session: session, inputStream: frameStream)
                sessionTransferred = true
                return response
            }
            return try await Self.makeResponse(parsed: parsed, info: info, session: session, inputStream: frameStream)
        } catch {
            return ProviderErrorResponse.response(for: error, path: Self.duplexPath)
        }
    }

    static func parseRequest(_ data: Data) throws(BasaltError) -> ParsedDuplexRequest {
        let wire: WireDuplexRequest
        do {
            wire = try JSONDecoder().decode(WireDuplexRequest.self, from: data)
        } catch {
            throw .invalidRequestStructure(details: "duplex: body must be valid JSON matching /v1/audio/duplex")
        }
        return try wire.toParsed()
    }

    private static func validateAgainstModel(
        parsed: ParsedDuplexRequest,
        info: DuplexSpeechModelInfo
    ) throws(BasaltError) -> Int {
        if let requestedModel = parsed.requestedModel, requestedModel != info.modelID {
            throw .invalidRequestStructure(
                details: "duplex: requested model '\(requestedModel)' does not match configured model '\(info.modelID)'"
            )
        }
        guard AudioChunk.validSampleRateRange.contains(info.sampleRate) else {
            throw .invalidRequestStructure(details: "duplex: configured model sample rate \(info.sampleRate) Hz is out of range")
        }
        let maxTargetSamples = info.sampleRate * maxAudioDurationSeconds
        guard let projected = AudioChunk.projectedSampleCount(
            inputSamples: parsed.samples.count,
            sourceRate: parsed.sampleRate,
            targetRate: info.sampleRate
        ), projected <= maxTargetSamples else {
            throw .invalidRequestStructure(
                details: "duplex: audio exceeds maximum duration of \(maxAudioDurationSeconds) seconds at \(info.sampleRate) Hz"
            )
        }
        return projected
    }
}

private actor InputFrameCursor {
    private let samples: [Float]
    private let sourceRate: Int
    private let targetRate: Int
    private let outCount: Int
    private let chunkLen: Int
    private let vadOverride: Float?
    private let eotOverride: Float?
    private var offset = 0
    private var emittedEmpty = false

    init(parsed: AudioDuplexController.ParsedDuplexRequest, targetRate: Int, frameSamples: Int, outCount: Int) {
        self.samples = parsed.samples
        self.sourceRate = parsed.sampleRate
        self.targetRate = targetRate
        self.outCount = outCount
        self.chunkLen = max(1, frameSamples)
        self.vadOverride = parsed.vadOverride
        self.eotOverride = parsed.eotOverride
    }

    func next() -> DuplexFrameInput? {
        if outCount == 0 {
            guard !emittedEmpty else { return nil }
            emittedEmpty = true
            return DuplexFrameInput(
                pcmSamples: Array(repeating: 0, count: chunkLen),
                sampleRate: targetRate,
                vadOverride: vadOverride,
                eotOverride: eotOverride
            )
        }
        guard offset < outCount else { return nil }
        let end = min(outCount, offset + chunkLen)
        let slice = renderSlice(from: offset, to: end)
        offset = end
        return DuplexFrameInput(
            pcmSamples: slice,
            sampleRate: targetRate,
            vadOverride: vadOverride,
            eotOverride: eotOverride
        )
    }

    private func renderSlice(from start: Int, to end: Int) -> [Float] {
        var slice: [Float] = []
        slice.reserveCapacity(chunkLen)
        if sourceRate == targetRate {
            for idx in start ..< end {
                let s = samples[idx]
                slice.append(s.isFinite ? s : 0)
            }
        } else if samples.count == 1 {
            let v = samples[0].isFinite ? samples[0] : 0
            slice.append(contentsOf: repeatElement(v, count: end - start))
        } else {
            let ratio = Double(samples.count - 1) / Double(max(1, outCount - 1))
            for idx in start ..< end {
                let pos = Double(idx) * ratio
                let lo = min(samples.count - 1, Int(pos))
                let hi = min(samples.count - 1, lo + 1)
                let frac = Float(pos - Double(lo))
                let loV = samples[lo].isFinite ? samples[lo] : 0
                let hiV = samples[hi].isFinite ? samples[hi] : 0
                slice.append(loV * (1 - frac) + hiV * frac)
            }
        }
        if slice.count < chunkLen {
            slice.append(contentsOf: repeatElement(Float(0), count: chunkLen - slice.count))
        }
        return slice
    }
}

extension AudioDuplexController {
    enum StreamMode: String, Sendable {
        case sse
        case audio
        case json
    }

    struct ModelsEnvelope: Encodable, Sendable {
        let models: [DuplexSpeechModelInfo]
    }

    struct WireDuplexRequest: Decodable {
        var model: String?
        var audio: String?
        var format: String?
        var sampleRate: Int?
        var streamFormat: String?
        var vadOverride: Float?
        var eotOverride: Float?

        enum CodingKeys: String, CodingKey {
            case model, audio, format
            case sampleRate = "sample_rate"
            case streamFormat = "stream_format"
            case vadOverride = "vad_override"
            case eotOverride = "eot_override"
        }

        func toParsed() throws(BasaltError) -> ParsedDuplexRequest {
            let requestedModel = try validatedModel()
            try validateProbability(vadOverride, name: "vad_override")
            try validateProbability(eotOverride, name: "eot_override")
            guard let audio, !audio.isEmpty, let rawBytes = Data(base64Encoded: audio), !rawBytes.isEmpty else {
                throw .invalidRequestStructure(details: "duplex: audio must be non-empty base64 WAV or PCM16LE")
            }
            let fmt = (format ?? "wav").lowercased()
            let (decodedSamples, decodedRate) = try decodeAudio(rawBytes: rawBytes, format: fmt)
            guard AudioChunk.validSampleRateRange.contains(decodedRate) else {
                throw .invalidRequestStructure(
                    details: "duplex: sample_rate must be between \(AudioChunk.validSampleRateRange.lowerBound) and \(AudioChunk.validSampleRateRange.upperBound) Hz, got \(decodedRate)"
                )
            }
            let maxDecodedSamples = decodedRate * AudioDuplexController.maxAudioDurationSeconds
            guard decodedSamples.count <= maxDecodedSamples else {
                throw .invalidRequestStructure(
                    details: "duplex: decoded audio exceeds maximum duration of \(AudioDuplexController.maxAudioDurationSeconds) seconds"
                )
            }
            let modeStr = (streamFormat ?? "sse").lowercased()
            guard let mode = StreamMode(rawValue: modeStr) else {
                throw .invalidRequestStructure(details: "duplex: stream_format must be sse, audio, or json")
            }
            return ParsedDuplexRequest(
                requestedModel: requestedModel,
                samples: decodedSamples,
                sampleRate: decodedRate,
                audioFormat: fmt,
                streamMode: mode,
                vadOverride: vadOverride,
                eotOverride: eotOverride
            )
        }

        private func validatedModel() throws(BasaltError) -> String? {
            guard let model else { return nil }
            let trimmed = model.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else {
                throw .invalidRequestStructure(details: "duplex: model must not be empty when specified")
            }
            return trimmed
        }

        private func validateProbability(_ value: Float?, name: String) throws(BasaltError) {
            guard let value else { return }
            guard value.isFinite, (0 ... 1).contains(value) else {
                throw .invalidRequestStructure(details: "duplex: \(name) must be a finite number in 0...1")
            }
        }

        private func decodeAudio(rawBytes: Data, format fmt: String) throws(BasaltError) -> ([Float], Int) {
            if fmt == "wav" {
                let wav = try WAVEncoder.decode(rawBytes)
                return (wav.samples, wav.sampleRate)
            }
            if fmt == "pcm" || fmt == "pcm_24k" {
                if fmt == "pcm_24k", let rate = sampleRate, rate != SpeechRequest.defaultSampleRate {
                    throw .invalidRequestStructure(
                        details: "duplex: format pcm_24k requires sample_rate \(SpeechRequest.defaultSampleRate), got \(rate)"
                    )
                }
                let rate = fmt == "pcm_24k" ? SpeechRequest.defaultSampleRate : (sampleRate ?? SpeechRequest.defaultSampleRate)
                let chunk = try AudioChunk.decodePCM16LE(rawBytes, sampleRate: rate)
                return (chunk.samples, chunk.sampleRate)
            }
            throw .invalidRequestStructure(details: "duplex: format must be wav, pcm, or pcm_24k")
        }
    }

    struct ParsedDuplexRequest: Sendable {
        let requestedModel: String?
        let samples: [Float]
        let sampleRate: Int
        let audioFormat: String
        let streamMode: StreamMode
        let vadOverride: Float?
        let eotOverride: Float?
    }
}

extension AudioDuplexController {
    struct DuplexDeltaEvent: Encodable, Sendable {
        let type = "duplex.delta"
        let frameIndex: Int
        let textToken: Int32?
        let textPiece: String?
        let userCodes: [Int32]
        let agentCodes: [Int32]
        let audio: String
        let sampleRate: Int
        let latencyMs: Double

        enum CodingKeys: String, CodingKey {
            case type, audio
            case frameIndex = "frame_index"
            case textToken = "text_token"
            case textPiece = "text_piece"
            case userCodes = "user_codes"
            case agentCodes = "agent_codes"
            case sampleRate = "sample_rate"
            case latencyMs = "latency_ms"
        }
    }

    struct DuplexDoneEvent: Encodable, Sendable {
        let type = "duplex.done"
        let model: String
        let totalFrames: Int
        let sampleRate: Int
        let durationSeconds: Double
        let meanFrameMs: Double
        let transcript: String

        enum CodingKeys: String, CodingKey {
            case type, model, transcript
            case totalFrames = "total_frames"
            case sampleRate = "sample_rate"
            case durationSeconds = "duration_seconds"
            case meanFrameMs = "mean_frame_ms"
        }
    }

    struct DuplexJSONResponse: Encodable, Sendable {
        let model: String
        let totalFrames: Int
        let sampleRate: Int
        let durationSeconds: Double
        let meanFrameMs: Double
        let transcript: String
        let audioBase64: String

        enum CodingKeys: String, CodingKey {
            case model, transcript
            case totalFrames = "total_frames"
            case sampleRate = "sample_rate"
            case durationSeconds = "duration_seconds"
            case meanFrameMs = "mean_frame_ms"
            case audioBase64 = "audio_base64"
        }
    }
}

extension AudioDuplexController {
    private static func makeInputStream(
        parsed: ParsedDuplexRequest,
        targetRate: Int,
        frameSamples: Int,
        outCount: Int
    ) -> AsyncThrowingStream<DuplexFrameInput, any Error> {
        let cursor = InputFrameCursor(parsed: parsed, targetRate: targetRate, frameSamples: frameSamples, outCount: outCount)
        return AsyncThrowingStream {
            guard !Task.isCancelled else { return nil }
            return await cursor.next()
        }
    }

    private static func makeResponse(
        parsed: ParsedDuplexRequest,
        info: DuplexSpeechModelInfo,
        session: any DuplexSpeechSession,
        inputStream: AsyncThrowingStream<DuplexFrameInput, any Error>
    ) async throws -> Response {
        switch parsed.streamMode {
        case .sse:
            return sseResponse(info: info, session: session, inputStream: inputStream)
        case .audio:
            return try await audioResponse(parsed: parsed, info: info, session: session, inputStream: inputStream)
        case .json:
            return try await jsonResponse(info: info, session: session, inputStream: inputStream)
        }
    }

    private static func sseResponse(
        info: DuplexSpeechModelInfo,
        session: any DuplexSpeechSession,
        inputStream: AsyncThrowingStream<DuplexFrameInput, any Error>
    ) -> Response {
        let headers: HTTPFields = [.contentType: "text/event-stream", .cacheControl: "no-cache", .connection: "keep-alive"]
        return SSEStream.response(headers: headers) { continuation in
            await streamSSE(info: info, session: session, inputStream: inputStream, continuation: continuation)
        }
    }

    private static func streamSSE(
        info: DuplexSpeechModelInfo,
        session: any DuplexSpeechSession,
        inputStream: AsyncThrowingStream<DuplexFrameInput, any Error>,
        continuation: AsyncStream<ByteBuffer>.Continuation
    ) async {
        defer { await withTaskCancellationShield { await session.close() } }
        guard !Task.isCancelled else { return }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var frameCount = 0
        var totalSamples = 0
        var totalLatencyMs = 0.0
        var transcript = ""
        let outputStream = await session.stream(inputStream)
        do {
            for try await step in outputStream {
                guard !Task.isCancelled else { return }
                frameCount += 1
                totalSamples += step.pcmSamples.count
                totalLatencyMs += step.frameLatencyMs
                if let piece = step.textPiece { transcript += piece }
                if !yieldDeltaEvent(step: step, encoder: encoder, to: continuation) { return }
            }
            guard !Task.isCancelled else { return }
            let done = DuplexDoneEvent(
                model: info.modelID,
                totalFrames: frameCount,
                sampleRate: info.sampleRate,
                durationSeconds: Double(totalSamples) / Double(max(1, info.sampleRate)),
                meanFrameMs: frameCount > 0 ? totalLatencyMs / Double(frameCount) : 0,
                transcript: transcript
            )
            _ = yieldEncodedEvent("duplex.done", payload: done, encoder: encoder, to: continuation)
        } catch {
            yieldErrorEvent(error, to: continuation)
        }
    }

    private static func yieldDeltaEvent(
        step: DuplexFrameOutput,
        encoder: JSONEncoder,
        to continuation: AsyncStream<ByteBuffer>.Continuation
    ) -> Bool {
        let b64 = AudioChunk(samples: step.pcmSamples, sampleRate: step.sampleRate).encodePCM16LE().base64EncodedString()
        let delta = DuplexDeltaEvent(
            frameIndex: step.frameIndex,
            textToken: step.textToken,
            textPiece: step.textPiece,
            userCodes: step.userAudioCodes,
            agentCodes: step.agentAudioCodes,
            audio: b64,
            sampleRate: step.sampleRate,
            latencyMs: step.frameLatencyMs
        )
        return yieldEncodedEvent("duplex.delta", payload: delta, encoder: encoder, to: continuation)
    }

    private static func yieldErrorEvent(_ error: any Error, to continuation: AsyncStream<ByteBuffer>.Continuation) {
        guard !SSEStream.isCancellation(error) else { return }
        let message = ModelsController.publicMessage(for: error)
        do {
            let json = try JSONSerialization.data(withJSONObject: ["type": "error", "error": ["message": message]])
            SSEStream.yieldEvent("error", data: String(decoding: json, as: UTF8.self), to: continuation)
        } catch {
            logger.error("Failed to encode duplex SSE error event: \(error.localizedDescription)")
        }
    }

    private static func yieldEncodedEvent<T: Encodable>(
        _ eventName: String,
        payload: T,
        encoder: JSONEncoder,
        to continuation: AsyncStream<ByteBuffer>.Continuation
    ) -> Bool {
        do {
            let json = try encoder.encode(payload)
            return SSEStream.yieldEvent(eventName, data: String(decoding: json, as: UTF8.self), to: continuation)
        } catch {
            logger.error("Failed to encode duplex SSE '\(eventName)' event: \(error.localizedDescription)")
            return true
        }
    }
}

extension AudioDuplexController {
    private static func collectOutput(
        info: DuplexSpeechModelInfo,
        session: any DuplexSpeechSession,
        inputStream: AsyncThrowingStream<DuplexFrameInput, any Error>
    ) async throws -> (samples: [Float], frames: Int, latencySum: Double, transcript: String) {
        defer {
            await withTaskCancellationShield {
                await session.close()
            }
        }
        let maxSamples = min(WAVEncoder.maxEncodedSampleCount, max(1, info.sampleRate) * maxOutputDurationSeconds)
        var samples: [Float] = []
        var frames = 0
        var latencySum = 0.0
        var transcript = ""
        let outputStream = await session.stream(inputStream)
        for try await step in outputStream {
            guard samples.count + step.pcmSamples.count <= maxSamples else {
                throw BasaltError.invalidRequestStructure(
                    details: "duplex: output audio exceeds maximum duration of \(maxOutputDurationSeconds) seconds"
                )
            }
            frames += 1
            latencySum += step.frameLatencyMs
            samples.append(contentsOf: step.pcmSamples)
            if let piece = step.textPiece { transcript += piece }
        }
        return (samples, frames, latencySum, transcript)
    }

    private static func audioResponse(
        parsed: ParsedDuplexRequest,
        info: DuplexSpeechModelInfo,
        session: any DuplexSpeechSession,
        inputStream: AsyncThrowingStream<DuplexFrameInput, any Error>
    ) async throws -> Response {
        let collected = try await collectOutput(info: info, session: session, inputStream: inputStream)
        let bytes = parsed.audioFormat == "wav"
            ? try WAVEncoder.encodeChecked(samples: collected.samples, sampleRate: info.sampleRate)
            : AudioChunk(samples: collected.samples, sampleRate: info.sampleRate).encodePCM16LE()
        let contentType = parsed.audioFormat == "wav" ? SpeechAudioFormat.wav.contentType : SpeechAudioFormat.pcm.contentType
        let headers: HTTPFields = [
            .contentType: contentType,
            modelHeader: info.modelID,
            sampleRateHeader: String(info.sampleRate),
        ]
        var buffer = ByteBuffer()
        buffer.writeBytes(bytes)
        return Response(status: .ok, headers: headers, body: ResponseBody(byteBuffer: buffer))
    }

    private static func jsonResponse(
        info: DuplexSpeechModelInfo,
        session: any DuplexSpeechSession,
        inputStream: AsyncThrowingStream<DuplexFrameInput, any Error>
    ) async throws -> Response {
        let collected = try await collectOutput(info: info, session: session, inputStream: inputStream)
        let wav = try WAVEncoder.encodeChecked(samples: collected.samples, sampleRate: info.sampleRate)
        let payload = DuplexJSONResponse(
            model: info.modelID,
            totalFrames: collected.frames,
            sampleRate: info.sampleRate,
            durationSeconds: Double(collected.samples.count) / Double(max(1, info.sampleRate)),
            meanFrameMs: collected.frames > 0 ? collected.latencySum / Double(collected.frames) : 0,
            transcript: collected.transcript,
            audioBase64: wav.base64EncodedString()
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var buffer = ByteBuffer()
        buffer.writeBytes(try encoder.encode(payload))
        return Response(status: .ok, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: buffer))
    }
}
