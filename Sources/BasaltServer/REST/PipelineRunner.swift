import Foundation
import BasaltCore

package struct PipelineStages: Sendable {
    package let ocr: (any ModelOrchestrating)?
    package let audio: (any ModelOrchestrating)?
    package let speech: (any AudioTranscriber)?
    package let abstainBelow: Double?
    package let minMargin: Double?
    package let questions: [String: SystemOneQuestion]
    package var swap: PipelineSwap?
    package var onDemand: [PipelineCore.Perceiver: OnDemandModel] = [:]
    package var answers: AnswerRouter?
    package var shareMedia = false
    package var epistemic: EpistemicGateSpec?
    package var hasTools = false

    package init(
        ocr: (any ModelOrchestrating)? = nil, audio: (any ModelOrchestrating)? = nil, speech: (any AudioTranscriber)? = nil,
        abstainBelow: Double? = nil, minMargin: Double? = nil, questions: [String: SystemOneQuestion] = [:]
    ) {
        (self.ocr, self.audio, self.speech, self.abstainBelow, self.minMargin, self.questions) = (ocr, audio, speech, abstainBelow, minMargin, questions)
    }
}

struct PipelineRunner: Sendable {
    let chat: any ModelOrchestrating
    let decisions: (any DecisionEngine)?
    let stages: PipelineStages

    func perceivers() async -> PipelineCore.Perceivers {
        PipelineCore.Perceivers(
            ocrModel: stages.ocr != nil, appleVision: await chat.readsDocuments, speechModel: stages.audio != nil,
            chatAudio: await chat.transcribesAudio, speechAnalyzer: stages.speech != nil)
    }

    func missingStage(_ request: PipelineRequest) async -> String? {
        if let missing = PipelineCore.missingStage(request, perceivers: await perceivers(), hasDecisions: decisions != nil) { return missing }
        if stages.epistemic?.enabled == true, decisions == nil {
            return "An epistemic gate needs a decision model; start basalt serve with --decision-model <self|repo|dir>."
        }
        return nil
    }

    struct RoutingIdentity: Sendable {
        let sessionId: String?
        let budgetKey: String?
    }

    func run(
        _ request: PipelineRequest, graph: String = ComposeSpec.defaultPipeline, origin: RequestOrigin, sessionId: String?, budgetKey: String? = nil
    ) async throws(BasaltError) -> PipelineResponse {
        try await runWithReceipt(request, graph: graph, origin: origin, sessionId: sessionId, budgetKey: budgetKey).response
    }

    func runStages(
        _ request: PipelineRequest, graph: String = ComposeSpec.defaultPipeline, origin: RequestOrigin, sessionId: String?, budgetKey: String? = nil
    ) async throws(BasaltError) -> PipelineResponse {
        try await runStagesWithReceipt(request, graph: graph, origin: origin, sessionId: sessionId, budgetKey: budgetKey).response
    }

    struct Perceived: Sendable {
        let index: Int
        let receipt: PipelineStageReceipt
        let pages: [PipelinePage]
        let transcript: String?
    }

    struct Perception: Sendable {
        var items: [Perceived] = []
        var swap = Duration.zero

        var ordered: [Perceived] { items.sorted { $0.index < $1.index } }
        var receipts: [PipelineStageReceipt] { ordered.map(\.receipt) }

        var perceived: PipelinePerceived {
            let (pages, transcripts) = (ordered.flatMap(\.pages), ordered.compactMap(\.transcript))
            return PipelinePerceived(pages: pages.isEmpty ? nil : pages, transcript: transcripts.isEmpty ? nil : transcripts.joined(separator: "\n\n"))
        }
    }

    func perceive(_ order: [PipelineCore.Perceiving], pages selection: String?, swap: PipelineSwap?) async throws(BasaltError) -> Perception {
        var perception = Perception()
        var resident: (any ModelOrchestrating)?
        do throws(BasaltError) {
            for item in order {
                guard let perceiver = item.perceiver else { throw .invalidRequestStructure(details: "pipeline: no perceiver for attachment \(item.index + 1)") }
                if let swap { perception.swap += try await bring(perceiver, swap: swap, resident: &resident) }
                let (perceived, load) = try await perceiveHeld(item, with: perceiver, gated: swap == nil && perceiver.betweenGenerations, pages: selection)
                perception.items.append(perceived)
                perception.swap += load
            }
        } catch {
            if let resident { await withTaskCancellationShield { await resident.unloadModel() } }
            throw error
        }
        if let resident { perception.swap += await withTaskCancellationShield { await Self.timed { await resident.unloadModel() } } }
        return perception
    }

    func perceiveHeld(
        _ item: PipelineCore.Perceiving, with perceiver: PipelineCore.Perceiver, gated: Bool, pages selection: String?
    ) async throws(BasaltError) -> (Perceived, Duration) {
        guard let held = stages.onDemand[perceiver] else { return (try await perceive(item, with: perceiver, gated: gated, pages: selection), .zero) }
        let (load, epoch) = try await held.acquireGrant()
        do throws(BasaltError) {
            let perceived = try await perceive(item, with: perceiver, gated: gated, pages: selection)
            await held.release(epoch: epoch)
            return (perceived, load)
        } catch {
            await held.release(epoch: epoch)
            throw error
        }
    }

    func perceive(
        _ item: PipelineCore.Perceiving, with perceiver: PipelineCore.Perceiver, gated: Bool, pages selection: String?
    ) async throws(BasaltError) -> Perceived {
        let started = ContinuousClock.now
        switch item.attachment {
        case .document(let document):
            let result = try await readPaged(document, pages: selection, with: perceiver, gated: gated)
            let receipt = PipelineStageReceipt(stage: .perceive, model: result.model, ms: Self.elapsed(since: started), tokens: result.pages.reduce(0) { $0 + $1.tokens })
            return Perceived(index: item.index, receipt: receipt, pages: result.pages.map { PipelinePage(attachment: item.index, page: $0.page, markdown: $0.markdown) }, transcript: nil)
        case .audio(let clip):
            let heard = try await betweenGenerations(gated) { () async throws(BasaltError) in try await transcribe(clip, with: perceiver) }
            return Perceived(index: item.index, receipt: PipelineStageReceipt(stage: .perceive, model: heard.model, ms: Self.elapsed(since: started), tokens: 0), pages: [], transcript: heard.text)
        }
    }

    func betweenGenerations<T: Sendable>(_ gated: Bool, _ body: @Sendable () async throws(BasaltError) -> T) async throws(BasaltError) -> T {
        guard gated else { return try await body() }
        do {
            return try await chat.gate.boundedExclusively(body)
        } catch {
            throw error as? BasaltError ?? .cancelled
        }
    }

    func readPaged(_ document: OCRDocument, pages: String?, with perceiver: PipelineCore.Perceiver, gated: Bool) async throws(BasaltError) -> (model: String, pages: [OCRPageResult]) {
        guard gated, let numbers = try document.pageNumbers(pages), numbers.count > 1 else {
            let result = try await betweenGenerations(gated) { () async throws(BasaltError) in try await read(document, pages: pages, with: perceiver) }
            return (result.model, result.pages)
        }
        var (model, read) = ("", [OCRPageResult]())
        for number in numbers {
            let page = try await betweenGenerations(true) { () async throws(BasaltError) in try await self.read(document, pages: String(number), with: perceiver) }
            (model, read) = (page.model, read + page.pages)
        }
        return (model, read)
    }

    func read(_ document: OCRDocument, pages: String?, with perceiver: PipelineCore.Perceiver) async throws(BasaltError) -> OCRResult {
        let selection = if case .pdf = document { pages } else { String?.none }
        guard perceiver == .ocrModel, let ocr = stages.ocr else {
            return try await chat.ocr(OCRRequest(document: document, pages: selection, task: nil, format: nil, model: OCRRequest.appleVision))
        }
        return try await ocr.ocr(OCRRequest(document: document, pages: selection, task: nil, format: nil, model: nil))
    }

    func transcribe(_ clip: AudioClip, with perceiver: PipelineCore.Perceiver) async throws(BasaltError) -> (text: String, model: String) {
        let request = try TranscriptionRequest(audio: clip)
        switch perceiver {
        case .speechModel:
            if let audio = stages.audio { return (try await audio.transcribe(request).text, await audio.modelInfo) }
        case .speechAnalyzer:
            if let speech = stages.speech { return (try await speech.transcribe(request).text, PipelineCore.speechAnalyzerModel) }
        case .chatModel, .ocrModel, .appleVision:
            break
        }
        return (try await chat.transcribe(request).text, await chat.modelInfo)
    }

    struct DecideContext: Sendable {
        let state: String
        var media: [DecisionMedia]? = nil
        var perceived = false
    }

    func decide(
        _ questions: [String: SystemOneQuestion], context: DecideContext,
        by decisions: (any DecisionEngine)?, origin: RequestOrigin, sessionId: String?
    ) async throws(BasaltError) -> (SystemOneResponse?, PipelineStageReceipt?) {
        guard !questions.isEmpty, let decisions else { return (nil, nil) }
        let started = ContinuousClock.now
        guard !context.state.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, context.state.count <= SystemOneCore.maxStateCharacters else {
            return (nil, PipelineCore.skipped(decisions.modelID, ms: Self.elapsed(since: started)))
        }
        var request = SystemOneRequest(state: context.state, questions: questions, abstainBelow: stages.abstainBelow, minMargin: stages.minMargin)
        request.media = context.media
        request.hasPerceivedContent = context.perceived ? true : nil
        do {
            let response = try await SystemOneController.decide(decisions, request, log: chat.sessionLog, origin: origin, sessionId: sessionId, telemetry: chat.telemetry)
            return (response, PipelineCore.decided(response, ms: Self.elapsed(since: started)))
        } catch .contextLengthExceeded, .invalidRequestStructure {
            return (nil, PipelineCore.skipped(decisions.modelID, ms: Self.elapsed(since: started)))
        }
    }

    static func elapsed(since start: ContinuousClock.Instant) -> Int {
        PipelineCore.milliseconds(ContinuousClock.now - start)
    }
}

extension PipelineRunner {
    func runWithReceipt(
        _ request: PipelineRequest, graph: String = ComposeSpec.defaultPipeline, origin: RequestOrigin, sessionId: String?, budgetKey: String? = nil
    ) async throws(BasaltError) -> (response: PipelineResponse, runReceipt: ComposeRunReceipt) {
        guard let swap = stages.swap else {
            return try await runStagesWithReceipt(request, graph: graph, origin: origin, sessionId: sessionId, budgetKey: budgetKey)
        }
        do {
            return try await swap.serial.boundedExclusively {
                try await self.runStagesWithReceipt(request, graph: graph, origin: origin, sessionId: sessionId, budgetKey: budgetKey)
            }
        } catch {
            throw error as? BasaltError ?? .cancelled
        }
    }

    func runStagesWithReceipt(
        _ request: PipelineRequest, graph: String = ComposeSpec.defaultPipeline, origin: RequestOrigin, sessionId: String?, budgetKey: String? = nil
    ) async throws(BasaltError) -> (response: PipelineResponse, runReceipt: ComposeRunReceipt) {
        let perceivers = await perceivers()
        if let missing = PipelineCore.missingStage(request, perceivers: perceivers, hasDecisions: decisions != nil) { throw .invalidRequestStructure(details: missing) }
        if stages.epistemic?.enabled == true, decisions == nil {
            throw .invalidRequestStructure(details: "An epistemic gate needs a decision model; start basalt serve with --decision-model <self|repo|dir>.")
        }
        let started = ContinuousClock.now
        let perception = try await perceiveStage(request, perceivers: perceivers)
        let perceived = perception.perceived
        let state = PipelineCore.state(perceived, text: request.text)
        let typed = perceived.pages == nil && perceived.transcript == nil
        let share = !typed && stages.shareMedia && decisions?.sharesPerceived == true
        let media = share ? request.attachments.compactMap(\.media) : nil
        let decideCtx = DecideContext(state: state, media: media, perceived: !typed)
        let decided = try await decideWithEpistemic(
            request, context: decideCtx,
            by: typed || share ? decisions : decisions?.onDevice, origin: origin, sessionId: sessionId)
        let executed = try await executeRoute(
            request, state: state, typed: typed, decided: decided, origin: origin,
            routing: RoutingIdentity(sessionId: sessionId, budgetKey: budgetKey))
        var receipt = PipelineCore.receipt(
            perception.receipts + [decided.receipt].compactMap { $0 }, replies: executed.replies, answers: executed.answers, ms: Self.elapsed(since: started))
        receipt.swapMs = stages.swap == nil && stages.onDemand.isEmpty ? nil : PipelineCore.milliseconds(perception.swap)
        receipt.epistemic = decided.epistemic
        if decided.epistemic?.action == .escalate { receipt.escalated = true }
        await chat.sessionLog?.logPipeline(origin: origin, sessionId: sessionId, receipt: receipt)
        let recorded = await chat.telemetry.recordPipelineAndReturnReceipt(
            receipt, graph: graph, questions: request.questions, answers: executed.answers
        ) ?? ComposeRunReceipt(
            id: "run-0",
            graph: graph,
            startedAt: Date().addingTimeInterval(-Double(max(0, receipt.ms)) / 1000.0),
            ms: receipt.ms,
            status: "ok",
            steps: receipt.stages.map(ComposeRunStepReceipt.init)
        )
        return (PipelineResponse(perceived: perceived, answers: executed.answers, system2: executed.system2, receipt: receipt), recorded)
    }
}

extension TelemetryTracker {
    func recordPipelineAndReturnReceipt(
        _ receipt: PipelineReceipt,
        graph: String = ComposeSpec.defaultPipeline,
        questions: [String: SystemOneQuestion] = [:],
        answers: [String: PipelineAnswer] = [:]
    ) -> ComposeRunReceipt? {
        recordPipeline(receipt, graph: graph, questions: questions, answers: answers)
        return coreState.runReceipts.last
    }
}
