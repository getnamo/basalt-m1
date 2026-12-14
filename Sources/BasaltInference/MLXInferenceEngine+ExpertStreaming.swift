import Foundation
import MLXLMCommon
import BasaltCore

extension MLXInferenceEngine {
    public func expertCacheStats() async -> (stats: ExpertCacheStats, capacity: ByteCount)? {
        guard let container else { return nil }
        return await container.performEvaluating(nonSendable: ()) { context, _ in
            ExpertStreamingLoader.store(in: context.model).map { ($0.stats, $0.capacity) }
        }
    }

    public var activeWeightBytes: UInt64 { loadedWeightBytes.active }

    public var drafterWeightBytes: UInt64 { loadedWeightBytes.drafter }

    public var expertTelemetry: ExpertTelemetry? {
        get async {
            let epoch = modelEpoch
            let keeperSaved = await expertProfiles.keeper?.hasSaved ?? false
            guard epoch == modelEpoch, let container else { return nil }
            let profileSaved = expertProfiles.saved || keeperSaved
            return await container.performEvaluating(nonSendable: ()) { context, _ in
                if let store = ExpertStreamingLoader.store(in: context.model) {
                    return ExpertTelemetry(
                        cache: store.stats,
                        capacityBytes: store.capacity.rawValue,
                        layers: store.routing.layers(expertCounts: store.expertCountsByLayer),
                        placement: store.placementStats(profileSaved: profileSaved),
                        budget: store.budgetPlan
                    )
                }
                return ResidentExpertRoutingTap.store(in: context.model)?.snapshot()
            }
        }
    }

    func loadContainer(from directory: URL, reserving drafter: ByteCount = .zero) async throws -> ModelContainer {
        let kvBytes = ModelFitAnalyzer.estimatedKVBytes(
            directory: directory,
            kvPrecision: configuration.kvPrecision,
            kvZones: configuration.kvZones
        )
        let budget = Self.fitBudget(PromptCacheBudget.gpuWorkingSet(), reserving: drafter)
        let autoPLE = !configuration.pleOnDisk && ModelFitAnalyzer.shouldAutoEnablePLEOnDisk(
            directory: directory, workingSetBudget: budget, kvBytes: kvBytes
        )
        if let special = try await loadNativeQuantizedContainer(
            from: directory, autoPLEOnDisk: autoPLE, workingSetBudget: budget, kvBytes: kvBytes
        ) {
            return special
        }
        let resolvedStreaming = ModelFitAnalyzer.autoExpertStreaming(
            directory: directory,
            workingSetBudget: budget,
            kvBytes: kvBytes,
            explicit: configuration.expertStreaming,
            disabled: configuration.disableExpertStreaming
        )
        guard let expertStreaming = resolvedStreaming else {
            return try await residentContainer(directory, autoPLEOnDisk: autoPLE)
        }
        guard let loaded = try await ExpertStreamingLoader.loadContainer(
            from: directory, streaming: expertStreaming, kvBytes: kvBytes, tokenizerLoader: DefaultTokenizerLoader()
        ) else {
            logger.warn("--expert-streaming: \(directory.lastPathComponent) has no routed experts to stream; it loads resident")
            return try await residentContainer(directory, autoPLEOnDisk: autoPLE)
        }
        if configuration.pleOnDisk {
            let streamsPLE = await loaded.perform { ($0.model as? any Qwen4PLEHost)?.hasAttachedNGramRowStore == true }
            if streamsPLE {
                logger.info("Per-layer n-gram row store: \(directory.lastPathComponent) streams PLE rows via NGramRowStore")
            } else {
                logger.warn("--experimental-ple-on-disk: \(directory.lastPathComponent) streams its routed experts, and an expert-streaming load keeps any per-layer token table resident")
            }
        }
        if let details = await loaded.perform({ context -> (ByteCount, String?)? in
            ExpertStreamingLoader.store(in: context.model).map { ($0.capacity, $0.budgetPlan?.summary) }
        }) {
            let suffix = details.1.map { " (\($0))" } ?? ""
            logger.info("Expert streaming: routed experts stay in the safetensors shards and load on demand into \(formatRAMBytes(details.0.rawValue)) of expert slots\(suffix)")
        }
        return loaded
    }
}

extension MLXInferenceEngine {
    private func loadSpecializedNativeContainer(from directory: URL) async throws -> ModelContainer? {
        if let media = try await loadSpecializedMediaContainer(from: directory) {
            return media
        }
        if let parakeet = try await ParakeetLoader.loadContainer(from: directory) {
            logger.info("Parakeet TDT speech recognition: \(directory.lastPathComponent) (NeMo config without model_type) serves /v1/audio/transcriptions only")
            return parakeet
        }
        if let magenta = try await MagentaRealtime3Loader.loadContainer(from: directory) {
            logger.info("Magenta RealTime 3: \(directory.lastPathComponent) loaded for real-time audio-to-audio music generation")
            return magenta
        }
        if let sam3 = try await SAM3Loader.loadContainer(from: directory) {
            logger.info("SAM3 / SAM-3D-Body vision model: \(directory.lastPathComponent) loaded resident")
            return sam3
        }
        if let mirage = try await MirageLoader.loadContainer(from: directory) {
            logger.info("Mirage multimodal model: \(directory.lastPathComponent) loaded resident")
            return mirage
        }
        if let brain = try await UniversalBrainBaseLoader.loadContainer(from: directory) {
            logger.info("Universal Brain Base encoder: \(directory.lastPathComponent) loaded for EEG/MEG/iEEG/fMRI/fNIRS encoding")
            return brain
        }
        if let audio = try await GigaChatAudioLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            logger.info("GigaChat audio: \(directory.lastPathComponent) wraps its deepseek_v3 decoder with the GigaAM conformer named by gigachat_audio_mlx and loads resident")
            return audio
        }
        return nil
    }
}

extension MLXInferenceEngine {
    private func loadNativeQuantizedContainer(
        from directory: URL, autoPLEOnDisk: Bool, workingSetBudget: ByteCount, kvBytes: ByteCount
    ) async throws -> ModelContainer? {
        if let specialized = try await loadSpecializedNativeContainer(from: directory) {
            return specialized
        }
        if let macaq = try await loadMACaQContainer(
            from: directory, autoPLEOnDisk: autoPLEOnDisk, workingSetBudget: workingSetBudget, kvBytes: kvBytes
        ) {
            return macaq
        }
        if let basis = try await BasisTransformNativeLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            logger.info("Experimental FlatQuant/LIRQuant native weights: \(directory.lastPathComponent) runs Kronecker/Givens prologue decode on basalt's Metal kernels")
            return basis
        }
        if let tucker3d = try await Tucker3DNativeLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            logger.info("Tucker-3D + GaugeRoPE surgery weights: \(directory.lastPathComponent) runs latent 3D-head KV compression")
            return tucker3d
        }
        if let qtip = try await QTIPNativeLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            logger.info("Experimental QTIP native weights: \(directory.lastPathComponent) runs bitshift trellis blocks on basalt's Metal decode kernel")
            return qtip
        }
        if let nf4 = try await NF4NativeLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            logger.info("Experimental NF4 native weights: \(directory.lastPathComponent) runs NormalFloat 4-bit blocks on basalt's Metal kernels")
            return nf4
        }
        if let native = try await loadGGUFNativeContainer(
            from: directory, workingSetBudget: workingSetBudget, kvBytes: kvBytes
        ) {
            return native
        }
        if let edge0 = try await Edge0PackReader.loadContainer(
            from: directory,
            streaming: shouldStreamEdge0Pack(in: directory),
            tokenizerLoader: DefaultTokenizerLoader()
        ) {
            logger.info("Edge0 pack: \(directory.lastPathComponent) runs group-latent MoE experts with SSD-resident PLE")
            return edge0
        }
        if let w4a8 = try await StaticW4A8NativeLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            logger.info("Static W4A8 weights: \(directory.lastPathComponent) runs static FP8 activation + affine weight Metal kernels")
            return w4a8
        }
        return nil
    }

    private func loadGGUFNativeContainer(
        from directory: URL, workingSetBudget: ByteCount, kvBytes: ByteCount
    ) async throws -> ModelContainer? {
        guard GGUFNativeLoader.entries(in: directory) != nil else { return nil }
        let resolvedStreaming = ModelFitAnalyzer.autoExpertStreaming(
            directory: directory,
            workingSetBudget: workingSetBudget,
            kvBytes: kvBytes,
            explicit: configuration.expertStreaming,
            disabled: configuration.disableExpertStreaming
        )
        if let expertStreaming = resolvedStreaming {
            if let streamed = try await ExpertStreamingLoader.loadContainer(
                from: directory, streaming: expertStreaming, kvBytes: kvBytes, tokenizerLoader: DefaultTokenizerLoader()
            ) {
                logger.info("Experimental GGUF native weights: \(directory.lastPathComponent) streams routed experts with i-quant/k-quant Metal kernels")
                return streamed
            }
            if configuration.expertStreaming != nil {
                logger.warn("--expert-streaming: \(directory.lastPathComponent) has no routed experts to stream; it loads resident")
            }
        }
        guard let native = try await GGUFNativeLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) else {
            return nil
        }
        logger.info("Experimental GGUF native weights: \(directory.lastPathComponent) runs its i-quant and k-quant blocks on basalt's Metal kernels")
        return native
    }

    private func loadMACaQContainer(
        from directory: URL, autoPLEOnDisk: Bool, workingSetBudget: ByteCount, kvBytes: ByteCount
    ) async throws -> ModelContainer? {
        guard try MACaQNativeLoader.manifest(in: directory) != nil else { return nil }
        let resolvedStreaming = ModelFitAnalyzer.autoExpertStreaming(
            directory: directory,
            workingSetBudget: workingSetBudget,
            kvBytes: kvBytes,
            explicit: configuration.expertStreaming,
            disabled: configuration.disableExpertStreaming
        )
        if let expertStreaming = resolvedStreaming {
            if let streamed = try await ExpertStreamingLoader.loadContainer(
                from: directory, streaming: expertStreaming, kvBytes: kvBytes, tokenizerLoader: DefaultTokenizerLoader()
            ) {
                logger.info("Experimental MACaQ native weights: \(directory.lastPathComponent) runs fused Hadamard + channel-balanced low-bit decode on basalt's Metal kernels")
                if let details = await streamed.perform({ context -> (ByteCount, String?)? in
                    ExpertStreamingLoader.store(in: context.model).map { ($0.capacity, $0.budgetPlan?.summary) }
                }) {
                    let suffix = details.1.map { " (\($0))" } ?? ""
                    logger.info("Expert streaming: routed experts stay in the safetensors shards and load on demand into \(formatRAMBytes(details.0.rawValue)) of expert slots\(suffix)")
                }
                if configuration.pleOnDisk || autoPLEOnDisk {
                    await logPerLayerDiskStatus(in: streamed, directory: directory, automatic: !configuration.pleOnDisk)
                }
                return streamed
            }
            if configuration.expertStreaming != nil {
                logger.warn("--expert-streaming: \(directory.lastPathComponent) has no routed experts to stream; it loads resident")
            }
        }
        let loaded: (container: ModelContainer, usedPLE: Bool)?
        if !configuration.pleOnDisk && autoPLEOnDisk {
            do {
                loaded = try await MACaQNativeLoader.loadContainer(
                    from: directory, tokenizerLoader: DefaultTokenizerLoader(), pleOnDisk: true
                ).map { ($0, true) }
            } catch {
                logger.warn("Per-layer table on disk (auto) skipped for \(directory.lastPathComponent): \(error.localizedDescription); loading resident")
                loaded = try await MACaQNativeLoader.loadContainer(
                    from: directory, tokenizerLoader: DefaultTokenizerLoader(), pleOnDisk: false
                ).map { ($0, false) }
            }
        } else {
            let usePLE = configuration.pleOnDisk
            loaded = try await MACaQNativeLoader.loadContainer(
                from: directory, tokenizerLoader: DefaultTokenizerLoader(), pleOnDisk: usePLE
            ).map { ($0, usePLE) }
        }
        guard let loaded else { return nil }
        logger.info("Experimental MACaQ native weights: \(directory.lastPathComponent) runs fused Hadamard + channel-balanced low-bit decode on basalt's Metal kernels")
        if loaded.usedPLE {
            await logPerLayerDiskStatus(in: loaded.container, directory: directory, automatic: !configuration.pleOnDisk)
        }
        return loaded.container
    }
}

extension MLXInferenceEngine {
    private func logPerLayerDiskStatus(in container: ModelContainer, directory: URL, automatic: Bool = false) async {
        let table = await container.perform { context -> String? in
            if DiskEmbeddingLoader.isInstalled(in: context.model) { return DiskEmbeddingLoader.tableName }
            if (context.model as? any Qwen4PLEHost)?.hasAttachedNGramRowStore == true { return "ngram_embedding" }
            return nil
        }
        if let table {
            let tag = automatic ? "Per-layer table on disk (auto)" : "Experimental per-layer table on disk"
            logger.info("\(tag): \(directory.lastPathComponent) keeps \(table) in its safetensors shards and reads only each forward's token rows")
        } else if !automatic {
            logger.warn("--experimental-ple-on-disk: \(directory.lastPathComponent) has no per-layer token table (\(DiskEmbeddingLoader.tableName) or ngram_embedding); it loads as usual")
        }
    }

    private func shouldStreamEdge0Pack(in directory: URL) -> Bool {
        if configuration.expertStreaming != nil { return true }
        if configuration.disableExpertStreaming { return false }
        guard let summary = ModelFitAnalyzer.edge0PackSummary(in: directory) else { return true }
        let total = summary.residentWeights + summary.expertBytes
        return total > PromptCacheBudget.gpuWorkingSet()
    }

    private func residentContainer(_ directory: URL, autoPLEOnDisk: Bool = false) async throws -> ModelContainer {
        if configuration.pleOnDisk {
            if let loaded = try await DiskEmbeddingLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
                logger.info("Experimental per-layer table on disk: \(directory.lastPathComponent) keeps \(DiskEmbeddingLoader.tableName) in its safetensors shards and reads only each forward's token rows")
                return loaded
            }
            if let loaded = try await NGramRowStore.loadDiskPLEContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
                logger.info("Experimental per-layer table on disk: \(directory.lastPathComponent) keeps ngram_embedding in its safetensors shards and streams PLE rows via NGramRowStore")
                return loaded
            }
            logger.warn("--experimental-ple-on-disk: \(directory.lastPathComponent) has no per-layer token table (\(DiskEmbeddingLoader.tableName) or ngram_embedding); it loads as usual")
        } else if autoPLEOnDisk {
            do {
                if let loaded = try await DiskEmbeddingLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
                    logger.info("Per-layer table on disk (auto): \(directory.lastPathComponent) exceeds the resident working set, so \(DiskEmbeddingLoader.tableName) stays in its safetensors shards")
                    return loaded
                }
                if let loaded = try await NGramRowStore.loadDiskPLEContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
                    logger.info("Per-layer table on disk (auto): \(directory.lastPathComponent) exceeds the resident working set, so ngram_embedding streams from its safetensors shards")
                    return loaded
                }
            } catch {
                logger.warn("Per-layer table on disk (auto) skipped for \(directory.lastPathComponent): \(error.localizedDescription); loading resident")
            }
        }
        if let injected = try await InjectedBiasLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            return injected
        } else if let unfused = try await Qwen35MoEUnfusedLoader.loadContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader()) {
            return unfused
        } else {
            return try await ModelContainerLoadRequest.loadResidentContainer(from: directory, tokenizerLoader: DefaultTokenizerLoader())
        }
    }

    static func expertReserve(_ container: ModelContainer) async -> ByteCount {
        await container.perform { ExpertStreamingLoader.store(in: $0.model)?.unclaimedReserve } ?? .zero
    }
}

extension MLXInferenceEngine {
    private func loadSpecializedMediaContainer(from directory: URL) async throws -> ModelContainer? {
        if let parakeet = try await ParakeetLoader.loadContainer(from: directory) {
            logger.info("Parakeet TDT speech recognition: \(directory.lastPathComponent) (NeMo config without model_type) serves /v1/audio/transcriptions only")
            return parakeet
        }
        if let theta = try await ThetaLoader.loadContainer(from: directory) {
            logger.info("Theta weight-space autoencoder: \(directory.lastPathComponent) loaded for encode/decode weight-space inference")
            return theta
        }
        if let flux3 = try await Flux3KleinLoader.loadContainer(from: directory) {
            logger.info("FLUX.3-Klein flow-map transformer: \(directory.lastPathComponent) loaded")
            return flux3
        }
        if let kandinsky = try await KandinskyImageSR2Loader.loadContainer(from: directory) {
            logger.info("Kandinsky-ImageSR-2.0 super-resolution transformer: \(directory.lastPathComponent) loaded")
            return kandinsky
        }
        if let ideogram46 = try await Ideogram46Loader.loadContainer(from: directory) {
            logger.info("Ideogram-4.6-dev image transformer: \(directory.lastPathComponent) loaded")
            return ideogram46
        }
        return nil
    }
}
