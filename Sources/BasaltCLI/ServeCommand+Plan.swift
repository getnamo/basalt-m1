import Foundation
import ArgumentParser
import BasaltCore
import BasaltInference

extension ServeCommand {
    static func weightBytes(_ path: String) -> Int64 {
        let root = URL(fileURLWithPath: path).resolvingSymlinksInPath()
        let files = (try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? []
        return files.filter { ["safetensors", "aimodel", "mlirb"].contains($0.pathExtension) }.reduce(Int64(0)) { total, file in
            let resolved = file.resolvingSymlinksInPath()
            let size = (try? resolved.resourceValues(forKeys: [.fileSizeKey, .totalFileAllocatedSizeKey]))
            return total + Int64(size?.fileSize ?? size?.totalFileAllocatedSize ?? 0)
        }
    }

    func sidecarWorkloads(embeddings: (any EmbeddingEngine)?, decisions: (any DecisionEngine)?) async throws -> [Workload] {
        var workloads: [Workload] = []
        if let embeddingModel, let embeddings {
            let path = try await resolvedPath(embeddingModel, quant: nil)
            let ane = embeddings is CoreAIEmbeddingService
            workloads.append(Workload(name: embeddingModel, role: "embed", unit: ane ? .ane : .gpu, kind: .encoder, residentBytes: Self.weightBytes(ane ? path + "/encoder.aimodel" : path)))
        }
        if let decisionModel = decision.localModel, let decisions, decisionModel != "self" {
            let path = try await resolvedPath(decisionModel, quant: nil)
            let ane = decisions is CoreAIDecisionEngine
            let bytes = try await decisionResidentBytes(decisions, path: path)
            workloads.append(Workload(name: decisionModel, role: "decide", unit: ane ? .ane : .gpu, kind: .encoder, residentBytes: bytes))
        }
        return workloads
    }

    func decisionResidentBytes(_ decisions: any DecisionEngine, path: String) async throws -> Int64 {
        if decisions is CoreAIDecisionEngine {
            return Self.weightBytes(path + "/decision.aimodel") + Self.weightBytes(path + "/token_table.aimodel")
        }
        if decisions is JevEvaluator {
            let base = try await resolvedPath(try JevEvaluator.baseModel(of: URL(fileURLWithPath: path)), quant: nil)
            return Self.weightBytes(path) + Self.weightBytes(base)
        }
        if let bank = decisions as? MultiHeadDecisionEngine {
            let baseModel = bank.manifest.baseModelID
            guard baseModel != "self", baseModel != targetModel else { return Self.weightBytes(path) }
            let base = try await resolvedPath(baseModel, quant: nil)
            return Self.weightBytes(path) + Self.weightBytes(base)
        }
        return Self.weightBytes(path)
    }

    static func bundleBaseBytes(_ directory: URL) -> Int64 {
        let base: String?
        if JevEvaluator.isBundle(directory) {
            base = try? JevEvaluator.baseModel(of: directory)
        } else if MultiHeadDecisionEngine.isBundle(directory) {
            base = try? MultiHeadDecisionEngine.baseModel(of: directory)
        } else {
            base = nil
        }
        guard let base, base != "self", let path = ModelCache.resolve(repoId: base) else { return 0 }
        return weightBytes(path.path)
    }

    func admitComputePlan(chatPath: String, embeddings: (any EmbeddingEngine)?, decisions: (any DecisionEngine)?, perceive paths: PerceivePaths) async throws -> PlanVerdict {
        let chatDirectory = URL(fileURLWithPath: chatPath)
        let weights = ByteCount(Self.weightBytes(chatPath))
        let resources = await SystemProfiler().detectResources()
        let budget = resources.gpuMemory
        let host = ExpertArenaHost(resources: resources)
        let kvBytes = ModelFitAnalyzer.estimatedKVBytes(
            directory: chatDirectory,
            kvPrecision: kvCache.bits?.budgetPrecision,
            kvZones: kvCache.zones
        )
        let resident = chatResidentBytes(
            chatDirectory: chatDirectory,
            weights: weights,
            budget: budget,
            kvBytes: kvBytes,
            host: host
        )
        let chat = Workload(name: model ?? chatPath.split(separator: "/").last.map(String.init) ?? chatPath, role: "chat", unit: .gpu, kind: .decode, residentBytes: resident.rawValue)
        let perceive = [(pipeline.ocrModel, paths.ocr), (pipeline.audioModel, paths.audio)].compactMap { model, path in
            path.map { Self.perceiveWorkload(model ?? $0, path: $0) }
        }
        let workloads = [chat] + (try await sidecarWorkloads(embeddings: embeddings, decisions: decisions)) + perceive
        let verdict = ComputePlan.admit(workloads, budgetBytes: budget, power: PowerSource.current(), memory: pipeline.memory)
        for line in ComputePlan.describe(verdict) { log(line) }
        if verdict.degraded { log("\(yellow("[warn]")) running on a weak power source: sidecars wait for decode and speed numbers taken now are not representative") }
        if let refusal = verdict.refusal {
            log("\(red("[error]")) \(refusal); serve fewer or smaller models")
            throw ExitCode.failure
        }
        return verdict
    }

    func chatResidentBytes(
        chatDirectory: URL,
        weights: ByteCount,
        budget: Int64,
        kvBytes: ByteCount,
        host: ExpertArenaHost
    ) -> ByteCount {
        let budgetBytes = ByteCount(max(0, budget))
        let resolvedStreaming = ModelFitAnalyzer.autoExpertStreaming(
            directory: chatDirectory,
            workingSetBudget: budgetBytes,
            kvBytes: kvBytes,
            explicit: expertStreaming.setting,
            disabled: expertStreaming.disabled
        )
        if let resolvedStreaming {
            if let stacked = ModelFitAnalyzer.stackedExperts(in: chatDirectory),
               let footprint = ExpertStreamingFootprint(
                   residentWeights: stacked.residentWeights,
                   expertBytes: stacked.expertBytes,
                   kv: kvBytes,
                   host: host,
                   streaming: resolvedStreaming
               ) {
                return footprint.residentWeights + footprint.expertCache
            }
            return resolvedStreaming.residentBytes(weights: weights, modelId: targetModel)
        }
        let useDiskPLE = experimental.pleOnDisk
            || ModelFitAnalyzer.shouldAutoEnablePLEOnDisk(
                directory: chatDirectory,
                workingSetBudget: budgetBytes,
                kvBytes: kvBytes
            )
        if useDiskPLE {
            let ssdExcluded = ModelFitAnalyzer.ssdResidentBytes(in: chatDirectory, perLayerTableOnDisk: true)
            return ByteCount(max(0, weights.rawValue - ssdExcluded.rawValue))
        }
        return weights
    }
}
