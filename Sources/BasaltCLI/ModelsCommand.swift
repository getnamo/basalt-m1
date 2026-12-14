import Foundation
import ArgumentParser
import BasaltCore
import BasaltInference

struct ModelsCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "models",
        abstract: "Browse, download and manage MLX models (Gemma, Qwen, …)",
        subcommands: [
            ListSubcommand.self,
            DownloadSubcommand.self,
            PublishSubcommand.self,
            InfoSubcommand.self,
            CacheSubcommand.self,
            CheckSubcommand.self,
            InspectSubcommand.self,
            ConvertSubcommand.self,
            TrainSubcommand.self,
            TrainJepaSubcommand.self, EvalJepaSubcommand.self, PlatonicCommand.self,
            DistillSubcommand.self,
            CalibrateDecideSubcommand.self,
            TypesSubcommand.self,
            QualitySubcommand.self,
            AuditVocabSubcommand.self,
            HealVocabSubcommand.self,
            ComposeAdaptersSubcommand.self,
            ModelsRubricCommand.self, ModelsCircuitSubcommand.self, DataValueSubcommand.self,
        ],
        defaultSubcommand: ListSubcommand.self
    )
}

// MARK: — models list

@available(macOS 10.15, macCatalyst 13, iOS 13, tvOS 13, watchOS 6, *)
struct ListSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "list",
        abstract: "List available MLX models on Hugging Face (Gemma, Qwen, …)"
    )

    @Option(name: .shortAndLong, help: "Search term  (e.g. gemma-4 | Qwen3 | Qwen2.5-Coder)")
    var search: String = ""

    @Option(name: .long, help: "HuggingFace author / org (default: mlx-community)")
    var author: String = "mlx-community"

    @Option(name: .shortAndLong, help: "Filter by quantization: 4bit | 8bit | bf16")
    var quant: String?

    @Option(name: .shortAndLong, help: "Maximum number of results")
    var limit: Int = 20

    mutating func run() async throws {
        let hub = HuggingFaceHub()
        printFetching(author: author, search: search, quant: quant)

        let models: [HFModelInfo]
        do {
            models = try await hub.listModels(author: author, search: search, quant: quant, limit: limit)
        } catch {
            printError(error.localizedDescription)
            throw ExitCode.failure
        }

        guard !models.isEmpty else {
            print("No models found for search='\(search)'" + (quant.map { " quant=\($0)" } ?? ""))
            return
        }

        printModelTable(models)
        printHints(models)
    }
}

// MARK: — models download

@available(macOS 10.15, macCatalyst 13, iOS 13, tvOS 13, watchOS 6, *)
struct DownloadSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "download",
        abstract: "Download a model (interactive picker if no ID given)"
    )

    @Argument(help: "Model repo ID, e.g. mlx-community/gemma-4-e2b-it-4bit (optional — shows picker)")
    var modelId: String? = nil

    @Option(name: .long, help: "HuggingFace author / org (default: mlx-community)")
    var author: String = "mlx-community"

    @Option(name: .long, help: "HuggingFace token for private/gated models")
    var token: String?

    @Option(name: .shortAndLong, help: "Filter picker by quantization: 4bit | 8bit | bf16 | nvfp4 | dq")
    var quant: String?

    @Option(name: .shortAndLong, help: "Search term for interactive picker (e.g. Qwen3 | Qwen2.5-Coder | gemma-4 | Huihui | PRISM)")
    var search: String = ""

    @Flag(name: .customLong("require-verified"), help: "Refuse a file the server sends no digest for, instead of keeping it with an `unverified` warning")
    var requireVerified: Bool = false

    mutating func run() async throws {
        let hub = HuggingFaceHub(requireVerified: requireVerified)

        let repoId: String
        if let explicit = modelId {
            repoId = explicit
        } else {
            // Interactive selection
            guard let selected = try await interactivePicker(hub: hub) else {
                print("Cancelled.")
                return
            }
            repoId = selected
        }

        // Deliberately not short-circuiting on ModelCache.isDownloaded here.
        //
        // That check only looks for config.json, so a repo whose weight shards were
        // left half-written by an interrupted transfer reported "Already downloaded"
        // and could never finish — which is how several models ended up cached as
        // 2 MB stubs that failed much later, at load time.
        //
        // download() already decides per file: complete files are skipped after a
        // HEAD, partial ones resume. Letting it run is cheap and self-healing.

        if ContainerImageRef.isHuggingFaceReference(repoId) {
            print("\nPulling container checkpoint \(bold(repoId))…\n")
            do {
                let ref = try ContainerImageRef.parse(repoId)
                let outcome = try await ContainerTransferService.pull(
                    client: HFContainerRegistryClient(token: token),
                    ref: ref,
                    options: ContainerTransferOptions(requireVerified: requireVerified)
                )
                printSuccess("Saved to \(outcome.snapshotURL.path)")
                return
            } catch {
                printError(error.localizedDescription)
                throw ExitCode.failure
            }
        }

        print("\nDownloading \(bold(repoId))…\n")
        let dest: URL
        do {
            dest = try await hub.download(repoId: repoId, token: token,
                                          onFile: DownloadProgressReporter().callAsFunction)
        } catch {
            print()
            printError(error.localizedDescription)
            throw ExitCode.failure
        }

        print("\n")
        printSuccess("Saved to \(dest.path)")
        do {
            if let pack = try await ModelOptAutoImport.ensureImported(repoId: repoId, onProgress: { print("  [import] \($0)") }) {
                printSuccess("ModelOpt checkpoint imported losslessly to MLX nvfp4: \(pack.path)")
            }
        } catch {
            printError("ModelOpt import failed: \(error.localizedDescription)")
            throw ExitCode.failure
        }
        printRunHint(repoId: repoId)
    }

    // MARK: — Interactive picker

    private func interactivePicker(hub: HuggingFaceHub) async throws -> String? {
        printFetching(author: author, search: search, quant: quant)
        let models = try await hub.listModels(author: author, search: search, quant: quant, limit: 20)
        guard !models.isEmpty else {
            print("No models found.")
            return nil
        }

        printModelTable(models, numbered: true)
        print()

        let prompt = "Select [\(green("1"))–\(green("\(models.count)"))] or \(red("q")) to quit: "
        print(prompt, terminator: "")
        fflush(stdout)

        guard let input = readLine()?.trimmingCharacters(in: .whitespaces),
              input.lowercased() != "q",
              let idx = Int(input),
              (1...models.count).contains(idx)
        else { return nil }

        return models[idx - 1].id
    }
}

// MARK: — models info

@available(macOS 10.15, macCatalyst 13, iOS 13, tvOS 13, watchOS 6, *)
struct InfoSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "info",
        abstract: "Show details and file list for a model"
    )

    @Argument(help: "Model repo ID, e.g. mlx-community/gemma-4-e2b-it-4bit")
    var modelId: String

    mutating func run() async throws {
        let hub = HuggingFaceHub()
        print("Fetching info for \(bold(modelId))…\n")
        let details: HFModelDetails
        do {
            details = try await hub.modelDetails(repoId: modelId)
        } catch {
            printError(error.localizedDescription)
            throw ExitCode.failure
        }

        let cached = ModelCache.isDownloaded(repoId: modelId)
        print("  ID:        \(details.id)")
        print("  Downloads: \(details.downloads.map { "\($0)" } ?? "—")")
        print("  Likes:     \(details.likes.map    { "\($0)" } ?? "—")")
        print("  Cached:    \(cached ? green("yes → \(ModelCache.cacheDir(for: modelId).path)") : red("no"))")
        print()
        print("  Files:")
        for file in details.siblings ?? [] {
            let sizeStr = file.size.map { formatBytes(Int64($0)) } ?? ""
            let col = file.rfilename.hasSuffix(".safetensors") ? yellow : { $0 }
            print("    \(col(file.rfilename))\(sizeStr.isEmpty ? "" : "  \(dim(sizeStr))")")
        }
        print()
        if !cached {
            print("  \(dim("basalt models download \(modelId)"))")
        }
    }
}

@available(macOS 10.15, macCatalyst 13, iOS 13, tvOS 13, watchOS 6, *)
struct CacheSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "cache",
        abstract: "List locally downloaded models"
    )

    @Option(name: .shortAndLong, help: "Filter by repo ID substring")
    var search: String?

    @Flag(name: .long, help: "Output in machine-readable JSON format")
    var json: Bool = false

    mutating func run() async throws {
        try ListCommand.runListing(search: search, json: json)
    }
}

// MARK: — Shared formatting helpers

func printFetching(author: String = "mlx-community", search: String, quant: String?) {
    let qualifier = quant.map { " [\($0)]" } ?? ""
    print("\nFetching \(bold("\(author)/\(search)*"))\(qualifier) from Hugging Face…\n")
}

func printModelTable(_ models: [HFModelInfo], numbered: Bool = false) {
    let numWidth = numbered ? 4 : 0
    let idWidth = 48
    let quantWidth = 8

    // Header
    let numCol    = numbered ? padded("#",       numWidth) + "  " : ""
    let cached    = "★"
    print("  \(numCol)\(padded("MODEL",         idWidth))  \(padded("QUANT", quantWidth))  \(padded("PARAMS", 7))  \(padded("↓", 7))  \(cached)")
    print("  " + String(repeating: "─", count: idWidth + numWidth + 32))

    for (idx, m) in models.enumerated() {
        let num     = numbered ? padded("\(idx + 1)", numWidth - 1) + "  " : ""
        let isCached = ModelCache.isDownloaded(repoId: m.id) ? green("★") : " "
        let row = "  \(num)\(padded(m.id, idWidth))  \(padded(m.quantization, quantWidth))  \(padded(m.parameterSize, 7))  \(padded(m.formattedDownloads, 7))  \(isCached)"
        print(row)
    }
}

func printHints(_ models: [HFModelInfo]) {
    guard let first = models.first else { return }
    print()
    print(dim("  basalt models download \(first.id)"))
    print(dim("  basalt models download          ← interactive picker"))
    print(dim("  basalt serve --model \(first.id)"))
    print()
}

func printRunHint(repoId: String) {
    print()
    print(dim("  basalt serve --model \(repoId)"))
    print()
}

func printFileProgress(filename: String, downloaded: Int64, total: Int64, useStderr: Bool = false) {
    let name = padded(filename, 40)
    let line: String
    if total > 0 {
        let pct  = Double(downloaded) / Double(total)
        let bar  = progressBar(fraction: pct, width: 20)
        let pctStr = String(format: "%3.0f%%", pct * 100)
        line = "\r  \(name)  \(bar) \(pctStr)  \(formatBytes(downloaded))/\(formatBytes(total))"
    } else {
        line = "\r  \(name)  \(formatBytes(downloaded))"
    }
    if useStderr {
        fputs(line, stderr)
        fflush(stderr)
    } else {
        print(line, terminator: "")
        fflush(stdout)
    }
}

func progressBar(fraction: Double, width: Int) -> String {
    let filled = Int((fraction * Double(width)).rounded())
    let empty  = width - filled
    return "[" + String(repeating: "█", count: max(0, filled)) + String(repeating: "░", count: max(0, empty)) + "]"
}

func printError(_ msg: String) {
    fputs(red("Error: \(msg)") + "\n", stderr)
}

func printSuccess(_ msg: String) {
    print(green("✓ \(msg)"))
}

func printJSON<T: Encodable>(_ value: T) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    print(String(decoding: try encoder.encode(value), as: UTF8.self))
}

@available(macOS 10.15, macCatalyst 13, iOS 13, tvOS 13, watchOS 6, *)
struct CheckSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "check",
        abstract: "Dry-run memory feasibility evaluation for a model or system hardware check",
        aliases: ["dry-run", "eval"]
    )

    @Argument(help: "Model repo ID, e.g. AutisticAF/Huihui-Qwen3.8-27B-abliterated-mlx-4Bit (optional if --system is used)")
    var modelId: String? = nil

    @Flag(name: .long, help: "Perform system hardware diagnostic check without downloading models")
    var system: Bool = false

    @Flag(name: .long, help: "Output in machine-readable JSON format")
    var json: Bool = false

    @Flag(name: .long, help: "Before any download: fetch only the safetensors headers, build the model shape-only and render the chat template")
    var deep: Bool = false

    @Option(name: .customLong("kv-bits"), help: "Size the context budget for `serve --kv-bits` (4, 8, k8v4, k8v4h, turbo3, turbo4, turbo8v4, polar4 or auto)")
    var kvBits: KVBitsSetting?

    @Flag(name: .customLong("kv-zones"), help: KVBitsSetting.zonesHelp)
    var kvZones: Bool = false

    @Option(name: .customLong("kv-evict"), help: KVBitsSetting.evictHelp)
    var kvEvict: Double?

    @Flag(name: .customLong("experimental-ple-on-disk"), help: "Count embed_tokens_per_layer as SSD-resident, matching serve --experimental-ple-on-disk (#940)")
    var pleOnDisk: Bool = false

    @OptionGroup var expertStreaming: ExpertStreamingOptions

    func validate() throws {
        try KVBitsSetting.validate(zones: kvZones, bits: kvBits, evict: kvEvict)
    }

    mutating func run() async throws {
        if system {
            let report = await SystemProfiler().generateReport()
            if json { try printJSON(report) } else { printSystemReport(report) }
            return
        }

        guard let id = modelId else {
            throw ValidationError("Pass a model repo ID, or --system for a hardware check.")
        }
        let evaluator = MemoryEvaluator(expertStreaming: expertStreaming.setting, disableExpertStreaming: expertStreaming.disabled, perLayerTableOnDisk: pleOnDisk)
        let assessment = await evaluator.evaluate(modelId: id, kvPrecision: kvBits?.budgetPrecision, kvZones: KVBitsSetting.zones(kvZones, evicting: kvEvict))
        let deepCheck: ModelDeepCheck?
        do {
            deepCheck = deep ? try await ModelDeepCheck.run(repoId: id, hub: HuggingFaceHub()) : nil
        } catch {
            printError("--deep: \(error.localizedDescription)")
            throw ExitCode.failure
        }
        let passed = assessment.fitsInMemory && deepCheck?.passed != false

        if json {
            if let deepCheck {
                try printJSON(DeepCheckOutput(fit: assessment, deep: deepCheck))
            } else {
                try printJSON(assessment)
            }
            if !passed { throw ExitCode.failure }
            return
        }

        printAssessment(assessment, id: id)
        if let deepCheck { printDeepCheck(deepCheck) }
        print()
        if !passed { throw ExitCode.failure }
    }

    private func printSystemReport(_ report: SystemProfiler.HardwareDiagnosticReport) {
        print("\n🖥️  System Hardware Diagnostics:\n")
        print("  Chip:            \(bold(report.chip))")
        print("  Total RAM:       \(report.totalRAMGB) GB")
        print("  Available RAM:   \(report.availableRAMGB) GB")
        print("  GPU:             \(report.gpu) (\(report.gpuMemoryGB) GB working set)")
        print("  GPU details:     \(AppleSiliconChip.gpuSummary(architecture: report.gpuArchitecture, cores: report.gpuCores, neuralAccelerators: report.neuralAccelerators))")
        print("  CPU Cores:       \(report.cpuCores)")
        print("  Disk Space:      \(report.diskSpaceGB) GB free")
        print("  OS Version:      \(report.osVersion)")
        print("  Compatibility:   \(report.compatible ? green("✓ Apple Silicon / Metal supported") : yellow("⚠️ Limited support"))")
        print()
    }

    private func printAssessment(_ assessment: MemoryAssessment, id: String) {
        print("\n🔍 Evaluating memory feasibility for \(bold(id))…\n")
        for line in assessment.reportLines(
            kvZones: kvZones, kvEvict: kvEvict,
            fits: "✓ Feasible: Model fits within system memory budget.", exceeds: "❌ Insufficient Memory: Model exceeds available memory!"
        ) { print(line) }
    }

    private struct DeepCheckOutput: Encodable {
        let fit: MemoryAssessment
        let deep: ModelDeepCheck
    }

    private func printDeepCheck(_ check: ModelDeepCheck) {
        let source = check.folder.map { "\(check.repoId)/\($0)" } ?? check.repoId
        print()
        print("  Deep check:      \(source), headers only (\(formatBytes(Int64(check.bytesFetched))) fetched)")
        print("  Load:            " + (check.load.isEmpty
            ? green("✓ \(check.modelType ?? "model"): \(check.tensors) tensors in \(check.shards) shard(s) match the model")
            : red("❌ \(check.load.count) problem(s)")))
        printProblems(check.load)
        print("  Chat template:   " + (check.template.isEmpty
            ? green("✓ renders a system prompt, tools, a tool call and its result")
            : red("❌ does not render")))
        printProblems(check.template)
    }

    private func printProblems(_ problems: [String]) {
        for problem in problems.prefix(20) { print(red("    • \(problem)")) }
        if problems.count > 20 { print(red("    … \(problems.count - 20) more, --json lists all")) }
    }
}

// MARK: — models inspect

@available(macOS 10.15, macCatalyst 13, iOS 13, tvOS 13, watchOS 6, *)
struct InspectSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "inspect",
        abstract: "Verify shard integrity and detect actual bit width of MLX/Safetensors weights"
    )

    @Argument(help: "Model repo ID or local path, e.g. ornith-ai/Ornith-1.5-9B-MLX-4bit")
    var modelId: String

    @Option(name: .long, help: "Quantization subfolder to inspect, as for `serve --quant` (default: the one serve picks)")
    var quant: String?

    @Flag(name: .long, help: "Output in machine-readable JSON format")
    var json: Bool = false

    @Flag(name: .long, help: "Re-hash every file against its .<file>.sha256 sidecar, or the Hub tree API digest where there is none, and report verified true, false or unknown per file; reads only, never writes the snapshot or its blobs")
    var verify: Bool = false

    mutating func run() async throws {
        let inspector = ModelInspector()
        let report = await inspector.inspect(modelIdOrPath: modelId, quant: quant, verifyingWith: verify ? HuggingFaceHub() : nil)

        if json {
            try printJSON(report)
            // Agents key on the exit status (AGENTS.md §2.2): a broken model must fail here too.
            if !report.errors.isEmpty { throw ExitCode.failure }
        } else {
            print("\n🔬 Weight Inspection for \(bold(report.modelId)):\n")
            print("  Location:        \(report.path)")
            print("  Intact:          \(report.intact ? green("✓ Yes") : red("❌ No"))")
            print("  Total Shards:    \(report.totalShards)")
            print("  Total Size:      \(report.totalSizeFormatted) (\(report.totalSizeBytes) bytes)")
            print("  Detected Width:  \(cyan("\(report.detectedBitWidth)-bit")) (\(report.bitWidthDescription))")
            if let mode = report.quantizationMode {
                print("  Quant Mode:      \(mode)")
            }
            if let group = report.groupSize {
                print("  Group Size:      \(group)")
            }
            print("  Tensor Dtypes:   \(report.tensorDtype)")
            print()

            if !report.shardFiles.isEmpty {
                print("  Shards:")
                for s in report.shardFiles {
                    let status = s.valid ? green("✓") : red("✗")
                    print("    \(status) \(padded(s.name, 45))  \(dim(s.sizeFormatted))")
                }
                print()
            }

            if let files = report.files { printVerdicts(files) }

            if !report.errors.isEmpty {
                print(red("  Errors detected:"))
                for e in report.errors {
                    print(red("    • \(e)"))
                }
                print()
                throw ExitCode.failure
            }
        }
    }

    private func printVerdicts(_ files: [HubFileVerdict]) {
        print("  Verified:")
        for file in files {
            let status = switch file.verified {
            case .verified: green("✓ true   ")
            case .mismatch: red("✗ false  ")
            case .unknown: yellow("? unknown")
            }
            print("    \(status) \(file.name)")
        }
        print()
    }
}

extension MemoryAssessment {
    func reportLines(kvZones: Bool, kvEvict: Double?, fits: String, exceeds: String) -> [String] {
        var lines = [
            "  Model:           \(modelName) (\(modelId))",
            "  Required RAM:    \(requiredRAMFormatted)",
            "  Available RAM:   \(availableRAMFormatted)",
            "  Physical RAM:    \(totalRAMFormatted)",
            "  Memory budget:   \(memoryBudgetFormatted) (Metal working set)",
            "  Fit Level:       \(fitLevel.emoji) \(fitLevel.rawValue)",
            "  Context Budget:  \(contextBudgetLine)",
        ]
        if kvZones { lines.append("  KV zones:        \(KVBitsSetting.zonesAssumption)") }
        if let line = KVBitsSetting.evictionSizing(kvEvict) { lines.append("  KV eviction:     \(line)") }
        lines.append("")
        if let warning { lines.append((fitsInMemory ? yellow : red)("  \(warning)")) }
        if let expertStreaming {
            lines.append(yellow(fitsInMemory
                ? "  Loads with experimental expert streaming: \(expertStreaming.summary)."
                : "  Needs expert streaming (#225): \(expertStreaming.summary) fits the budget; pass --experimental-expert-streaming."))
        }
        if let recommendation { lines.append(yellow("  💡 Recommendation: \(recommendation)")) }
        lines.append(fitsInMemory ? green("  \(fits)") : red("  \(exceeds)"))
        return lines
    }
}
