import ArgumentParser
import BasaltCore
import Foundation

extension ContainersCommand {
    struct PullSubcommand: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "pull",
            abstract: "Pull and SHA-256 verify OCI container layers or a ModelPack checkpoint"
        )

        @Argument(help: "Container reference (e.g. cr.hf.co/org/repo:tag)")
        var reference: String

        @Option(name: .long, help: "Destination directory (defaults to ~/.cache/huggingface/basalt-containers)")
        var dest: String?

        @Option(name: .long, help: "Xet transport mode: auto | off (default: auto)")
        var xet: ContainerXetMode = .auto

        @Flag(name: .customLong("preserve-digests"), help: "Prefer compressed digests and disable Xet reconstruction")
        var preserveDigests: Bool = false

        @Flag(name: .customLong("require-verified"), help: "Refuse unverified layers or missing digests")
        var requireVerified: Bool = false

        @Flag(name: .long, help: "Emit JSON result")
        var json: Bool = false

        mutating func run() async throws {
            let ref = try ContainerImageRef.parse(reference)
            let destURL = dest.map { URL(fileURLWithPath: NSString(string: $0).expandingTildeInPath) }
            let options = ContainerTransferOptions(
                preserveDigests: preserveDigests,
                requireVerified: requireVerified,
                xetMode: xet
            )
            let client = HFContainerRegistryClient()
            let outcome = try await ContainerTransferService.pull(
                client: client,
                ref: ref,
                destination: destURL,
                options: options
            )
            if json { try printContainerJSON(outcome); return }
            let size = ByteCountFormatter.string(fromByteCount: outcome.totalSizeBytes, countStyle: .file)
            let transport = Set(outcome.transferPaths.map(\.rawValue)).sorted().joined(separator: ",")
            printSuccess("Pulled \(outcome.ref) [\(transport)] (\(size)) -> \(outcome.snapshotURL.path)")
        }
    }

    struct PushSubcommand: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "push",
            abstract: "Package and push a directory or ModelPack checkpoint to cr.hf.co"
        )

        @Argument(help: "Local directory path or cached model id")
        var source: String

        @Option(name: .long, help: "Target OCI reference (e.g. cr.hf.co/org/repo:tag)")
        var repo: String

        @Flag(name: .long, help: "Create repository as private")
        var `private`: Bool = false

        @Flag(name: .customLong("preserve-digests"), help: "Push gzip-compressed layers instead of uncompressed Xet diff_id layers")
        var preserveDigests: Bool = false

        @Option(name: .long, help: "Xet transport mode: auto | off (default: auto)")
        var xet: ContainerXetMode = .auto

        @Flag(name: .long, help: "Emit JSON result")
        var json: Bool = false

        mutating func run() async throws {
            let ref = try ContainerImageRef.parse(repo)
            let directory = try PublishSubcommand.resolveSourceDirectory(source)
            let options = ContainerTransferOptions(preserveDigests: preserveDigests, xetMode: xet)
            let client = HFContainerRegistryClient()
            let outcome = try await ContainerTransferService.push(
                client: client,
                sourceDirectory: directory,
                to: ref,
                privateRepo: `private`,
                options: options
            )
            if json { try printContainerJSON(outcome); return }
            let size = ByteCountFormatter.string(fromByteCount: outcome.totalSizeBytes, countStyle: .file)
            printSuccess("Pushed \(outcome.ref) (\(outcome.layerCount) layers, \(size)) digest=\(outcome.digest)")
        }
    }

    static func printContainerJSON(_ value: some Encodable) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(value)
        print(String(decoding: data, as: UTF8.self))
    }

    static func printInspectionReport(_ info: ContainerInspection) {
        let size = ByteCountFormatter.string(fromByteCount: info.totalSizeBytes, countStyle: .file)
        print("Ref:       \(info.ref)")
        print("Digest:    \(info.digest)")
        print("Type:      \(info.mediaType)\(info.isModelPack ? " (ModelPack)" : "")")
        print("Size:      \(size)")
        if !info.tags.isEmpty { print("Tags:      \(info.tags.joined(separator: ", "))") }
        if !info.platforms.isEmpty {
            print("Platforms: \(info.platforms.map { "\($0.os)/\($0.architecture)" }.joined(separator: ", "))")
        }
        if let mp = info.modelPackConfig?.config {
            print("ModelPack: format=\(mp.format ?? "-") arch=\(mp.architecture ?? "-") quant=\(mp.quantization ?? "-")")
        }
        print("Layers (\(info.layers.count)):")
        for (idx, layer) in info.layers.enumerated() {
            let diff = idx < info.diffIds.count ? " diff_id=\(info.diffIds[idx])" : ""
            print("  [\(idx)] \(layer.mediaType) \(layer.size)B \(layer.digest)\(diff)")
        }
        if !info.referrers.isEmpty {
            print("Referrers (\(info.referrers.count)):")
            for referrer in info.referrers {
                print("  - \(referrer.artifactType ?? referrer.mediaType) \(referrer.digest)")
            }
        }
    }
}
