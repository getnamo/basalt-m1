import ArgumentParser
import BasaltCore
import Foundation

extension ContainerXetMode: ExpressibleByArgument {}
extension ContainerRuntimeKind: ExpressibleByArgument {}

struct ContainersCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "containers",
        abstract: "Manage Hugging Face Container Repos (cr.hf.co) and OCI ModelPack artifacts",
        subcommands: [
            LoginSubcommand.self,
            ListSubcommand.self,
            InspectSubcommand.self,
            PullSubcommand.self,
            PushSubcommand.self,
            RemoveSubcommand.self,
        ],
        defaultSubcommand: ListSubcommand.self
    )
}

extension ContainersCommand {
    struct LoginSubcommand: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "login",
            abstract: "Authenticate local container runtime with cr.hf.co via stdin (never argv)"
        )

        @Option(name: .long, help: "Target container registry (default: cr.hf.co)")
        var registry: String = ContainerImageRef.defaultHuggingFaceRegistry

        @Option(name: .long, help: "Registry username (default: hf)")
        var username: String = "hf"

        @Flag(name: .customLong("token-stdin"), help: "Read Hugging Face token from stdin")
        var tokenStdin: Bool = false

        @Flag(name: .customLong("password-stdin"), help: "Alias for --token-stdin")
        var passwordStdin: Bool = false

        @Option(name: .long, help: "Runtime: auto | apple-container | docker | podman")
        var runtime: ContainerRuntimeKind = .auto

        mutating func run() async throws {
            let token: String?
            if tokenStdin || passwordStdin {
                let data = FileHandle.standardInput.readDataToEndOfFile()
                token = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
            } else {
                token = HuggingFaceHub.resolvedToken()
            }
            guard let token, !token.isEmpty else {
                printError("No HF token found. Pass --token-stdin, set HF_TOKEN, or run `hf auth login`.")
                throw ExitCode.failure
            }
            let driver = ContainerRuntimeDriver()
            let used = try await driver.login(registry: registry, username: username, token: token, runtime: runtime)
            printSuccess("Logged into \(registry) via \(used.rawValue) (credential passed over stdin).")
        }
    }

    struct ListSubcommand: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "ls",
            abstract: "List Hugging Face container repositories or cached ModelPack artifacts"
        )

        @Argument(help: "Optional organization or user namespace")
        var org: String?

        @Flag(name: .long, help: "List locally cached container artifacts only")
        var local: Bool = false

        @Flag(name: .long, help: "Emit JSON output")
        var json: Bool = false

        mutating func run() async throws {
            if local {
                let cached = ModelCache.listCachedContainers()
                if json { try printContainerJSON(cached); return }
                guard !cached.isEmpty else { print("No cached container artifacts."); return }
                for item in cached {
                    let size = ByteCountFormatter.string(fromByteCount: item.sizeBytes, countStyle: .file)
                    let kind = item.isModelPack ? "modelpack" : "oci"
                    print("  \(item.canonicalRef)  [\(kind)]  \(size)  \(item.digest)")
                }
                return
            }
            let client = HFContainerRegistryClient()
            let repos = try await client.listContainers(org: org)
            if json { try printContainerJSON(repos); return }
            guard !repos.isEmpty else { print("No container repositories found."); return }
            for repo in repos {
                let vis = repo.private ? "private" : "public"
                let tags = repo.tags.isEmpty ? "-" : repo.tags.joined(separator: ",")
                print("  \(ContainerImageRef.defaultHuggingFaceRegistry)/\(repo.id)  (\(vis))  tags: \(tags)")
            }
        }
    }

    struct InspectSubcommand: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "inspect",
            abstract: "Inspect manifest, layers, diff_ids, ModelPack metadata, and referrers"
        )

        @Argument(help: "Container ref (e.g. cr.hf.co/org/model:latest)")
        var reference: String

        @Flag(name: .long, help: "Emit JSON output")
        var json: Bool = false

        mutating func run() async throws {
            let ref = try ContainerImageRef.parse(reference)
            let client = HFContainerRegistryClient()
            let inspection = try await client.inspect(ref)
            if json { try printContainerJSON(inspection); return }
            printInspectionReport(inspection)
        }
    }

    struct RemoveSubcommand: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "rm",
            abstract: "Delete a manifest tag or Hugging Face container repository"
        )

        @Argument(help: "Container ref (e.g. cr.hf.co/org/repo:tag)")
        var reference: String

        @Flag(name: .long, help: "Delete the entire container repository on Hub")
        var repo: Bool = false

        mutating func run() async throws {
            let ref = try ContainerImageRef.parse(reference)
            let client = HFContainerRegistryClient()
            if repo {
                try await client.deleteContainer(for: ref)
                printSuccess("Deleted container repository \(ref.registry)/\(ref.repository).")
            } else {
                try await client.deleteManifest(for: ref)
                printSuccess("Deleted manifest \(ref.canonical).")
            }
        }
    }
}
