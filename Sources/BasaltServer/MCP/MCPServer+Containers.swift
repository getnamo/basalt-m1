import BasaltCore
import Foundation

extension MCPServer {
    package func withContainerOperations(_ operations: ContainerOperations) -> MCPServer {
        var copy = options
        copy.containerOps = operations
        return MCPServer(self, options: copy)
    }

    func containerTool(_ tool: ContainerTool, args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        switch tool {
        case .list:
            return await handleContainersList(args)
        case .inspect:
            return try await handleContainersInspect(args)
        case .pull:
            return try await handleContainersPull(args)
        case .push:
            return try await handleContainersPush(args)
        }
    }

    private func handleContainersList(_ args: [String: Any]?) async -> ToolResult {
        let org = args?["org"] as? String
        let scope = (args?["scope"] as? String) ?? "all"
        let local = scope == "hub" ? [] : ModelCache.listCachedContainers(hubRoot: containerOps.hubRoot)
        let runtimes = await containerOps.probeRuntimes()
        var hub: [HFContainerRepoInfo] = []
        if scope != "local" {
            hub = (try? await containerOps.listHub(org)) ?? []
        }
        struct ListResult: Encodable {
            var local: [LocalContainerArtifact]
            var hub: [HFContainerRepoInfo]
            var runtimes: [ContainerRuntimeProbeResult]
        }
        return .json(ListResult(local: local, hub: hub, runtimes: runtimes))
    }

    private func handleContainersInspect(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let ref = try parseRef(args)
        do {
            return .json(try await containerOps.inspect(ref))
        } catch {
            throw .invalidParams((error as? LocalizedError)?.errorDescription ?? error.localizedDescription)
        }
    }

    private func handleContainersPull(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let ref = try parseRef(args)
        let preserveDigests = (args?["preserveDigests"] as? Bool) ?? false
        let requireVerified = (args?["requireVerified"] as? Bool) ?? false
        let opts = ContainerTransferOptions(
            preserveDigests: preserveDigests,
            requireVerified: requireVerified,
            hubRoot: containerOps.hubRoot
        )
        do {
            return .json(try await containerOps.pull(ref, opts, nil))
        } catch {
            throw .invalidParams((error as? LocalizedError)?.errorDescription ?? error.localizedDescription)
        }
    }

    private func handleContainersPush(_ args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        let ref = try parseRef(args)
        guard let source = args?["source"] as? String, !source.isEmpty else {
            throw .invalidParams("Missing required argument: source")
        }
        let expanded = NSString(string: source).expandingTildeInPath
        var isDir: ObjCBool = false
        let sourceURL: URL
        if FileManager.default.fileExists(atPath: expanded, isDirectory: &isDir), isDir.boolValue {
            sourceURL = URL(fileURLWithPath: expanded)
        } else if let cached = ModelCache.resolve(repoId: source, root: containerOps.hubRoot) {
            sourceURL = cached
        } else {
            throw .invalidParams("Source checkpoint '\(source)' not found.")
        }
        let isPrivate = (args?["private"] as? Bool) ?? false
        let preserveDigests = (args?["preserveDigests"] as? Bool) ?? false
        let opts = ContainerTransferOptions(preserveDigests: preserveDigests, hubRoot: containerOps.hubRoot)
        do {
            return .json(try await containerOps.push(sourceURL, ref, isPrivate, opts, nil))
        } catch {
            throw .invalidParams((error as? LocalizedError)?.errorDescription ?? error.localizedDescription)
        }
    }

    private func parseRef(_ args: [String: Any]?) throws(MCPFailure) -> ContainerImageRef {
        guard let raw = args?["ref"] as? String, !raw.isEmpty else {
            throw .invalidParams("Missing required argument: ref")
        }
        do {
            return try ContainerImageRef.parse(raw)
        } catch {
            throw .invalidParams(error.localizedDescription)
        }
    }
}
