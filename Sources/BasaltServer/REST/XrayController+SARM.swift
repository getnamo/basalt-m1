import BasaltCore
import Darwin
import Foundation
import Hummingbird

package enum SARMHeadPathPolicy {
    package static func defaultAllowedRoots() -> [URL] {
        var roots: [URL] = [
            FileManager.default.homeDirectoryForCurrentUser.appending(path: ".basalt/adapters"),
        ]
        if let env = ProcessInfo.processInfo.environment["BASALT_SARM_HEAD_ROOTS"], !env.isEmpty {
            for part in env.split(separator: ":") {
                let trimmed = String(part).trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty {
                    roots.append(URL(fileURLWithPath: (trimmed as NSString).expandingTildeInPath))
                }
            }
        }
        return roots
    }

    package static func validateHeadPath(
        _ rawPath: String,
        allowedRoots: [URL]
    ) throws(BasaltError) -> String {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0") else {
            throw .invalidRequestStructure(details: "sarm: headPath cannot be empty")
        }
        guard !allowedRoots.isEmpty else {
            throw .invalidRequestStructure(details: "sarm: allowedHeadRoots is empty (fail-closed)")
        }
        let expanded = (trimmed as NSString).expandingTildeInPath
        guard !expanded.isEmpty, !expanded.contains("\0") else {
            throw .invalidRequestStructure(details: "sarm: headPath cannot be empty")
        }
        let resolvedPath = URL(fileURLWithPath: expanded).resolvingSymlinksInPath().standardizedFileURL.path
        let insideAllowed = allowedRoots.contains { root in
            let rootPath = root.resolvingSymlinksInPath().standardizedFileURL.path
            let prefix = rootPath.hasSuffix("/") ? rootPath : rootPath + "/"
            return resolvedPath == rootPath || resolvedPath.hasPrefix(prefix)
        }
        guard insideAllowed else {
            throw .invalidRequestStructure(details: "sarm: headPath must reside inside an allowed head root")
        }
        let fd = Darwin.open(expanded, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        if fd < 0 {
            let code = errno
            let reason = code == ELOOP ? "symbolic links are not permitted" : String(cString: strerror(code))
            throw .invalidRequestStructure(details: "sarm: cannot open headPath: \(reason)")
        }
        var st = stat()
        let statOK = Darwin.fstat(fd, &st) == 0
        _ = Darwin.close(fd)
        guard statOK else {
            throw .invalidRequestStructure(details: "sarm: cannot stat headPath")
        }
        let mode = st.st_mode & S_IFMT
        guard mode == S_IFDIR || mode == S_IFREG else {
            throw .invalidRequestStructure(details: "sarm: headPath must be a regular file or directory")
        }
        return resolvedPath
    }
}

extension XrayController {
    func addSARMRoutes(to group: RouterGroup<BasicRequestContext>) {
        group.post("/xray/reward-sarm", use: rewardSARM)
        group.post("/xray/reward-sarm/steer", use: rewardSARMSteer)
    }

    @Sendable
    func rewardSARM(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows("sarm_attribute", researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: "sarm_attribute")
        }
        return try await postJSON(request, path: "/v1/xray/reward-sarm") { (dto: SARMAttributeRequest) in
            try dto.validate(prefix: "sarm")
            var sanitized = dto
            sanitized.headPath = try SARMHeadPathPolicy.validateHeadPath(dto.headPath, allowedRoots: allowedHeadRoots)
            let finalRequest = sanitized
            return try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runSARMAttribute(finalRequest)
            }
        }
    }

    @Sendable
    func rewardSARMSteer(request: Request, context: BasicRequestContext) async throws -> Response {
        guard toolFilter.allows("sarm_steer", researchTools: researchTools) else {
            return Self.researchDisabledResponse(tool: "sarm_steer")
        }
        return try await postJSON(request, path: "/v1/xray/reward-sarm/steer") { (dto: SARMSteerRequest) in
            try dto.validate(prefix: "sarm")
            var sanitized = dto
            sanitized.headPath = try SARMHeadPathPolicy.validateHeadPath(dto.headPath, allowedRoots: allowedHeadRoots)
            let finalRequest = sanitized
            let report = try await orchestrator.research { model throws(BasaltError) in
                try await ResearchCall.lab(model).runSARMSteer(finalRequest)
            }
            await orchestrator.telemetry.recordIntervention(InterventionTelemetryEvent(kind: "sarm_steer"))
            return report
        }
    }
}
