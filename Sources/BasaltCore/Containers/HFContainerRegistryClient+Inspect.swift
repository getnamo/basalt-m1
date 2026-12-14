import Foundation

extension HFContainerRegistryClient {
    public func listTags(for ref: ContainerImageRef) async throws -> [String] {
        struct TagList: Decodable { let tags: [String]? }
        let base = try registryBaseURL(for: ref)
        let url = base.appending(path: "v2/\(ref.repository)/tags/list")
        var request = URLRequest(url: url)
        request.httpMethod = "GET"
        let (data, response, _) = try await performOCIRequest(request, ref: ref, actions: "pull")
        if response.statusCode == 404 { return [] }
        guard (200..<300).contains(response.statusCode) else {
            throw ContainerRegistryError.httpError(status: response.statusCode, detail: "GET \(url.path)")
        }
        return (try JSONDecoder().decode(TagList.self, from: data)).tags ?? []
    }

    public func getReferrers(for ref: ContainerImageRef, digest: String, artifactType: String? = nil) async throws -> OCIIndex {
        let base = try registryBaseURL(for: ref)
        var components = URLComponents(
            url: base.appending(path: "v2/\(ref.repository)/referrers/\(digest)"),
            resolvingAgainstBaseURL: false
        )
        if let artifactType {
            components?.queryItems = [URLQueryItem(name: "artifactType", value: artifactType)]
        }
        guard let url = components?.url else {
            return OCIIndex(manifests: [])
        }
        var request = URLRequest(url: url)
        request.httpMethod = "GET"
        request.setValue(OCIMediaType.ociImageIndex, forHTTPHeaderField: "Accept")
        let (data, response, _) = try await performOCIRequest(request, ref: ref, actions: "pull")
        if response.statusCode == 404 {
            return OCIIndex(manifests: [])
        }
        guard (200..<300).contains(response.statusCode) else {
            throw ContainerRegistryError.httpError(status: response.statusCode, detail: "GET \(url.path)")
        }
        return try JSONDecoder().decode(OCIIndex.self, from: data)
    }

    public func inspect(_ ref: ContainerImageRef, platform: OCIPlatform = .currentHost) async throws -> ContainerInspection {
        let resolved = try await resolveManifest(for: ref, platform: platform)
        let manifest = resolved.manifest
        let (configData, _, _) = try await fetchBlobData(for: ref, descriptor: manifest.config)
        let modelPackConfig = manifest.isModelPack
            ? try? JSONDecoder().decode(OCIModelPackConfig.self, from: configData)
            : nil
        let imageConfig = manifest.isModelPack ? nil : (try? JSONDecoder().decode(OCIImageConfig.self, from: configData))
        let diffIds = modelPackConfig?.modelfs.diffIds ?? imageConfig?.rootfs?.diffIds ?? []
        let referrers = (try? await getReferrers(for: ref, digest: resolved.digest))?.manifests ?? []
        let tags = (try? await listTags(for: ref)) ?? []
        var platforms = resolved.platforms
        if platforms.isEmpty, let os = imageConfig?.os, let arch = imageConfig?.architecture {
            platforms = [OCIPlatform(os: os, architecture: arch)]
        }
        var inspection = ContainerInspection(
            ref: ref.canonical,
            digest: resolved.digest,
            mediaType: resolved.mediaType,
            isModelPack: manifest.isModelPack,
            totalSizeBytes: manifest.totalLayerBytes + max(0, manifest.config.size),
            layers: manifest.layers
        )
        inspection.artifactType = manifest.artifactType
        inspection.platforms = platforms
        inspection.diffIds = diffIds
        inspection.modelPackConfig = modelPackConfig
        inspection.referrers = referrers
        inspection.tags = tags
        return inspection
    }
}
