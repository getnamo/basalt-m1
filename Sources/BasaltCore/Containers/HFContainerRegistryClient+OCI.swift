import Foundation

extension HFContainerRegistryClient {
    public struct ManifestHead: Sendable, Equatable {
        public var digest: String?
        public var mediaType: String?
        public var contentLength: Int64?
    }

    public struct ResolvedManifest: Sendable, Equatable {
        public var digest: String
        public var mediaType: String
        public var manifest: OCIManifest
        public var platforms: [OCIPlatform]
    }

    public func headManifest(for ref: ContainerImageRef) async throws -> ManifestHead {
        let base = try registryBaseURL(for: ref)
        let url = base.appending(path: "v2/\(ref.repository)/manifests/\(ref.reference)")
        var request = URLRequest(url: url)
        request.httpMethod = "HEAD"
        request.setValue(OCIMediaType.acceptedManifestHeaders, forHTTPHeaderField: "Accept")
        let (_, response, _) = try await performOCIRequest(request, ref: ref, actions: "pull")
        if response.statusCode == 404 {
            throw ContainerRegistryError.notFound(ref.canonical)
        }
        guard (200..<300).contains(response.statusCode) else {
            throw ContainerRegistryError.httpError(status: response.statusCode, detail: "HEAD \(url.path)")
        }
        let len = response.value(forHTTPHeaderField: "Content-Length").flatMap(Int64.init)
        return ManifestHead(
            digest: response.value(forHTTPHeaderField: "Docker-Content-Digest"),
            mediaType: response.value(forHTTPHeaderField: "Content-Type"),
            contentLength: len
        )
    }

    public func getManifestData(
        for ref: ContainerImageRef,
        referenceOverride: String? = nil,
        expectedDigest: String? = nil
    ) async throws -> (data: Data, digest: String, mediaType: String) {
        let base = try registryBaseURL(for: ref)
        let targetRef = referenceOverride ?? ref.reference
        let url = base.appending(path: "v2/\(ref.repository)/manifests/\(targetRef)")
        var request = URLRequest(url: url)
        request.httpMethod = "GET"
        request.setValue(OCIMediaType.acceptedManifestHeaders, forHTTPHeaderField: "Accept")
        let (data, response, _) = try await performOCIRequest(request, ref: ref, actions: "pull")
        if response.statusCode == 404 {
            throw ContainerRegistryError.notFound(ref.canonical)
        }
        guard (200..<300).contains(response.statusCode) else {
            throw ContainerRegistryError.httpError(status: response.statusCode, detail: "GET \(url.path)")
        }
        let actualDigest = ContainerArchiveCompression.sha256Digest(of: data)
        if let expected = expectedDigest ?? (referenceOverride == nil ? ref.digest : nil), actualDigest != expected {
            throw ContainerRegistryError.digestMismatch(expected: expected, actual: actualDigest)
        }
        if let headerDigest = response.value(forHTTPHeaderField: "Docker-Content-Digest"),
           ContainerImageRef.isValidDigest(headerDigest),
           headerDigest != actualDigest {
            throw ContainerRegistryError.digestMismatch(expected: headerDigest, actual: actualDigest)
        }
        let mediaType = response.value(forHTTPHeaderField: "Content-Type") ?? OCIMediaType.ociImageManifest
        return (data, actualDigest, mediaType)
    }

    public func resolveManifest(
        for ref: ContainerImageRef,
        platform: OCIPlatform = .currentHost
    ) async throws -> ResolvedManifest {
        let (data, digest, headerMediaType) = try await getManifestData(for: ref)
        let decoder = JSONDecoder()
        let probed = try? decoder.decode(OCIIndex.self, from: data)
        if let index = probed,
           !index.manifests.isEmpty || OCIMediaType.isIndexMediaType(index.mediaType ?? headerMediaType) {
            let platforms = index.manifests.compactMap(\.platform)
            guard let chosen = index.selectDescriptor(for: platform) else {
                throw ContainerRegistryError.notFound("\(ref.canonical) (\(platform.os)/\(platform.architecture))")
            }
            let child = try await getManifestData(for: ref, referenceOverride: chosen.digest, expectedDigest: chosen.digest)
            let manifest = try decoder.decode(OCIManifest.self, from: child.data)
            let mediaType = manifest.mediaType ?? child.mediaType
            return ResolvedManifest(digest: child.digest, mediaType: mediaType, manifest: manifest, platforms: platforms)
        }
        let manifest = try decoder.decode(OCIManifest.self, from: data)
        let mediaType = manifest.mediaType ?? headerMediaType
        return ResolvedManifest(digest: digest, mediaType: mediaType, manifest: manifest, platforms: [])
    }

    public func putManifest(_ data: Data, mediaType: String, for ref: ContainerImageRef) async throws -> String {
        let base = try registryBaseURL(for: ref)
        let url = base.appending(path: "v2/\(ref.repository)/manifests/\(ref.reference)")
        var request = URLRequest(url: url)
        request.httpMethod = "PUT"
        request.httpBody = data
        request.setValue(mediaType, forHTTPHeaderField: "Content-Type")
        let (_, response, _) = try await performOCIRequest(request, ref: ref, actions: "pull,push")
        guard (200..<300).contains(response.statusCode) else {
            throw ContainerRegistryError.httpError(status: response.statusCode, detail: "PUT \(url.path)")
        }
        return response.value(forHTTPHeaderField: "Docker-Content-Digest")
            ?? ContainerArchiveCompression.sha256Digest(of: data)
    }

    public func deleteManifest(for ref: ContainerImageRef) async throws {
        let base = try registryBaseURL(for: ref)
        let url = base.appending(path: "v2/\(ref.repository)/manifests/\(ref.reference)")
        var request = URLRequest(url: url)
        request.httpMethod = "DELETE"
        let (_, response, _) = try await performOCIRequest(request, ref: ref, actions: "pull,push")
        if response.statusCode == 404 {
            throw ContainerRegistryError.notFound(ref.canonical)
        }
        guard (200..<300).contains(response.statusCode) else {
            throw ContainerRegistryError.httpError(status: response.statusCode, detail: "DELETE \(url.path)")
        }
    }
}
