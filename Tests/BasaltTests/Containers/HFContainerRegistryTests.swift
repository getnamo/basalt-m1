import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLX
import MLXNN
import NIOCore
import Synchronization
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private final class AtomicIntBox: Sendable {
    let inner = Mutex(0)
}

private actor MockRegistryState {
    struct StoredManifest: Sendable {
        var data: Data
        var mediaType: String
        var digest: String
    }

    var repos: [String: HFContainerRepoInfo] = [
        "tiny/qwen": HFContainerRepoInfo(id: "tiny/qwen", private: false, tags: ["v1"], totalSize: 1024, isModelPack: true),
    ]
    var manifests: [String: StoredManifest] = [:]
    var blobs: [String: Data] = [:]
    var uploads: [String: Data] = [:]
    var referrers: [String: [OCIDescriptor]] = [:]
    var corruptBlobDigest: String?
    var redirectToCDN = false
    var cdnBaseURL: String?
    var cdnReceivedAuthHeader: String?
    var xetDigestToAdvertise: String?
    var chunkPatchCount = 0

    func setCDN(url: String?, redirect: Bool) {
        cdnBaseURL = url
        redirectToCDN = redirect
    }

    func recordCDNAuth(_ auth: String?) { cdnReceivedAuthHeader = auth }
    func setCorruptBlob(_ digest: String?) { corruptBlobDigest = digest }
    func setXetAdvertise(_ digest: String?) { xetDigestToAdvertise = digest }
    func setRepo(id: String, info: HFContainerRepoInfo) { repos[id] = info }
    func removeRepo(id: String) -> Bool { repos.removeValue(forKey: id) != nil }
    func startUpload(id: String) { uploads[id] = Data() }

    func appendUpload(id: String, chunk: Data) -> Int {
        var current = uploads[id] ?? Data()
        current.append(chunk)
        uploads[id] = current
        chunkPatchCount += 1
        return current.count
    }

    func finishUpload(id: String, digest: String) -> Bool {
        guard let data = uploads.removeValue(forKey: id) else { return false }
        guard ContainerArchiveCompression.sha256Digest(of: data) == digest else { return false }
        blobs[digest] = data
        return true
    }

    func putManifest(repo: String, reference: String, data: Data, mediaType: String) -> String {
        let digest = ContainerArchiveCompression.sha256Digest(of: data)
        let stored = StoredManifest(data: data, mediaType: mediaType, digest: digest)
        manifests["\(repo)|\(reference)"] = stored
        manifests["\(repo)|\(digest)"] = stored
        return digest
    }

    func getManifest(repo: String, reference: String) -> StoredManifest? {
        manifests["\(repo)|\(reference)"]
    }

    func deleteManifest(repo: String, reference: String) -> Bool {
        manifests.removeValue(forKey: "\(repo)|\(reference)") != nil
    }

    func addReferrer(repo: String, subjectDigest: String, descriptor: OCIDescriptor) {
        referrers["\(repo)|\(subjectDigest)", default: []].append(descriptor)
    }

    func tags(for repo: String) -> [String] {
        manifests.keys.compactMap { key in
            let parts = key.split(separator: "|", maxSplits: 1).map(String.init)
            guard parts.count == 2, parts[0] == repo, !parts[1].hasPrefix("sha256:") else { return nil }
            return parts[1]
        }.sorted()
    }
}

private enum MockOCIRouter {
    static let issuedToken = "oci-scoped-jwt-token"
    static let expectedHFToken = "hf_test_token_123"

    static func makeCDNRouter(state: MockRegistryState) -> Router<BasicRequestContext> {
        let router = Router(context: BasicRequestContext.self)
        router.get("/cdn/{digest}") { req, ctx in
            await state.recordCDNAuth(req.headers[.authorization])
            let digest = ctx.parameters.get("digest") ?? ""
            guard let blob = await state.blobs[digest] else { return Response(status: .notFound) }
            return Response(status: .ok, headers: [.contentLength: "\(blob.count)"], body: ResponseBody(byteBuffer: ByteBuffer(bytes: blob)))
        }
        return router
    }

    static func makeRegistryRouter(state: MockRegistryState, tokenPort: AtomicIntBox) -> Router<BasicRequestContext> {
        let router = Router(context: BasicRequestContext.self)
        addHubAndAuthRoutes(to: router, state: state)
        addBlobRoutes(to: router, state: state, tokenPort: tokenPort)
        addUploadRoutes(to: router, state: state, tokenPort: tokenPort)
        addManifestRoutes(to: router, state: state, tokenPort: tokenPort)
        addTagAndReferrerRoutes(to: router, state: state, tokenPort: tokenPort)
        return router
    }

    private static func unauthorized(repo: String, port: Int) -> Response {
        var headers = HTTPFields()
        headers[.wwwAuthenticate] = #"Bearer realm="http://localhost:\#(port)/token",service="cr.hf.co",scope="repository:\#(repo):pull,push""#
        return Response(status: .unauthorized, headers: headers)
    }

    private static func addHubAndAuthRoutes(to router: Router<BasicRequestContext>, state: MockRegistryState) {
        router.get("/token") { req, _ in
            let expectedBasic = "Basic " + Data("hf:\(expectedHFToken)".utf8).base64EncodedString()
            guard req.headers[.authorization] == expectedBasic else { return Response(status: .unauthorized) }
            let payload = Data("{\"token\":\"\(issuedToken)\",\"expires_in\":300}".utf8)
            return Response(status: .ok, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: ByteBuffer(bytes: payload)))
        }
        router.get("/api/containers") { req, _ in
            guard req.headers[.authorization] == "Bearer \(expectedHFToken)" else { return Response(status: .unauthorized) }
            let orgFilter = req.uri.queryParameters.get("namespace")
            let list = await state.repos.values.filter { orgFilter == nil || $0.namespace == orgFilter }.sorted { $0.id < $1.id }
            let data = (try? JSONEncoder().encode(list)) ?? Data()
            return Response(status: .ok, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: ByteBuffer(bytes: data)))
        }
        router.post("/api/containers/{org}/{repo}") { req, ctx in
            guard req.headers[.authorization] == "Bearer \(expectedHFToken)" else { return Response(status: .unauthorized) }
            let id = "\(ctx.parameters.get("org") ?? "")/\(ctx.parameters.get("repo") ?? "")"
            let created = HFContainerRepoInfo(id: id, private: true, tags: [], isModelPack: true)
            await state.setRepo(id: id, info: created)
            let data = (try? JSONEncoder().encode(created)) ?? Data()
            return Response(status: .created, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: ByteBuffer(bytes: data)))
        }
    }

    private static func addBlobRoutes(to router: Router<BasicRequestContext>, state: MockRegistryState, tokenPort: AtomicIntBox) {
        router.head("/v2/{org}/{repo}/blobs/{digest}") { req, ctx in
            let repo = "\(ctx.parameters.get("org") ?? "")/\(ctx.parameters.get("repo") ?? "")"
            guard req.headers[.authorization] == "Bearer \(issuedToken)" else { return unauthorized(repo: repo, port: tokenPort.inner.withLock { $0 }) }
            let digest = ctx.parameters.get("digest") ?? ""
            guard let blob = await state.blobs[digest] else { return Response(status: .notFound) }
            var headers: HTTPFields = [.contentLength: "\(blob.count)"]
            if await state.xetDigestToAdvertise == digest, let xetHeader = HTTPField.Name("X-Xet-Hash") {
                headers[xetHeader] = String(repeating: "e", count: 64)
            }
            return Response(status: .ok, headers: headers)
        }
        router.get("/v2/{org}/{repo}/blobs/{digest}") { req, ctx in
            let repo = "\(ctx.parameters.get("org") ?? "")/\(ctx.parameters.get("repo") ?? "")"
            guard req.headers[.authorization] == "Bearer \(issuedToken)" else { return unauthorized(repo: repo, port: tokenPort.inner.withLock { $0 }) }
            let digest = ctx.parameters.get("digest") ?? ""
            if await state.redirectToCDN, let cdn = await state.cdnBaseURL {
                return Response(status: .temporaryRedirect, headers: [.location: "\(cdn)/cdn/\(digest)"])
            }
            guard let blob = await state.blobs[digest] else { return Response(status: .notFound) }
            let body = await state.corruptBlobDigest == digest ? Data([0xFF, 0x00, 0xFF]) : blob
            return Response(status: .ok, headers: [.contentLength: "\(body.count)"], body: ResponseBody(byteBuffer: ByteBuffer(bytes: body)))
        }
    }

    private static func addUploadRoutes(to router: Router<BasicRequestContext>, state: MockRegistryState, tokenPort: AtomicIntBox) {
        router.post("/v2/{org}/{repo}/blobs/uploads/") { req, ctx in
            let repo = "\(ctx.parameters.get("org") ?? "")/\(ctx.parameters.get("repo") ?? "")"
            guard req.headers[.authorization] == "Bearer \(issuedToken)" else { return unauthorized(repo: repo, port: tokenPort.inner.withLock { $0 }) }
            let id = UUID().uuidString
            await state.startUpload(id: id)
            return Response(status: .accepted, headers: [.location: "/v2/\(repo)/blobs/uploads/\(id)"])
        }
        router.patch("/v2/{org}/{repo}/blobs/uploads/{id}") { req, ctx in
            let repo = "\(ctx.parameters.get("org") ?? "")/\(ctx.parameters.get("repo") ?? "")"
            guard req.headers[.authorization] == "Bearer \(issuedToken)" else { return unauthorized(repo: repo, port: tokenPort.inner.withLock { $0 }) }
            let buf = try await req.body.collect(upTo: 16 * 1024 * 1024)
            let id = ctx.parameters.get("id") ?? ""
            _ = await state.appendUpload(id: id, chunk: Data(buf.readableBytesView))
            return Response(status: .accepted, headers: [.location: "/v2/\(repo)/blobs/uploads/\(id)"])
        }
        router.put("/v2/{org}/{repo}/blobs/uploads/{id}") { req, ctx in
            let repo = "\(ctx.parameters.get("org") ?? "")/\(ctx.parameters.get("repo") ?? "")"
            guard req.headers[.authorization] == "Bearer \(issuedToken)" else { return unauthorized(repo: repo, port: tokenPort.inner.withLock { $0 }) }
            let digest = req.uri.queryParameters.get("digest") ?? ""
            let id = ctx.parameters.get("id") ?? ""
            guard await state.finishUpload(id: id, digest: digest) else { return Response(status: .badRequest) }
            return Response(status: .created)
        }
    }

    private static func addManifestRoutes(to router: Router<BasicRequestContext>, state: MockRegistryState, tokenPort: AtomicIntBox) {
        router.put("/v2/{org}/{repo}/manifests/{ref}") { req, ctx in
            let repo = "\(ctx.parameters.get("org") ?? "")/\(ctx.parameters.get("repo") ?? "")"
            guard req.headers[.authorization] == "Bearer \(issuedToken)" else { return unauthorized(repo: repo, port: tokenPort.inner.withLock { $0 }) }
            let reference = ctx.parameters.get("ref") ?? "latest"
            let buf = try await req.body.collect(upTo: 2 * 1024 * 1024)
            let media = req.headers[.contentType] ?? OCIMediaType.ociImageManifest
            let digest = await state.putManifest(repo: repo, reference: reference, data: Data(buf.readableBytesView), mediaType: media)
            var headers = HTTPFields()
            if let dcd = HTTPField.Name("Docker-Content-Digest") { headers[dcd] = digest }
            return Response(status: .created, headers: headers)
        }
        router.get("/v2/{org}/{repo}/manifests/{ref}") { req, ctx in
            let repo = "\(ctx.parameters.get("org") ?? "")/\(ctx.parameters.get("repo") ?? "")"
            guard req.headers[.authorization] == "Bearer \(issuedToken)" else { return unauthorized(repo: repo, port: tokenPort.inner.withLock { $0 }) }
            let reference = ctx.parameters.get("ref") ?? "latest"
            guard let stored = await state.getManifest(repo: repo, reference: reference) else { return Response(status: .notFound) }
            var headers: HTTPFields = [.contentType: stored.mediaType]
            if let dcd = HTTPField.Name("Docker-Content-Digest") { headers[dcd] = stored.digest }
            return Response(status: .ok, headers: headers, body: ResponseBody(byteBuffer: ByteBuffer(bytes: stored.data)))
        }
        router.delete("/v2/{org}/{repo}/manifests/{ref}") { req, ctx in
            let repo = "\(ctx.parameters.get("org") ?? "")/\(ctx.parameters.get("repo") ?? "")"
            guard req.headers[.authorization] == "Bearer \(issuedToken)" else { return unauthorized(repo: repo, port: tokenPort.inner.withLock { $0 }) }
            let reference = ctx.parameters.get("ref") ?? "latest"
            return Response(status: (await state.deleteManifest(repo: repo, reference: reference)) ? .accepted : .notFound)
        }
    }

    private static func addTagAndReferrerRoutes(to router: Router<BasicRequestContext>, state: MockRegistryState, tokenPort: AtomicIntBox) {
        router.get("/v2/{org}/{repo}/tags/list") { req, ctx in
            let repo = "\(ctx.parameters.get("org") ?? "")/\(ctx.parameters.get("repo") ?? "")"
            guard req.headers[.authorization] == "Bearer \(issuedToken)" else { return unauthorized(repo: repo, port: tokenPort.inner.withLock { $0 }) }
            struct TagsEnvelope: Encodable { var name: String; var tags: [String] }
            let data = (try? JSONEncoder().encode(TagsEnvelope(name: repo, tags: await state.tags(for: repo)))) ?? Data()
            return Response(status: .ok, headers: [.contentType: "application/json"], body: ResponseBody(byteBuffer: ByteBuffer(bytes: data)))
        }
        router.get("/v2/{org}/{repo}/referrers/{digest}") { req, ctx in
            let repo = "\(ctx.parameters.get("org") ?? "")/\(ctx.parameters.get("repo") ?? "")"
            guard req.headers[.authorization] == "Bearer \(issuedToken)" else { return unauthorized(repo: repo, port: tokenPort.inner.withLock { $0 }) }
            let digest = ctx.parameters.get("digest") ?? ""
            let data = (try? JSONEncoder().encode(OCIIndex(manifests: await state.referrers["\(repo)|\(digest)"] ?? []))) ?? Data()
            return Response(status: .ok, headers: [.contentType: OCIMediaType.ociImageIndex], body: ResponseBody(byteBuffer: ByteBuffer(bytes: data)))
        }
    }
}

@Suite("HFContainerRegistryClient OCI v2 + Xet + Hub API + Redirect Auth Stripping (#1122)")
struct HFContainerRegistryTests {
    @Test("Rejects non-HTTPS challenge realms outside loopback and parses complex Bearer headers")
    func authChallengeValidation() async throws {
        let parsed = WWWAuthenticateChallenge.parse(#"Bearer realm="https://huggingface.co/v2/auth",service="cr.hf.co",scope="repository:org/m:pull""#)
        #expect(parsed?.scheme == "Bearer")
        #expect(parsed?.realm == "https://huggingface.co/v2/auth")
        #expect(parsed?.service == "cr.hf.co")

        let insecure = WWWAuthenticateChallenge.parse(#"Bearer realm="http://evil.example/token",service="cr.hf.co""#)
        let auth = HFContainerAuth(explicitToken: "hf_secret")
        await #expect(throws: ContainerRegistryError.self) {
            _ = try await auth.tokenForChallenge(#require(insecure), repository: "org/m", actions: "pull")
        }
        let redacted = HFContainerAuth.redactedHeaders(["Authorization": "Bearer secret", "Accept": "application/json"])
        #expect(redacted["Authorization"] == "[REDACTED]" && redacted["Accept"] == "application/json")
    }

    @Test("End-to-end chunked ModelPack push, inspect with referrers, CDN redirect auth-strip, Xet vs preserveDigests, and mismatch refusal")
    func registryEndToEnd() async throws {
        let state = MockRegistryState()
        let portHolder = AtomicIntBox()
        let tmp = FileManager.default.temporaryDirectory.appending(path: "basalt-reg-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let src = try makeTinySourceDirectory(in: tmp)

        try await Application(router: MockOCIRouter.makeCDNRouter(state: state), server: BasaltHTTPServer.http1()).test(.live) { cdn in
            let cdnPort = try #require(cdn.port)
            await state.setCDN(url: "http://localhost:\(cdnPort)", redirect: false)
            let regRouter = MockOCIRouter.makeRegistryRouter(state: state, tokenPort: portHolder)
            try await Application(router: regRouter, server: BasaltHTTPServer.http1()).test(.live) { reg in
                let regPort = try #require(reg.port)
                portHolder.inner.withLock { $0 = regPort }
                let baseURL = try #require(URL(string: "http://localhost:\(regPort)"))
                let client = HFContainerRegistryClient(
                    token: MockOCIRouter.expectedHFToken, hubBaseURL: baseURL, registryBaseURLOverride: baseURL
                )
                try await verifyPushInspectAndCDN(client: client, state: state, src: src, tmp: tmp)
                try await verifyXetPreserveAndCorrupt(client: client, state: state, src: src, tmp: tmp)
            }
        }
    }

    private func makeTinySourceDirectory(in tmp: URL) throws -> URL {
        let src = tmp.appending(path: "src")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        let model = try TinyModel.make(.qwen3Small)
        eval(model as Module)
        let flat = Dictionary(uniqueKeysWithValues: (model as Module).parameters().flattened())
        try MLX.save(arrays: flat, metadata: ["format": "mlx"], url: src.appending(path: "model.safetensors"))
        try Data(TinyModel.Family.qwen3Small.config.utf8).write(to: src.appending(path: "config.json"))
        try Data(repeating: 0x42, count: 140_000).write(to: src.appending(path: "vocab.bin"))
        return src
    }

    private func verifyPushInspectAndCDN(
        client: HFContainerRegistryClient,
        state: MockRegistryState,
        src: URL,
        tmp: URL
    ) async throws {
        let repos = try await client.listContainers(org: "tiny")
        #expect(repos.map(\.id) == ["tiny/qwen"])

        let ref = try ContainerImageRef.parse("cr.hf.co/tiny/tiny-model:v1")
        let pushOpts = ContainerTransferOptions(preserveDigests: false, hubRoot: tmp.appending(path: "hub"))
        var optsWithChunk = pushOpts
        optsWithChunk.chunkSizeBytes = 64 * 1024
        let pushed = try await ContainerTransferService.push(
            client: client, sourceDirectory: src, to: ref, privateRepo: true, options: optsWithChunk
        )
        #expect(pushed.isModelPack && pushed.layerCount == 2)
        #expect(await state.chunkPatchCount >= 2)

        let sbomDesc = OCIDescriptor(
            mediaType: OCIMediaType.ociImageManifest,
            digest: "sha256:" + String(repeating: "d", count: 64),
            size: 128,
            artifactType: OCIMediaType.spdxJSON
        )
        await state.addReferrer(repo: ref.repository, subjectDigest: pushed.digest, descriptor: sbomDesc)
        let inspection = try await client.inspect(ref)
        #expect(inspection.isModelPack && inspection.referrers.count == 1 && inspection.tags == ["v1"])

        await state.setCDN(url: await state.cdnBaseURL, redirect: true)
        let pulled = try await ContainerTransferService.pull(
            client: client, ref: ref, destination: tmp.appending(path: "pulled"), options: optsWithChunk
        )
        #expect(pulled.verified && pulled.transferPaths.allSatisfy { $0 == .ociV2 })
        #expect(await state.cdnReceivedAuthHeader == nil)
    }

    private func verifyXetPreserveAndCorrupt(
        client: HFContainerRegistryClient,
        state: MockRegistryState,
        src: URL,
        tmp: URL
    ) async throws {
        await state.setCDN(url: nil, redirect: false)
        let ref = try ContainerImageRef.parse("cr.hf.co/tiny/tiny-model:v1")
        let inspection = try await client.inspect(ref)
        let firstDigest = try #require(inspection.layers.first?.digest)
        await state.setXetAdvertise(firstDigest)
        let xetHits = AtomicIntBox()
        let xetBackend = ContainerTransferBackend { _, _, _, destURL in
            xetHits.inner.withLock { $0 += 1 }
            if let raw = await state.blobs[firstDigest] { try raw.write(to: destURL) }
        }
        let opts = ContainerTransferOptions(preserveDigests: false, hubRoot: tmp.appending(path: "hub"))
        let xetPulled = try await ContainerTransferService.pull(
            client: client, ref: ref, destination: tmp.appending(path: "pulled-xet"), options: opts, backend: xetBackend
        )
        #expect(xetHits.inner.withLock { $0 } == 1 && xetPulled.transferPaths.contains(.xetCAS))

        xetHits.inner.withLock { $0 = 0 }
        let strictRef = try ContainerImageRef.parse("cr.hf.co/tiny/tiny-model:strict")
        _ = try await ContainerTransferService.push(
            client: client, sourceDirectory: src, to: strictRef,
            options: ContainerTransferOptions(preserveDigests: true, hubRoot: tmp.appending(path: "hub"))
        )
        let strictPulled = try await ContainerTransferService.pull(
            client: client, ref: strictRef, destination: tmp.appending(path: "pulled-strict"),
            options: ContainerTransferOptions(preserveDigests: true, xetMode: .auto, hubRoot: tmp.appending(path: "hub")),
            backend: xetBackend
        )
        #expect(xetHits.inner.withLock { $0 } == 0 && strictPulled.transferPaths.allSatisfy { $0 == .ociV2 })

        await state.setCorruptBlob(firstDigest)
        await #expect(throws: ContainerRegistryError.self) {
            _ = try await ContainerTransferService.pull(
                client: client, ref: ref, destination: tmp.appending(path: "pulled-corrupt"),
                options: ContainerTransferOptions(xetMode: .off, hubRoot: tmp.appending(path: "hub"))
            )
        }
    }
}
