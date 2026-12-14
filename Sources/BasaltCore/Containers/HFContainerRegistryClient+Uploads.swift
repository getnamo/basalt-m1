import CryptoKit
import Foundation

extension HFContainerRegistryClient {
    private struct ChunkUploadState {
        var uploadURL: URL
        var baseURL: URL
        var ref: ContainerImageRef
        var bearerToken: String?
        var chunkSize: Int
    }

    public func blobExists(for ref: ContainerImageRef, digest: String) async throws -> Bool {
        let base = try registryBaseURL(for: ref)
        let url = base.appending(path: "v2/\(ref.repository)/blobs/\(digest)")
        var request = URLRequest(url: url)
        request.httpMethod = "HEAD"
        let (_, response, _) = try await performOCIRequest(request, ref: ref, actions: "pull")
        return (200..<300).contains(response.statusCode)
    }

    public func uploadBlob(
        _ data: Data,
        digest: String,
        to ref: ContainerImageRef,
        chunkSize: Int = 4 * 1024 * 1024,
        onProgress: TransferByteProgress? = nil
    ) async throws {
        let actual = ContainerArchiveCompression.sha256Digest(of: data)
        guard actual == digest else {
            throw ContainerRegistryError.digestMismatch(expected: digest, actual: actual)
        }
        if try await blobExists(for: ref, digest: digest) {
            onProgress?(Int64(data.count), Int64(data.count))
            return
        }
        let base = try registryBaseURL(for: ref)
        let startURL = base.appending(path: "v2/\(ref.repository)/blobs/uploads/")
        var startReq = URLRequest(url: startURL)
        startReq.httpMethod = "POST"
        let (_, startResp, initialToken) = try await performOCIRequest(startReq, ref: ref, actions: "pull,push")
        if startResp.statusCode == 201 {
            onProgress?(Int64(data.count), Int64(data.count))
            return
        }
        guard startResp.statusCode == 202,
              let locationHeader = startResp.value(forHTTPHeaderField: "Location"),
              let uploadURL = resolveLocation(locationHeader, relativeTo: base) else {
            throw ContainerRegistryError.httpError(status: startResp.statusCode, detail: "POST \(startURL.path)")
        }
        let state = ChunkUploadState(
            uploadURL: uploadURL, baseURL: base, ref: ref, bearerToken: initialToken, chunkSize: max(64 * 1024, chunkSize)
        )
        try await uploadChunks(data, digest: digest, state: state, onProgress: onProgress)
    }

    private func uploadChunks(
        _ data: Data,
        digest: String,
        state initialState: ChunkUploadState,
        onProgress: TransferByteProgress?
    ) async throws {
        let total = Int64(data.count)
        var state = initialState
        var offset = 0
        while offset < data.count {
            let end = min(data.count, offset + state.chunkSize)
            let chunk = Data(data[offset..<end])
            var patchReq = URLRequest(url: state.uploadURL)
            patchReq.httpMethod = "PATCH"
            patchReq.httpBody = chunk
            patchReq.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
            patchReq.setValue("\(offset)-\(end - 1)", forHTTPHeaderField: "Content-Range")
            patchReq.setValue("\(chunk.count)", forHTTPHeaderField: "Content-Length")
            let (_, patchResp, nextToken) = try await performOCIRequest(
                patchReq, ref: state.ref, actions: "pull,push", bearerToken: state.bearerToken
            )
            state.bearerToken = nextToken ?? state.bearerToken
            guard (200..<300).contains(patchResp.statusCode) else {
                throw ContainerRegistryError.httpError(status: patchResp.statusCode, detail: "PATCH \(state.uploadURL.path)")
            }
            if let nextLoc = patchResp.value(forHTTPHeaderField: "Location"),
               let resolved = resolveLocation(nextLoc, relativeTo: state.baseURL) {
                state.uploadURL = resolved
            }
            offset = end
            onProgress?(Int64(offset), total)
        }
        try await finalizeUpload(at: state.uploadURL, digest: digest, ref: state.ref, bearerToken: state.bearerToken)
    }

    private func finalizeUpload(at uploadURL: URL, digest: String, ref: ContainerImageRef, bearerToken: String?) async throws {
        var components = URLComponents(url: uploadURL, resolvingAgainstBaseURL: false)
        var items = components?.queryItems ?? []
        items.append(URLQueryItem(name: "digest", value: digest))
        components?.queryItems = items
        guard let commitURL = components?.url else {
            throw ContainerRegistryError.invalidResponse("Malformed upload finalize URL")
        }
        var putReq = URLRequest(url: commitURL)
        putReq.httpMethod = "PUT"
        putReq.setValue("0", forHTTPHeaderField: "Content-Length")
        let (_, resp, _) = try await performOCIRequest(putReq, ref: ref, actions: "pull,push", bearerToken: bearerToken)
        guard resp.statusCode == 201 || resp.statusCode == 202 || resp.statusCode == 200 else {
            throw ContainerRegistryError.httpError(status: resp.statusCode, detail: "PUT \(commitURL.path)")
        }
    }

    private func resolveLocation(_ location: String, relativeTo base: URL) -> URL? {
        if let full = URL(string: location), full.scheme != nil {
            return full
        }
        return URL(string: location, relativeTo: base)?.absoluteURL
    }
}
