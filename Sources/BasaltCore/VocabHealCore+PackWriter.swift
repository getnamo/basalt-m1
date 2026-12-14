import Foundation

extension VocabPackWriter {
    static func validateDirectories(source: URL, output: URL) throws(BasaltError) {
        let fm = FileManager.default
        var isSourceDir: ObjCBool = false
        guard fm.fileExists(atPath: source.path, isDirectory: &isSourceDir), isSourceDir.boolValue else {
            throw .modelNotFound(identifier: source.path)
        }
        let sourceCanon = canonicalComponents(source)
        let outputCanon = canonicalComponents(output)
        guard sourceCanon != outputCanon else {
            throw .invalidRequestStructure(details: "output directory must differ from source directory")
        }
        guard !outputCanon.starts(with: sourceCanon), !sourceCanon.starts(with: outputCanon) else {
            throw .invalidRequestStructure(details: "output directory must not overlap or nest inside source directory")
        }
        var isOutDir: ObjCBool = false
        if fm.fileExists(atPath: output.path, isDirectory: &isOutDir) {
            guard isOutDir.boolValue else {
                throw .invalidRequestStructure(details: "output path exists and is not a directory: \(output.path)")
            }
            let existing = (try? fm.contentsOfDirectory(atPath: output.path)) ?? []
            guard existing.isEmpty else {
                throw .invalidRequestStructure(details: "output directory must be empty: \(output.path)")
            }
        }
    }

    private static func canonicalComponents(_ url: URL) -> [String] {
        var existing = url.standardizedFileURL
        var missing: [String] = []
        while !FileManager.default.fileExists(atPath: existing.path), existing.pathComponents.count > 1 {
            missing.insert(existing.lastPathComponent, at: 0)
            existing = existing.deletingLastPathComponent()
        }
        return (existing.resolvingSymlinksInPath().pathComponents + missing).map { $0.lowercased() }
    }

    static func secureDirectoryPermissions(_ url: URL) throws {
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: url.path)
    }

    static func secureFilePermissions(_ url: URL) throws {
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
    }

    static func secureTreePermissions(at url: URL) throws {
        let values = try url.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
        guard values.isSymbolicLink != true else { return }
        if values.isDirectory == true {
            try secureDirectoryPermissions(url)
            let children = try FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: nil)
            for child in children { try secureTreePermissions(at: child) }
        } else {
            try secureFilePermissions(url)
        }
    }

    static func uniqueOldNameMap(_ renames: [VocabResolvedRename]) -> [String: String] {
        var map: [String: String] = [:]
        var duplicates: Set<String> = []
        for entry in renames {
            guard let old = entry.oldName, !old.isEmpty else { continue }
            if map[old] != nil {
                duplicates.insert(old)
            } else {
                map[old] = entry.newName
            }
        }
        for duplicate in duplicates { map.removeValue(forKey: duplicate) }
        return map
    }
}

enum VocabPackWriter {
    static func write(
        source: URL,
        output: URL,
        patches: [VocabShardPatch],
        renames: [VocabResolvedRename]
    ) throws(BasaltError) {
        do {
            try FileManager.default.createDirectory(
                at: output,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            try secureDirectoryPermissions(output)
        } catch {
            throw .weightsCorrupted(path: output.path, reason: "cannot create output directory: \(error.localizedDescription)")
        }

        var patchesByName: [String: [VocabShardPatch]] = [:]
        for patch in patches {
            patchesByName[patch.shardURL.lastPathComponent, default: []].append(patch)
        }
        let rewrittenJSON = try buildRenamedTokenizerFiles(in: source, renames: renames)
        let touchedNames = Set(patchesByName.keys).union(rewrittenJSON.keys)

        let entries: [URL]
        do {
            entries = try FileManager.default.contentsOfDirectory(at: source, includingPropertiesForKeys: [.isDirectoryKey], options: [])
        } catch {
            throw .weightsCorrupted(path: source.path, reason: "cannot list source directory: \(error.localizedDescription)")
        }
        for entry in entries {
            let name = entry.lastPathComponent
            if touchedNames.contains(name) { continue }
            if isStaleSidecar(name, touched: touchedNames) { continue }
            try linkOrCopyItem(from: entry, to: output.appendingPathComponent(name))
        }
        for (shardName, shardPatches) in patchesByName.sorted(by: { $0.key < $1.key }) {
            let srcShard = source.appendingPathComponent(shardName)
            let dstShard = output.appendingPathComponent(shardName)
            try rewriteShardAtomically(from: srcShard, to: dstShard, patches: shardPatches)
        }
        for (fileName, data) in rewrittenJSON.sorted(by: { $0.key < $1.key }) {
            try writeFileAtomically(data, to: output.appendingPathComponent(fileName))
        }
    }

    private static func isStaleSidecar(_ name: String, touched: Set<String>) -> Bool {
        guard name.hasPrefix("."), name.hasSuffix(".sha256") else { return false }
        let inner = String(name.dropFirst().dropLast(".sha256".count))
        return touched.contains(inner)
    }

    private static func linkOrCopyItem(from src: URL, to dst: URL) throws(BasaltError) {
        let resolved = src.resolvingSymlinksInPath()
        let fm = FileManager.default
        let temp = dst.deletingLastPathComponent().appendingPathComponent(".\(dst.lastPathComponent).tmp.\(UUID().uuidString)")
        defer { try? fm.removeItem(at: temp) }
        do {
            try fm.copyItem(at: resolved, to: temp)
            try secureTreePermissions(at: temp)
            try moveAtomically(from: temp, to: dst)
        } catch {
            throw .weightsCorrupted(path: dst.path, reason: "cannot copy '\(src.lastPathComponent)': \(error.localizedDescription)")
        }
    }

    private static func rewriteShardAtomically(from src: URL, to dst: URL, patches: [VocabShardPatch]) throws(BasaltError) {
        let resolved = src.resolvingSymlinksInPath()
        let temp = dst.deletingLastPathComponent().appendingPathComponent(".\(dst.lastPathComponent).tmp.\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: temp) }
        do {
            guard FileManager.default.createFile(atPath: temp.path, contents: nil, attributes: [.posixPermissions: 0o600]) else {
                throw CocoaError(.fileWriteUnknown)
            }
            let inHandle = try FileHandle(forReadingFrom: resolved)
            defer { try? inHandle.close() }
            let outHandle = try FileHandle(forWritingTo: temp)
            defer { try? outHandle.close() }
            while let chunk = try inHandle.read(upToCount: 1_048_576), !chunk.isEmpty {
                try outHandle.write(contentsOf: chunk)
            }
            for patch in patches {
                try outHandle.seek(toOffset: UInt64(patch.offset))
                try outHandle.write(contentsOf: patch.bytes)
            }
            try outHandle.close()
            try moveAtomically(from: temp, to: dst)
        } catch {
            throw .weightsCorrupted(path: dst.path, reason: "cannot rewrite shard '\(dst.lastPathComponent)': \(error.localizedDescription)")
        }
    }

    private static func writeFileAtomically(_ data: Data, to dst: URL) throws(BasaltError) {
        let temp = dst.deletingLastPathComponent().appendingPathComponent(".\(dst.lastPathComponent).tmp.\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: temp) }
        do {
            guard FileManager.default.createFile(atPath: temp.path, contents: data, attributes: [.posixPermissions: 0o600]) else {
                throw CocoaError(.fileWriteUnknown)
            }
            try moveAtomically(from: temp, to: dst)
        } catch {
            throw .weightsCorrupted(path: dst.path, reason: "cannot write '\(dst.lastPathComponent)': \(error.localizedDescription)")
        }
    }

    private static func moveAtomically(from temp: URL, to dst: URL) throws {
        let fm = FileManager.default
        if fm.fileExists(atPath: dst.path) {
            _ = try fm.replaceItemAt(dst, withItemAt: temp)
        } else {
            try fm.moveItem(at: temp, to: dst)
        }
    }

    private static func buildRenamedTokenizerFiles(
        in source: URL,
        renames: [VocabResolvedRename]
    ) throws(BasaltError) -> [String: Data] {
        guard !renames.isEmpty else { return [:] }
        var output: [String: Data] = [:]
        let byID = Dictionary(uniqueKeysWithValues: renames.map { ($0.tokenId, $0) })
        let byOld = uniqueOldNameMap(renames)

        if var tokJSON = try VocabAuditMetadata.readOptionalJSON(source.appendingPathComponent("tokenizer.json")) {
            applyRenamesToTokenizerJSON(&tokJSON, byID: byID)
            output["tokenizer.json"] = try serializeJSON(tokJSON, name: "tokenizer.json")
        }
        if var cfgJSON = try VocabAuditMetadata.readOptionalJSON(source.appendingPathComponent("tokenizer_config.json")) {
            applyRenamesToTokenizerConfig(&cfgJSON, byID: byID, byOld: byOld)
            output["tokenizer_config.json"] = try serializeJSON(cfgJSON, name: "tokenizer_config.json")
        }
        return output
    }

    private static func applyRenamesToTokenizerJSON(_ json: inout [String: Any], byID: [Int: VocabResolvedRename]) {
        if var added = json["added_tokens"] as? [[String: Any]] {
            for idx in 0 ..< added.count {
                guard let id = VocabAuditMetadata.strictInt(added[idx]["id"]), let rename = byID[id] else { continue }
                added[idx]["content"] = rename.newName
            }
            json["added_tokens"] = added
        }
        if var model = json["model"] as? [String: Any] {
            if var vocab = model["vocab"] as? [String: Any] {
                for rename in byID.values {
                    if let old = rename.oldName, VocabAuditMetadata.strictInt(vocab[old]) == rename.tokenId {
                        vocab.removeValue(forKey: old)
                        vocab[rename.newName] = rename.tokenId
                    }
                }
                model["vocab"] = vocab
            } else if var vocabList = model["vocab"] as? [[Any]] {
                for rename in byID.values where rename.tokenId < vocabList.count && !vocabList[rename.tokenId].isEmpty {
                    vocabList[rename.tokenId][0] = rename.newName
                }
                model["vocab"] = vocabList
            }
            json["model"] = model
        }
    }

    private static func applyRenamesToTokenizerConfig(
        _ json: inout [String: Any],
        byID: [Int: VocabResolvedRename],
        byOld: [String: String]
    ) {
        if var decoder = json["added_tokens_decoder"] as? [String: Any] {
            for rename in byID.values {
                let key = "\(rename.tokenId)"
                if var entry = decoder[key] as? [String: Any] {
                    entry["content"] = rename.newName
                    decoder[key] = entry
                }
            }
            json["added_tokens_decoder"] = decoder
        }
        if var additional = json["additional_special_tokens"] as? [Any] {
            for idx in 0 ..< additional.count {
                if let str = additional[idx] as? String, let replacement = byOld[str] {
                    additional[idx] = replacement
                } else if var obj = additional[idx] as? [String: Any],
                          let content = obj["content"] as? String,
                          let replacement = byOld[content] {
                    obj["content"] = replacement
                    additional[idx] = obj
                }
            }
            json["additional_special_tokens"] = additional
        }
    }

    private static func serializeJSON(_ object: [String: Any], name: String) throws(BasaltError) -> Data {
        do {
            return try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
        } catch {
            throw .modelConfigurationInvalid(path: name, reason: "cannot encode updated \(name)")
        }
    }
}
