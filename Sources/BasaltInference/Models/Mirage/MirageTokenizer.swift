import BasaltCore
import Foundation
import MLXLMCommon

package struct MirageCactTokenizer: MLXLMCommon.Tokenizer, Sendable {
    struct Header: Sendable {
        let padId: Int
        let eosId: Int
        let bosId: Int
        let unkId: Int
        let addDummyPrefix: Bool
        let byteFallback: Bool
    }

    static let cactMagic: UInt32 = 0x05E12A84
    static let cactHeaderBytes = 49 * 4
    static let cactRecordBytes = 44
    static let rawDType: UInt8 = 4
    static let metaSpace = "\u{2581}"

    static let typeNormal: UInt8 = 0
    static let typeUnknown: UInt8 = 1
    static let typeControl: UInt8 = 2
    static let typeUserDefined: UInt8 = 3
    static let typeByte: UInt8 = 4

    let pieces: [String]
    let scores: [Float]
    let types: [UInt8]
    let header: Header
    let vocabSize: Int

    private let pieceToId: [String: Int]
    private let byteToId: [UInt8: Int]
    private let markers: [String]

    init(pieces: [String], scores: [Float], types: [UInt8], header: Header, vocabSize: Int? = nil) {
        self.pieces = pieces
        self.scores = scores
        self.types = types
        self.header = header
        self.vocabSize = max(pieces.count, vocabSize ?? pieces.count)
        var p2id: [String: Int] = [:]
        p2id.reserveCapacity(pieces.count)
        var b2id: [UInt8: Int] = [:]
        var userMarkers: [String] = []
        for (idx, piece) in pieces.enumerated() {
            p2id[piece] = idx
            guard idx < types.count else { continue }
            if types[idx] == Self.typeByte, let byte = Self.parseByteToken(piece) {
                b2id[byte] = idx
            } else if types[idx] == Self.typeUserDefined, !piece.isEmpty {
                userMarkers.append(piece)
            }
        }
        self.pieceToId = p2id
        self.byteToId = b2id
        self.markers = userMarkers.sorted { $0.count > $1.count }
    }

    package func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        guard !text.isEmpty else {
            return addSpecialTokens ? [header.bosId] : []
        }
        var escaped = text.replacingOccurrences(of: " ", with: Self.metaSpace)
        if header.addDummyPrefix {
            escaped = Self.metaSpace + escaped
        }
        var ids: [Int] = addSpecialTokens ? [header.bosId] : []
        var buffer = ""
        var index = escaped.startIndex
        while index < escaped.endIndex {
            if let marker = matchMarker(in: escaped, at: index), let markerId = pieceToId[marker] {
                if !buffer.isEmpty {
                    ids.append(contentsOf: encodeBPE(buffer))
                    buffer.removeAll(keepingCapacity: true)
                }
                ids.append(markerId)
                index = escaped.index(index, offsetBy: marker.count)
            } else {
                buffer.append(escaped[index])
                index = escaped.index(after: index)
            }
        }
        if !buffer.isEmpty {
            ids.append(contentsOf: encodeBPE(buffer))
        }
        return ids
    }

    package func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        var output = ""
        var byteBuffer: [UInt8] = []
        for id in tokenIds {
            appendDecodedToken(id, skipSpecialTokens: skipSpecialTokens, output: &output, byteBuffer: &byteBuffer)
        }
        flushBytes(&byteBuffer, into: &output)
        if header.addDummyPrefix && output.hasPrefix(" ") {
            output.removeFirst()
        }
        return output
    }

    package func convertTokenToId(_ token: String) -> Int? {
        pieceToId[token]
    }

    package func convertIdToToken(_ id: Int) -> String? {
        guard id >= 0, id < pieces.count else { return nil }
        return pieces[id]
    }

    package var bosToken: String? { convertIdToToken(header.bosId) }
    package var eosToken: String? { convertIdToToken(header.eosId) }
    package var unknownToken: String? { convertIdToToken(header.unkId) }

    package func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        let text = messages.compactMap { $0["content"] as? String }.joined(separator: "\n")
        return encode(text: text, addSpecialTokens: true)
    }
}

private extension MirageCactTokenizer {
    func appendDecodedToken(
        _ id: Int,
        skipSpecialTokens: Bool,
        output: inout String,
        byteBuffer: inout [UInt8]
    ) {
        guard id >= 0, id < pieces.count else {
            if !skipSpecialTokens, id >= pieces.count, id < vocabSize {
                flushBytes(&byteBuffer, into: &output)
                output.append("<slot_\(id - pieces.count)>")
            }
            return
        }
        let type = types[id]
        let piece = pieces[id]
        if type == Self.typeByte, let byte = Self.parseByteToken(piece) {
            byteBuffer.append(byte)
        } else if type == Self.typeControl || type == Self.typeUnknown {
            if !skipSpecialTokens {
                flushBytes(&byteBuffer, into: &output)
                output.append(piece)
            }
        } else if skipSpecialTokens && type == Self.typeUserDefined && piece.hasPrefix("<|") && piece.hasSuffix("|>") {
            return
        } else {
            byteBuffer.append(contentsOf: piece.utf8)
        }
    }

    func flushBytes(_ byteBuffer: inout [UInt8], into output: inout String) {
        guard !byteBuffer.isEmpty else { return }
        output.append(String(decoding: byteBuffer, as: UTF8.self).replacingOccurrences(of: Self.metaSpace, with: " "))
        byteBuffer.removeAll(keepingCapacity: true)
    }

    func matchMarker(in text: String, at index: String.Index) -> String? {
        let slice = text[index...]
        for marker in markers where slice.hasPrefix(marker) {
            return marker
        }
        return nil
    }

    func encodeBPE(_ segment: String) -> [Int] {
        var symbols = segment.map(String.init)
        while symbols.count > 1 {
            guard let mergeIndex = bestMergeIndex(in: symbols) else { break }
            symbols[mergeIndex] += symbols[mergeIndex + 1]
            symbols.remove(at: mergeIndex + 1)
        }
        var ids: [Int] = []
        ids.reserveCapacity(symbols.count)
        for symbol in symbols {
            if let idx = pieceToId[symbol] {
                ids.append(idx)
            } else if header.byteFallback {
                for byte in symbol.utf8 {
                    ids.append(byteToId[byte] ?? header.unkId)
                }
            } else {
                ids.append(header.unkId)
            }
        }
        return ids
    }

    func bestMergeIndex(in symbols: [String]) -> Int? {
        var bestScore: Float?
        var bestIndex: Int?
        for j in 0 ..< (symbols.count - 1) {
            guard let idx = pieceToId[symbols[j] + symbols[j + 1]] else { continue }
            let score = scores[idx]
            if bestScore == nil || score > bestScore! {
                bestScore = score
                bestIndex = j
            }
        }
        return bestIndex
    }

    static func parseByteToken(_ piece: String) -> UInt8? {
        guard piece.count == 6, piece.hasPrefix("<0x"), piece.hasSuffix(">") else { return nil }
        let start = piece.index(piece.startIndex, offsetBy: 3)
        let end = piece.index(start, offsetBy: 2)
        return UInt8(piece[start ..< end], radix: 16)
    }
}

extension MirageCactTokenizer {
    package static func loadFromCact(at url: URL, vocabSize: Int? = nil) throws(BasaltError) -> MirageCactTokenizer {
        let data: Data
        do {
            data = try Data(contentsOf: url.resolvingSymlinksInPath(), options: [.mappedIfSafe])
        } catch {
            throw .weightsCorrupted(path: url.path, reason: "failed to read .cact archive: \(error.localizedDescription)")
        }
        let blob = try extractTokenizerBlob(from: data, path: url.path)
        return try parse(blob: blob, vocabSize: vocabSize, path: url.path)
    }

    static func extractTokenizerBlob(from data: Data, path: String) throws(BasaltError) -> Data {
        var reader = CactBinaryReader(data: data, path: path)
        let magic = try reader.readUInt32LE()
        guard magic == cactMagic else {
            throw .weightsCorrupted(path: path, reason: "invalid .cact magic 0x\(String(magic, radix: 16))")
        }
        let tensorCount = Int(try reader.readUInt32LE())
        let codebookCount = Int(try reader.readUInt32LE())
        let directoryStart = cactHeaderBytes + codebookCount * 4
        let dirMul = tensorCount.multipliedReportingOverflow(by: cactRecordBytes)
        guard directoryStart >= cactHeaderBytes, !dirMul.overflow, directoryStart + dirMul.partialValue <= data.count else {
            throw .weightsCorrupted(path: path, reason: "truncated .cact tensor directory")
        }
        reader.offset = directoryStart
        for _ in 0 ..< tensorCount {
            let dtype = try reader.readUInt8()
            try reader.skip(19)
            let offset = try reader.readUInt64LE()
            let nbytes = try reader.readUInt64LE()
            try reader.skip(8)
            if dtype == rawDType {
                guard offset <= UInt64(data.count), nbytes <= UInt64(data.count) - offset else {
                    throw .weightsCorrupted(path: path, reason: "truncated .cact RAW tokenizer blob")
                }
                let start = Int(offset)
                return data.subdata(in: start ..< (start + Int(nbytes)))
            }
        }
        throw .weightsCorrupted(path: path, reason: ".cact archive contains no RAW tokenizer blob")
    }

    static func parse(blob: Data, vocabSize: Int? = nil, path: String = "mirage.cact") throws(BasaltError) -> MirageCactTokenizer {
        var reader = CactBinaryReader(data: blob, path: path)
        let count = Int(try reader.readUInt32LE())
        let padId = Int(try reader.readUInt32LE())
        let eosId = Int(try reader.readUInt32LE())
        let bosId = Int(try reader.readUInt32LE())
        let unkId = Int(try reader.readUInt32LE())
        let addDummy = try reader.readUInt8() != 0
        let byteFb = try reader.readUInt8() != 0
        try reader.skip(2)
        guard count > 0, count <= 1_000_000 else {
            throw .weightsCorrupted(path: path, reason: "invalid .cact tokenizer piece count \(count)")
        }
        var pieces: [String] = []
        var scores: [Float] = []
        var types: [UInt8] = []
        pieces.reserveCapacity(count)
        scores.reserveCapacity(count)
        types.reserveCapacity(count)
        for _ in 0 ..< count {
            let score = try reader.readFloatLE()
            let type = try reader.readUInt8()
            let length = Int(try reader.readUInt16LE())
            let bytes = try reader.readBytes(length)
            pieces.append(String(decoding: bytes, as: UTF8.self))
            scores.append(score)
            types.append(type)
        }
        let header = Header(
            padId: padId, eosId: eosId, bosId: bosId, unkId: unkId,
            addDummyPrefix: addDummy, byteFallback: byteFb
        )
        return MirageCactTokenizer(pieces: pieces, scores: scores, types: types, header: header, vocabSize: vocabSize)
    }
}

private struct CactBinaryReader {
    let data: Data
    let path: String
    var offset: Int = 0

    mutating func skip(_ count: Int) throws(BasaltError) {
        guard count >= 0, offset + count <= data.count else {
            throw .weightsCorrupted(path: path, reason: "unexpected EOF skipping \(count) bytes at offset \(offset)")
        }
        offset += count
    }

    mutating func readUInt8() throws(BasaltError) -> UInt8 {
        guard offset < data.count else {
            throw .weightsCorrupted(path: path, reason: "unexpected EOF reading UInt8 at offset \(offset)")
        }
        let value = data[offset]
        offset += 1
        return value
    }

    mutating func readUInt16LE() throws(BasaltError) -> UInt16 {
        guard offset + 2 <= data.count else {
            throw .weightsCorrupted(path: path, reason: "unexpected EOF reading UInt16 at offset \(offset)")
        }
        let value = UInt16(data[offset]) | (UInt16(data[offset + 1]) << 8)
        offset += 2
        return value
    }

    mutating func readUInt32LE() throws(BasaltError) -> UInt32 {
        guard offset + 4 <= data.count else {
            throw .weightsCorrupted(path: path, reason: "unexpected EOF reading UInt32 at offset \(offset)")
        }
        var value: UInt32 = 0
        for shift in 0 ..< 4 {
            value |= UInt32(data[offset + shift]) << (shift * 8)
        }
        offset += 4
        return value
    }

    mutating func readUInt64LE() throws(BasaltError) -> UInt64 {
        guard offset + 8 <= data.count else {
            throw .weightsCorrupted(path: path, reason: "unexpected EOF reading UInt64 at offset \(offset)")
        }
        var value: UInt64 = 0
        for shift in 0 ..< 8 {
            value |= UInt64(data[offset + shift]) << (shift * 8)
        }
        offset += 8
        return value
    }

    mutating func readFloatLE() throws(BasaltError) -> Float {
        Float(bitPattern: try readUInt32LE())
    }

    mutating func readBytes(_ count: Int) throws(BasaltError) -> Data {
        guard count >= 0, offset + count <= data.count else {
            throw .weightsCorrupted(path: path, reason: "unexpected EOF reading \(count) bytes at offset \(offset)")
        }
        let slice = data.subdata(in: offset ..< (offset + count))
        offset += count
        return slice
    }
}
