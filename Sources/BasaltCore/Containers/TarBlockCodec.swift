import Foundation

enum TarBlockCodec {
    static let blockSize = 512

    struct ParsedHeader {
        var name: String
        var linkName: String
        var size: Int
        var typeFlag: UInt8
    }

    static func parseHeader(_ block: Data.SubSequence, pax: [String: String]) throws(ContainerArchiveError) -> ParsedHeader {
        let bytes = [UInt8](block)
        let recordedChecksum = try parseOctal(bytes[148..<156])
        var sum = 0
        for idx in 0..<blockSize {
            sum += (148..<156).contains(idx) ? 0x20 : Int(bytes[idx])
        }
        guard sum == recordedChecksum else {
            throw .invalidArchive("Invalid tar header checksum")
        }
        let rawName = parseCString(bytes[0..<100])
        let prefix = parseCString(bytes[345..<500])
        let baseName = prefix.isEmpty ? rawName : "\(prefix)/\(rawName)"
        let name = pax["path"] ?? baseName
        let linkName = pax["linkpath"] ?? parseCString(bytes[157..<257])
        let size: Int
        if let paxSize = pax["size"].flatMap(Int.init) {
            size = paxSize
        } else {
            size = try parseSize(bytes[124..<136])
        }
        return ParsedHeader(name: name, linkName: linkName, size: size, typeFlag: bytes[156])
    }

    static func appendEntry(name: String, mode: UInt32, data: Data, isDir: Bool, to archive: inout Data) throws(ContainerArchiveError) {
        let (prefix, shortName) = try splitUstarName(name)
        var header = [UInt8](repeating: 0, count: blockSize)
        writeBytes(shortName, into: &header, offset: 0, maxLength: 100)
        writeOctal(Int(mode & 0o7777), into: &header, offset: 100, width: 8)
        writeOctal(0, into: &header, offset: 108, width: 8)
        writeOctal(0, into: &header, offset: 116, width: 8)
        writeOctal(data.count, into: &header, offset: 124, width: 12)
        writeOctal(0, into: &header, offset: 136, width: 12)
        for i in 148..<156 { header[i] = 0x20 }
        header[156] = isDir ? 0x35 : 0x30
        writeBytes("ustar\0", into: &header, offset: 257, maxLength: 6)
        writeBytes("00", into: &header, offset: 263, maxLength: 2)
        if !prefix.isEmpty {
            writeBytes(prefix, into: &header, offset: 345, maxLength: 155)
        }
        let checksum = header.reduce(0) { $0 + Int($1) }
        writeOctal(checksum, into: &header, offset: 148, width: 7)
        header[155] = 0x20
        archive.append(contentsOf: header)
        if !data.isEmpty {
            archive.append(data)
            let rem = data.count % blockSize
            if rem != 0 { archive.append(Data(repeating: 0, count: blockSize - rem)) }
        }
    }

    static func parsePAX(_ data: Data.SubSequence) -> [String: String] {
        guard let text = String(data: data, encoding: .utf8) else { return [:] }
        var result: [String: String] = [:]
        for line in text.split(separator: "\n") {
            guard let space = line.firstIndex(of: " "),
                  let eq = line[space...].firstIndex(of: "=") else { continue }
            let key = String(line[line.index(after: space)..<eq])
            let val = String(line[line.index(after: eq)...])
            result[key] = val
        }
        return result
    }

    private static func splitUstarName(_ name: String) throws(ContainerArchiveError) -> (String, String) {
        let utf8Count = name.utf8.count
        if utf8Count <= 100 { return ("", name) }
        guard utf8Count <= 256 else { throw .invalidArchive("Path exceeds ustar 255-byte limit: \(name)") }
        let parts = name.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
        for cut in (1..<parts.count).reversed() {
            let prefix = parts[..<cut].joined(separator: "/")
            let suffix = parts[cut...].joined(separator: "/")
            if prefix.utf8.count <= 155, suffix.utf8.count <= 100 {
                return (prefix, suffix)
            }
        }
        throw .invalidArchive("Cannot split path for ustar header: \(name)")
    }

    private static func parseCString(_ bytes: ArraySlice<UInt8>) -> String {
        let end = bytes.firstIndex(of: 0) ?? bytes.endIndex
        return String(decoding: bytes[..<end], as: UTF8.self)
    }

    private static func parseOctal(_ bytes: ArraySlice<UInt8>) throws(ContainerArchiveError) -> Int {
        let str = parseCString(bytes).trimmingCharacters(in: CharacterSet(charactersIn: " \0"))
        if str.isEmpty { return 0 }
        guard let val = Int(str, radix: 8) else { throw .invalidArchive("Malformed octal field '\(str)'") }
        return val
    }

    private static func parseSize(_ bytes: ArraySlice<UInt8>) throws(ContainerArchiveError) -> Int {
        if let first = bytes.first, first & 0x80 != 0 {
            return bytes.dropFirst().reduce(0) { ($0 << 8) | Int($1) }
        }
        return try parseOctal(bytes)
    }

    private static func writeBytes(_ text: String, into buffer: inout [UInt8], offset: Int, maxLength: Int) {
        for (i, byte) in text.utf8.prefix(maxLength).enumerated() { buffer[offset + i] = byte }
    }

    private static func writeOctal(_ value: Int, into buffer: inout [UInt8], offset: Int, width: Int) {
        let digitsWidth = max(1, width - 1)
        let encoded = String(value, radix: 8)
        let padded = String(repeating: "0", count: max(0, digitsWidth - encoded.count)) + encoded.suffix(digitsWidth)
        writeBytes(padded, into: &buffer, offset: offset, maxLength: digitsWidth)
    }
}
