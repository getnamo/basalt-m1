import BasaltEnvs
import Foundation

public enum UCISearchLimit: Sendable, Codable, Equatable {
    case nodes(Int)
    case depth(Int)
    case moveTimeMs(Int)

    public var goCommand: String {
        switch self {
        case .nodes(let n): "go nodes \(max(1, n))"
        case .depth(let d): "go depth \(max(1, d))"
        case .moveTimeMs(let ms): "go movetime \(max(1, ms))"
        }
    }
}

public struct UCIGauntletConfig: Sendable, Codable, Equatable {
    public let engineName: String
    public let isChess960: Bool
    public let limitStrength: Bool
    public let targetElo: Int?
    public let searchLimit: UCISearchLimit

    public init(
        engineName: String = "stockfish",
        isChess960: Bool = false,
        limitStrength: Bool = true,
        targetElo: Int? = 1500,
        searchLimit: UCISearchLimit = .moveTimeMs(50)
    ) {
        self.engineName = engineName
        self.isChess960 = isChess960
        self.limitStrength = limitStrength
        self.targetElo = targetElo
        self.searchLimit = searchLimit
    }
}

public struct UCIInfoLine: Sendable, Equatable {
    public let depth: Int?
    public let scoreCp: Int?
    public let mateIn: Int?
    public let nodes: Int?
    public let pv: [String]
}

public enum UCIEngineCodec {
    public static func startupCommands(config: UCIGauntletConfig) -> [String] {
        var cmds = ["uci"]
        if config.isChess960 {
            cmds.append("setoption name UCI_Chess960 value true")
        }
        if config.limitStrength {
            cmds.append("setoption name UCI_LimitStrength value true")
            if let elo = config.targetElo {
                cmds.append("setoption name UCI_Elo value \(elo)")
            }
        }
        cmds.append("isready")
        return cmds
    }

    public static func positionCommand(startFEN: String?, movesUCI: [String]) -> String {
        let base = startFEN.map { "position fen \($0)" } ?? "position startpos"
        if movesUCI.isEmpty { return base }
        return "\(base) moves \(movesUCI.joined(separator: " "))"
    }

    public static func goCommand(config: UCIGauntletConfig) -> String {
        config.searchLimit.goCommand
    }

    public static func parseInfoLine(_ line: String) -> UCIInfoLine? {
        let parts = line.split(whereSeparator: \.isWhitespace).map(String.init)
        guard parts.first == "info" else { return nil }
        var depth: Int?
        var scoreCp: Int?
        var mateIn: Int?
        var nodes: Int?
        var pv: [String] = []
        var i = 1
        while i < parts.count {
            switch parts[i] {
            case "depth" where i + 1 < parts.count:
                depth = Int(parts[i + 1]); i += 2
            case "nodes" where i + 1 < parts.count:
                nodes = Int(parts[i + 1]); i += 2
            case "score" where i + 2 < parts.count:
                if parts[i + 1] == "cp" { scoreCp = Int(parts[i + 2]); i += 3 }
                else if parts[i + 1] == "mate" { mateIn = Int(parts[i + 2]); i += 3 }
                else { i += 1 }
            case "pv":
                pv = Array(parts.dropFirst(i + 1))
                i = parts.count
            default:
                i += 1
            }
        }
        return UCIInfoLine(depth: depth, scoreCp: scoreCp, mateIn: mateIn, nodes: nodes, pv: pv)
    }

    public static func parseBestMove(_ line: String) -> String? {
        let parts = line.split(whereSeparator: \.isWhitespace).map(String.init)
        guard parts.first == "bestmove", parts.count >= 2 else { return nil }
        return parts[1] == "(none)" ? nil : parts[1]
    }
}

public protocol EngineLineTransport: Sendable {
    func send(_ line: String) async throws
    func receiveLine() async throws -> String?
    func close() async
}

public actor ScriptedEngineTransport: EngineLineTransport {
    private var responses: [String]
    public private(set) var sentCommands: [String] = []

    public init(responses: [String]) {
        self.responses = responses
    }

    public func send(_ line: String) async throws {
        sentCommands.append(line)
    }

    public func receiveLine() async throws -> String? {
        guard !responses.isEmpty else { return nil }
        return responses.removeFirst()
    }

    public func close() async {}
}

public actor SubprocessEngineTransport: EngineLineTransport {
    private let executablePath: String
    private let arguments: [String]
    private var process: Process?
    private var stdinHandle: FileHandle?
    private var stdoutIterator: AsyncLineSequence<FileHandle.AsyncBytes>.AsyncIterator?
    private var runGeneration: UInt64 = 0

    public init(executablePath: String, arguments: [String] = []) {
        self.executablePath = executablePath
        self.arguments = arguments
    }

    public func send(_ line: String) async throws {
        try ensureRunning()
        guard let stdinHandle else { throw EnvError.malformed("engine stdin unavailable") }
        let payload = Data((line + "\n").utf8)
        try stdinHandle.write(contentsOf: payload)
    }

    public func receiveLine() async throws -> String? {
        try ensureRunning()
        guard var iter = stdoutIterator else { return nil }
        let gen = runGeneration
        stdoutIterator = nil
        let line = try await iter.next()
        if gen == runGeneration, stdoutIterator == nil {
            stdoutIterator = iter
        }
        return line
    }

    public func close() async {
        runGeneration &+= 1
        try? stdinHandle?.close()
        process?.terminate()
        stdinHandle = nil
        stdoutIterator = nil
        process = nil
    }

    private func ensureRunning() throws {
        guard process == nil else { return }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: executablePath)
        proc.arguments = arguments
        let inPipe = Pipe()
        let outPipe = Pipe()
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        try proc.run()
        self.process = proc
        self.stdinHandle = inPipe.fileHandleForWriting
        self.stdoutIterator = outPipe.fileHandleForReading.bytes.lines.makeAsyncIterator()
    }
}

public enum UCIMatchRunner {
    public static func handshake(transport: some EngineLineTransport, config: UCIGauntletConfig) async throws {
        for cmd in UCIEngineCodec.startupCommands(config: config) {
            try await transport.send(cmd)
        }
        while let line = try await transport.receiveLine() {
            if line.trimmingCharacters(in: .whitespacesAndNewlines) == "readyok" { break }
        }
    }

    public static func queryMove(
        transport: some EngineLineTransport,
        startFEN: String?,
        movesUCI: [String],
        config: UCIGauntletConfig
    ) async throws -> (bestMove: String?, lastInfo: UCIInfoLine?) {
        try await transport.send(UCIEngineCodec.positionCommand(startFEN: startFEN, movesUCI: movesUCI))
        try await transport.send(UCIEngineCodec.goCommand(config: config))
        var latestInfo: UCIInfoLine?
        while let line = try await transport.receiveLine() {
            if let info = UCIEngineCodec.parseInfoLine(line) {
                latestInfo = info
            } else if let best = UCIEngineCodec.parseBestMove(line) {
                return (best, latestInfo)
            } else if line.hasPrefix("bestmove") {
                return (nil, latestInfo)
            }
        }
        return (nil, latestInfo)
    }
}

public enum DXPMessage: Sendable, Equatable {
    case gameRequest(initiatorWhite: Bool, boardState51: String, movesLimit: Int, timeMinutes: Int)
    case gameAccept(accepted: Bool)
    case move(fromSquare: Int, toSquare: Int, captures: [Int], elapsedSeconds: Int)
    case gameEnd(reasonCode: Int)
    case unknown(String)
}

public enum DXPCodec {
    public static func encodeBoardState(_ draughts: Draughts100) -> String {
        var chars = [draughts.firstPlayerToMove ? "W" : "Z"]
        chars.reserveCapacity(51)
        for pdn in 1 ... 50 {
            guard let piece = draughts.displayPiece(atPDNSquare: pdn) else {
                chars.append("e")
                continue
            }
            if piece.isWhite {
                chars.append(piece.isKing ? "W" : "w")
            } else {
                chars.append(piece.isKing ? "Z" : "z")
            }
        }
        return chars.joined()
    }

    public static func formatGameRequest(
        draughts: Draughts100,
        initiatorWhite: Bool,
        movesLimit: Int = 75,
        timeMinutes: Int = 5
    ) -> String {
        let side = initiatorWhite ? "W" : "Z"
        let timeStr = String(format: "%03d", max(1, min(999, timeMinutes)))
        let movesStr = String(format: "%03d", max(1, min(999, movesLimit)))
        let board = encodeBoardState(draughts)
        return "R01BasaltDXP                       \(side)\(timeStr)\(movesStr)A\(board)"
    }

    public static func formatMove(fromSquare: Int, toSquare: Int, captures: [Int], elapsedSeconds: Int) -> String {
        let t = String(format: "%04d", max(0, min(9999, elapsedSeconds)))
        let f = String(format: "%02d", max(1, min(50, fromSquare)))
        let to = String(format: "%02d", max(1, min(50, toSquare)))
        let capCount = String(format: "%02d", min(20, captures.count))
        let capSquares = captures.prefix(20).map { String(format: "%02d", $0) }.joined()
        return "M\(t)\(f)\(to)\(capCount)\(capSquares)"
    }

    public static func parsePacket(_ raw: String) -> DXPMessage {
        let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let kind = line.first else { return .unknown(line) }
        switch kind {
        case "A":
            let acc = line.dropFirst().first == "0" || line.dropFirst().first == "A"
            return .gameAccept(accepted: acc)
        case "E":
            let code = Int(String(line.dropFirst().prefix(1))) ?? 0
            return .gameEnd(reasonCode: code)
        case "M" where line.count >= 11:
            return parseMovePacket(line)
        case "R" where line.count >= 94:
            return parseRequestPacket(line)
        default:
            return .unknown(line)
        }
    }

    private static func parseMovePacket(_ line: String) -> DXPMessage {
        let body = String(line.dropFirst())
        guard let elapsed = Int(body.prefix(4)),
              let fromSq = Int(body.dropFirst(4).prefix(2)),
              let toSq = Int(body.dropFirst(6).prefix(2)),
              let capCount = Int(body.dropFirst(8).prefix(2))
        else { return .unknown(line) }
        var rest = Substring(body.dropFirst(10))
        var caps: [Int] = []
        for _ in 0 ..< capCount where rest.count >= 2 {
            if let sq = Int(rest.prefix(2)) { caps.append(sq) }
            rest = rest.dropFirst(2)
        }
        return .move(fromSquare: fromSq, toSquare: toSq, captures: caps, elapsedSeconds: elapsed)
    }

    private static func parseRequestPacket(_ line: String) -> DXPMessage {
        let chars = Array(line)
        let colorChar = chars[35]
        let timeMinutes = Int(String(chars[36 ... 38])) ?? 5
        let movesLimit = Int(String(chars[39 ... 41])) ?? 75
        let board51 = String(chars[43 ..< 94])
        return .gameRequest(initiatorWhite: colorChar == "W", boardState51: board51, movesLimit: movesLimit, timeMinutes: timeMinutes)
    }
}
