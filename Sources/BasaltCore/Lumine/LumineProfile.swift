import Foundation

public enum LumineVariant: String, Sendable, Codable, CaseIterable, Equatable {
    case lumine2 = "LumineResearch/Lumine2"
    case lumine2EN = "LumineResearch/Lumine2-EN"

    public var repositoryID: String { rawValue }
    public var composeProfileID: String { self == .lumine2 ? "24gb-agent-lumine2" : "24gb-agent-lumine2-en" }
    public var supportedModelTypes: [String] { ["qwen3_5", "qwen3_5_text"] }

    public init?(identifier: String) {
        let normalized = identifier.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if normalized.contains("lumine2-en") || normalized.contains("lumine2_en") || normalized.contains("lumine-2-en") { self = .lumine2EN }
        else if normalized.contains("lumine2") || normalized.contains("lumine-2") || normalized.contains("lumine_2") { self = .lumine2 }
        else { return nil }
    }
}

public struct LumineCadence: Sendable, Codable, Equatable {
    public static let defaultFrameHz = 5.0
    public static let defaultActionHz = 30.0
    public static let standard = LumineCadence(uncheckedFrameHz: defaultFrameHz, actionHz: defaultActionHz)

    public let frameHz: Double
    public let actionHz: Double

    public var frameDurationSeconds: Double { 1.0 / frameHz }
    public var actionStepSeconds: Double { 1.0 / actionHz }
    public var subActionsPerFrame: Int { max(1, Int((actionHz / frameHz).rounded())) }

    private init(uncheckedFrameHz: Double, actionHz: Double) {
        self.frameHz = uncheckedFrameHz
        self.actionHz = actionHz
    }

    public init(frameHz: Double = defaultFrameHz, actionHz: Double = defaultActionHz) throws(LumineActionError) {
        guard frameHz.isFinite, actionHz.isFinite, frameHz > 0, actionHz >= frameHz, actionHz <= 240.0 else {
            throw .invalidCadence(frameHz: frameHz, actionHz: actionHz)
        }
        self.frameHz = frameHz
        self.actionHz = actionHz
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(frameHz: try container.decode(Double.self, forKey: .frameHz), actionHz: try container.decode(Double.self, forKey: .actionHz))
    }
}

public enum LumineKVStrategy: Sendable, Codable, Equatable {
    case sash(windowSeconds: Double, keyframeIntervalFrames: Int, maxBudgetGB: Double)
    case zoned(sinkTokens: Int, windowTokens: Int, migrationStep: Int, precision: String)
    case tucker3DGaugeRoPE(latentHeads: Int, ropeRank: Int?, valueRank: Int?)

    public static let defaultSASH = LumineKVStrategy.sash(windowSeconds: 2.0, keyframeIntervalFrames: 5, maxBudgetGB: 24.0)

    public var kvFlags: [String] {
        switch self {
        case .sash: ["--kv-bits", "k8v4", "--kv-zones"]
        case .zoned(_, _, _, let precision): ["--kv-bits", precision, "--kv-zones"]
        case .tucker3DGaugeRoPE(let latentHeads, let ropeRank, let valueRank):
            ["--kv-bits", QuantizationTarget.tucker3dGaugeRoPE(latentHeads: latentHeads, ropeRank: ropeRank, valueRank: valueRank).specString]
        }
    }

    public var quantizationTarget: QuantizationTarget? {
        guard case .tucker3DGaugeRoPE(let rH, let rr, let rv) = self else { return nil }
        return .tucker3dGaugeRoPE(latentHeads: rH, ropeRank: rr, valueRank: rv)
    }

    public var kvZones: KVZones? {
        switch self {
        case .zoned(let sink, let window, let step, _): KVZones(sinkTokens: max(0, sink), windowTokens: max(0, window), migrationStep: max(1, step))
        case .sash: KVZones(sinkTokens: 512, windowTokens: 2048, migrationStep: 256)
        case .tucker3DGaugeRoPE: nil
        }
    }
}

public struct LumineRecipeDescriptor: Sendable, Codable, Equatable {
    public static let defaultQuantizationTarget = QuantizationTarget.macaqAffine(bits: 4, groupSize: 64)
    public static let defaultTucker3DKV = LumineKVStrategy.tucker3DGaugeRoPE(latentHeads: 2, ropeRank: nil, valueRank: nil)
    public static let defaultZonedKV = LumineKVStrategy.zoned(sinkTokens: 256, windowTokens: 2048, migrationStep: 256, precision: "k8v4")

    public let quantizationTarget: QuantizationTarget
    public let pvTune: Bool
    public let pvTunePreset: PVTunePreset
    public let kvStrategy: LumineKVStrategy
    public let estimatedWeightsGB: Double
    public let estimatedPeakGB: Double

    public static let recommended24GB = LumineRecipeDescriptor()
    public static let recommended24GBWithTucker3D = LumineRecipeDescriptor(kvStrategy: defaultTucker3DKV, estimatedWeightsGB: 5.8, estimatedPeakGB: 9.6)
    public static let recommended24GBWithZonedKV = LumineRecipeDescriptor(kvStrategy: defaultZonedKV, estimatedWeightsGB: 5.8, estimatedPeakGB: 10.2)

    public init(
        quantizationTarget: QuantizationTarget = defaultQuantizationTarget,
        pvTune: Bool = true, pvTunePreset: PVTunePreset = .balanced,
        kvStrategy: LumineKVStrategy = .defaultSASH,
        estimatedWeightsGB: Double = 5.8, estimatedPeakGB: Double = 10.4
    ) {
        self.quantizationTarget = quantizationTarget; self.pvTune = pvTune; self.pvTunePreset = pvTunePreset
        self.kvStrategy = kvStrategy; self.estimatedWeightsGB = estimatedWeightsGB; self.estimatedPeakGB = estimatedPeakGB
    }

    public var convertArguments: [String] {
        var args = ["--quantize", quantizationTarget.specString]
        if pvTune { args.append(contentsOf: ["--pv-tune", "--pv-tune-preset", pvTunePreset.rawValue]) }
        return args
    }

    public var serveArguments: [String] { kvStrategy.kvFlags }
}

public struct LumineProfile: ModelProfile, Codable, Equatable {
    public static let supportedRepositories = LumineVariant.allCases.map(\.repositoryID)
    public static let supportedModelTypes = ["qwen3_5", "qwen3_5_text"]

    public let name: String
    public let variant: LumineVariant
    public let thinkingEnabled: Bool
    public let cadence: LumineCadence
    public let recipe: LumineRecipeDescriptor

    public init(
        variant: LumineVariant = .lumine2, thinkingEnabled: Bool = true,
        cadence: LumineCadence = .standard, recipe: LumineRecipeDescriptor = .recommended24GB
    ) {
        self.name = "lumine2"; self.variant = variant; self.thinkingEnabled = thinkingEnabled
        self.cadence = cadence; self.recipe = recipe
    }

    public func templateContext(for reasoning: ReasoningPolicy) -> [String: any Sendable] {
        switch reasoning {
        case .modelDefault: return thinkingEnabled ? [:] : ["enable_thinking": false]
        case .disabled: return ["enable_thinking": false]
        case .effort(let level):
            let lowered = level.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if lowered == "none" || lowered == "off" { return ["enable_thinking": false] }
            return QwenProfile().templateContext(for: .effort(lowered))
        }
    }

    public var thinkingMarkers: ThinkingMarkers { ThinkingMarkers(open: ["<think>"], close: ["</think>"]) }
    public var defaultMaxTokens: Int { 8192 }
    public var defaultMinP: Float? { nil }

    public static func matches(modelType: String?, pathOrRepoID: String?, chatTemplate: String? = nil) -> Bool {
        if let pathOrRepoID, LumineVariant(identifier: pathOrRepoID) != nil { return true }
        if let modelType {
            let lowered = modelType.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if lowered == "lumine2" || lowered == "lumine_2" || lowered == "lumine2_en" { return true }
        }
        return chatTemplate?.contains("<|action|>") == true || chatTemplate?.contains("Lumine2") == true
    }

    public static var composeSpecialists: [V22ComposeSpecialist] {
        LumineVariant.allCases.map { LumineProfile(variant: $0).composeSpecialist() }
    }

    public func composeSpecialist(tier: ComposeMemoryTier = .gb24) -> V22ComposeSpecialist {
        let specialistID = tier == .gb24
            ? variant.composeProfileID
            : "\(tier.rawValue)-agent-\(variant == .lumine2 ? "lumine2" : "lumine2-en")"
        return V22ComposeSpecialist(
            id: specialistID, tier: tier, archetype: .multimodalDesk, primaryModel: variant.repositoryID,
            estimatedPeakGB: recipe.estimatedPeakGB, badges: ["Lumine 2", "5Hz/30Hz Action", "MACaQ+PV-Tune", "SASH KV"],
            yaml: """
                version: "2.2"
                name: \(specialistID)
                memory: auto
                mcp:
                  enabled: true
                  rest: true
                models:
                  agent:
                    source: \(variant.repositoryID)
                pipeline:
                  answer:
                    model: agent
                """
        )
    }
}

public enum LumineMouseButton: String, Sendable, Codable, Equatable, CaseIterable {
    case left, right, middle
    case doubleLeft = "double_left"
}

public enum LumineKeyState: String, Sendable, Codable, Equatable, CaseIterable { case press, down, up }
public enum LumineCoordinateBoundsMode: String, Sendable, Codable, Equatable, CaseIterable { case reject, clamp }

public struct LumineViewportPoint: Sendable, Codable, Equatable {
    public static let normalizedRange = 0.0 ... 1.0
    public let x: Double
    public let y: Double

    public init(x: Double, y: Double, boundsMode: LumineCoordinateBoundsMode = .reject) throws(LumineActionError) {
        let validated = try Self.validated(x: x, y: y, boundsMode: boundsMode).point
        self.x = validated.x
        self.y = validated.y
    }

    private init(uncheckedX: Double, y: Double) { self.x = uncheckedX; self.y = y }

    public static func validated(
        x: Double, y: Double, action: String = "point", boundsMode: LumineCoordinateBoundsMode = .reject
    ) throws(LumineActionError) -> (point: LumineViewportPoint, clamped: Bool) {
        guard x.isFinite else { throw .nonFiniteCoordinate(action: action, axis: "x", value: x) }
        guard y.isFinite else { throw .nonFiniteCoordinate(action: action, axis: "y", value: y) }
        if boundsMode == .reject {
            guard normalizedRange.contains(x) else { throw .coordinateOutOfBounds(action: action, axis: "x", value: x) }
            guard normalizedRange.contains(y) else { throw .coordinateOutOfBounds(action: action, axis: "y", value: y) }
            return (LumineViewportPoint(uncheckedX: x, y: y), false)
        }
        let cx = min(1.0, max(0.0, x)), cy = min(1.0, max(0.0, y))
        return (LumineViewportPoint(uncheckedX: cx, y: cy), cx != x || cy != y)
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self = try Self.validated(x: try container.decode(Double.self, forKey: .x), y: try container.decode(Double.self, forKey: .y)).point
    }
}

public enum LumineAction: Sendable, Codable, Equatable {
    case move(LumineViewportPoint)
    case click(button: LumineMouseButton, at: LumineViewportPoint?)
    case key(code: String, state: LumineKeyState)
    case scroll(dx: Double, dy: Double, at: LumineViewportPoint?)
    case wait(durationSeconds: Double)
}

public struct LumineTimedAction: Sendable, Codable, Equatable {
    public let subActionIndex, frameIndex: Int; public let timestampSeconds: Double
    public let action: LumineAction; public let clampedCoordinates: Bool
    public init(subActionIndex: Int, frameIndex: Int, timestampSeconds: Double, action: LumineAction, clampedCoordinates: Bool = false) {
        self.subActionIndex = subActionIndex; self.frameIndex = frameIndex
        self.timestampSeconds = timestampSeconds; self.action = action; self.clampedCoordinates = clampedCoordinates
    }
}

public struct LumineFrameBatch: Sendable, Codable, Equatable {
    public let frameIndex: Int; public let timestampSeconds: Double; public let actions: [LumineTimedAction]
    public init(frameIndex: Int, timestampSeconds: Double, actions: [LumineTimedAction]) {
        self.frameIndex = frameIndex; self.timestampSeconds = timestampSeconds; self.actions = actions
    }
}

public struct LumineParsedTurn: Sendable, Codable, Equatable {
    public let thinking: String?; public let actions: [LumineTimedAction]
    public let frameBatches: [LumineFrameBatch]; public let rawActionBody: String
    public init(thinking: String?, actions: [LumineTimedAction], frameBatches: [LumineFrameBatch], rawActionBody: String) {
        self.thinking = thinking; self.actions = actions; self.frameBatches = frameBatches; self.rawActionBody = rawActionBody
    }
}

public enum LumineActionError: Error, Sendable, Equatable, LocalizedError {
    case inputTooLarge(bytes: Int, limit: Int)
    case tooManyActions(count: Int, limit: Int)
    case unclosedThinkBlock
    case malformedActionToken(token: String, reason: String)
    case unknownAction(name: String)
    case invalidArity(action: String, expected: String, got: Int)
    case nonFiniteCoordinate(action: String, axis: String, value: Double)
    case coordinateOutOfBounds(action: String, axis: String, value: Double)
    case invalidKeyToken(String)
    case invalidScalarValue(action: String, reason: String)
    case invalidCadence(frameHz: Double, actionHz: Double)

    public var errorDescription: String? {
        switch self {
        case .inputTooLarge(let bytes, let limit): "Lumine action stream exceeds \(limit) byte cap (\(bytes) bytes)"
        case .tooManyActions(let count, let limit): "Lumine action stream exceeds \(limit) action cap (\(count) actions)"
        case .unclosedThinkBlock: "Unclosed <think> block in Lumine turn"
        case .malformedActionToken(let token, let reason): "Malformed Lumine action token '\(token)': \(reason)"
        case .unknownAction(let name): "Unknown Lumine action '\(name)'"
        case .invalidArity(let action, let expected, let got): "Invalid arity for '\(action)': expected \(expected), got \(got)"
        case .nonFiniteCoordinate(let action, let axis, let value): "Non-finite coordinate \(axis)=\(value) in '\(action)'"
        case .coordinateOutOfBounds(let action, let axis, let value): "Coordinate \(axis)=\(value) outside [0, 1] in '\(action)'"
        case .invalidKeyToken(let token): "Invalid key token '\(token)'"
        case .invalidScalarValue(let action, let reason): "Invalid scalar in '\(action)': \(reason)"
        case .invalidCadence(let frameHz, let actionHz): "Invalid cadence frameHz=\(frameHz), actionHz=\(actionHz)"
        }
    }
}

public enum LumineActionParser: Sendable {
    public static let maxInputBytes = 65_536
    public static let maxActionsPerTurn = 1_024
    public static let maxWaitSeconds = 60.0
    public static let maxScrollDelta = 100_000.0
    public static let maxKeyLength = 64

    struct RawCall { let name: String; let rawArgs: String }

    public static func extractThinkingAndBody(
        from text: String, thinkingEnabled: Bool = true
    ) throws(LumineActionError) -> (thinking: String?, body: String) {
        guard text.utf8.count <= maxInputBytes else { throw .inputTooLarge(bytes: text.utf8.count, limit: maxInputBytes) }
        let thought: String?, body: String
        if let openRange = text.range(of: "<think>") {
            guard let closeRange = text.range(of: "</think>", range: openRange.upperBound ..< text.endIndex) else { throw .unclosedThinkBlock }
            thought = String(text[openRange.upperBound ..< closeRange.lowerBound])
            body = String(text[..<openRange.lowerBound]) + String(text[closeRange.upperBound...])
        } else if let closeRange = text.range(of: "</think>") {
            thought = String(text[..<closeRange.lowerBound]); body = String(text[closeRange.upperBound...])
        } else { thought = nil; body = text }
        let cleaned = thinkingEnabled ? thought?.trimmingCharacters(in: .whitespacesAndNewlines) : nil
        return (cleaned?.isEmpty == true ? nil : cleaned, body.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    public static func parseTurn(
        _ text: String, cadence: LumineCadence = .standard, thinkingEnabled: Bool = true, boundsMode: LumineCoordinateBoundsMode = .reject
    ) throws(LumineActionError) -> LumineParsedTurn {
        let (thinking, strippedBody) = try extractThinkingAndBody(from: text, thinkingEnabled: thinkingEnabled)
        let actionBody = try unwrapActionBlocks(from: strippedBody)
        let calls = try scanCalls(in: actionBody)
        guard calls.count <= maxActionsPerTurn else { throw .tooManyActions(count: calls.count, limit: maxActionsPerTurn) }
        let stride = cadence.subActionsPerFrame
        var timed: [LumineTimedAction] = []; timed.reserveCapacity(calls.count)
        for (index, call) in calls.enumerated() {
            let (action, clamped) = try LumineActionDecoder.decode(call, cadence: cadence, boundsMode: boundsMode)
            timed.append(LumineTimedAction(subActionIndex: index, frameIndex: index / stride, timestampSeconds: Double(index) * cadence.actionStepSeconds, action: action, clampedCoordinates: clamped))
        }
        return LumineParsedTurn(thinking: thinking, actions: timed, frameBatches: groupFrameBatches(timed, cadence: cadence), rawActionBody: actionBody)
    }

    private static func groupFrameBatches(_ actions: [LumineTimedAction], cadence: LumineCadence) -> [LumineFrameBatch] {
        var batches: [LumineFrameBatch] = []
        for item in actions {
            if let last = batches.last, last.frameIndex == item.frameIndex {
                batches[batches.count - 1] = LumineFrameBatch(frameIndex: last.frameIndex, timestampSeconds: last.timestampSeconds, actions: last.actions + [item])
            } else {
                batches.append(LumineFrameBatch(frameIndex: item.frameIndex, timestampSeconds: Double(item.frameIndex) * cadence.frameDurationSeconds, actions: [item]))
            }
        }
        return batches
    }

    private static func unwrapActionBlocks(from body: String) throws(LumineActionError) -> String {
        for (openTag, closeTag) in [("<|action|>", "<|/action|>"), ("<action>", "</action>")] where body.contains(openTag) || body.contains(closeTag) {
            return try extractWrappedSegments(in: body, openTag: openTag, closeTag: closeTag)
        }
        return body
    }

    private static func extractWrappedSegments(in body: String, openTag: String, closeTag: String) throws(LumineActionError) -> String {
        var cursor = body.startIndex, chunks: [String] = []
        while cursor < body.endIndex {
            guard let openRange = body.range(of: openTag, range: cursor ..< body.endIndex) else {
                let trailing = body[cursor...].trimmingCharacters(in: .whitespacesAndNewlines)
                if !trailing.isEmpty { throw .malformedActionToken(token: String(trailing.prefix(32)), reason: "unexpected text outside action block") }
                break
            }
            let leading = body[cursor ..< openRange.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
            if !leading.isEmpty { throw .malformedActionToken(token: String(leading.prefix(32)), reason: "unexpected text outside action block") }
            guard let closeRange = body.range(of: closeTag, range: openRange.upperBound ..< body.endIndex) else {
                throw .malformedActionToken(token: openTag, reason: "unclosed action block")
            }
            chunks.append(String(body[openRange.upperBound ..< closeRange.lowerBound]))
            cursor = closeRange.upperBound
        }
        return chunks.joined(separator: "; ")
    }

    private static func scanCalls(in source: String) throws(LumineActionError) -> [RawCall] {
        var calls: [RawCall] = [], cursor = source.startIndex
        while cursor < source.endIndex {
            while cursor < source.endIndex, source[cursor].isWhitespace || source[cursor] == ";" || source[cursor] == "," { cursor = source.index(after: cursor) }
            guard cursor < source.endIndex else { break }
            let nameStart = cursor
            while cursor < source.endIndex, source[cursor].isASCII && (source[cursor].isLetter || source[cursor].isNumber || source[cursor] == "_") { cursor = source.index(after: cursor) }
            let name = String(source[nameStart ..< cursor])
            guard !name.isEmpty else { throw .malformedActionToken(token: String(source[cursor...].prefix(24)), reason: "expected action identifier") }
            while cursor < source.endIndex, source[cursor].isWhitespace { cursor = source.index(after: cursor) }
            guard cursor < source.endIndex, source[cursor] == "(" else { throw .malformedActionToken(token: name, reason: "expected '(' after action name") }
            let argsStart = source.index(after: cursor)
            let (argsEnd, nextCursor) = try scanBalancedParen(in: source, from: argsStart, actionName: name)
            calls.append(RawCall(name: name.lowercased(), rawArgs: String(source[argsStart ..< argsEnd])))
            cursor = nextCursor
            if calls.count > maxActionsPerTurn { throw .tooManyActions(count: calls.count, limit: maxActionsPerTurn) }
        }
        return calls
    }

    private static func scanBalancedParen(in source: String, from start: String.Index, actionName: String) throws(LumineActionError) -> (String.Index, String.Index) {
        var cursor = start, depth = 1, quote: Character? = nil, escaped = false
        while cursor < source.endIndex {
            let ch = source[cursor]
            if escaped { escaped = false }
            else if let q = quote { if ch == "\\" { escaped = true } else if ch == q { quote = nil } }
            else if ch == "\"" || ch == "'" { quote = ch }
            else if ch == "(" { depth += 1 }
            else if ch == ")" { depth -= 1; if depth == 0 { return (cursor, source.index(after: cursor)) } }
            cursor = source.index(after: cursor)
        }
        throw .malformedActionToken(token: actionName, reason: "unclosed '(' in parameter list")
    }
}

enum LumineActionArgLexer {
    struct ParsedArgs {
        var positional: [String] = []
        var named: [String: String] = [:]
        var totalCount: Int { positional.count + named.count }
        func value(named key: String, at index: Int) -> String? { named[key] ?? (index < positional.count ? positional[index] : nil) }
    }

    static func parseArguments(_ rawArgs: String, actionName: String) throws(LumineActionError) -> ParsedArgs {
        let trimmed = rawArgs.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return ParsedArgs() }
        var parsed = ParsedArgs()
        for part in try splitTopLevelCommas(trimmed, actionName: actionName) {
            if let eq = topLevelEquals(in: part) {
                let key = part[..<eq].trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                let val = part[part.index(after: eq)...].trimmingCharacters(in: .whitespacesAndNewlines)
                guard !key.isEmpty, !val.isEmpty else { throw .malformedActionToken(token: part, reason: "invalid named argument in '\(actionName)'") }
                guard parsed.named[key] == nil else { throw .malformedActionToken(token: part, reason: "duplicate parameter '\(key)' in '\(actionName)'") }
                parsed.named[key] = val
            } else {
                guard parsed.named.isEmpty else { throw .malformedActionToken(token: part, reason: "positional after named argument in '\(actionName)'") }
                parsed.positional.append(part)
            }
        }
        return parsed
    }

    private static func splitTopLevelCommas(_ raw: String, actionName: String) throws(LumineActionError) -> [String] {
        var items: [String] = [], itemStart = raw.startIndex, cursor = raw.startIndex, quote: Character? = nil, escaped = false, depth = 0
        while cursor < raw.endIndex {
            let ch = raw[cursor]
            if escaped { escaped = false }
            else if let q = quote { if ch == "\\" { escaped = true } else if ch == q { quote = nil } }
            else if ch == "\"" || ch == "'" { quote = ch }
            else if ch == "(" { depth += 1 } else if ch == ")" { depth -= 1 }
            else if ch == ",", depth == 0 {
                let part = raw[itemStart ..< cursor].trimmingCharacters(in: .whitespacesAndNewlines)
                guard !part.isEmpty else { throw .malformedActionToken(token: actionName, reason: "empty argument before ','") }
                items.append(part)
                itemStart = raw.index(after: cursor)
            }
            cursor = raw.index(after: cursor)
        }
        let tail = raw[itemStart...].trimmingCharacters(in: .whitespacesAndNewlines)
        guard !tail.isEmpty else { throw .malformedActionToken(token: actionName, reason: "trailing ',' in arguments") }
        items.append(tail)
        return items
    }

    private static func topLevelEquals(in slice: String) -> String.Index? {
        var cursor = slice.startIndex, quote: Character? = nil
        while cursor < slice.endIndex {
            let ch = slice[cursor]
            if let q = quote { if ch == q { quote = nil } } else if ch == "\"" || ch == "'" { quote = ch } else if ch == "=" { return cursor }
            cursor = slice.index(after: cursor)
        }
        return nil
    }
}

enum LumineActionDecoder {
    static func decode(
        _ call: LumineActionParser.RawCall, cadence: LumineCadence, boundsMode: LumineCoordinateBoundsMode
    ) throws(LumineActionError) -> (LumineAction, Bool) {
        let args = try LumineActionArgLexer.parseArguments(call.rawArgs, actionName: call.name)
        switch call.name {
        case "move", "mouse_move": return try parseMove(args, action: call.name, boundsMode: boundsMode)
        case "click", "double_click": return try parseClick(args, action: call.name, boundsMode: boundsMode)
        case "key": return (try parseKey(args), false)
        case "scroll": return try parseScroll(args, boundsMode: boundsMode)
        case "wait": return (try parseWait(args, cadence: cadence), false)
        default: throw .unknownAction(name: call.name)
        }
    }

    private static func parseMove(_ args: LumineActionArgLexer.ParsedArgs, action: String, boundsMode: LumineCoordinateBoundsMode) throws(LumineActionError) -> (LumineAction, Bool) {
        try rejectKeys(args.named, allowed: ["x", "y"], action: action)
        guard args.totalCount == 2, let rawX = args.value(named: "x", at: 0), let rawY = args.value(named: "y", at: 1) else {
            throw .invalidArity(action: action, expected: "2 (x, y)", got: args.totalCount)
        }
        let pt = try parsePoint(rawX: rawX, rawY: rawY, action: action, boundsMode: boundsMode)
        return (.move(pt.point), pt.clamped)
    }

    private static func parseClick(_ args: LumineActionArgLexer.ParsedArgs, action: String, boundsMode: LumineCoordinateBoundsMode) throws(LumineActionError) -> (LumineAction, Bool) {
        try rejectKeys(args.named, allowed: ["button", "x", "y"], action: action)
        let def: LumineMouseButton = action == "double_click" ? .doubleLeft : .left
        let resolved: (button: LumineMouseButton, x: String?, y: String?)
        if !args.named.isEmpty {
            let button = if let b = args.named["button"] { try parseMouseButton(b, action: action) } else { def }
            resolved = (button, args.named["x"], args.named["y"])
        } else {
            switch args.positional.count {
            case 0: resolved = (def, nil, nil)
            case 1: resolved = (try parseMouseButton(args.positional[0], action: action), nil, nil)
            case 2: resolved = (def, args.positional[0], args.positional[1])
            case 3: resolved = (try parseMouseButton(args.positional[0], action: action), args.positional[1], args.positional[2])
            default: throw .invalidArity(action: action, expected: "0..3", got: args.positional.count)
            }
        }
        let pt = try parseOptionalPoint(rawX: resolved.x, rawY: resolved.y, action: action, boundsMode: boundsMode)
        return (.click(button: resolved.button, at: pt.point), pt.clamped)
    }

    private static func parseKey(_ args: LumineActionArgLexer.ParsedArgs) throws(LumineActionError) -> LumineAction {
        try rejectKeys(args.named, allowed: ["code", "key", "state"], action: "key")
        let rawCode = args.named["code"] ?? args.named["key"] ?? args.positional.first
        guard args.totalCount >= 1, args.totalCount <= 2, let rawCode else { throw .invalidArity(action: "key", expected: "1..2", got: args.totalCount) }
        let code = unquoteSimple(rawCode)
        guard !code.isEmpty, code.count <= LumineActionParser.maxKeyLength,
              !code.unicodeScalars.contains(where: { $0.value < 0x20 || $0.value == 0x7F }) else { throw .invalidKeyToken(rawCode) }
        guard let rawState = args.named["state"] ?? (args.positional.count == 2 ? args.positional[1] : nil) else { return .key(code: code, state: .press) }
        guard let state = LumineKeyState(rawValue: unquoteSimple(rawState).lowercased()) else {
            throw .invalidScalarValue(action: "key", reason: "unknown key state '\(rawState)'")
        }
        return .key(code: code, state: state)
    }

    private static func parseScroll(_ args: LumineActionArgLexer.ParsedArgs, boundsMode: LumineCoordinateBoundsMode) throws(LumineActionError) -> (LumineAction, Bool) {
        try rejectKeys(args.named, allowed: ["dx", "dy", "x", "y"], action: "scroll")
        let resolved: (dx: String, dy: String, x: String?, y: String?)
        if !args.named.isEmpty {
            guard let dy = args.named["dy"] else { throw .invalidArity(action: "scroll", expected: "dy parameter", got: args.totalCount) }
            resolved = (args.named["dx"] ?? "0", dy, args.named["x"], args.named["y"])
        } else {
            switch args.positional.count {
            case 1: resolved = ("0", args.positional[0], nil, nil)
            case 2: resolved = (args.positional[0], args.positional[1], nil, nil)
            case 4: resolved = (args.positional[0], args.positional[1], args.positional[2], args.positional[3])
            default: throw .invalidArity(action: "scroll", expected: "1, 2, or 4", got: args.positional.count)
            }
        }
        let dx = try parseFiniteDouble(resolved.dx, action: "scroll", axis: "dx")
        let dy = try parseFiniteDouble(resolved.dy, action: "scroll", axis: "dy")
        guard abs(dx) <= LumineActionParser.maxScrollDelta, abs(dy) <= LumineActionParser.maxScrollDelta else {
            throw .invalidScalarValue(action: "scroll", reason: "scroll delta exceeds \(LumineActionParser.maxScrollDelta)")
        }
        let pt = try parseOptionalPoint(rawX: resolved.x, rawY: resolved.y, action: "scroll", boundsMode: boundsMode)
        return (.scroll(dx: dx, dy: dy, at: pt.point), pt.clamped)
    }

    private static func parseWait(_ args: LumineActionArgLexer.ParsedArgs, cadence: LumineCadence) throws(LumineActionError) -> LumineAction {
        try rejectKeys(args.named, allowed: ["duration", "seconds"], action: "wait")
        guard args.totalCount <= 1 else { throw .invalidArity(action: "wait", expected: "0..1", got: args.totalCount) }
        guard let raw = args.named["duration"] ?? args.named["seconds"] ?? args.positional.first else { return .wait(durationSeconds: cadence.actionStepSeconds) }
        let seconds = try parseFiniteDouble(raw, action: "wait", axis: "seconds")
        guard seconds >= 0, seconds <= LumineActionParser.maxWaitSeconds else {
            throw .invalidScalarValue(action: "wait", reason: "duration \(seconds) outside [0, \(LumineActionParser.maxWaitSeconds)]")
        }
        return .wait(durationSeconds: seconds)
    }

    private static func parseOptionalPoint(rawX: String?, rawY: String?, action: String, boundsMode: LumineCoordinateBoundsMode) throws(LumineActionError) -> (point: LumineViewportPoint?, clamped: Bool) {
        guard let rawX, let rawY else {
            guard rawX == nil && rawY == nil else { throw .invalidArity(action: action, expected: "both x and y", got: 1) }
            return (nil, false)
        }
        let pt = try parsePoint(rawX: rawX, rawY: rawY, action: action, boundsMode: boundsMode)
        return (pt.point, pt.clamped)
    }

    private static func parsePoint(rawX: String, rawY: String, action: String, boundsMode: LumineCoordinateBoundsMode) throws(LumineActionError) -> (point: LumineViewportPoint, clamped: Bool) {
        let x = try parseFiniteDouble(rawX, action: action, axis: "x", isCoordinate: true), y = try parseFiniteDouble(rawY, action: action, axis: "y", isCoordinate: true)
        return try LumineViewportPoint.validated(x: x, y: y, action: action, boundsMode: boundsMode)
    }

    private static func parseMouseButton(_ raw: String, action: String) throws(LumineActionError) -> LumineMouseButton {
        let normalized = unquoteSimple(raw).lowercased()
        if let direct = LumineMouseButton(rawValue: normalized) { return direct }
        if normalized == "double" || normalized == "doubleclick" { return .doubleLeft }
        throw .invalidScalarValue(action: action, reason: "unknown mouse button '\(raw)'")
    }

    private static func parseFiniteDouble(_ raw: String, action: String, axis: String, isCoordinate: Bool = false) throws(LumineActionError) -> Double {
        guard let value = Double(raw) else { throw .malformedActionToken(token: raw, reason: "expected numeric \(axis) in '\(action)'") }
        guard value.isFinite else {
            throw isCoordinate ? LumineActionError.nonFiniteCoordinate(action: action, axis: axis, value: value) : .invalidScalarValue(action: action, reason: "non-finite \(axis)")
        }
        return value
    }

    private static func rejectKeys(_ named: [String: String], allowed: Set<String>, action: String) throws(LumineActionError) {
        for key in named.keys where !allowed.contains(key) { throw .malformedActionToken(token: key, reason: "unexpected argument in '\(action)'") }
    }

    private static func unquoteSimple(_ raw: String) -> String {
        guard raw.count >= 2, let first = raw.first, let last = raw.last, (first == "\"" || first == "'"), first == last else { return raw }
        return String(raw.dropFirst().dropLast())
    }
}
