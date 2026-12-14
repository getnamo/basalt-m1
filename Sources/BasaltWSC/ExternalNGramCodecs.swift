import Foundation

public struct RawNGramCountItem: Sendable, Equatable {
    public let ngram: FixedNGram
    public let rawCount: UInt64

    public init(ngram: FixedNGram, rawCount: UInt64) {
        self.ngram = ngram
        self.rawCount = rawCount
    }
}

public struct SuffixCountNGramCodec: ExternalRunCodec {
    public let order: Int
    public let sortLeftLast: Bool

    public init(order: Int, sortLeftLast: Bool = true) {
        self.order = order
        self.sortLeftLast = sortLeftLast
    }

    public var approxElementMemoryBytes: Int { 48 }

    public func isSortedBefore(_ lhs: RawNGramCountItem, _ rhs: RawNGramCountItem) -> Bool {
        sortLeftLast
            ? FixedNGram.lessLeftContextLast(lhs.ngram, rhs.ngram)
            : FixedNGram.lessForward(lhs.ngram, rhs.ngram)
    }

    public func write(_ item: RawNGramCountItem, to writer: inout BinaryFileWriter) throws(BWSTError) {
        try item.ngram.writeTokens(count: order, to: &writer)
        try writer.appendLE(item.rawCount)
    }

    public func read(from reader: inout BinaryFileReader, scratch: inout [UInt8]) throws(BWSTError) -> RawNGramCountItem? {
        guard let ngram = try FixedNGram.readWithPayload(order: order, payloadBytes: 8, from: &reader, scratch: &scratch) else {
            return nil
        }
        let span = RawSpan(elements: scratch.span)
        return RawNGramCountItem(ngram: ngram, rawCount: BWSTByteCodec.loadLE(span, at: order * 4))
    }
}

public struct ForwardCountPairItem: Sendable, Equatable {
    public let ngram: FixedNGram
    public let rawCount: UInt64
    public let adjustedCount: UInt64

    public init(ngram: FixedNGram, rawCount: UInt64, adjustedCount: UInt64) {
        self.ngram = ngram
        self.rawCount = rawCount
        self.adjustedCount = adjustedCount
    }
}

public struct ForwardCountPairCodec: ExternalRunCodec {
    public let order: Int
    public init(order: Int) { self.order = order }
    public var approxElementMemoryBytes: Int { 56 }

    public func isSortedBefore(_ lhs: ForwardCountPairItem, _ rhs: ForwardCountPairItem) -> Bool {
        FixedNGram.lessForward(lhs.ngram, rhs.ngram)
    }

    public func write(_ item: ForwardCountPairItem, to writer: inout BinaryFileWriter) throws(BWSTError) {
        try item.ngram.writeTokens(count: order, to: &writer)
        try writer.appendLE(item.rawCount)
        try writer.appendLE(item.adjustedCount)
    }

    public func read(from reader: inout BinaryFileReader, scratch: inout [UInt8]) throws(BWSTError) -> ForwardCountPairItem? {
        guard let ngram = try FixedNGram.readWithPayload(order: order, payloadBytes: 16, from: &reader, scratch: &scratch) else {
            return nil
        }
        let span = RawSpan(elements: scratch.span)
        return ForwardCountPairItem(
            ngram: ngram,
            rawCount: BWSTByteCodec.loadLE(span, at: order * 4),
            adjustedCount: BWSTByteCodec.loadLE(span, at: order * 4 + 8)
        )
    }
}

public struct BackoffJoinItem: Sendable {
    public let ngram: FixedNGram
    public let rawCount: UInt64
    public let adjustedCount: UInt64
    public let denom: UInt64
    public let contextRawCount: UInt64
    public let backoffWeight: Double

    public init(
        ngram: FixedNGram,
        rawCount: UInt64,
        adjustedCount: UInt64,
        denom: UInt64,
        contextRawCount: UInt64,
        backoffWeight: Double
    ) {
        self.ngram = ngram
        self.rawCount = rawCount
        self.adjustedCount = adjustedCount
        self.denom = denom
        self.contextRawCount = contextRawCount
        self.backoffWeight = backoffWeight
    }
}

public struct BackoffJoinCodec: ExternalRunCodec {
    public let order: Int
    public init(order: Int) { self.order = order }
    public var approxElementMemoryBytes: Int { 72 }

    public func isSortedBefore(_ lhs: BackoffJoinItem, _ rhs: BackoffJoinItem) -> Bool {
        FixedNGram.lessLeftContextLast(lhs.ngram, rhs.ngram)
    }

    public func write(_ item: BackoffJoinItem, to writer: inout BinaryFileWriter) throws(BWSTError) {
        try item.ngram.writeTokens(count: order, to: &writer)
        try writer.appendLE(item.rawCount)
        try writer.appendLE(item.adjustedCount)
        try writer.appendLE(item.denom)
        try writer.appendLE(item.contextRawCount)
        try writer.appendLE(item.backoffWeight.bitPattern)
    }

    public func read(from reader: inout BinaryFileReader, scratch: inout [UInt8]) throws(BWSTError) -> BackoffJoinItem? {
        guard let ngram = try FixedNGram.readWithPayload(order: order, payloadBytes: 40, from: &reader, scratch: &scratch) else {
            return nil
        }
        let span = RawSpan(elements: scratch.span)
        return BackoffJoinItem(
            ngram: ngram,
            rawCount: BWSTByteCodec.loadLE(span, at: order * 4),
            adjustedCount: BWSTByteCodec.loadLE(span, at: order * 4 + 8),
            denom: BWSTByteCodec.loadLE(span, at: order * 4 + 16),
            contextRawCount: BWSTByteCodec.loadLE(span, at: order * 4 + 24),
            backoffWeight: Double(bitPattern: BWSTByteCodec.loadLE(span, at: order * 4 + 32))
        )
    }
}

public struct ContextProbItem: Sendable {
    public let ngram: FixedNGram
    public let rawCount: UInt64
    public let contextRawCount: UInt64
    public let probability: Double

    public init(ngram: FixedNGram, rawCount: UInt64, contextRawCount: UInt64, probability: Double) {
        self.ngram = ngram
        self.rawCount = rawCount
        self.contextRawCount = contextRawCount
        self.probability = probability
    }
}

public struct ContextProbCodec: ExternalRunCodec {
    public let order: Int
    public init(order: Int) { self.order = order }
    public var approxElementMemoryBytes: Int { 64 }

    public func isSortedBefore(_ lhs: ContextProbItem, _ rhs: ContextProbItem) -> Bool {
        FixedNGram.lessForward(lhs.ngram, rhs.ngram)
    }

    public func write(_ item: ContextProbItem, to writer: inout BinaryFileWriter) throws(BWSTError) {
        try item.ngram.writeTokens(count: order, to: &writer)
        try writer.appendLE(item.rawCount)
        try writer.appendLE(item.contextRawCount)
        try writer.appendLE(item.probability.bitPattern)
    }

    public func read(from reader: inout BinaryFileReader, scratch: inout [UInt8]) throws(BWSTError) -> ContextProbItem? {
        guard let ngram = try FixedNGram.readWithPayload(order: order, payloadBytes: 24, from: &reader, scratch: &scratch) else {
            return nil
        }
        let span = RawSpan(elements: scratch.span)
        return ContextProbItem(
            ngram: ngram,
            rawCount: BWSTByteCodec.loadLE(span, at: order * 4),
            contextRawCount: BWSTByteCodec.loadLE(span, at: order * 4 + 8),
            probability: Double(bitPattern: BWSTByteCodec.loadLE(span, at: order * 4 + 16))
        )
    }
}

public struct KeyedContextItem: Sendable {
    public let context: FixedNGram
    public let record: CompiledContextRecord

    public init(context: FixedNGram, record: CompiledContextRecord) {
        self.context = context
        self.record = record
    }
}

public struct KeyedContextCodec: ExternalRunCodec {
    public init() {}
    public var approxElementMemoryBytes: Int { 192 }

    public func isSortedBefore(_ lhs: KeyedContextItem, _ rhs: KeyedContextItem) -> Bool {
        if lhs.record.keyHash != rhs.record.keyHash {
            return lhs.record.keyHash < rhs.record.keyHash
        }
        if lhs.record.contextCount != rhs.record.contextCount {
            return lhs.record.contextCount > rhs.record.contextCount
        }
        return FixedNGram.lessForward(lhs.context, rhs.context)
    }

    public func write(_ item: KeyedContextItem, to writer: inout BinaryFileWriter) throws(BWSTError) {
        let ctxLen = Int(item.context.count)
        try writer.appendByte(item.context.count)
        try item.context.writeTokens(count: ctxLen, to: &writer)
        try item.record.writeBinary(to: &writer)
    }

    public func read(from reader: inout BinaryFileReader, scratch: inout [UInt8]) throws(BWSTError) -> KeyedContextItem? {
        guard try reader.readExact(into: &scratch, count: 1) else { return nil }
        let ctxLen = Int(scratch[0])
        let context: FixedNGram
        if ctxLen > 0 {
            guard let parsed = try FixedNGram.readWithPayload(order: ctxLen, payloadBytes: 0, from: &reader, scratch: &scratch) else {
                throw .ioFailure("unexpected EOF inside KeyedContextItem context tokens")
            }
            context = parsed
        } else {
            context = FixedNGram(count: 0)
        }
        guard let record = try CompiledContextRecord.readBinary(from: &reader, scratch: &scratch) else {
            throw .ioFailure("unexpected EOF inside KeyedContextItem record")
        }
        return KeyedContextItem(context: context, record: record)
    }
}
