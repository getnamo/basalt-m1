import BasaltCore
import Darwin
import Foundation

extension ExpertReader {
    static let smallGapLimit = 4_096
    static let largeGapLimit = 524_288

    struct SpanTarget {
        let relativeOffset: Int
        let destination: UnsafeMutableRawPointer
        let count: Int
    }

    struct SpanBatch {
        let descriptor: Int32
        let offset: Int64
        var totalLength: Int
        var usefulBytes: Int
        var bounce: UnsafeMutableRawPointer?
        var targets: [SpanTarget]

        var request: Request {
            Request(
                descriptor: descriptor,
                offset: offset,
                destination: bounce ?? targets[0].destination,
                count: totalLength
            )
        }

        mutating func allocateBounceIfNeeded() {
            guard targets.count > 1, bounce == nil else { return }
            bounce = UnsafeMutableRawPointer.allocate(
                byteCount: SlotBuffer.padded(totalLength),
                alignment: SlotBuffer.page
            )
        }

        mutating func scatterAndRelease() {
            guard let ptr = bounce else { return }
            bounce = nil
            defer { ptr.deallocate() }
            for target in targets {
                target.destination.copyMemory(from: ptr + target.relativeOffset, byteCount: target.count)
            }
        }

        mutating func releaseBounceOnly() {
            guard let ptr = bounce else { return }
            bounce = nil
            ptr.deallocate()
        }

        func deallocateBounce() {
            bounce?.deallocate()
        }
    }

    static func coalesceContiguous(_ requests: Span<Request>) -> [Request] {
        var sorted: [Request] = []
        sorted.reserveCapacity(requests.count)
        for index in 0 ..< requests.count where requests[index].count > 0 {
            sorted.append(requests[index])
        }
        guard !sorted.isEmpty else { return [] }
        sorted.sort { ($0.descriptor, $0.offset) < ($1.descriptor, $1.offset) }
        var coalesced: [Request] = []
        coalesced.reserveCapacity(sorted.count)
        var current = sorted[0]
        for next in sorted.dropFirst() {
            let expectedOffset = current.offset + Int64(current.count)
            let expectedDest = current.destination + current.count
            if next.descriptor == current.descriptor,
               next.offset == expectedOffset,
               next.destination == expectedDest,
               current.count + next.count <= coalesceMaxSpanBytes {
                current = Request(
                    descriptor: current.descriptor,
                    offset: current.offset,
                    destination: current.destination,
                    count: current.count + next.count
                )
            } else {
                coalesced.append(current)
                current = next
            }
        }
        coalesced.append(current)
        return coalesced
    }

    static func buildSpanBatches(_ requests: Span<Request>) -> [SpanBatch] {
        let coalesced = coalesceContiguous(requests)
        guard let first = coalesced.first else { return [] }
        var out: [SpanBatch] = []
        out.reserveCapacity(coalesced.count)
        var current = SpanBatch(
            descriptor: first.descriptor,
            offset: first.offset,
            totalLength: first.count,
            usefulBytes: first.count,
            bounce: nil,
            targets: [SpanTarget(relativeOffset: 0, destination: first.destination, count: first.count)]
        )
        var currentEnd = first.offset + Int64(first.count)
        for next in coalesced.dropFirst() {
            let nextEnd = next.offset + Int64(next.count)
            let mergedEnd = max(currentEnd, nextEnd)
            let mergedSpan64 = mergedEnd - current.offset
            let gap = next.offset - currentEnd
            let nextUseful = current.usefulBytes + next.count
            let gapOK = gap <= Int64(smallGapLimit)
                || (gap <= Int64(largeGapLimit) && nextUseful * 2 >= Int(mergedSpan64))
            if next.descriptor == current.descriptor,
               mergedSpan64 <= Int64(coalesceMaxSpanBytes),
               gapOK {
                let relative = Int(next.offset - current.offset)
                current.targets.append(
                    SpanTarget(relativeOffset: relative, destination: next.destination, count: next.count)
                )
                current.totalLength = Int(mergedSpan64)
                current.usefulBytes = nextUseful
                currentEnd = mergedEnd
            } else {
                current.allocateBounceIfNeeded()
                out.append(current)
                current = SpanBatch(
                    descriptor: next.descriptor,
                    offset: next.offset,
                    totalLength: next.count,
                    usefulBytes: next.count,
                    bounce: nil,
                    targets: [SpanTarget(relativeOffset: 0, destination: next.destination, count: next.count)]
                )
                currentEnd = nextEnd
            }
        }
        current.allocateBounceIfNeeded()
        out.append(current)
        return out
    }
}
