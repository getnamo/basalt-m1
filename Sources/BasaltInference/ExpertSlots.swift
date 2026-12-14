import BasaltCore
import Foundation
import MLX

enum ExpertReader {
    struct Request {
        let descriptor: Int32
        let offset: Int64
        let destination: UnsafeMutableRawPointer
        let count: Int
    }

    static let batch = 16
    static let window = 64

    struct InFlight: ~Copyable {
        private var batches: [ExpertReader.SpanBatch]
        private var blocks: UnsafeMutableBufferPointer<aiocb>?
        private var submitted: [Bool]

        init(_ requests: Span<Request>) {
            var planned = ExpertReader.buildSpanBatches(requests)
            if planned.count > ExpertReader.window {
                let split = planned.count - ExpertReader.window
                for start in stride(from: 0, to: split, by: ExpertReader.window) {
                    let end = min(split, start + ExpertReader.window)
                    var head = Self.takeSlice(&planned, range: start ..< end)
                    InFlight(ownedBatches: &head).finish()
                }
                var tail = Self.takeSlice(&planned, range: split ..< planned.count)
                self.init(ownedBatches: &tail)
                return
            }
            self.init(ownedBatches: &planned)
        }

        init(_ requests: [Request]) {
            self.init(requests.span)
        }

        init(ownedBatches: inout [ExpertReader.SpanBatch]) {
            let owned = ownedBatches
            for index in ownedBatches.indices { ownedBatches[index].bounce = nil }
            guard !owned.isEmpty else {
                batches = []
                blocks = nil
                submitted = []
                return
            }
            let buffer = UnsafeMutableBufferPointer<aiocb>.allocate(capacity: owned.count)
            for index in 0 ..< owned.count {
                let request = owned[index].request
                var block = aiocb()
                (block.aio_fildes, block.aio_offset, block.aio_buf) = (request.descriptor, off_t(request.offset), request.destination)
                (block.aio_nbytes, block.aio_lio_opcode) = (request.count, LIO_READ)
                buffer.initializeElement(at: index, to: block)
            }
            var accepted = [Bool](repeating: false, count: owned.count)
            for start in stride(from: 0, to: owned.count, by: batch) {
                let count = min(batch, owned.count - start)
                var list: [16 of UnsafeMutablePointer<aiocb>?] = .init(repeating: nil)
                for offset in 0 ..< count { list[offset] = buffer.baseAddress! + start + offset }
                var span = list.mutableSpan
                let rc = span.withUnsafeMutableBufferPointer { lio_listio(LIO_NOWAIT, $0.baseAddress, Int32(count), nil) }
                if rc == 0 {
                    for offset in 0 ..< count { accepted[start + offset] = true }
                } else {
                    for offset in 0 ..< count {
                        let ptr = buffer.baseAddress! + start + offset
                        if aio_error(ptr) != -1 || aio_read(ptr) == 0 {
                            accepted[start + offset] = true
                        }
                    }
                }
            }
            batches = owned
            blocks = buffer
            submitted = accepted
        }

        private static func takeSlice(_ planned: inout [ExpertReader.SpanBatch], range: Range<Int>) -> [ExpertReader.SpanBatch] {
            let slice = Array(planned[range])
            for index in range { planned[index].bounce = nil }
            return slice
        }

        mutating func drain() {
            guard let buffer = blocks else { return }
            blocks = nil
            defer {
                buffer.deinitialize()
                buffer.deallocate()
                for index in batches.indices { batches[index].releaseBounceOnly() }
            }
            for index in 0 ..< buffer.count where !submitted[index] {
                let block = buffer[index]
                guard let destination = block.aio_buf else { continue }
                let full = UnsafeMutableRawBufferPointer(start: destination, count: block.aio_nbytes)
                let read = ExpertReader.pread(block.aio_fildes, into: full, at: Int64(block.aio_offset))
                precondition(read == block.aio_nbytes, "expert streaming: read \(read) of \(block.aio_nbytes) bytes at \(block.aio_offset): \(String(cString: strerror(errno)))")
            }
            ExpertReader.waitAll(buffer, submitted: submitted)
            for index in 0 ..< buffer.count where submitted[index] {
                let block = buffer[index]
                let ptr = buffer.baseAddress! + index
                let count = ExpertReader.collectReturn(ptr)
                guard count < block.aio_nbytes, let destination = block.aio_buf else { continue }
                let rest = UnsafeMutableRawBufferPointer(start: destination + count, count: block.aio_nbytes - count)
                let read = ExpertReader.pread(block.aio_fildes, into: rest, at: Int64(block.aio_offset) + Int64(count))
                precondition(read == rest.count, "expert streaming: read \(count + read) of \(block.aio_nbytes) bytes at \(block.aio_offset): \(String(cString: strerror(errno)))")
            }
            for index in batches.indices {
                batches[index].scatterAndRelease()
            }
        }

        consuming func finish() {
            drain()
        }

        deinit {
            if let buffer = blocks {
                for index in 0 ..< buffer.count where submitted[index] {
                    ExpertReader.cancelAndWait(buffer.baseAddress! + index)
                }
                buffer.deinitialize()
                buffer.deallocate()
            }
            for index in batches.indices {
                batches[index].deallocateBounce()
            }
        }
    }
}

extension ExpertReader {
    static func waitAll(_ buffer: UnsafeMutableBufferPointer<aiocb>, submitted: [Bool]) {
        var pending: [UnsafePointer<aiocb>?] = []
        var pendingIndices: [Int] = []
        pending.reserveCapacity(buffer.count)
        pendingIndices.reserveCapacity(buffer.count)
        var previousPending = Int.max
        var stalledTicks = 0
        while true {
            pending.removeAll(keepingCapacity: true)
            pendingIndices.removeAll(keepingCapacity: true)
            for index in 0 ..< buffer.count where submitted[index] {
                let ptr = buffer.baseAddress! + index
                if aio_error(ptr) == EINPROGRESS {
                    pending.append(UnsafePointer(ptr))
                    pendingIndices.append(index)
                }
            }
            if pending.isEmpty { break }
            if pending.count < previousPending {
                previousPending = pending.count
                stalledTicks = 0
            } else {
                stalledTicks += 1
            }
            if stalledTicks >= 2 {
                for index in pendingIndices {
                    let ptr = buffer.baseAddress! + index
                    _ = aio_cancel(ptr.pointee.aio_fildes, ptr)
                }
                stalledTicks = 0
                continue
            }
            pending.withUnsafeBufferPointer { ptrs in
                var recheck = timespec(tv_sec: 0, tv_nsec: 5_000_000)
                _ = aio_suspend(ptrs.baseAddress, Int32(ptrs.count), &recheck)
            }
        }
    }

    static func collectReturn(_ block: UnsafeMutablePointer<aiocb>) -> Int {
        let err = aio_error(block)
        if err == -1 { return 0 }
        let ret = aio_return(block)
        return err == 0 ? max(0, ret) : 0
    }

    static func cancelAndWait(_ block: UnsafeMutablePointer<aiocb>) {
        if aio_error(block) == EINPROGRESS, aio_cancel(block.pointee.aio_fildes, block) == AIO_NOTCANCELED {
            while aio_error(block) == EINPROGRESS {
                var pending: [1 of UnsafePointer<aiocb>?] = [UnsafePointer(block)]
                var span = pending.mutableSpan
                var recheck = timespec(tv_sec: 0, tv_nsec: 1_000_000)
                _ = span.withUnsafeMutableBufferPointer { aio_suspend($0.baseAddress, 1, &recheck) }
            }
        }
        _ = collectReturn(block)
    }

    static let coalesceMaxSpanBytes = 4_194_304

    static func read(_ requests: Span<Request>) {
        guard !requests.isEmpty else { return }
        if requests.count == 1 {
            let single = requests[0]
            guard single.count > 0 else { return }
            let buffer = UnsafeMutableRawBufferPointer(start: single.destination, count: single.count)
            let read = ExpertReader.pread(single.descriptor, into: buffer, at: single.offset)
            precondition(read == single.count, "expert streaming: read \(read) of \(single.count) bytes at \(single.offset)")
            return
        }
        var batches = buildSpanBatches(requests)
        guard !batches.isEmpty else { return }
        if batches.count == 1 && batches[0].targets.count == 1 {
            let single = batches[0].request
            let buffer = UnsafeMutableRawBufferPointer(start: single.destination, count: single.count)
            let read = ExpertReader.pread(single.descriptor, into: buffer, at: single.offset)
            precondition(read == single.count, "expert streaming: read \(read) of \(single.count) bytes at \(single.offset)")
            return
        }
        for start in stride(from: 0, to: batches.count, by: window) {
            let end = min(start + window, batches.count)
            var slice = Array(batches[start ..< end])
            for idx in start ..< end { batches[idx].bounce = nil }
            InFlight(ownedBatches: &slice).finish()
        }
    }

    static func read(_ requests: [Request]) {
        read(requests.span)
    }

    static func pread(_ descriptor: Int32, into buffer: UnsafeMutableRawBufferPointer, at offset: Int64) -> Int {
        var done = 0
        while done < buffer.count {
            let count = Darwin.pread(descriptor, buffer.baseAddress! + done, buffer.count - done, off_t(offset) + off_t(done))
            if count < 0, errno == EINTR { continue }
            guard count > 0 else { return done }
            done += count
        }
        return done
    }
}

struct SlotBuffer: ~Copyable {
    static let page = 16_384

    let tensor: ExpertTensor
    let slots: Int
    private let pointer: UnsafeMutableRawPointer
    private let allocationBytes: Int
    private(set) var wiredBytes: Int = 0
    let array: MLXArray
    let stride: Int

    init(slots: Int, tensor: ExpertTensor) throws(BasaltError) {
        precondition(slots > 0, "SlotBuffer requires at least one slot")
        let padded = Self.padded(slots * tensor.expertBytes)
        let pointer = UnsafeMutableRawPointer.allocate(byteCount: padded, alignment: Self.page)
        let flat = MLXArray(rawPointer: pointer, [padded], dtype: .uint8) { pointer.deallocate() }
        let array = flat[0 ..< slots * tensor.expertBytes].view(dtype: tensor.dtype).reshaped([slots] + tensor.shape)
        eval(array)
        guard Self.address(of: flat) == UnsafeRawPointer(pointer), Self.address(of: array) == UnsafeRawPointer(pointer) else {
            throw .inferenceError("expert streaming: Metal did not wrap the expert slot buffer in place, so slots cannot be filled from disk")
        }
        self.tensor = tensor
        self.slots = slots
        self.pointer = pointer
        self.allocationBytes = padded
        self.array = array
        stride = tensor.expertBytes
    }

    var byteCount: Int { slots * stride }

    @discardableResult
    mutating func lockMemory(bytes: Int) -> Int {
        let pageAligned = (min(max(0, bytes), allocationBytes) / Self.page) * Self.page
        guard pageAligned > 0 else { return 0 }
        if wiredBytes > 0 {
            _ = Darwin.munlock(pointer, wiredBytes)
            wiredBytes = 0
        }
        guard Darwin.mlock(pointer, pageAligned) == 0 else { return 0 }
        wiredBytes = pageAligned
        return pageAligned
    }

    deinit {
        if wiredBytes > 0 {
            _ = Darwin.munlock(pointer, wiredBytes)
        }
    }

    static func padded(_ bytes: Int) -> Int { max(1, (bytes + page - 1) / page) * page }

    static func address(of array: MLXArray) -> UnsafeRawPointer? {
        array.asData(access: .noCopy).data.withUnsafeBytes { $0.baseAddress }
    }

    borrowing func destination(slot: Int) -> UnsafeMutableRawPointer {
        precondition(slot >= 0 && slot < slots, "expert slot \(slot) out of bounds 0..<\(slots)")
        return pointer + slot * stride
    }
}
