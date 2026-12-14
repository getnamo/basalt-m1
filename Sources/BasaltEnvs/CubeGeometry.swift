public enum CubeGeometry {
    public struct Sticker: Hashable, Sendable {
        public var position: SIMD3<Int>
        public var normal: SIMD3<Int>

        public init(position: SIMD3<Int>, normal: SIMD3<Int>) {
            self.position = position
            self.normal = normal
        }
    }

    public static let stickers2x2 = stickers(size: 2, includeCenter: true)
    public static let stickers3x3 = stickers(size: 3, includeCenter: false)
    public static let stickers4x4 = stickers(size: 4, includeCenter: true)
    public static let stickers5x5 = stickers(size: 5, includeCenter: true)

    public static let moves2x2 = buildMoves(stickers: stickers2x2, size: 2, faces: [0, 2, 4], widths: [1])
    public static let moves3x3 = buildMoves(stickers: stickers3x3, size: 3, faces: Array(0 ..< 6), widths: [1])
    public static let moves4x4 = buildMoves(stickers: stickers4x4, size: 4, faces: Array(0 ..< 6), widths: [1, 2])
    public static let moves5x5 = buildMoves(stickers: stickers5x5, size: 5, faces: Array(0 ..< 6), widths: [1, 2])

    public static func stickers(size: Int, includeCenter: Bool) -> [Sticker] {
        guard size >= 2 else { return [] }
        let coords = stride(from: -(size - 1), through: size - 1, by: 2)
        var all: [Sticker] = []
        all.reserveCapacity(6 * size * size)
        for face in 0 ..< 6 {
            let axis = face / 2
            let sign = face % 2 == 0 ? 1 : -1
            for first in coords {
                for second in coords {
                    if !includeCenter && first == 0 && second == 0 { continue }
                    var position = SIMD3<Int>.zero
                    position[axis] = sign * size
                    position[(axis + 1) % 3] = first
                    position[(axis + 2) % 3] = second
                    var normal = SIMD3<Int>.zero
                    normal[axis] = sign
                    all.append(Sticker(position: position, normal: normal))
                }
            }
        }
        return all
    }

    public static func rotated(_ vector: SIMD3<Int>, around axis: Int) -> SIMD3<Int> {
        var result = vector
        let first = (axis + 1) % 3
        let second = (axis + 2) % 3
        result[first] = -vector[second]
        result[second] = vector[first]
        return result
    }

    public static func quarterTurn(
        stickers: [Sticker],
        size: Int,
        face: Int,
        width: Int
    ) -> [UInt8] {
        let axis = face / 2
        let sign = face % 2 == 0 ? 1 : -1
        let threshold = size + 1 - 2 * width
        var indexBySticker: [Sticker: Int] = [:]
        indexBySticker.reserveCapacity(stickers.count)
        for (index, sticker) in stickers.enumerated() {
            indexBySticker[sticker] = index
        }
        var source = (0 ..< stickers.count).map { UInt8($0) }
        for (index, sticker) in stickers.enumerated() where sticker.position[axis] * sign >= threshold {
            let moved = Sticker(
                position: rotated(sticker.position, around: axis),
                normal: rotated(sticker.normal, around: axis))
            guard let destination = indexBySticker[moved] else { continue }
            source[destination] = UInt8(index)
        }
        return source
    }

    private static func buildMoves(
        stickers: [Sticker],
        size: Int,
        faces: [Int],
        widths: [Int]
    ) -> [UInt8] {
        var table: [UInt8] = []
        table.reserveCapacity(faces.count * widths.count * 3 * stickers.count)
        for face in faces {
            for width in widths {
                let quarter = quarterTurn(stickers: stickers, size: size, face: face, width: width)
                let half = quarter.map { quarter[Int($0)] }
                let threeQuarters = half.map { quarter[Int($0)] }
                table += quarter + half + threeQuarters
            }
        }
        return table
    }
}

extension CubeGeometry {
    public static func obtmAction(_ token: String) -> Int? {
        guard let first = token.first else { return nil }
        let faces: [Character: Int] = ["R": 0, "L": 1, "U": 2, "D": 3, "F": 4, "B": 5]
        guard let face = faces[first] else { return nil }
        var rest = token.dropFirst()
        let width: Int
        if rest.first == "w" {
            width = 1
            rest = rest.dropFirst()
        } else {
            width = 0
        }
        let turn: Int
        switch rest {
        case "": turn = face % 2 == 0 ? 2 : 0
        case "2": turn = 1
        case "'": turn = face % 2 == 0 ? 0 : 2
        default: return nil
        }
        return face * 6 + width * 3 + turn
    }

    public static func obtmSequence(_ text: String) -> [Int] {
        text.split(separator: " ").compactMap { obtmAction(String($0)) }
    }
}

public enum CubeMoveNormalizer {
    public static func normalize2x2(_ moves: [Int]) -> [Int] {
        var current = moves
        var changed = true
        while changed {
            changed = false
            var next: [Int] = []
            for move in current {
                guard move >= 0, move < 9 else { continue }
                if let last = next.last, last / 3 == move / 3 {
                    let sum = ((last % 3) + 1 + (move % 3) + 1) % 4
                    next.removeLast()
                    if sum != 0 { next.append((move / 3) * 3 + (sum - 1)) }
                    changed = true
                } else {
                    next.append(move)
                }
            }
            current = next
        }
        return current
    }

    public static func normalize3x3(_ moves: [Int]) -> [Int] {
        normalizeAxisCommuting(moves, blocksPerFace: 1, actionLimit: 18)
    }

    public static func normalizeOBTM(_ moves: [Int]) -> [Int] {
        normalizeAxisCommuting(moves, blocksPerFace: 2, actionLimit: 36)
    }

    private static func normalizeAxisCommuting(
        _ moves: [Int],
        blocksPerFace: Int,
        actionLimit: Int
    ) -> [Int] {
        let blocksPerAxis = 2 * blocksPerFace
        let movesPerAxis = blocksPerAxis * 3
        var current = moves.filter { $0 >= 0 && $0 < actionLimit }
        var changed = true
        while changed {
            changed = false
            var out: [Int] = []
            out.reserveCapacity(current.count)
            var index = 0
            while index < current.count {
                let axis = current[index] / movesPerAxis
                var turns = [Int](repeating: 0, count: blocksPerAxis)
                var end = index
                while end < current.count, current[end] / movesPerAxis == axis {
                    let rem = current[end] % movesPerAxis
                    let block = rem / 3
                    turns[block] = (turns[block] + (rem % 3) + 1) % 4
                    end += 1
                }
                var emitted: [Int] = []
                for block in 0 ..< blocksPerAxis where turns[block] != 0 {
                    emitted.append(axis * movesPerAxis + block * 3 + (turns[block] - 1))
                }
                if emitted.count != (end - index) || emitted != Array(current[index ..< end]) {
                    changed = true
                }
                out += emitted
                index = end
            }
            current = out
        }
        return current
    }
}
