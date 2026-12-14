import BasaltEnvs
import SwiftUI

struct ChessBoardView: View {
    let chess: Chess
    let selectedSquare: Int?
    let legalTargets: Set<Int>
    let lastMoveSquares: Set<Int>
    let onTapSquare: (Int) -> Void

    private let lightSquare = Color(red: 0.93, green: 0.90, blue: 0.82)
    private let darkSquare = Color(red: 0.45, green: 0.56, blue: 0.41)

    var body: some View {
        VStack(spacing: 0) {
            ForEach(Array(stride(from: 7, through: 0, by: -1)), id: \.self) { rank in
                HStack(spacing: 0) {
                    ForEach(0 ..< 8, id: \.self) { file in
                        let absSquare = rank * 8 + file
                        let isLight = (rank + file) % 2 == 1
                        chessCell(absSquare: absSquare, isLight: isLight, rank: rank, file: file)
                    }
                }
            }
        }
        .aspectRatio(1, contentMode: .fit)
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.primary.opacity(0.25), lineWidth: 1.5))
    }

    private func chessCell(absSquare: Int, isLight: Bool, rank: Int, file: Int) -> some View {
        let piece = chess.boardPiece(atAbsoluteSquare: absSquare)
        let isSelected = selectedSquare == absSquare
        let isTarget = legalTargets.contains(absSquare)
        let isLastMove = lastMoveSquares.contains(absSquare)
        return ZStack {
            Rectangle().fill(isLight ? lightSquare : darkSquare)
            if isLastMove { Color.yellow.opacity(0.32) }
            if isSelected { Color.blue.opacity(0.38) }
            if let piece {
                Text(symbol(kind: piece.kind, isWhite: piece.isWhite))
                    .font(.system(size: 32, weight: .regular))
                    .foregroundStyle(piece.isWhite ? Color.white : Color(white: 0.1))
                    .shadow(color: piece.isWhite ? .black.opacity(0.65) : .clear, radius: 1, x: 0, y: 1)
            }
            if isTarget {
                Circle()
                    .fill(piece == nil ? Color.black.opacity(0.26) : Color.red.opacity(0.45))
                    .frame(width: piece == nil ? 14 : 38, height: piece == nil ? 14 : 38)
            }
            if file == 0 {
                Text("\(rank + 1)")
                    .font(.system(size: 9, weight: .semibold, design: .monospaced))
                    .foregroundStyle(isLight ? darkSquare : lightSquare)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                    .padding(2)
            }
            if rank == 0 {
                Text(String(Character(UnicodeScalar(97 + file)!)))
                    .font(.system(size: 9, weight: .semibold, design: .monospaced))
                    .foregroundStyle(isLight ? darkSquare : lightSquare)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomTrailing)
                    .padding(2)
            }
        }
        .contentShape(Rectangle())
        .onTapGesture { onTapSquare(absSquare) }
    }

    private func symbol(kind: UInt8, isWhite: Bool) -> String {
        switch (kind, isWhite) {
        case (ChessPiece.king, true): "♔"
        case (ChessPiece.queen, true): "♕"
        case (ChessPiece.rook, true): "♖"
        case (ChessPiece.bishop, true): "♗"
        case (ChessPiece.knight, true): "♘"
        case (ChessPiece.pawn, true): "♙"
        case (ChessPiece.king, false): "♚"
        case (ChessPiece.queen, false): "♛"
        case (ChessPiece.rook, false): "♜"
        case (ChessPiece.bishop, false): "♝"
        case (ChessPiece.knight, false): "♞"
        default: "♟"
        }
    }
}

struct CheckersBoardView: View {
    let checkers: Checkers
    let selectedPDN: Int?
    let legalTargets: Set<Int>
    let lastMoveSquares: Set<Int>
    let onTapPDN: (Int) -> Void

    private let lightSquare = Color(red: 0.94, green: 0.89, blue: 0.78)
    private let darkSquare = Color(red: 0.36, green: 0.25, blue: 0.18)

    var body: some View {
        VStack(spacing: 0) {
            ForEach(0 ..< 8, id: \.self) { row in
                HStack(spacing: 0) {
                    ForEach(0 ..< 8, id: \.self) { col in
                        checkersCell(row: row, col: col)
                    }
                }
            }
        }
        .aspectRatio(1, contentMode: .fit)
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.primary.opacity(0.25), lineWidth: 1.5))
    }

    private func checkersCell(row: Int, col: Int) -> some View {
        let pdn = Checkers.pdnSquare(fromCoordinates: row, col: col)
        let piece = pdn.flatMap { checkers.displayPiece(atPDNSquare: $0) }
        let isSelected = pdn != nil && selectedPDN == pdn
        let isTarget = pdn != nil && legalTargets.contains(pdn!)
        let isLastMove = pdn != nil && lastMoveSquares.contains(pdn!)
        return ZStack {
            Rectangle().fill(pdn == nil ? lightSquare : darkSquare)
            if isLastMove { Color.yellow.opacity(0.25) }
            if isSelected { Color.blue.opacity(0.38) }
            if let pdn {
                Text("\(pdn)")
                    .font(.system(size: 9, weight: .semibold, design: .monospaced))
                    .foregroundStyle(Color.white.opacity(0.55))
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                    .padding(3)
            }
            if let piece {
                Circle()
                    .fill(piece.isWhite ? Color(white: 0.94) : Color(red: 0.15, green: 0.15, blue: 0.17))
                    .overlay(Circle().stroke(piece.isWhite ? Color.gray : Color.black, lineWidth: 2))
                    .padding(7)
                if piece.isKing {
                    Text("♛")
                        .font(.system(size: 16, weight: .bold))
                        .foregroundStyle(piece.isWhite ? Color.orange : Color.yellow)
                }
            }
            if isTarget {
                Circle()
                    .stroke(Color.green, lineWidth: 3)
                    .frame(width: 24, height: 24)
            }
        }
        .contentShape(Rectangle())
        .onTapGesture {
            if let pdn { onTapPDN(pdn) }
        }
    }
}
