import BasaltEnvs
import SwiftUI

struct Draughts100BoardView: View {
    let draughts: Draughts100
    let selectedPDN: Int?
    let legalTargets: Set<Int>
    let lastMoveSquares: Set<Int>
    let onTapPDN: (Int) -> Void

    private let lightSquare = Color(red: 0.94, green: 0.89, blue: 0.78)
    private let darkSquare = Color(red: 0.36, green: 0.25, blue: 0.18)

    var body: some View {
        VStack(spacing: 0) {
            ForEach(0 ..< 10, id: \.self) { row in
                HStack(spacing: 0) {
                    ForEach(0 ..< 10, id: \.self) { col in
                        draughtsCell(row: row, col: col)
                    }
                }
            }
        }
        .aspectRatio(1, contentMode: .fit)
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.primary.opacity(0.25), lineWidth: 1.5))
    }

    private func draughtsCell(row: Int, col: Int) -> some View {
        let pdn = Draughts100.pdnSquare(fromCoordinates: row, col: col)
        let piece = pdn.flatMap { draughts.displayPiece(atPDNSquare: $0) }
        let isSelected = pdn != nil && selectedPDN == pdn
        let isTarget = pdn != nil && legalTargets.contains(pdn!)
        let isLastMove = pdn != nil && lastMoveSquares.contains(pdn!)
        return ZStack {
            Rectangle().fill(pdn == nil ? lightSquare : darkSquare)
            if isLastMove { Color.yellow.opacity(0.25) }
            if isSelected { Color.blue.opacity(0.38) }
            if let pdn {
                Text("\(pdn)")
                    .font(.system(size: 8, weight: .semibold, design: .monospaced))
                    .foregroundStyle(Color.white.opacity(0.55))
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                    .padding(2)
            }
            if let piece {
                pieceMarker(piece)
            }
            if isTarget {
                Circle()
                    .stroke(Color.green, lineWidth: 2.5)
                    .frame(width: 18, height: 18)
            }
        }
        .contentShape(Rectangle())
        .onTapGesture {
            if let pdn { onTapPDN(pdn) }
        }
    }

    private func pieceMarker(_ piece: Draughts100DisplayPiece) -> some View {
        ZStack {
            Circle()
                .fill(piece.isWhite ? Color(white: 0.94) : Color(red: 0.15, green: 0.15, blue: 0.17))
                .overlay(Circle().stroke(piece.isWhite ? Color.gray : Color.black, lineWidth: 1.5))
                .padding(5)
                .opacity(piece.isCapturedMidTurn ? 0.35 : 1.0)
            if piece.isKing {
                Text("♛")
                    .font(.system(size: 13, weight: .bold))
                    .foregroundStyle(piece.isWhite ? Color.orange : Color.yellow)
                    .opacity(piece.isCapturedMidTurn ? 0.45 : 1.0)
            }
            if piece.isCapturedMidTurn {
                Text("✕")
                    .font(.system(size: 14, weight: .bold))
                    .foregroundStyle(Color.red.opacity(0.85))
            }
        }
    }
}
