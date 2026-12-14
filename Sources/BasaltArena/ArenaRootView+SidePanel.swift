import BasaltEnvs
import SwiftUI

extension ArenaRootView {
    var sidePanel: some View {
        VStack(alignment: .leading, spacing: 10) {
            if store.mode.isPuzzleMode {
                puzzleCard
            } else {
                positionNotationCard
            }

            Text("Moves (\(store.moveHistory.count))")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 4) {
                if store.moveHistory.isEmpty {
                    Text("No moves played yet.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(store.moveHistory.suffix(8)) { item in
                        HStack {
                            Text("\(item.ply).")
                                .font(.system(.caption, design: .monospaced))
                                .foregroundStyle(.secondary)
                            Text(item.actor)
                                .font(.caption.weight(.medium))
                            Spacer()
                            Text(item.notation)
                                .font(.system(.caption, design: .monospaced).bold())
                        }
                    }
                }
            }
            .frame(maxWidth: .infinity, minHeight: 110, alignment: .topLeading)
            .padding(8)
            .background(Color.secondary.opacity(0.08))
            .clipShape(RoundedRectangle(cornerRadius: 6))

            Text("Model Output (REST /v1/chat/completions)")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
            Text(store.modelTranscript.isEmpty ? "No model reply yet." : store.modelTranscript)
                .font(.system(.caption, design: .monospaced))
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                .textSelection(.enabled)
                .padding(8)
                .background(Color.secondary.opacity(0.08))
                .clipShape(RoundedRectangle(cornerRadius: 6))
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    private var puzzleCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 4) {
                ForEach(ArenaCorpusKind.allCases) { kind in
                    Button(kind.rawValue) { store.selectCorpus(kind) }
                        .buttonStyle(.bordered)
                        .tint(store.corpusKind == kind ? .accentColor : .secondary)
                        .controlSize(.mini)
                }
                Spacer()
                Text("Score: \(store.puzzlesSolved)/\(store.puzzlesAttempted)")
                    .font(.caption.monospacedDigit().bold())
            }
            switch store.game {
            case .chess, .chess960:
                if let puzzle = store.currentChessPuzzle() {
                    let count = store.game == .chess960 ? store.chess960Puzzles.count : store.chessPuzzles.count
                    Text("White to move • Mate in \(puzzle.mateIn) • #\(store.currentPuzzleIndex + 1)/\(count)")
                        .font(.subheadline.bold())
                    Text(puzzle.fen)
                        .font(.system(.caption2, design: .monospaced))
                        .textSelection(.enabled)
                }
            case .checkers:
                if let puzzle = store.currentCheckersPuzzle() {
                    Text("Side \(puzzle.sideToMove) • Win in \(puzzle.winInPlies) hops • #\(store.currentPuzzleIndex + 1)/\(store.checkersPuzzles.count)")
                        .font(.subheadline.bold())
                    Text(puzzle.pdn)
                        .font(.system(.caption2, design: .monospaced))
                        .textSelection(.enabled)
                }
            case .draughts100:
                if let puzzle = store.currentDraughts100Puzzle() {
                    Text("Side \(puzzle.sideToMove) • Win in \(puzzle.winInPlies) hops • #\(store.currentPuzzleIndex + 1)/\(store.draughts100Puzzles.count)")
                        .font(.subheadline.bold())
                    Text(puzzle.pdn)
                        .font(.system(.caption2, design: .monospaced))
                        .textSelection(.enabled)
                }
            }
        }
        .padding(10)
        .background(Color.accentColor.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }

    private var positionNotationCard: some View {
        let notationTitle: String
        let notationBody: String
        switch store.game {
        case .chess, .chess960:
            notationTitle = "FEN"
            notationBody = store.chess.fen
        case .checkers:
            notationTitle = "PDN"
            notationBody = store.checkers.pdn
        case .draughts100:
            notationTitle = "PDN"
            notationBody = store.draughts100.pdn
        }
        return VStack(alignment: .leading, spacing: 4) {
            Text(notationTitle)
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
            Text(notationBody)
                .font(.system(.caption2, design: .monospaced))
                .textSelection(.enabled)
            if store.game == .chess960 {
                Text("XFEN: \(store.chess.xfen)")
                    .font(.system(.caption2, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.secondary.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: 6))
    }
}
