import BasaltEnvs
import SwiftUI

public struct ArenaRootView: View {
    @Bindable var store: ArenaStore
    @State private var showServerPopover = false

    public init(store: ArenaStore) {
        self.store = store
    }

    public var body: some View {
        VStack(spacing: 12) {
            topControls
            if store.game == .chess960 && !store.mode.isPuzzleMode {
                chess960Bar
            }
            if store.game.isChessFamily && !store.mode.isPuzzleMode {
                rapidClockHUD
            }
            HStack(alignment: .top, spacing: 16) {
                boardColumn
                sidePanel
            }
        }
        .padding(16)
        .frame(minWidth: 920, minHeight: 620)
        .task { await store.connectServer() }
    }

    private var topControls: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                ForEach(ArenaGame.allCases) { item in
                    Button(LocalizedStringKey(item.rawValue)) { store.selectGame(item) }
                        .buttonStyle(.bordered)
                        .tint(store.game == item ? .accentColor : .secondary)
                        .controlSize(.small)
                        .disabled(store.mode.isPuzzleMode)
                }
                Spacer()
                Button(store.selectedModel.isEmpty ? "REST: \(store.serverURLText)" : store.selectedModel) {
                    showServerPopover.toggle()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .popover(isPresented: $showServerPopover) {
                    VStack(alignment: .leading, spacing: 8) {
                        TextField("REST Server URL", text: $store.serverURLText)
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 240)
                        TextField("Model ID (optional)", text: $store.selectedModel)
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 240)
                        Button("Connect") {
                            showServerPopover = false
                            Task { await store.connectServer() }
                        }
                    }
                    .padding(12)
                }
            }
            HStack(spacing: 4) {
                ForEach(ArenaMode.allCases) { item in
                    Button(LocalizedStringKey(item.rawValue)) { store.selectMode(item) }
                        .buttonStyle(.bordered)
                        .tint(store.mode == item ? .accentColor : .secondary)
                        .controlSize(.small)
                }
            }
        }
    }

    private var boardColumn: some View {
        VStack(alignment: .leading, spacing: 10) {
            Group {
                switch store.game {
                case .chess, .chess960:
                    ChessBoardView(
                        chess: store.chess,
                        selectedSquare: store.selectedSquare,
                        legalTargets: store.selectedSquare.map { store.legalChessDestinations(from: $0) } ?? [],
                        lastMoveSquares: store.lastMoveSquares,
                        onTapSquare: { store.tapChessSquare($0) }
                    )
                case .checkers:
                    CheckersBoardView(
                        checkers: store.checkers,
                        selectedPDN: store.selectedSquare,
                        legalTargets: store.selectedSquare.map { store.legalCheckersDestinations(from: $0) } ?? [],
                        lastMoveSquares: store.lastMoveSquares,
                        onTapPDN: { store.tapCheckersSquare($0) }
                    )
                case .draughts100:
                    Draughts100BoardView(
                        draughts: store.draughts100,
                        selectedPDN: store.selectedSquare,
                        legalTargets: store.selectedSquare.map { store.legalDraughts100Destinations(from: $0) } ?? [],
                        lastMoveSquares: store.lastMoveSquares,
                        onTapPDN: { store.tapDraughts100Square($0) }
                    )
                }
            }
            .frame(width: 440, height: 440)

            HStack(spacing: 10) {
                Circle()
                    .fill(store.isThinking ? Color.orange : Color.green)
                    .frame(width: 8, height: 8)
                Text(store.statusText)
                    .font(.headline)
                Spacer()
                if let verdict = store.lastPuzzleVerdict {
                    Text(verdict ? "SOLVED" : "INCORRECT")
                        .font(.caption.bold())
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(verdict ? Color.green.opacity(0.2) : Color.red.opacity(0.2))
                        .foregroundStyle(verdict ? Color.green : Color.red)
                        .clipShape(Capsule())
                }
            }

            actionButtons
        }
    }

    private var actionButtons: some View {
        HStack(spacing: 8) {
            if store.mode.isPuzzleMode {
                Button("Solve with Model") {
                    Task { await store.solveCurrentPuzzleWithModel() }
                }
                .disabled(store.isThinking)
                Button("Show Solution") { store.replayExpectedSolution() }
                Button("Prev") { store.selectPuzzle(at: store.currentPuzzleIndex - 1) }
                Button("Next") { store.selectPuzzle(at: store.currentPuzzleIndex + 1) }
                Button("Reset") { store.applyCurrentPuzzlePosition() }
            } else {
                Button("New Game") { store.resetLiveBoard() }
                Button("Model Move") {
                    Task { await store.requestModelMove() }
                }
                .disabled(store.isThinking)
                if store.mode == .playModelVsModel {
                    Button(store.isAutoPlaying ? "Pause Match" : "Start Match") {
                        store.toggleModelVsModel()
                    }
                }
            }
        }
    }
}
