import BasaltAppCore
import SwiftUI

public struct LibraryView: View {
    let store: LibraryStore
    @State private var repo = ""
    @State private var containerRef = ""
    @State private var deleting: String?
    @Environment(\.glassSurfacePolicy) private var policy

    public init(store: LibraryStore) { self.store = store }

    public var body: some View {
        List {
            if store.state.containers.selectedTab == .containers {
                ContainersSectionList(store: store)
            } else {
                modelSections
            }
        }
        .scrollEdgeEffectStyle(policy.usesLiquidGlass ? .automatic : .hard, for: .top)
        .safeAreaBar(edge: .top) {
            topBar
        }
        .frame(minWidth: 560, minHeight: 360)
        .sheet(
            isPresented: Binding(
                get: { store.state.convertDraft != nil },
                set: { if !$0 { store.send(.closeConvert) } })
        ) {
            ConvertModelSheet(store: store)
        }
        .sheet(
            isPresented: Binding(
                get: { store.state.publishDraft != nil },
                set: { if !$0 { store.send(.closePublish) } })
        ) {
            PublishModelSheet(store: store)
        }
        .confirmationDialog(
            "Delete \(deleting ?? "")?",
            isPresented: Binding(get: { deleting != nil }, set: { if !$0 { deleting = nil } })
        ) {
            Button("Delete", role: .destructive) { deleting.map { store.send(.delete($0)) } }
        } message: {
            Text("Its files are removed from the Hugging Face cache. It can be downloaded again.")
        }
        .task { store.send(.appeared) }
    }

    @ViewBuilder
    private var modelSections: some View {
        if !store.state.publishes.isEmpty {
            Section("Publishing") {
                ForEach(store.state.publishes.keys.sorted(), id: \.self) { id in
                    if let job = store.state.publishes[id] {
                        PublishRow(job: job, store: store)
                    }
                }
            }
        }
        if !store.state.conversions.isEmpty {
            Section("Converting") {
                ForEach(store.state.conversions.keys.sorted(), id: \.self) { id in
                    if let job = store.state.conversions[id] {
                        ConversionRow(job: job, store: store)
                    }
                }
            }
        }
        if !store.state.downloads.isEmpty {
            Section("Downloading") {
                ForEach(store.state.downloads.keys.sorted(), id: \.self) { id in
                    DownloadRow(id: id, download: store.state.downloads[id] ?? Download(), store: store)
                }
            }
        }
        Section("On this Mac") {
            ForEach(store.state.models) { model in
                ModelRow(model: model, fit: store.state.fits[model.id], store: store) { deleting = model.id }
            }
        }
    }

    private var topBar: some View {
        VStack(alignment: .leading, spacing: 6) {
            Picker(
                "Library Mode",
                selection: Binding(
                    get: { store.state.containers.selectedTab },
                    set: { store.send(.selectTab($0)) }
                )
            ) {
                Text("Models").tag(ContainerLibraryState.Tab.models)
                Text("Containers").tag(ContainerLibraryState.Tab.containers)
            }
            .labelsHidden()
            .pickerStyle(.segmented)
            .padding(.horizontal, 12)
            .padding(.top, 8)

            if store.state.containers.selectedTab == .containers {
                ContainerPullBar(store: store, refInput: $containerRef)
                    .padding(.horizontal, 12)
                    .padding(.bottom, 6)
            } else {
                downloadBar
            }
        }
    }

    private var downloadBar: some View {
        GlassEffectContainer(spacing: 8) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Image(systemName: "arrow.down.circle")
                        .foregroundStyle(.secondary)
                    TextField("Search Hugging Face or paste org/repo (e.g. mlx-community/Qwen3-4B-4bit)", text: $repo)
                        .textFieldStyle(.plain)
                        .onChange(of: repo) { _, newValue in
                            store.send(.searchQueryChanged(newValue))
                        }
                        .onSubmit(download)
                    Button("Download", action: download)
                        .controlSize(.small)
                        .adaptiveGlassButton(prominent: true)
                        .disabled(!LibraryReducer.isRepoID(repo))
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .adaptiveGlass(.chromeRegular, in: .capsule)

                if !store.state.hubSuggestions.isEmpty {
                    HubSuggestionList(suggestions: store.state.hubSuggestions) { chosen in
                        repo = ""
                        store.send(.download(chosen))
                    }
                }

                if let problem = store.state.problem {
                    Label(problem, systemImage: "exclamationmark.triangle")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 8)
                }
            }
            .padding(.horizontal, 12)
            .padding(.top, 10)
            .padding(.bottom, 6)
        }
    }

    func download() {
        store.send(.download(repo.trimmingCharacters(in: .whitespaces)))
        repo = ""
    }
}

struct HubSuggestionList: View {
    let suggestions: [HubModelSuggestion]
    let pick: (String) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(suggestions.prefix(6)) { item in
                HStack(spacing: 8) {
                    Text(item.id)
                        .font(.callout)
                        .lineLimit(1)
                    if item.quantization != "unknown" {
                        Text(item.quantization)
                            .font(.caption2.weight(.semibold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 1)
                            .background(Color.accentColor.opacity(0.14), in: .capsule)
                    }
                    Spacer()
                    Text("\(item.downloads)")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                    Button("Download") { pick(item.id) }
                        .controlSize(.mini)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 4)
            }
        }
        .padding(.vertical, 4)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 12))
    }
}

struct ModelRow: View {
    let model: LibraryModel
    let fit: ModelFit?
    let store: LibraryStore
    let delete: () -> Void

    var body: some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text(model.id).lineLimit(1)
                Text(ByteCountFormatter.string(fromByteCount: model.sizeBytes, countStyle: .file))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            FitBadge(fit: fit)
            Button("Convert…", systemImage: "arrow.triangle.2.circlepath") {
                store.send(.openConvert(model))
            }
            .controlSize(.small)
            Button("Publish…", systemImage: "icloud.and.arrow.up") {
                store.send(.openPublish(model))
            }
            .controlSize(.small)
            if model.isLoaded {
                Text("Loaded").foregroundStyle(.green)
            } else {
                Button(store.state.loading == model.id ? "Loading…" : "Load") { store.send(.load(model.id)) }
                    .disabled(!store.state.canLoad(model.id))
                Button("Delete", systemImage: "trash", role: .destructive, action: delete)
                    .labelStyle(.iconOnly)
            }
        }
    }
}

struct PublishRow: View {
    let job: PublishJobState
    let store: LibraryStore

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(job.repoId).font(.subheadline.weight(.medium)).lineLimit(1)
                Spacer()
                if let rate = HubTransferFormatting.rateAndETA(bytesPerSecond: job.bytesPerSecond, etaSeconds: job.etaSeconds), job.active {
                    Text(rate).font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                }
                Button(job.active ? "Cancel" : "Dismiss") { store.send(.cancelPublish(job.repoId)) }
            }
            ProgressView(value: job.fraction)
            if let error = job.error {
                Text(error).font(.caption).foregroundStyle(.red)
            } else if let url = job.publishedURL {
                Text(url).font(.caption).foregroundStyle(.green)
            } else {
                Text("\(ByteCountFormatter.string(fromByteCount: job.done, countStyle: .file)) of \(ByteCountFormatter.string(fromByteCount: job.total, countStyle: .file))")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }
}

struct ConversionRow: View {
    let job: ConversionJobState
    let store: LibraryStore

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(job.outputId).font(.subheadline.weight(.medium)).lineLimit(1)
                Text(job.phase)
                    .font(.caption2.weight(.semibold))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.accentColor.opacity(0.16), in: .capsule)
                Spacer()
                if let kl0 = job.valKLBefore, let kl1 = job.valKLCurrent {
                    Text(String(format: "KL %.4f → %.4f", kl0, kl1))
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                Button("Cancel") { store.send(.cancelConversion(job.outputId)) }
            }
            ProgressView(value: job.fraction)
            Text(job.error ?? job.message)
                .font(.caption)
                .foregroundStyle(job.error != nil ? .red : .secondary)
        }
    }
}

struct DownloadRow: View {
    let id: String
    let download: Download
    let store: LibraryStore

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(id).lineLimit(1)
                Spacer()
                if let rate = HubTransferFormatting.rateAndETA(bytesPerSecond: download.bytesPerSecond, etaSeconds: download.etaSeconds) {
                    Text(rate)
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                if download.error != nil { Button("Retry") { store.send(.download(id)) } }
                Button("Cancel") { store.send(.cancelDownload(id)) }
            }
            ProgressView(value: download.fraction)
            Text(download.error ?? "\(ByteCountFormatter.string(fromByteCount: download.done, countStyle: .file)) of \(ByteCountFormatter.string(fromByteCount: download.total, countStyle: .file))")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }
}

struct FitBadge: View {
    let fit: ModelFit?

    var body: some View {
        if let fit {
            Text(fit.fits ? "fits" : "does not fit")
                .font(.caption.weight(.medium))
                .padding(.horizontal, 8)
                .padding(.vertical, 2)
                .background((fit.fits ? Color.green : Color.red).opacity(0.18), in: .capsule)
                .accessibilityLabel(fit.fits ? Text("Fits on this Mac") : Text("Does not fit on this Mac"))
                .help(fit.warning ?? "\(ByteCountFormatter.string(fromByteCount: fit.requiredBytes, countStyle: .memory)) needed, \(ByteCountFormatter.string(fromByteCount: fit.availableBytes, countStyle: .memory)) available")
        } else {
            ProgressView().controlSize(.small).accessibilityLabel("Checking whether it fits")
        }
    }
}
