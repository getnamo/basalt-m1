import BasaltAppCore
import BasaltCore
import SwiftUI

struct ContainerPullBar: View {
    let store: LibraryStore
    @Binding var refInput: String
    @Environment(\.glassSurfacePolicy) private var policy

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Image(systemName: "shippingbox")
                    .foregroundStyle(.secondary)
                TextField("Paste cr.hf.co/org/repo:tag", text: $refInput)
                    .textFieldStyle(.plain)
                    .onSubmit(pull)
                Button("Pull", action: pull)
                    .controlSize(.small)
                    .adaptiveGlassButton(prominent: true)
                    .disabled(!LibraryReducer.isContainerRef(refInput))
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .adaptiveGlass(.chromeRegular, in: .capsule)

            HStack(spacing: 8) {
                RuntimeBadge(runtime: store.state.containers.activeRuntime)
                Spacer()
                if let problem = store.state.problem {
                    Label(problem, systemImage: "exclamationmark.triangle")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .padding(.horizontal, 4)
        }
    }

    private func pull() {
        let trimmed = refInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        store.send(.pullContainer(trimmed))
        refInput = ""
    }
}

struct ContainersSectionList: View {
    let store: LibraryStore

    var body: some View {
        if !store.state.containers.transfers.isEmpty {
            Section("Container Transfers") {
                ForEach(store.state.containers.transfers.keys.sorted(), id: \.self) { key in
                    if let job = store.state.containers.transfers[key] {
                        ContainerTransferRow(job: job, store: store)
                    }
                }
            }
        }
        Section("Local ModelPack Cache") {
            if store.state.containers.local.isEmpty {
                Text("No cached container checkpoints yet.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                ForEach(store.state.containers.local) { item in
                    LocalContainerRow(item: item, store: store)
                }
            }
        }
        Section("Hugging Face Container Repos") {
            if store.state.containers.hub.isEmpty {
                Text("No Hugging Face container repositories found.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                ForEach(store.state.containers.hub) { item in
                    HubContainerRow(item: item, store: store)
                }
            }
        }
    }
}

struct RuntimeBadge: View {
    let runtime: ContainerRuntimeProbeResult?

    var body: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(runtime?.healthy == true ? Color.green : Color.secondary.opacity(0.5))
                .frame(width: 7, height: 7)
            if let runtime {
                Text("Runtime: \(runtime.kind.rawValue)")
                    .font(.caption.weight(.medium))
            } else {
                Text("No container runtime detected")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(Color.secondary.opacity(0.12), in: .capsule)
    }
}

struct LocalContainerRow: View {
    let item: LibraryContainerRepo
    let store: LibraryStore

    var body: some View {
        HStack(spacing: 8) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(item.ref).lineLimit(1)
                    if item.isModelPack { ModelPackBadge() }
                }
                Text(ByteCountFormatter.string(fromByteCount: item.sizeBytes, countStyle: .file))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            if item.isModelPack {
                let isServing = store.state.containers.servingRef == item.ref
                Button(isServing ? "Serving…" : "Serve") {
                    store.send(.serveContainer(item.ref))
                }
                .controlSize(.small)
                .disabled(isServing || store.state.loading != nil)
            }
        }
    }
}

struct HubContainerRow: View {
    let item: LibraryContainerRepo
    let store: LibraryStore

    var body: some View {
        HStack(spacing: 8) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(item.ref).lineLimit(1)
                    if item.isModelPack { ModelPackBadge() }
                    Text(item.isPrivate ? "Private" : "Public")
                        .font(.caption2.weight(.medium))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 1)
                        .background(Color.secondary.opacity(0.15), in: .capsule)
                }
                if !item.tags.isEmpty {
                    Text(item.tags.prefix(4).joined(separator: ", "))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            Spacer()
            let targetRef = item.tags.first.map { "\(item.ref):\($0)" } ?? "\(item.ref):latest"
            Button("Pull") {
                store.send(.pullContainer(targetRef))
            }
            .controlSize(.small)
        }
    }
}

struct ContainerTransferRow: View {
    let job: ContainerTransferJob
    let store: LibraryStore

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(job.ref).font(.subheadline.weight(.medium)).lineLimit(1)
                Text(job.transferPath.uppercased())
                    .font(.caption2.weight(.semibold))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.accentColor.opacity(0.16), in: .capsule)
                Spacer()
                Button(job.active ? "Cancel" : "Dismiss") {
                    store.send(.cancelContainerTransfer(job.ref))
                }
            }
            ProgressView(value: job.fraction)
            if let error = job.error {
                Text(error).font(.caption).foregroundStyle(.red)
            } else {
                Text("\(ByteCountFormatter.string(fromByteCount: job.done, countStyle: .file)) of \(ByteCountFormatter.string(fromByteCount: job.total, countStyle: .file))")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }
}

struct ModelPackBadge: View {
    var body: some View {
        Text("ModelPack")
            .font(.caption2.weight(.semibold))
            .padding(.horizontal, 6)
            .padding(.vertical, 1)
            .background(Color.accentColor.opacity(0.16), in: .capsule)
    }
}
