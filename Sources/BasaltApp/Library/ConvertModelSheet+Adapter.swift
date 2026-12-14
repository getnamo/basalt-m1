import BasaltAppCore
import BasaltCore
import SwiftUI

extension ConvertModelSheet {
    func adapterSection(_ draft: ConversionDraft) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Merge Adapter (LoRA / DoRA / AdaLoRA / (IA)³ / VeRA / Basis / Sparse, Optional)")
                .font(.subheadline.weight(.semibold))
            TextField("org/adapter-repo", text: Binding(
                get: { draft.adapterRepoId },
                set: { value in
                    var next = draft
                    next.adapterRepoId = value
                    store.send(.updateConvertDraft(next))
                }
            ))
            .textFieldStyle(.plain)
            .font(.callout.monospaced())
            .padding(.horizontal, 10)
            .padding(.vertical, 7)
            .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 8))
            if !draft.adapterRepoId.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                Picker("Adapter Merge Mode", selection: binding(draft, \.adapterMergeMode)) {
                    Text("Auto").tag(AdapterMergeMode.auto)
                    Text("Zero-Dequant").tag(AdapterMergeMode.zeroDequant)
                    Text("Dense Requant").tag(AdapterMergeMode.denseRequant)
                }
                .pickerStyle(.segmented)
            }
            Text("Fuses a PEFT, mlx-lm, VeRA, PHM, OFT, FourierFT, HiRA, RoRA, LR-LoRA, RED, BitFit, SHiRA, WaveFT, FishMask, Diff Pruning, (IA)³, or mean-collapsed MoE-LoRA adapter into converted weights; nonlinear bottlenecks and soft prompts are refused cleanly.")
                .font(.caption2)
                .foregroundStyle(.secondary)
            if !draft.adapterRepoId.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                Toggle("Collapse MoE-LoRA experts to static mean", isOn: Binding(
                    get: { draft.moeFuseMean },
                    set: { value in
                        var next = draft
                        next.moeFuseMean = value
                        store.send(.updateConvertDraft(next))
                    }
                ))
                .font(.caption)
                Text("Off by default: dynamic MoE-LoRA adapters are refused unless you opt in to static mean folding.")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 12))
    }

    nonisolated static func isValidOptionalAdapter(_ raw: String) -> Bool {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return true }
        let normalized = trimmed.hasPrefix(ServedAdapterSource.repositoryPrefix)
            ? String(trimmed.dropFirst(ServedAdapterSource.repositoryPrefix.count))
            : trimmed
        return LibraryReducer.isRepoID(normalized)
    }
}
