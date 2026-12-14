import BasaltAppCore
import BasaltCore
import SwiftUI

extension ConvertModelSheet {
    func qatAuditSection(_ draft: ConversionDraft) -> some View {
        let qatSupported = draft.resolvedTarget.supportsQAT
        return VStack(alignment: .leading, spacing: 8) {
            Toggle(
                "QAT Fake-Quant Refinement (Domain STE)",
                isOn: Binding(
                    get: { draft.qatRefine },
                    set: { value in
                        var next = draft
                        next.qatRefine = value
                        store.send(.updateConvertDraft(next))
                    }
                )
            )
            .disabled(!qatSupported)
            if qatSupported && draft.qatRefine {
                HStack(spacing: 12) {
                    Picker("QAD Loss", selection: qatLossBinding(draft)) {
                        Text("Forward KL").tag(QADLossKind.forwardKL)
                        Text("Reverse KL").tag(QADLossKind.reverseKL)
                        Text("JSD").tag(QADLossKind.jsd)
                    }
                    .pickerStyle(.segmented)
                    Stepper("QAT Steps: \(draft.qatSteps)", value: qatStepsBinding(draft), in: 4 ... 32, step: 4)
                        .font(.callout)
                        .fixedSize()
                }
            } else if !qatSupported {
                Text("QAT refinement applies to Affine, NF4, MXFP4, NVFP4, and MACaQ targets.")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            Toggle(
                "Post-Quantization Quality & Fairness Audit",
                isOn: Binding(
                    get: { draft.runPostQuantAudit },
                    set: { value in
                        var next = draft
                        next.runPostQuantAudit = value
                        store.send(.updateConvertDraft(next))
                    }
                )
            )
            .disabled(true)
            Text("Post-quantization audit runner not wired yet (#616)")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .adaptiveGlass(.chromeRegular, in: .rect(cornerRadius: 12))
    }

    private func qatLossBinding(_ draft: ConversionDraft) -> Binding<QADLossKind> {
        Binding(
            get: { draft.qatLoss },
            set: { value in
                var next = draft
                next.qatLoss = value
                store.send(.updateConvertDraft(next))
            }
        )
    }

    private func qatStepsBinding(_ draft: ConversionDraft) -> Binding<Int> {
        Binding(
            get: { draft.qatSteps },
            set: { value in
                var next = draft
                next.qatSteps = value
                store.send(.updateConvertDraft(next))
            }
        )
    }
}
