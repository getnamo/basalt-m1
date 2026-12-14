import BasaltCore
import Foundation
import Yams

extension ComposeFile {
    static func relativeResearchVault(_ spec: ComposeSpec, base: URL?) -> ComposeSpec {
        var updated = spec
        if var vault = updated.vault {
            vault.root = resolveVaultPath(vault.root, base: base)
            vault.workspaceRoot = resolveVaultPath(vault.workspaceRoot, base: base)
            updated.vault = vault
        }
        if var attestation = updated.attestation, let manifestPath = attestation.manifestPath {
            attestation.manifestPath = resolveVaultPath(manifestPath, base: base)
            updated.attestation = attestation
        }
        return updated
    }

    private static func resolveVaultPath(_ path: String, base: URL?) -> String {
        let trimmed = path.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !path.contains("..") else { return path }
        if path == "~" || path.hasPrefix("~/") {
            return (path as NSString).expandingTildeInPath
        }
        guard let base, !path.hasPrefix("/") else { return path }
        if path == "." {
            return base.standardizedFileURL.path
        }
        return base.appending(path: path).standardizedFileURL.path
    }
}

extension ComposeFile.Walk {
    mutating func researchVault(_ top: [String: Node], into spec: inout ComposeSpec) {
        if let vaultNode = top["vault"], let vf = fields(vaultNode, path: "vault", section: "vault") {
            let root = text(vf["root"], "vault.root") ?? ""
            if vf["root"] == nil {
                issue("vault.root", vaultNode, "vault requires root: <directory outside workspace>")
            }
            let workspaceRoot = text(vf["workspace_root"], "vault.workspace_root") ?? "."
            let maxVal = integer(vf["max_val_queries"], "vault.max_val_queries") ?? 10
            let trainSplit = text(vf["train_split"], "vault.train_split") ?? "train.jsonl"
            let valSplit = text(vf["val_split"], "vault.val_split") ?? "val.jsonl"
            let testSplit = text(vf["test_split"], "vault.test_split") ?? "test.jsonl"
            let maxPct = number(vf["max_contamination_pct"], "vault.max_contamination_pct") ?? 0.0
            var vault = ResearchVaultComposeSpec(
                root: root,
                workspaceRoot: workspaceRoot,
                maxValQueries: maxVal,
                maxContaminationPct: maxPct
            )
            (vault.trainSplit, vault.valSplit, vault.testSplit) = (trainSplit, valSplit, testSplit)
            spec.vault = vault
        }
        if let attNode = top["attestation"], let af = fields(attNode, path: "attestation", section: "attestation") {
            spec.attestation = RunAttestationComposeSpec(
                enabled: boolean(af["enabled"], "attestation.enabled") ?? true,
                manifestPath: text(af["manifest_path"], "attestation.manifest_path"),
                requireCleanContamination: boolean(af["require_clean_contamination"], "attestation.require_clean_contamination") ?? true,
                verifyOnLoad: boolean(af["verify_on_load"], "attestation.verify_on_load") ?? true
            )
        }
    }
}
