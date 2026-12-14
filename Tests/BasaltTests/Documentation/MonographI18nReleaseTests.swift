import BasaltCore
import Foundation
import Testing

@Suite("Monograph I18n, Appendix C & Release Audit Tests (#1215)")
struct MonographI18nReleaseTests {
    private static func findRepoRoot(from filePath: String = #filePath) throws -> URL {
        var current = URL(fileURLWithPath: filePath).deletingLastPathComponent()
        for _ in 0 ..< 10 {
            let pkg = current.appending(path: "Package.swift")
            if FileManager.default.fileExists(atPath: pkg.path) {
                return current
            }
            current = current.deletingLastPathComponent()
        }
        throw CocoaError(.fileNoSuchFile)
    }

    private static func runPublishDryRun(repoRoot: URL, outDir: URL) throws -> Data {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.currentDirectoryURL = repoRoot
        process.arguments = [
            "python3",
            repoRoot.appending(path: "scripts/publish_monographs_hf.py").path,
            "--repo-root", repoRoot.path,
            "--out-dir", outDir.path,
            "--dry-run",
            "--json",
        ]
        let stdout = Pipe()
        let stderr = Pipe()
        process.standardOutput = stdout
        process.standardError = stderr
        try process.run()
        let outData = stdout.fileHandleForReading.readDataToEndOfFile()
        let errData = stderr.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        let errText = String(decoding: errData, as: UTF8.self)
        #expect(process.terminationStatus == 0, "publish_monographs_hf.py failed: \(errText)")
        return outData
    }

    @Test("All 11 README files preserve pill bar completeness and Model X-Ray (Glass-Box) pairing")
    func readme11LocalePillsAndTerminology() throws {
        let root = try Self.findRepoRoot()
        var files: [String: String] = [:]
        for spec in MonographReleaseCore.readmePillSpecs {
            let url = root.appending(path: spec.file)
            #expect(FileManager.default.fileExists(atPath: url.path), "Missing \(spec.file)")
            files[spec.file] = try String(contentsOf: url, encoding: .utf8)
        }
        let findings = MonographReleaseCore.auditReadmeCorpus(files: files)
        #expect(findings.isEmpty, "README audit findings: \(findings)")
    }

    @Test("Monograph README and en/ru Appendix C sections cover 9 locales and Waves 12-17")
    func monographAppendixCAnd9LanguageMatrix() throws {
        let root = try Self.findRepoRoot()
        var files: [String: String] = [:]
        let rels = ["docs/monograph/README.md"] + MonographReleaseCore.appendixCSpecs.map(\.file)
        for rel in rels {
            let url = root.appending(path: rel)
            #expect(FileManager.default.fileExists(atPath: url.path), "Missing \(rel)")
            files[rel] = try String(contentsOf: url, encoding: .utf8)
        }
        let findings = MonographReleaseCore.auditMonographDocs(files: files)
        #expect(findings.isEmpty, "Monograph audit findings: \(findings)")
    }

    @Test("translate_docs.swift registers ar, sw, --monographs, and --check-monographs")
    func translateDocsScriptRegistration() throws {
        let root = try Self.findRepoRoot()
        let scriptURL = root.appending(path: "scripts/translate_docs.swift")
        let content = try String(contentsOf: scriptURL, encoding: .utf8)
        let findings = MonographReleaseCore.auditTranslateScript(content)
        #expect(findings.isEmpty, "translate_docs.swift audit findings: \(findings)")
    }

    @Test("publish_monographs_hf.py --dry-run is deterministic across 3 HF repos and 9 locales")
    func publishMonographsDryRunDeterminismAndAudit() throws {
        let root = try Self.findRepoRoot()
        let fm = FileManager.default
        let baseTmp = fm.temporaryDirectory.appending(path: "monograph-publish-\(UUID().uuidString)")
        let outA = baseTmp.appending(path: "runA")
        let outB = baseTmp.appending(path: "runB")
        defer { try? fm.removeItem(at: baseTmp) }

        let jsonA = try Self.runPublishDryRun(repoRoot: root, outDir: outA)
        let jsonB = try Self.runPublishDryRun(repoRoot: root, outDir: outB)
        #expect(jsonA == jsonB)

        let report = MonographReleaseCore.auditRepository(at: root, publishOutDir: outA)
        #expect(report.isClean, "Repository release audit findings: \(report.findings)")

        let siteA = try Data(contentsOf: outA.appending(path: "basalt-site/monographs-i18n-manifest.json"))
        let siteB = try Data(contentsOf: outB.appending(path: "basalt-site/monographs-i18n-manifest.json"))
        #expect(siteA == siteB)

        let decodedSite = try JSONDecoder().decode(MonographSiteManifest.self, from: siteA)
        #expect(decodedSite.locales.map(\.code) == MonographReleaseCore.monographLocales)
        #expect(decodedSite.monographs.count == 3)
        #expect(Set(decodedSite.monographs.map(\.sitePath)) == Set(MonographReleaseCore.siteMonographPaths))
        #expect(Set(decodedSite.monographs.map(\.hfDatasetRepo)) == Set(MonographReleaseCore.hfDatasetRepos))

        for repo in MonographReleaseCore.hfDatasetRepos {
            let rel = "huggingface/\(repo.replacingOccurrences(of: "/", with: "--"))/README.md"
            let cardA = try Data(contentsOf: outA.appending(path: rel))
            let cardB = try Data(contentsOf: outB.appending(path: rel))
            #expect(cardA == cardB)
        }
    }

    @Test("MonographReleaseCore rejects incomplete READMEs, stale Appendix C, and invalid manifests")
    func negativeValidationCases() throws {
        let badReadmeFindings = MonographReleaseCore.auditReadmeCorpus(files: [
            "README.md": "[English](README.md)\nNo paired terms here.",
        ])
        #expect(badReadmeFindings.contains(where: { $0.category == .readmePills }))
        #expect(badReadmeFindings.contains(where: { $0.category == .readmeTerminology }))

        let badMonoFindings = MonographReleaseCore.auditMonographDocs(files: [
            "docs/monograph/README.md": "incomplete readme",
        ])
        #expect(badMonoFindings.contains(where: { $0.category == .monographMatrix }))
        #expect(badMonoFindings.contains(where: { $0.category == .appendixCWaves }))

        let badScriptFindings = MonographReleaseCore.auditTranslateScript("let x = 1")
        #expect(!badScriptFindings.isEmpty)

        let badPublishFindings = MonographReleaseCore.auditPublishOutputs(
            summaryData: Data("{}".utf8),
            siteManifestData: Data("{}".utf8),
            cardMarkdowns: [:]
        )
        #expect(badPublishFindings.contains(where: { $0.category == .publishArtifacts }))
    }
}
