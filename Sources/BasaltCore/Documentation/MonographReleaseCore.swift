import Foundation

public struct MonographAuditFinding: Sendable, Equatable, Codable, Hashable {
    public enum Category: String, Sendable, Codable, Equatable, Hashable {
        case readmePills
        case readmeTerminology
        case monographMatrix
        case appendixCWaves
        case translateScript
        case publishArtifacts
    }

    public let category: Category
    public let file: String
    public let detail: String

    public init(category: Category, file: String, detail: String) {
        self.category = category
        self.file = file
        self.detail = detail
    }
}

public struct MonographReleaseAuditReport: Sendable, Equatable, Codable {
    public let findings: [MonographAuditFinding]

    public var isClean: Bool { findings.isEmpty }

    public init(findings: [MonographAuditFinding]) {
        self.findings = findings
    }
}

public struct MonographPublishSummaryManifest: Sendable, Equatable, Codable {
    public let schemaVersion: Int
    public let dryRun: Bool
    public let hfRepos: [String]
    public let sitePaths: [String]
    public let locales: [String]
    public let files: [String: String]

    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case dryRun = "dry_run"
        case hfRepos = "hf_repos"
        case sitePaths = "site_paths"
        case locales
        case files
    }
}

public struct MonographSiteManifest: Sendable, Equatable, Codable {
    public struct Terminology: Sendable, Equatable, Codable {
        public let primary: String
        public let cliMCP: String

        private enum CodingKeys: String, CodingKey {
            case primary
            case cliMCP = "cli_mcp"
        }
    }

    public struct LocaleEntry: Sendable, Equatable, Codable {
        public let code: String
        public let nativeName: String
        public let englishName: String
        public let rtl: Bool
        public let role: String

        private enum CodingKeys: String, CodingKey {
            case code
            case nativeName = "native_name"
            case englishName = "english_name"
            case rtl
            case role
        }
    }

    public struct EditionEntry: Sendable, Equatable, Codable {
        public let locale: String
        public let file: String
        public let present: Bool
        public let status: String
        public let sha256: String?
        public let siteRoute: String

        private enum CodingKeys: String, CodingKey {
            case locale
            case file
            case present
            case status
            case sha256
            case siteRoute = "site_route"
        }
    }

    public struct MonographEntry: Sendable, Equatable, Codable {
        public let slug: String
        public let hfDatasetRepo: String
        public let sitePath: String
        public let problemBookIssue: Int
        public let appendixCWaves: String
        public let editions: [String: EditionEntry]

        private enum CodingKeys: String, CodingKey {
            case slug
            case hfDatasetRepo = "hf_dataset_repo"
            case sitePath = "site_path"
            case problemBookIssue = "problem_book_issue"
            case appendixCWaves = "appendix_c_waves"
            case editions
        }
    }

    public let schemaVersion: Int
    public let issue: Int
    public let terminology: Terminology
    public let locales: [LocaleEntry]
    public let monographs: [MonographEntry]

    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case issue
        case terminology
        case locales
        case monographs
    }
}

public enum MonographReleaseCore: Sendable {
    public static let readmePillSpecs: [(file: String, label: String)] = [
        ("README.md", "English"),
        ("README.ru.md", "Русский"),
        ("README.zh.md", "中文"),
        ("README.es.md", "Español"),
        ("README.fr.md", "Français"),
        ("README.ja.md", "日本語"),
        ("README.de.md", "Deutsch"),
        ("README.ko.md", "한국어"),
        ("README.id.md", "Bahasa Indonesia"),
        ("README.ar.md", "العربية"),
        ("README.sw.md", "Kiswahili"),
    ]

    public static let monographLocales: [String] = [
        "en", "ru", "zh", "es", "fr", "ar", "ja", "id", "sw",
    ]

    public static let checkedInMonographLocales: Set<String> = [
        "en", "ru", "zh", "es", "fr", "ar",
    ]

    public static let hfDatasetRepos: [String] = [
        "goodmai/neural-network-evolution-1958-2027",
        "goodmai/neural-network-finetuning-2018-2027",
        "goodmai/additive-models-feature-interactions-2006-2027",
    ]

    public static let siteMonographPaths: [String] = [
        "/monograph/",
        "/monograph/finetune/",
        "/monograph/additive/",
    ]

    public static let appendixCSpecs: [(file: String, markers: [String])] = [
        ("docs/monograph/evo.en.md", [
            "Appendix C", "BSL-101", "RFC-001", ".bslt", "Qwen4", "Gemma 4", "Inkling 2", "GigaChat4", "Granite Docling", "Unlimited-SVG",
        ]),
        ("docs/monograph/evo.ru.md", [
            "Приложение В", "BSL-101", "RFC-001", ".bslt", "Qwen4", "Gemma 4", "Inkling 2", "GigaChat4", "Granite Docling", "Unlimited-SVG",
        ]),
        ("docs/monograph/finetune.en.md", [
            "Appendix C", "BSL-101", "RFC-001", ".bslt", "Qwen4", "Gemma 4", "Inkling 2", "GigaChat4", "Granite Docling", "Unlimited-SVG", "Quantization Pareto",
        ]),
        ("docs/monograph/finetune.ru.md", [
            "Приложение C", "BSL-101", "RFC-001", ".bslt", "Qwen4", "Gemma 4", "Inkling 2", "GigaChat4", "GraniteDocling", "Unlimited-SVG", "Quantization Pareto",
        ]),
        ("docs/monograph/additive.en.md", [
            "Appendix C", "BSL-101", "RFC-001", ".bslt", "Qwen4", "Gemma 4", "Inkling 2", "GigaChat4", "Granite Docling", "Unlimited-SVG", "Quantization Pareto", "BasaltAdditiveMLX", "Model X-Ray (Glass-Box)", "glassbox",
        ]),
        ("docs/monograph/additive.ru.md", [
            "Приложение C", "BSL-101", "RFC-001", ".bslt", "Qwen4", "Gemma 4", "Inkling 2", "GigaChat4", "Granite Docling", "Unlimited-SVG", "Quantization Pareto", "BasaltAdditiveMLX", "Model X-Ray (Glass-Box)", "glassbox",
        ]),
    ]

    public static func auditReadmeCorpus(files: [String: String]) -> [MonographAuditFinding] {
        var findings: [MonographAuditFinding] = []
        for spec in readmePillSpecs {
            guard let content = files[spec.file] else {
                findings.append(MonographAuditFinding(category: .readmePills, file: spec.file, detail: "missing README file"))
                continue
            }
            findings.append(contentsOf: auditSingleReadme(file: spec.file, selfLabel: spec.label, content: content))
        }
        return findings
    }

    private static func auditSingleReadme(file: String, selfLabel: String, content: String) -> [MonographAuditFinding] {
        var findings: [MonographAuditFinding] = []
        let pillLine = content.split(separator: "\n", omittingEmptySubsequences: false).first(where: {
            $0.contains("bas-alt.vercel.app") && ($0.contains("[English](README.md)") || $0.contains("**English**"))
        })
        if let pillLine {
            for target in readmePillSpecs {
                let linkToken = "[\(target.label)](\(target.file))"
                let boldSelfToken = "**\(selfLabel)**"
                let present = target.file == file
                    ? (pillLine.contains(boldSelfToken) || pillLine.contains(linkToken))
                    : pillLine.contains(linkToken)
                if !present {
                    findings.append(MonographAuditFinding(category: .readmePills, file: file, detail: "pill line missing \(boldSelfToken) or \(linkToken)"))
                }
            }
        } else {
            findings.append(MonographAuditFinding(category: .readmePills, file: file, detail: "missing 11-locale pill header line"))
        }
        if !content.contains("Model X-Ray (Glass-Box)") {
            findings.append(MonographAuditFinding(category: .readmeTerminology, file: file, detail: "missing Model X-Ray (Glass-Box) pairing"))
        }
        if !content.contains("glassbox") {
            findings.append(MonographAuditFinding(category: .readmeTerminology, file: file, detail: "missing xray (glassbox) token"))
        }
        return findings
    }

    public static func auditMonographDocs(files: [String: String]) -> [MonographAuditFinding] {
        var findings: [MonographAuditFinding] = []
        if let readme = files["docs/monograph/README.md"] {
            findings.append(contentsOf: auditMonographReadme(readme))
        } else {
            findings.append(MonographAuditFinding(category: .monographMatrix, file: "docs/monograph/README.md", detail: "missing monograph README"))
        }
        for spec in appendixCSpecs {
            guard let text = files[spec.file] else {
                findings.append(MonographAuditFinding(category: .appendixCWaves, file: spec.file, detail: "missing monograph file"))
                continue
            }
            for marker in spec.markers where !text.contains(marker) {
                findings.append(MonographAuditFinding(category: .appendixCWaves, file: spec.file, detail: "missing Appendix C Wave 12-17 marker: \(marker)"))
            }
        }
        return findings
    }

    private static func auditMonographReadme(_ readme: String) -> [MonographAuditFinding] {
        var findings: [MonographAuditFinding] = []
        let requiredTokens = monographLocales + hfDatasetRepos + siteMonographPaths + [
            "Model X-Ray (Glass-Box)",
            "xray (glassbox)",
            "BSL-101",
            "RFC-001",
            "BasaltAdditiveMLX",
            "Quantization Pareto",
        ]
        for token in requiredTokens where !readme.contains(token) {
            findings.append(MonographAuditFinding(category: .monographMatrix, file: "docs/monograph/README.md", detail: "missing token: \(token)"))
        }
        return findings
    }

    public static func auditTranslateScript(_ content: String) -> [MonographAuditFinding] {
        let required = [
            "\"ar\"",
            "\"sw\"",
            "--monographs",
            "--check-monographs",
            "docs/monograph/evo.en.md",
            "docs/monograph/finetune.en.md",
            "docs/monograph/additive.en.md",
            "Model X-Ray",
            "glassbox",
            "images/",
            "$$",
        ]
        var findings: [MonographAuditFinding] = []
        for token in required where !content.contains(token) {
            findings.append(MonographAuditFinding(category: .translateScript, file: "scripts/translate_docs.swift", detail: "missing translation script feature/token: \(token)"))
        }
        return findings
    }
}

extension MonographReleaseCore {
    public static func auditPublishOutputs(
        summaryData: Data,
        siteManifestData: Data,
        cardMarkdowns: [String: String]
    ) -> [MonographAuditFinding] {
        var findings: [MonographAuditFinding] = []
        let decoder = JSONDecoder()
        guard let summary = try? decoder.decode(MonographPublishSummaryManifest.self, from: summaryData) else {
            return [MonographAuditFinding(category: .publishArtifacts, file: "publish-manifest.json", detail: "invalid JSON")]
        }
        guard let site = try? decoder.decode(MonographSiteManifest.self, from: siteManifestData) else {
            return [MonographAuditFinding(category: .publishArtifacts, file: "basalt-site/monographs-i18n-manifest.json", detail: "invalid JSON")]
        }
        findings.append(contentsOf: auditSummaryAndSite(summary: summary, site: site))
        findings.append(contentsOf: auditHFCards(summary: summary, cardMarkdowns: cardMarkdowns))
        return findings
    }

    private static func auditSummaryAndSite(
        summary: MonographPublishSummaryManifest,
        site: MonographSiteManifest
    ) -> [MonographAuditFinding] {
        var findings: [MonographAuditFinding] = []
        if summary.locales != monographLocales {
            findings.append(MonographAuditFinding(category: .publishArtifacts, file: "publish-manifest.json", detail: "locale mismatch"))
        }
        if Set(summary.hfRepos) != Set(hfDatasetRepos) {
            findings.append(MonographAuditFinding(category: .publishArtifacts, file: "publish-manifest.json", detail: "HF dataset repo mismatch"))
        }
        if Set(summary.sitePaths) != Set(siteMonographPaths) {
            findings.append(MonographAuditFinding(category: .publishArtifacts, file: "publish-manifest.json", detail: "site path mismatch"))
        }
        if site.terminology.primary != "Model X-Ray (Glass-Box)" || site.terminology.cliMCP != "xray (glassbox)" {
            findings.append(MonographAuditFinding(category: .publishArtifacts, file: "basalt-site/monographs-i18n-manifest.json", detail: "terminology mismatch"))
        }
        let arLocale = site.locales.first(where: { $0.code == "ar" })
        if arLocale?.rtl != true || site.locales.map(\.code) != monographLocales {
            findings.append(MonographAuditFinding(category: .publishArtifacts, file: "basalt-site/monographs-i18n-manifest.json", detail: "locale RTL/order mismatch"))
        }
        for entry in site.monographs {
            findings.append(contentsOf: auditSiteMonographEntry(entry))
        }
        return findings
    }

    private static func auditSiteMonographEntry(_ entry: MonographSiteManifest.MonographEntry) -> [MonographAuditFinding] {
        var findings: [MonographAuditFinding] = []
        for loc in monographLocales {
            guard let ed = entry.editions[loc] else {
                findings.append(MonographAuditFinding(category: .publishArtifacts, file: entry.slug, detail: "missing edition \(loc)"))
                continue
            }
            if checkedInMonographLocales.contains(loc), (!ed.present || (ed.sha256?.isEmpty ?? true)) {
                findings.append(MonographAuditFinding(category: .publishArtifacts, file: ed.file, detail: "expected checked-in SHA-256"))
            }
        }
        return findings
    }

    private static func auditHFCards(
        summary: MonographPublishSummaryManifest,
        cardMarkdowns: [String: String]
    ) -> [MonographAuditFinding] {
        var findings: [MonographAuditFinding] = []
        for repo in hfDatasetRepos {
            let rel = "huggingface/\(repo.replacingOccurrences(of: "/", with: "--"))/README.md"
            guard summary.files[rel] != nil, let card = cardMarkdowns[rel] else {
                findings.append(MonographAuditFinding(category: .publishArtifacts, file: rel, detail: "missing generated HF card"))
                continue
            }
            let requiredTokens = ["license: cc-by-4.0", "Model X-Ray (Glass-Box)", "xray (glassbox)"] + monographLocales.map { "  - \($0)" }
            for token in requiredTokens where !card.contains(token) {
                findings.append(MonographAuditFinding(category: .publishArtifacts, file: rel, detail: "HF card missing \(token)"))
            }
        }
        return findings
    }

    public static func auditRepository(at root: URL, publishOutDir: URL? = nil) -> MonographReleaseAuditReport {
        var files: [String: String] = [:]
        let relPaths = readmePillSpecs.map(\.file) + ["docs/monograph/README.md"] + appendixCSpecs.map(\.file)
        for rel in relPaths {
            let url = root.appending(path: rel)
            if let text = try? String(contentsOf: url, encoding: .utf8) {
                files[rel] = text
            }
        }
        var findings: [MonographAuditFinding] = []
        findings.append(contentsOf: auditReadmeCorpus(files: files))
        findings.append(contentsOf: auditMonographDocs(files: files))
        if let scriptText = try? String(contentsOf: root.appending(path: "scripts/translate_docs.swift"), encoding: .utf8) {
            findings.append(contentsOf: auditTranslateScript(scriptText))
        } else {
            findings.append(MonographAuditFinding(category: .translateScript, file: "scripts/translate_docs.swift", detail: "missing translate_docs.swift"))
        }
        if let outDir = publishOutDir {
            findings.append(contentsOf: auditPublishDirectory(outDir))
        }
        return MonographReleaseAuditReport(findings: findings)
    }

    private static func auditPublishDirectory(_ outDir: URL) -> [MonographAuditFinding] {
        guard let summaryData = try? Data(contentsOf: outDir.appending(path: "publish-manifest.json")),
              let siteData = try? Data(contentsOf: outDir.appending(path: "basalt-site/monographs-i18n-manifest.json")) else {
            return [MonographAuditFinding(category: .publishArtifacts, file: outDir.path, detail: "missing manifest output files")]
        }
        var cards: [String: String] = [:]
        for repo in hfDatasetRepos {
            let rel = "huggingface/\(repo.replacingOccurrences(of: "/", with: "--"))/README.md"
            if let text = try? String(contentsOf: outDir.appending(path: rel), encoding: .utf8) {
                cards[rel] = text
            }
        }
        return auditPublishOutputs(summaryData: summaryData, siteManifestData: siteData, cardMarkdowns: cards)
    }
}
