#!/usr/bin/env swift
import CryptoKit
import Foundation

struct CLIOptions {
    var root: URL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
    var endpoint: String = "http://127.0.0.1:8080/v1"
    var model: String = "default"
    static let defaultLocales: [String] = ["ru", "zh", "es", "fr", "ja", "de", "ko", "id", "ar", "sw"]
    static let monographLocales: [String] = ["ja", "id", "sw"]
    var locales: [String] = CLIOptions.defaultLocales
    var explicitLocales: Bool = false
    var monographs: Bool = false
    var checkMonographs: Bool = false
    var checkOnly: Bool = false
    var dryRun: Bool = false
    var syncManifest: Bool = false
    var force: Bool = false
    var xrayBelnap: Bool = false
    var escalateEndpoint: String? = nil
    var escalateModel: String? = nil
    var xrayMaxTokens: Int = 256
}

struct ManifestEntry: Codable {
    var sourceSHA256: String
    var translatedLocales: [String: String]
}

struct Manifest: Codable {
    var version: Int = 1
    var files: [String: ManifestEntry] = [:]
}

let localeMeta: [String: (native: String, english: String)] = [
    "ru": ("Русский", "Russian"),
    "zh": ("中文", "Simplified Chinese"),
    "es": ("Español", "Spanish"),
    "fr": ("Français", "French"),
    "ja": ("日本語", "Japanese"),
    "de": ("Deutsch", "German"),
    "ko": ("한국어", "Korean"),
    "id": ("Bahasa Indonesia", "Indonesian"),
    "ar": ("العربية", "Arabic"),
    "sw": ("Kiswahili", "Swahili"),
]

let canonicalSources: [String] = [
    "README.md",
    "docs/architecture.md",
    "docs/benchmarks.md",
    "docs/cloud-decisions.md",
    "docs/commands.md",
    "docs/compose.md",
    "docs/install.md",
    "docs/integrations.md",
    "docs/mac-app.md",
    "docs/models.md",
    "docs/pipelines.md",
    "docs/research-foundations.md",
    "docs/research-tools.md",
    "docs/rest-api.md",
]

let canonicalMonographs: [String] = [
    "docs/monograph/evo.en.md",
    "docs/monograph/finetune.en.md",
    "docs/monograph/additive.en.md",
]

func applyFlag(_ flag: String, to opts: inout CLIOptions) -> Bool {
    switch flag {
    case "--monographs": opts.monographs = true
    case "--check-monographs": opts.checkMonographs = true
    case "--check": opts.checkOnly = true
    case "--dry-run": opts.dryRun = true
    case "--sync-manifest": opts.syncManifest = true
    case "--force": opts.force = true
    case "--xray-belnap": opts.xrayBelnap = true
    default: return false
    }
    return true
}

func applyValueOption(_ flag: String, value: String, to opts: inout CLIOptions) {
    switch flag {
    case "--root": opts.root = URL(fileURLWithPath: value)
    case "--endpoint": opts.endpoint = normalizedEndpoint(value)
    case "--model": opts.model = value
    case "--escalate-endpoint": opts.escalateEndpoint = normalizedEndpoint(value)
    case "--escalate-model": opts.escalateModel = value
    case "--xray-max-tokens":
        if let parsed = Int(value) { opts.xrayMaxTokens = max(1, min(256, parsed)) }
    case "--locales":
        opts.explicitLocales = true
        opts.locales = value
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
    default: break
    }
}

func parseArgs(_ args: [String]) -> CLIOptions {
    var opts = CLIOptions()
    var i = 1
    while i < args.count {
        let arg = args[i]
        if !applyFlag(arg, to: &opts), i + 1 < args.count {
            i += 1
            applyValueOption(arg, value: args[i], to: &opts)
        }
        i += 1
    }
    return opts
}

func sha256Hex(_ text: String) -> String {
    SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined()
}

func targetPath(for source: String, locale: String, monographs: Bool = false) -> String {
    if monographs {
        if source.hasSuffix(".en.md") { return String(source.dropLast(6)) + ".\(locale).md" }
        return source + ".\(locale).md"
    }
    if source == "README.md" { return "README.\(locale).md" }
    if source.hasPrefix("docs/") { return "docs/i18n/\(locale)/\(source.dropFirst(5))" }
    return "docs/i18n/\(locale)/\(source)"
}

func loadManifest(at url: URL) -> Manifest {
    guard let data = try? Data(contentsOf: url),
          let decoded = try? JSONDecoder().decode(Manifest.self, from: data) else {
        return Manifest()
    }
    return decoded
}

func saveManifest(_ manifest: Manifest, to url: URL) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try encoder.encode(manifest)
    try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try data.write(to: url)
}

func maskInline(_ text: String) -> (masked: String, tokens: [String: String]) {
    var tokens: [String: String] = [:]
    var idx = 0
    func sub(_ pattern: String, in input: String) -> String {
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return input }
        let ns = input as NSString
        let matches = regex.matches(in: input, range: NSRange(location: 0, length: ns.length))
        guard !matches.isEmpty else { return input }
        var out = ""
        var pos = 0
        for m in matches {
            if m.range.location > pos { out += ns.substring(with: NSRange(location: pos, length: m.range.location - pos)) }
            let key = "__BASALT_PH_\(idx)__"
            idx += 1
            tokens[key] = ns.substring(with: m.range)
            out += key
            pos = m.range.location + m.range.length
        }
        if pos < ns.length { out += ns.substring(from: pos) }
        return out
    }
    let step1 = sub("`[^`\\n]+`", in: text)
    let step2 = sub("https?://[^\\s)\\]>]+", in: step1)
    let step3 = sub("images/[A-Za-z0-9_./-]+", in: step2)
    let step4 = sub("(?<!\\\\)\\$\\$[^$\\n]+?(?<!\\\\)\\$\\$", in: step3)
    let step5 = sub("(?<!\\\\)\\$(?!\\$)[^$\\n]+?(?<!\\\\)\\$", in: step4)
    let step6 = sub("Model X-Ray \\(Glass-Box\\)", in: step5)
    let step7 = sub("xray \\(glassbox\\)", in: step6)
    return (step7, tokens)
}

func fenceDelimiter(for line: String) -> String? {
    let stripped = line.drop(while: { $0 == " " })
    if stripped.hasPrefix("```") { return "```" }
    if stripped.hasPrefix("~~~") { return "~~~" }
    return nil
}

func isClosingFence(_ line: String, fence: String) -> Bool {
    let trimmed = line.trimmingCharacters(in: .whitespaces)
    guard trimmed.hasPrefix(fence), let ch = fence.first else { return false }
    return trimmed.allSatisfy { $0 == ch }
}

func isDisplayMathStart(_ trimmed: String) -> Bool {
    trimmed == "$$" || (trimmed.hasPrefix("$$") && !trimmed.dropFirst(2).contains("$$"))
}

func flushMarkdownSegment(_ buf: inout [String], isProtected: Bool, into out: inout [(protected: Bool, text: String)]) {
    guard !buf.isEmpty else { return }
    out.append((isProtected, buf.joined(separator: "\n")))
    buf.removeAll(keepingCapacity: true)
}

func splitMarkdown(_ markdown: String) -> [(protected: Bool, text: String)] {
    let lines = markdown.split(separator: "\n", omittingEmptySubsequences: false).map { String($0) }
    var out: [(protected: Bool, text: String)] = []
    var buf: [String] = []
    var fence: String?
    var inMath = false
    for line in lines {
        if let f = fence {
            buf.append(line)
            if isClosingFence(line, fence: f) { flushMarkdownSegment(&buf, isProtected: true, into: &out); fence = nil }
            continue
        }
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        if inMath {
            buf.append(line)
            if trimmed == "$$" || trimmed.hasSuffix("$$") { flushMarkdownSegment(&buf, isProtected: true, into: &out); inMath = false }
        } else if let openedFence = fenceDelimiter(for: line) {
            flushMarkdownSegment(&buf, isProtected: false, into: &out)
            fence = openedFence
            buf.append(line)
        } else if isDisplayMathStart(trimmed) {
            flushMarkdownSegment(&buf, isProtected: false, into: &out)
            inMath = true
            buf.append(line)
        } else if trimmed.hasPrefix("[![") && line.contains("img.shields.io") {
            flushMarkdownSegment(&buf, isProtected: false, into: &out)
            out.append((true, line))
        } else {
            buf.append(line)
        }
    }
    flushMarkdownSegment(&buf, isProtected: fence != nil || inMath, into: &out)
    return out
}

func chunkMonographSections(_ segments: [(protected: Bool, text: String)], maxChars: Int = 6000) -> [(protected: Bool, text: String)] {
    var result: [(Bool, String)] = []
    for seg in segments {
        if seg.protected || seg.text.count <= maxChars {
            result.append(seg)
            continue
        }
        var current = ""
        for line in seg.text.split(separator: "\n", omittingEmptySubsequences: false) {
            let lineStr = String(line)
            let isHeading = lineStr.hasPrefix("## ") || lineStr.hasPrefix("### ")
            if !current.isEmpty && ((isHeading && current.count > 400) || current.count + lineStr.count + 1 > maxChars) {
                result.append((false, current))
                current = lineStr
            } else {
                current = current.isEmpty ? lineStr : "\(current)\n\(lineStr)"
            }
        }
        if !current.isEmpty { result.append((false, current)) }
    }
    return result
}

func translationSystemPrompt(for locale: String) throws -> String {
    guard let meta = localeMeta[locale] else {
        throw NSError(domain: "TranslateDocs", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid locale \(locale)"])
    }
    return "You are a technical documentation translator for Basalt (Apple Silicon MLX). Translate English Markdown into natural \(meta.english) (\(meta.native)). Preserve every __BASALT_PH_N__ placeholder, math equations ($$...$$, $...$), relative image paths (images/...), Model X-Ray (Glass-Box) / xray (glassbox) terminology pairing, Markdown syntax, product names, CLI flags, and model IDs verbatim. Output only translated Markdown."
}

func normalizedEndpoint(_ endpoint: String) -> String {
    var trimmed = endpoint
    while trimmed.hasSuffix("/") { trimmed.removeLast() }
    return trimmed
}

func writeStderr(_ message: String) {
    if let data = message.data(using: .utf8) {
        FileHandle.standardError.write(data)
    }
}

func callEndpoint(endpoint: String, model: String, locale: String, text: String) async throws -> String {
    let system = try translationSystemPrompt(for: locale)
    let base = normalizedEndpoint(endpoint)
    guard let url = URL(string: "\(base)/chat/completions") else {
        throw NSError(domain: "TranslateDocs", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid endpoint \(endpoint)"])
    }
    let body: [String: Any] = [
        "model": model,
        "temperature": 0.1,
        "messages": [
            ["role": "system", "content": system],
            ["role": "user", "content": text],
        ],
    ]
    var req = URLRequest(url: url)
    req.httpMethod = "POST"
    req.timeoutInterval = 300
    req.setValue("application/json", forHTTPHeaderField: "Content-Type")
    req.httpBody = try JSONSerialization.data(withJSONObject: body)
    let (data, response) = try await URLSession.shared.data(for: req)
    let code = (response as? HTTPURLResponse)?.statusCode ?? 0
    guard (200 ..< 300).contains(code),
          let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
          let choices = json["choices"] as? [[String: Any]],
          let message = choices.first?["message"] as? [String: Any],
          let content = message["content"] as? String else {
        throw NSError(domain: "TranslateDocs", code: code, userInfo: [NSLocalizedDescriptionKey: "Translation request failed (HTTP \(code))"])
    }
    return content
}

struct XrayTranslationResult {
    let text: String
    let belnapState: String
    let highRiskCount: Int
    let completionTokens: Int
}

func callXrayBelnap(endpoint: String, locale: String, text: String, maxTokens: Int) async throws -> XrayTranslationResult {
    let system = try translationSystemPrompt(for: locale)
    let base = normalizedEndpoint(endpoint)
    guard let url = URL(string: "\(base)/xray/tokens") else {
        throw NSError(domain: "TranslateDocs", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid xray endpoint \(endpoint)"])
    }
    let body: [String: Any] = [
        "messages": [
            ["role": "system", "content": system],
            ["role": "user", "content": text],
        ],
        "max_tokens": max(1, min(256, maxTokens)),
        "temperature": 0.0,
        "top_logprobs": 5,
        "top_heads": 4,
        "include_logit_lens": false,
    ]
    var req = URLRequest(url: url)
    req.httpMethod = "POST"
    req.timeoutInterval = 300
    req.setValue("application/json", forHTTPHeaderField: "Content-Type")
    req.httpBody = try JSONSerialization.data(withJSONObject: body)
    let (data, response) = try await URLSession.shared.data(for: req)
    let code = (response as? HTTPURLResponse)?.statusCode ?? 0
    guard (200 ..< 300).contains(code),
          let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
          let generated = json["generated_text"] as? String,
          let summary = json["summary"] as? [String: Any],
          let belnap = summary["belnap_state"] as? String else {
        throw NSError(domain: "TranslateDocs", code: code, userInfo: [NSLocalizedDescriptionKey: "Xray Belnap request failed (HTTP \(code))"])
    }
    let highRisk = (summary["high_risk_token_indices"] as? [Any])?.count ?? 0
    let completionTokens = json["completion_tokens"] as? Int ?? 0
    return XrayTranslationResult(text: generated, belnapState: belnap, highRiskCount: highRisk, completionTokens: completionTokens)
}

func missingPlaceholders(in reply: String, expected: [String: String]) -> [String] {
    expected.keys.sorted().filter { !reply.contains($0) }
}

func translateChunk(_ masked: String, tokens: [String: String], locale: String, opts: CLIOptions) async throws -> String {
    var reply: String
    var reasons: [String] = []
    let xrayLimit = max(1, min(256, opts.xrayMaxTokens))
    if opts.xrayBelnap, masked.count <= xrayLimit * 3 {
        let xray = try await callXrayBelnap(endpoint: opts.endpoint, locale: locale, text: masked, maxTokens: xrayLimit)
        if xray.completionTokens >= xrayLimit {
            writeStderr("  WARN [\(locale)] xray hit max_tokens (\(xray.completionTokens)/\(xrayLimit)); falling back to /chat/completions\n")
            reply = try await callEndpoint(endpoint: opts.endpoint, model: opts.model, locale: locale, text: masked)
        } else {
            reply = xray.text
            if xray.belnapState != "true" { reasons.append("belnap=\(xray.belnapState)") }
            if xray.highRiskCount > 0 { reasons.append("high_risk=\(xray.highRiskCount)") }
        }
    } else {
        reply = try await callEndpoint(endpoint: opts.endpoint, model: opts.model, locale: locale, text: masked)
    }
    let missing = missingPlaceholders(in: reply, expected: tokens)
    if !missing.isEmpty { reasons.append("missing_placeholders=\(missing.count)") }
    if !reasons.isEmpty {
        let reason = reasons.joined(separator: ",")
        if let escEndpoint = opts.escalateEndpoint {
            let target = normalizedEndpoint(escEndpoint)
            print("  ESCALATE [\(locale)] \(reason) -> \(target)")
            reply = try await callEndpoint(endpoint: target, model: opts.escalateModel ?? opts.model, locale: locale, text: masked)
            let postMissing = missingPlaceholders(in: reply, expected: tokens)
            if !postMissing.isEmpty {
                throw NSError(
                    domain: "TranslateDocs",
                    code: 2,
                    userInfo: [NSLocalizedDescriptionKey: "Escalation [\(locale)] dropped placeholders: \(postMissing.joined(separator: ", "))"]
                )
            }
        } else {
            writeStderr("  WARN [\(locale)] flagged (\(reason)) without --escalate-endpoint; keeping primary translation\n")
        }
    }
    for key in tokens.keys.sorted() {
        if let orig = tokens[key] { reply = reply.replacingOccurrences(of: key, with: orig) }
    }
    return reply
}

struct StaleItem {
    let source: String
    let locale: String
    let target: String
    let text: String
    let digest: String
}

func activeSources(for opts: CLIOptions) -> [String] {
    opts.monographs ? canonicalMonographs : canonicalSources
}

func activeLocales(for opts: CLIOptions) -> [String] {
    (opts.monographs && !opts.explicitLocales) ? CLIOptions.monographLocales : opts.locales
}

func syncManifestEntries(opts: CLIOptions, manifest: inout Manifest, manifestURL: URL) throws {
    let fm = FileManager.default
    let locales = activeLocales(for: opts)
    for source in activeSources(for: opts) {
        guard let text = try? String(contentsOf: opts.root.appending(path: source), encoding: .utf8) else { continue }
        let digest = sha256Hex(text)
        var entry = manifest.files[source] ?? ManifestEntry(sourceSHA256: digest, translatedLocales: [:])
        entry.sourceSHA256 = digest
        for locale in locales {
            let dst = targetPath(for: source, locale: locale, monographs: opts.monographs)
            if fm.fileExists(atPath: opts.root.appending(path: dst).path) {
                entry.translatedLocales[locale] = digest
            }
        }
        manifest.files[source] = entry
    }
    try saveManifest(manifest, to: manifestURL)
    print("Updated \(manifestURL.path)")
}

func collectStale(opts: CLIOptions, manifest: Manifest) -> [StaleItem] {
    let fm = FileManager.default
    var stale: [StaleItem] = []
    let locales = activeLocales(for: opts)
    for source in activeSources(for: opts) {
        guard let text = try? String(contentsOf: opts.root.appending(path: source), encoding: .utf8) else { continue }
        let digest = sha256Hex(text)
        for locale in locales where localeMeta[locale] != nil {
            let dstRel = targetPath(for: source, locale: locale, monographs: opts.monographs)
            let dstExists = fm.fileExists(atPath: opts.root.appending(path: dstRel).path)
            if opts.force || !dstExists || manifest.files[source]?.translatedLocales[locale] != digest {
                stale.append(StaleItem(source: source, locale: locale, target: dstRel, text: text, digest: digest))
            }
        }
    }
    return stale
}

func translateItem(_ item: StaleItem, opts: CLIOptions, manifest: inout Manifest, manifestURL: URL) async throws {
    let rawSegments = splitMarkdown(item.text)
    let segments = opts.monographs ? chunkMonographSections(rawSegments) : rawSegments
    let count = segments.filter { !$0.protected && !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }.count
    if opts.dryRun {
        print("PLAN [\(item.locale)] \(item.source) -> \(item.target) (\(count) chunks)")
        return
    }
    print("Translating [\(item.locale)] \(item.source) -> \(item.target) (\(count) chunks)...")
    var translatedParts: [String] = []
    for seg in segments {
        if seg.protected || seg.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            translatedParts.append(seg.text)
            continue
        }
        let (masked, tokens) = maskInline(seg.text)
        let reply = try await translateChunk(masked, tokens: tokens, locale: item.locale, opts: opts)
        translatedParts.append(reply)
    }
    let dstURL = opts.root.appending(path: item.target)
    try FileManager.default.createDirectory(at: dstURL.deletingLastPathComponent(), withIntermediateDirectories: true)
    try translatedParts.joined(separator: "\n").write(to: dstURL, atomically: true, encoding: .utf8)
    var entry = manifest.files[item.source] ?? ManifestEntry(sourceSHA256: item.digest, translatedLocales: [:])
    entry.sourceSHA256 = item.digest
    entry.translatedLocales[item.locale] = item.digest
    manifest.files[item.source] = entry
    try saveManifest(manifest, to: manifestURL)
}

func checkMonographsSync(root: URL) -> [String] {
    var errors: [String] = []
    let readmeURL = root.appending(path: "docs/monograph/README.md")
    if let readme = try? String(contentsOf: readmeURL, encoding: .utf8) {
        let requiredTokens = [
            "en", "ru", "zh", "es", "fr", "ar", "ja", "id", "sw",
            "goodmai/neural-network-evolution-1958-2027",
            "goodmai/neural-network-finetuning-2018-2027",
            "goodmai/additive-models-feature-interactions-2006-2027",
            "Model X-Ray (Glass-Box)", "xray (glassbox)",
        ]
        for token in requiredTokens where !readme.contains(token) {
            errors.append("docs/monograph/README.md missing token: \(token)")
        }
    } else {
        errors.append("Missing docs/monograph/README.md")
    }
    let specs: [(file: String, markers: [String])] = [
        ("docs/monograph/evo.en.md", ["Appendix C", "BSL-101", "RFC-001", "Qwen4", "Gemma 4", "Inkling 2", "GigaChat4", "Granite Docling", "Unlimited-SVG"]),
        ("docs/monograph/evo.ru.md", ["Приложение В", "BSL-101", "RFC-001", "Qwen4", "Gemma 4", "Inkling 2", "GigaChat4", "Granite Docling", "Unlimited-SVG"]),
        ("docs/monograph/finetune.en.md", ["Appendix C", "BSL-101", "RFC-001", "Qwen4", "Gemma 4", "Inkling 2", "GigaChat4", "Quantization Pareto"]),
        ("docs/monograph/finetune.ru.md", ["Приложение C", "BSL-101", "RFC-001", "Qwen4", "Gemma 4", "Inkling 2", "GigaChat4", "Quantization Pareto"]),
        ("docs/monograph/additive.en.md", ["Appendix C", "BSL-101", "RFC-001", "Qwen4", "Gemma 4", "Inkling 2", "GigaChat4", "BasaltAdditiveMLX", "Quantization Pareto"]),
        ("docs/monograph/additive.ru.md", ["Приложение C", "BSL-101", "RFC-001", "Qwen4", "Gemma 4", "Inkling 2", "GigaChat4", "BasaltAdditiveMLX", "Quantization Pareto"]),
    ]
    for spec in specs {
        let url = root.appending(path: spec.file)
        guard let text = try? String(contentsOf: url, encoding: .utf8) else {
            errors.append("Missing \(spec.file)")
            continue
        }
        for marker in spec.markers where !text.contains(marker) {
            errors.append("\(spec.file) missing Appendix C Wave 12-17 marker: \(marker)")
        }
    }
    return errors
}

func validateLocales(_ locales: [String]) throws {
    let invalid = locales.filter { localeMeta[$0] == nil }
    guard !locales.isEmpty, invalid.isEmpty else {
        let supported = localeMeta.keys.sorted().joined(separator: ", ")
        let bad = invalid.isEmpty ? "<empty>" : invalid.joined(separator: ", ")
        throw NSError(
            domain: "TranslateDocs",
            code: 1,
            userInfo: [NSLocalizedDescriptionKey: "Invalid locale(s): \(bad). Supported locales: \(supported)"]
        )
    }
}

func run() async throws {
    let opts = parseArgs(CommandLine.arguments)
    if opts.checkMonographs {
        let errors = checkMonographsSync(root: opts.root)
        if errors.isEmpty {
            print("Monographs Appendix C & 9-language matrix checks passed.")
            return
        }
        for err in errors { writeStderr("MONOG_ERR: \(err)\n") }
        exit(1)
    }
    let locales = activeLocales(for: opts)
    try validateLocales(locales)
    let manifestRel = opts.monographs ? "docs/monograph/.manifest.json" : "docs/i18n/.manifest.json"
    let manifestURL = opts.root.appending(path: manifestRel)
    var manifest = loadManifest(at: manifestURL)
    if opts.syncManifest {
        try syncManifestEntries(opts: opts, manifest: &manifest, manifestURL: manifestURL)
        return
    }
    let stale = collectStale(opts: opts, manifest: manifest)
    if opts.checkOnly {
        if stale.isEmpty {
            print("All documentation translations are up to date.")
            return
        }
        for item in stale { print("STALE [\(item.locale)] \(item.source) -> \(item.target)") }
        exit(1)
    }
    for item in stale {
        try await translateItem(item, opts: opts, manifest: &manifest, manifestURL: manifestURL)
    }
}

do {
    try await run()
} catch {
    writeStderr("\(error.localizedDescription)\n")
    exit(1)
}
