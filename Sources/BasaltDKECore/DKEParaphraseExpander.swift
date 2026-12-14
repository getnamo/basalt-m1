import Foundation

public enum DKERelationKind: Equatable, Sendable {
    case location
    case capital
    case headquarters
    case birthplace
    case leader
    case creator
    case author
    case language
    case generic(String)
}

public struct DKEParsedPrompt: Equatable, Sendable {
    public let subject: String
    public let subjectWithArticle: String
    public let relation: String
    public let kind: DKERelationKind
}

public enum DKEParaphraseExpander {
    private static let trailingClauses = [
        " is currently", " is now", " was originally", " is located in", " is based in", " is situated in",
        " is", " was", " are", " were", " in", " at", " on", " of", " to", " by", ":", "?",
    ]
    private static let locationWords: Set<String> = [
        "city", "location", "place", "country", "region", "state", "province", "town", "village", "site", "home",
    ]
    private static let capitalWords: Set<String> = ["capital", "capital city", "seat of government"]
    private static let hqWords: Set<String> = ["hq", "headquarters", "headquarter", "main office", "home base", "base"]
    private static let birthplaceWords: Set<String> = ["birthplace", "birth place", "birth city", "place of birth"]
    private static let leaderWords: Set<String> = [
        "ceo", "president", "prime minister", "leader", "head", "chief executive", "director",
        "mayor", "governor", "king", "queen", "monarch", "chancellor", "chair", "chairperson", "coach", "manager",
    ]
    private static let creatorWords: Set<String> = [
        "founder", "creator", "inventor", "developer", "designer", "manufacturer", "maker",
    ]
    private static let authorWords: Set<String> = ["author", "writer", "novelist", "poet", "composer"]
    private static let languageWords: Set<String> = [
        "language", "official language", "native language", "spoken language", "language spoken",
    ]

    public static func expandedTemplates(for rule: FactEditRule, limit: Int = 14) -> [String] {
        guard limit > 0,
              let primary = rule.calibrationPrompts.first?.trimmingCharacters(in: .whitespacesAndNewlines),
              !primary.isEmpty else {
            return []
        }
        var seen = Set(rule.calibrationPrompts.map { normalizeKey($0) })
        var templates: [String] = []
        func appendUnique(_ candidate: String) {
            let trimmed = candidate.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, seen.insert(normalizeKey(trimmed)).inserted else { return }
            templates.append(trimmed)
        }

        appendAliasSubstitutions(primary: primary, aliases: rule.subjectAliases, append: appendUnique)
        if let parsed = parsePrompt(primary, aliases: rule.subjectAliases) {
            appendRelationFrames(parsed: parsed, aliases: rule.subjectAliases, append: appendUnique)
        } else {
            appendFallbackRewrites(primary: primary, aliases: rule.subjectAliases, append: appendUnique)
        }
        return Array(templates.prefix(limit))
    }

    public static func syntheticContrastiveNegatives(for rule: FactEditRule) -> [String] {
        guard rule.hardNegativePrompts.isEmpty,
              let primary = rule.calibrationPrompts.first?.trimmingCharacters(in: .whitespacesAndNewlines),
              !primary.isEmpty else {
            return []
        }
        let parsed = parsePrompt(primary, aliases: rule.subjectAliases)
        let subject = parsed?.subject
            ?? rule.subjectAliases.first(where: { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty })
            ?? ""
        guard !subject.isEmpty else { return [] }
        let lowerPrimary = primary.lowercased()
        let candidates: [(keyword: String, prompt: String)]
        switch parsed?.kind {
        case .location, .capital, .headquarters, .birthplace:
            candidates = [
                ("year", "When was \(subject) founded? In year"),
                ("currency", "The main currency used in \(subject) is"),
                ("height", "The physical height of \(subject) is"),
                ("founder", "The founder of \(subject) is"),
            ]
        case .leader, .creator, .author:
            candidates = [
                ("year", "When was \(subject) established? In year"),
                ("location", "The geographic location of \(subject) is"),
                ("currency", "The currency associated with \(subject) is"),
            ]
        default:
            candidates = [
                ("year", "When was \(subject) created? In year"),
                ("height", "The physical height of \(subject) is"),
                ("currency", "The main currency of \(subject) is"),
            ]
        }
        return candidates
            .filter { !lowerPrimary.contains($0.keyword) }
            .map(\.prompt) + ["Regarding \(subject), the topic is"]
    }

    public static func parsePrompt(_ prompt: String, aliases: [String] = []) -> DKEParsedPrompt? {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count >= 4 else { return nil }
        if let parsed = parseQuestionForm(trimmed, aliases: aliases) { return parsed }
        if let parsed = parseTheOfForm(trimmed, aliases: aliases) { return parsed }
        if let parsed = parsePossessiveForm(trimmed) { return parsed }
        return parseVerbalForm(trimmed, aliases: aliases)
    }

    public static func classifyRelation(_ relation: String) -> DKERelationKind {
        let lower = relation.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if capitalWords.contains(lower) { return .capital }
        if hqWords.contains(lower) { return .headquarters }
        if birthplaceWords.contains(lower) { return .birthplace }
        if locationWords.contains(lower) { return .location }
        if leaderWords.contains(lower) { return .leader }
        if creatorWords.contains(lower) { return .creator }
        if authorWords.contains(lower) { return .author }
        if languageWords.contains(lower) { return .language }
        return .generic(relation)
    }

    private static func normalizeKey(_ text: String) -> String {
        text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    private static func stripTrailingClause(_ text: String) -> String {
        var core = text.trimmingCharacters(in: .whitespacesAndNewlines)
        for _ in 0 ..< 3 {
            var stripped = false
            for suffix in trailingClauses {
                if let range = core.range(of: suffix, options: [.caseInsensitive, .anchored, .backwards]) {
                    core = String(core[..<range.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                    stripped = true
                    break
                }
            }
            if !stripped { break }
        }
        return core
    }
}

extension DKEParaphraseExpander {
    private static func parseTheOfForm(_ prompt: String, aliases: [String] = []) -> DKEParsedPrompt? {
        let core = stripTrailingClause(prompt)
        guard let theRange = core.range(of: "the ", options: [.caseInsensitive, .anchored]) else { return nil }
        if let ofRange = core.range(of: " of ", options: .caseInsensitive, range: theRange.upperBound ..< core.endIndex) {
            let relation = String(core[theRange.upperBound ..< ofRange.lowerBound]).trimmingCharacters(in: .whitespaces)
            let rawSubject = String(core[ofRange.upperBound...]).trimmingCharacters(in: .whitespaces)
            return makeParsed(rawSubject: rawSubject, relation: relation)
        }
        for sep in [" in ", " for "] {
            guard let sepRange = core.range(of: sep, options: .caseInsensitive, range: theRange.upperBound ..< core.endIndex) else {
                continue
            }
            let relation = String(core[theRange.upperBound ..< sepRange.lowerBound]).trimmingCharacters(in: .whitespaces)
            let rawSubject = String(core[sepRange.upperBound...]).trimmingCharacters(in: .whitespaces)
            let knownRel = classifyRelation(relation) != .generic(relation)
            let matchesAlias = aliases.contains { alias in
                !alias.isEmpty && rawSubject.range(of: alias, options: .caseInsensitive) != nil
            }
            if knownRel || matchesAlias {
                return makeParsed(rawSubject: rawSubject, relation: relation)
            }
        }
        return nil
    }

    private static func parsePossessiveForm(_ prompt: String) -> DKEParsedPrompt? {
        let core = stripTrailingClause(prompt)
        guard let apos = core.range(of: "'s ") ?? core.range(of: "\u{2019}s ") else { return nil }
        let rawSubject = String(core[..<apos.lowerBound]).trimmingCharacters(in: .whitespaces)
        let relation = String(core[apos.upperBound...]).trimmingCharacters(in: .whitespaces)
        return makeParsed(rawSubject: rawSubject, relation: relation)
    }

    private static func parseQuestionForm(_ prompt: String, aliases: [String] = []) -> DKEParsedPrompt? {
        var core = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if core.hasSuffix("?") { core = String(core.dropLast()).trimmingCharacters(in: .whitespaces) }
        if let whereParsed = parseWhereQuestion(core) { return whereParsed }
        for prefix in ["what is ", "who is "] {
            if let prefixRange = core.range(of: prefix, options: [.caseInsensitive, .anchored]) {
                let rest = String(core[prefixRange.upperBound...]).trimmingCharacters(in: .whitespaces)
                return parseTheOfForm(rest, aliases: aliases) ?? parsePossessiveForm(rest)
            }
        }
        if let langRange = core.range(of: "what language is spoken in ", options: [.caseInsensitive, .anchored]) {
            return makeParsed(rawSubject: String(core[langRange.upperBound...]), relation: "language")
        }
        return parseWhoVerbQuestion(core)
    }
}

extension DKEParaphraseExpander {
    private static func parseWhereQuestion(_ core: String) -> DKEParsedPrompt? {
        let wherePrefixes = ["where is ", "where was ", "in which city is ", "which city is "]
        for prefix in wherePrefixes {
            guard let whereRange = core.range(of: prefix, options: [.caseInsensitive, .anchored]) else { continue }
            let rest = String(core[whereRange.upperBound...]).trimmingCharacters(in: .whitespaces)
            let tails: [(suffix: String, relation: String)] = [
                (" located", "location"), (" situated", "location"), (" built", "location"),
                (" based", "headquarters"), (" headquartered", "headquarters"),
                (" founded", "headquarters"), (" established", "headquarters"),
                (" born", "birthplace"), (" in", "location"),
            ]
            for (tail, rel) in tails {
                if let tailRange = rest.range(of: tail, options: [.caseInsensitive, .anchored, .backwards]) {
                    let subject = String(rest[..<tailRange.lowerBound]).trimmingCharacters(in: .whitespaces)
                    return makeParsed(rawSubject: subject, relation: rel)
                }
            }
            return makeParsed(rawSubject: rest, relation: "location")
        }
        return nil
    }

    private static func parseWhoVerbQuestion(_ core: String) -> DKEParsedPrompt? {
        let patterns: [(prefix: String, relation: String)] = [
            ("who wrote ", "author"), ("who authored ", "author"),
            ("who created ", "creator"), ("who founded ", "founder"),
            ("who invented ", "creator"), ("who designed ", "creator"),
            ("who directed ", "creator"), ("who leads ", "leader"),
        ]
        for (prefix, rel) in patterns {
            if let range = core.range(of: prefix, options: [.caseInsensitive, .anchored]) {
                return makeParsed(rawSubject: String(core[range.upperBound...]), relation: rel)
            }
        }
        return nil
    }

    private static func parseVerbalForm(_ prompt: String, aliases: [String]) -> DKEParsedPrompt? {
        let patterns: [(marker: String, relation: String)] = [
            (" has its headquarters in", "headquarters"), (" is headquartered in", "headquarters"),
            (" is headquartered at", "headquarters"), (" is based in", "headquarters"),
            (" operates out of", "headquarters"), (" operates from", "headquarters"),
            (" is located in", "location"), (" is situated in", "location"),
            (" is found in", "location"), (" stands inside", "location"),
            (" stands in", "location"), (" lies in", "location"), (" sits in", "location"),
            (" was born in", "birthplace"), (" was written by", "author"),
            (" was authored by", "author"), (" was composed by", "author"),
            (" was founded by", "founder"), (" was created by", "creator"),
            (" was invented by", "creator"), (" was designed by", "creator"),
            (" was developed by", "creator"), (" was directed by", "creator"),
            (" is led by", "leader"), (" is ruled by", "leader"),
            (" is governed by", "leader"), (" is headed by", "leader"), (" speaks", "language"),
        ]
        for (marker, rel) in patterns {
            guard let range = prompt.range(of: marker, options: .caseInsensitive) else { continue }
            let rawSubject = String(prompt[..<range.lowerBound]).trimmingCharacters(in: .whitespaces)
            if let parsed = makeParsed(rawSubject: rawSubject, relation: rel) {
                return parsed
            }
        }
        return parseInSuffixVerbal(prompt, aliases: aliases)
    }

    private static func parseInSuffixVerbal(_ prompt: String, aliases: [String]) -> DKEParsedPrompt? {
        for suffix in [" is in", " was in"] {
            if let endRange = prompt.range(of: suffix, options: [.caseInsensitive, .anchored, .backwards]) {
                let rawSubject = String(prompt[..<endRange.lowerBound]).trimmingCharacters(in: .whitespaces)
                if let parsed = makeParsed(rawSubject: rawSubject, relation: "location") {
                    return parsed
                }
            }
        }
        for lead in ["visit ", "find "] {
            if let leadRange = prompt.range(of: lead, options: [.caseInsensitive, .anchored]),
               let inRange = prompt.range(of: " in", options: [.caseInsensitive, .anchored, .backwards]),
               leadRange.upperBound < inRange.lowerBound {
                let rawSubject = String(prompt[leadRange.upperBound ..< inRange.lowerBound]).trimmingCharacters(in: .whitespaces)
                if let parsed = makeParsed(rawSubject: rawSubject, relation: "location") {
                    return parsed
                }
            }
        }
        if let alias = aliases.first(where: { !$0.trimmingCharacters(in: .whitespaces).isEmpty }),
           prompt.range(of: " is in", options: [.caseInsensitive, .anchored, .backwards]) != nil {
            return makeParsed(rawSubject: alias, relation: "location")
        }
        return nil
    }

    private static func makeParsed(rawSubject: String, relation: String) -> DKEParsedPrompt? {
        let cleanedRel = relation.trimmingCharacters(in: .whitespacesAndNewlines)
        let withArticle = rawSubject.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanedRel.isEmpty, !withArticle.isEmpty else { return nil }
        let bare: String
        if let theRange = withArticle.range(of: "the ", options: [.caseInsensitive, .anchored]) {
            bare = String(withArticle[theRange.upperBound...]).trimmingCharacters(in: .whitespaces)
        } else {
            bare = withArticle
        }
        guard !bare.isEmpty else { return nil }
        return DKEParsedPrompt(
            subject: bare,
            subjectWithArticle: withArticle,
            relation: cleanedRel,
            kind: classifyRelation(cleanedRel))
    }
}

extension DKEParaphraseExpander {
    private static func appendAliasSubstitutions(
        primary: String,
        aliases: [String],
        append: (String) -> Void
    ) {
        let cleaned = aliases.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        guard cleaned.count >= 2 else { return }
        guard let matched = cleaned.first(where: { primary.range(of: $0, options: .caseInsensitive) != nil }),
              let matchRange = primary.range(of: matched, options: .caseInsensitive) else { return }
        for alias in cleaned where alias.caseInsensitiveCompare(matched) != .orderedSame {
            var replaced = primary
            replaced.replaceSubrange(matchRange, with: alias)
            append(replaced)
        }
    }

    private static func appendRelationFrames(
        parsed: DKEParsedPrompt,
        aliases: [String],
        append: (String) -> Void
    ) {
        let secondaryAliases = aliases
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty && $0.caseInsensitiveCompare(parsed.subject) != .orderedSame }
        switch parsed.kind {
        case .location, .capital, .headquarters, .birthplace:
            appendSpatialFrames(parsed: parsed, secondaryAliases: secondaryAliases, append: append)
        case .leader, .creator, .author, .language, .generic:
            appendEntityFrames(parsed: parsed, secondaryAliases: secondaryAliases, append: append)
        }
    }

    private static func appendSpatialFrames(
        parsed: DKEParsedPrompt,
        secondaryAliases: [String],
        append: (String) -> Void
    ) {
        let s = parsed.subject
        let sa = parsed.subjectWithArticle
        let capSA = capitalizeFirst(sa)
        switch parsed.kind {
        case .location:
            append("\(s)'s \(parsed.relation) is")
            append("The \(parsed.relation) of \(sa) is")
            append("\(capSA) is located in")
            append("\(capSA) is situated in")
            append("\(capSA) stands in")
            append("\(capSA) stands inside")
            append("Visit \(sa) in")
            append("Where is \(sa) located? In")
            append("\(s) is in")
            for alias in secondaryAliases {
                appendLocationAliasFrames(alias: alias, relation: parsed.relation, append: append)
            }
        case .capital:
            append("\(s)'s capital is")
            append("\(s)'s seat of government is")
            append("The capital city of \(sa) is")
            append("The seat of government of \(sa) is")
            append("What is the capital of \(sa)?")
            append("Which city is the capital of \(sa)?")
            for alias in secondaryAliases {
                appendCapitalAliasFrames(alias: alias, append: append)
            }
        case .headquarters:
            append("\(s)'s headquarters is")
            append("The headquarters of \(sa) is")
            append("\(capSA) is headquartered in")
            append("\(capSA) is based in")
            append("\(capSA) operates out of")
            append("\(capSA) operates from")
            append("\(capSA) has its headquarters in")
            append("Where is \(sa) headquartered? In")
            append("Where is \(sa) based? In")
            for alias in secondaryAliases where !containsCyrillic(alias) {
                append("\(alias) is headquartered in")
                append("\(alias) operates out of")
            }
        case .birthplace:
            append("\(s)'s birthplace is")
            append("\(capSA) was born in")
            append("Where was \(sa) born? In")
            append("The birth city of \(sa) is")
        default:
            break
        }
    }
}

extension DKEParaphraseExpander {
    private static func appendEntityFrames(
        parsed: DKEParsedPrompt,
        secondaryAliases: [String],
        append: (String) -> Void
    ) {
        let s = parsed.subject
        let sa = parsed.subjectWithArticle
        let capSA = capitalizeFirst(sa)
        let rel = parsed.relation
        switch parsed.kind {
        case .leader:
            append("\(s)'s \(rel) is")
            append("\(capSA) is led by")
            append("Who is the \(rel) of \(sa)?")
            append("The leader of \(sa) is")
            for alias in secondaryAliases { append("\(alias)'s \(rel) is") }
        case .creator:
            append("\(s)'s \(rel) is")
            append("\(capSA) was founded by")
            append("\(capSA) was created by")
            append("Who created \(sa)?")
            for alias in secondaryAliases { append("\(alias) was created by") }
        case .author:
            append("\(s)'s \(rel) is")
            append("\(capSA) was written by")
            append("Who wrote \(sa)?")
            append("The writer of \(sa) is")
            for alias in secondaryAliases { append("\(alias) was written by") }
        case .language:
            append("\(s)'s \(rel) is")
            append("People in \(sa) speak")
            append("The language spoken in \(sa) is")
            append("What language is spoken in \(sa)?")
            for alias in secondaryAliases { append("People in \(alias) speak") }
        case .generic(let rawRel):
            append("\(s)'s \(rawRel) is")
            append("What is the \(rawRel) of \(sa)?")
            append("The \(rawRel) of \(sa):")
            append("The \(rawRel) of \(sa) is")
            for alias in secondaryAliases { append("\(alias)'s \(rawRel) is") }
        default:
            break
        }
    }

    private static func appendLocationAliasFrames(alias: String, relation: String, append: (String) -> Void) {
        if containsCyrillic(alias) {
            append("\(alias) находится в")
            append("Где находится \(alias)? В")
            return
        }
        append("\(alias) stands in")
        append("\(alias) stands inside")
        append("\(alias) is located in")
        append("The \(relation) of \(alias) is")
        append("Visit \(alias) in")
    }

    private static func appendCapitalAliasFrames(alias: String, append: (String) -> Void) {
        if containsCyrillic(alias) {
            let prep = russianPrepositional(alias)
            append("В \(prep) главным городом является")
            append("В \(prep) столицей является")
            append("Столицей \(russianGenitive(alias)) является")
            return
        }
        append("\(alias)'s capital is")
        append("The capital of \(alias) is")
    }

    private static func appendFallbackRewrites(
        primary: String,
        aliases: [String],
        append: (String) -> Void
    ) {
        let core = stripTrailingClause(primary)
        guard core.count >= 4 else { return }
        append("\(core):")
        append("\(core) is")
        append("What is \(lowercaseLeadingThe(core))?")
        appendAliasSubstitutions(primary: "\(core):", aliases: aliases, append: append)
        appendAliasSubstitutions(primary: "What is \(lowercaseLeadingThe(core))?", aliases: aliases, append: append)
    }
}

extension DKEParaphraseExpander {
    private static func capitalizeFirst(_ text: String) -> String {
        guard let first = text.first else { return text }
        return first.uppercased() + text.dropFirst()
    }

    private static func lowercaseLeadingThe(_ text: String) -> String {
        text.hasPrefix("The ") ? "the " + text.dropFirst(4) : text
    }

    private static func containsCyrillic(_ text: String) -> Bool {
        text.unicodeScalars.contains { $0.value >= 0x0400 && $0.value <= 0x04FF }
    }

    private static func russianPrepositional(_ phrase: String) -> String {
        var words = phrase.split(whereSeparator: \.isWhitespace).map(String.init)
        guard !words.isEmpty, containsCyrillic(words[0]) else { return phrase }
        let first = words[0]
        if first.hasSuffix("ия") {
            words[0] = String(first.dropLast(1)) + "и"
        } else if first.hasSuffix("а") || first.hasSuffix("я") {
            words[0] = String(first.dropLast(1)) + "е"
        }
        return words.joined(separator: " ")
    }

    private static func russianGenitive(_ phrase: String) -> String {
        var words = phrase.split(whereSeparator: \.isWhitespace).map(String.init)
        guard !words.isEmpty, containsCyrillic(words[0]) else { return phrase }
        let first = words[0]
        if first.hasSuffix("я") {
            words[0] = String(first.dropLast(1)) + "и"
        } else if first.hasSuffix("а") {
            let stem = String(first.dropLast(1))
            let velarOrSibilant: Set<Character> = ["к", "г", "х", "ж", "ч", "ш", "щ"]
            let ending = stem.last.map { velarOrSibilant.contains($0) } == true ? "и" : "ы"
            words[0] = stem + ending
        }
        return words.joined(separator: " ")
    }
}
