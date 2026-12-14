import Foundation

enum RubricJSONSchemaValidator {
    static let maxVisits = 4096

    fileprivate struct ValidationBudget {
        var visits = 0
        var activeRefs: [(pointer: String, value: OrderedJSON)] = []
    }

    static func matches(candidateJSON: String, schemaJSON: String) -> Bool {
        let candidateSpan = candidateJSON.utf8Span
        let schemaSpan = schemaJSON.utf8Span
        guard let instance = OrderedJSON.parse(candidateSpan.span),
              let rootSchema = OrderedJSON.parse(schemaSpan.span) else {
            return false
        }
        var budget = ValidationBudget()
        return validate(instance, against: rootSchema, rootSchema: rootSchema, depth: 0, budget: &budget)
    }

    private static func validate(
        _ value: OrderedJSON,
        against schema: OrderedJSON,
        rootSchema: OrderedJSON,
        depth: Int,
        budget: inout ValidationBudget
    ) -> Bool {
        budget.visits += 1
        guard budget.visits <= maxVisits, depth <= 64 else { return false }
        if case .scalar(let s) = schema { return s == "true" }
        guard case .object = schema else { return false }
        guard checkRef(value, schema: schema, root: rootSchema, depth: depth, budget: &budget),
              checkCombinators(value, schema: schema, root: rootSchema, depth: depth, budget: &budget),
              checkLiterals(value, schema: schema),
              checkType(value, schema: schema) else {
            return false
        }
        return switch value {
        case .object(let members): validateObject(members, schema: schema, root: rootSchema, depth: depth, budget: &budget)
        case .array(let items): validateArray(items, schema: schema, root: rootSchema, depth: depth, budget: &budget)
        case .scalar(let raw): validateScalar(raw, schema: schema)
        }
    }

    private static func checkRef(
        _ value: OrderedJSON,
        schema: OrderedJSON,
        root: OrderedJSON,
        depth: Int,
        budget: inout ValidationBudget
    ) -> Bool {
        guard case .scalar(let rawRef)? = schema["$ref"] else { return true }
        let pointer = OrderedJSON.Reader.decoded(rawRef)
        guard !budget.activeRefs.contains(where: { $0.pointer == pointer && $0.value == value }) else {
            return false
        }
        guard let target = resolvePointer(pointer, in: root) else { return false }
        budget.activeRefs.append((pointer: pointer, value: value))
        defer { budget.activeRefs.removeLast() }
        return validate(value, against: target, rootSchema: root, depth: depth + 1, budget: &budget)
    }

    private static func checkLiterals(_ value: OrderedJSON, schema: OrderedJSON) -> Bool {
        if let constant = schema["const"], !equalJSON(value, constant) {
            return false
        }
        if case .array(let options)? = schema["enum"] {
            guard options.contains(where: { equalJSON(value, $0) }) else { return false }
        }
        return true
    }

    private static func checkType(_ value: OrderedJSON, schema: OrderedJSON) -> Bool {
        guard let rawType = schema["type"] else { return true }
        let allowed: [String] = switch rawType {
        case .scalar(let s): [OrderedJSON.Reader.decoded(s)]
        case .array(let list): list.compactMap { if case .scalar(let s) = $0 { OrderedJSON.Reader.decoded(s) } else { nil } }
        case .object: []
        }
        guard !allowed.isEmpty else { return false }
        return allowed.contains { isValue(value, ofType: $0) }
    }

    private static func validateObject(
        _ members: [OrderedJSON.Member],
        schema: OrderedJSON,
        root: OrderedJSON,
        depth: Int,
        budget: inout ValidationBudget
    ) -> Bool {
        let byKey = Dictionary(members.map { ($0.key, $0.value) }, uniquingKeysWith: { _, latest in latest })
        if let minP = numberValue(schema["minProperties"]), Double(byKey.count) < minP { return false }
        if let maxP = numberValue(schema["maxProperties"]), Double(byKey.count) > maxP { return false }
        guard checkRequiredKeys(in: byKey, schema: schema) else { return false }
        return checkProperties(in: byKey, schema: schema, root: root, depth: depth, budget: &budget)
    }

    private static func checkRequiredKeys(in byKey: [String: OrderedJSON], schema: OrderedJSON) -> Bool {
        guard case .array(let req)? = schema["required"] else { return true }
        return req.allSatisfy { item in
            guard case .scalar(let quoted) = item else { return false }
            return byKey[OrderedJSON.Reader.decoded(quoted)] != nil
        }
    }

    private static func checkProperties(
        in byKey: [String: OrderedJSON],
        schema: OrderedJSON,
        root: OrderedJSON,
        depth: Int,
        budget: inout ValidationBudget
    ) -> Bool {
        let propMap: [String: OrderedJSON] = if case .object(let props)? = schema["properties"] {
            Dictionary(props.map { ($0.key, $0.value) }, uniquingKeysWith: { _, latest in latest })
        } else {
            [:]
        }
        for (key, propSchema) in propMap {
            if let propValue = byKey[key], !validate(propValue, against: propSchema, rootSchema: root, depth: depth + 1, budget: &budget) {
                return false
            }
        }
        guard let additional = schema["additionalProperties"] else { return true }
        for (key, propValue) in byKey where propMap[key] == nil {
            if !validate(propValue, against: additional, rootSchema: root, depth: depth + 1, budget: &budget) {
                return false
            }
        }
        return true
    }

    private static func validateArray(
        _ items: [OrderedJSON],
        schema: OrderedJSON,
        root: OrderedJSON,
        depth: Int,
        budget: inout ValidationBudget
    ) -> Bool {
        if let minItems = numberValue(schema["minItems"]), Double(items.count) < minItems { return false }
        if let maxItems = numberValue(schema["maxItems"]), Double(items.count) > maxItems { return false }
        if let itemSchema = schema["items"] {
            for item in items where !validate(item, against: itemSchema, rootSchema: root, depth: depth + 1, budget: &budget) {
                return false
            }
        }
        return true
    }
}

private extension RubricJSONSchemaValidator {
    static func checkCombinators(
        _ value: OrderedJSON,
        schema: OrderedJSON,
        root: OrderedJSON,
        depth: Int,
        budget: inout ValidationBudget
    ) -> Bool {
        if case .array(let list)? = schema["allOf"],
           !checkAllOf(value, list: list, root: root, depth: depth, budget: &budget) {
            return false
        }
        if case .array(let list)? = schema["anyOf"],
           !checkAnyOf(value, list: list, root: root, depth: depth, budget: &budget) {
            return false
        }
        if case .array(let list)? = schema["oneOf"],
           !checkOneOf(value, list: list, root: root, depth: depth, budget: &budget) {
            return false
        }
        return true
    }

    static func checkAllOf(
        _ value: OrderedJSON,
        list: [OrderedJSON],
        root: OrderedJSON,
        depth: Int,
        budget: inout ValidationBudget
    ) -> Bool {
        for item in list where !validate(value, against: item, rootSchema: root, depth: depth + 1, budget: &budget) {
            return false
        }
        return true
    }

    static func checkAnyOf(
        _ value: OrderedJSON,
        list: [OrderedJSON],
        root: OrderedJSON,
        depth: Int,
        budget: inout ValidationBudget
    ) -> Bool {
        for item in list {
            if validate(value, against: item, rootSchema: root, depth: depth + 1, budget: &budget) {
                return true
            }
            if budget.visits > maxVisits { return false }
        }
        return false
    }

    static func checkOneOf(
        _ value: OrderedJSON,
        list: [OrderedJSON],
        root: OrderedJSON,
        depth: Int,
        budget: inout ValidationBudget
    ) -> Bool {
        var matches = 0
        for item in list {
            if validate(value, against: item, rootSchema: root, depth: depth + 1, budget: &budget) {
                matches += 1
                if matches > 1 { return false }
            }
            if budget.visits > maxVisits { return false }
        }
        return matches == 1
    }
}

private extension RubricJSONSchemaValidator {
    static func validateScalar(_ raw: String, schema: OrderedJSON) -> Bool {
        if raw.hasPrefix("\"") {
            let text = OrderedJSON.Reader.decoded(raw)
            if let minLen = numberValue(schema["minLength"]), Double(text.count) < minLen { return false }
            if let maxLen = numberValue(schema["maxLength"]), Double(text.count) > maxLen { return false }
            if case .scalar(let patternQuoted)? = schema["pattern"] {
                let pattern = OrderedJSON.Reader.decoded(patternQuoted)
                if !RubricEvaluator.matchesRegex(text, pattern: pattern, caseSensitive: true) { return false }
            }
            return true
        }
        if raw != "true", raw != "false", raw != "null", let num = Double(raw), num.isFinite {
            if let lo = numberValue(schema["minimum"]), num < lo { return false }
            if let hi = numberValue(schema["maximum"]), num > hi { return false }
            if let loEx = numberValue(schema["exclusiveMinimum"]), num <= loEx { return false }
            if let hiEx = numberValue(schema["exclusiveMaximum"]), num >= hiEx { return false }
        }
        return true
    }

    static func isValue(_ value: OrderedJSON, ofType type: String) -> Bool {
        switch (value, type) {
        case (.object, "object"), (.array, "array"): return true
        case (.scalar(let raw), _):
            switch type {
            case "string": return raw.hasPrefix("\"")
            case "boolean": return raw == "true" || raw == "false"
            case "null": return raw == "null"
            case "number": return Double(raw)?.isFinite == true && raw != "true" && raw != "false"
            case "integer":
                guard let d = Double(raw), d.isFinite, raw != "true", raw != "false" else { return false }
                return d.rounded() == d
            default: return false
            }
        default: return false
        }
    }

    static func numberValue(_ node: OrderedJSON?) -> Double? {
        guard case .scalar(let raw)? = node, !raw.hasPrefix("\""), raw != "true", raw != "false" else { return nil }
        return Double(raw)
    }

    static func equalJSON(_ lhs: OrderedJSON, _ rhs: OrderedJSON) -> Bool {
        switch (lhs, rhs) {
        case (.scalar(let a), .scalar(let b)):
            if a == b { return true }
            if a.hasPrefix("\"") && b.hasPrefix("\"") {
                return OrderedJSON.Reader.decoded(a) == OrderedJSON.Reader.decoded(b)
            }
            if !a.hasPrefix("\""), !b.hasPrefix("\""), let da = Double(a), let db = Double(b) {
                return da == db
            }
            return false
        case (.array(let a), .array(let b)):
            return a.count == b.count && zip(a, b).allSatisfy(equalJSON)
        case (.object(let a), .object(let b)):
            let mapA = Dictionary(a.map { ($0.key, $0.value) }, uniquingKeysWith: { _, latest in latest })
            let mapB = Dictionary(b.map { ($0.key, $0.value) }, uniquingKeysWith: { _, latest in latest })
            return mapA.count == mapB.count && mapA.allSatisfy { k, v in mapB[k].map { equalJSON(v, $0) } ?? false }
        default:
            return false
        }
    }

    static func resolvePointer(_ pointer: String, in root: OrderedJSON) -> OrderedJSON? {
        guard pointer == "#" || pointer.hasPrefix("#/") else { return nil }
        if pointer == "#" { return root }
        var current = root
        for part in pointer.dropFirst(2).split(separator: "/", omittingEmptySubsequences: false) {
            let key = part.replacingOccurrences(of: "~1", with: "/").replacingOccurrences(of: "~0", with: "~")
            if let next = current[key] {
                current = next
            } else if case .array(let list) = current, let idx = Int(key), list.indices.contains(idx) {
                current = list[idx]
            } else {
                return nil
            }
        }
        return current
    }
}
