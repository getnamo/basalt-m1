import Foundation
import GraphQL
import BasaltCore

enum GraphQLQueryLimits {
    static let maxBodyBytes = 16 * 1024
    static let maxDepth = 12
    static let maxLexicalNesting = maxDepth * 2
    static let maxSelectedFields = 300
    static let maxListArgument = 64
    static let maxOperationNameBytes = 256
    static let maxVariableNodes = 512
    static let maxVariableDepth = 16
    static let timeout = Duration.seconds(2)

    fileprivate struct WalkContext {
        let fragments: [String: FragmentDefinition]
        let variables: [String: Map]
        let defaults: [String: Value]
    }

    private struct WalkState {
        var fieldCount = 0
        var maxDepthSeen = 0
        var activeFragments: Set<String> = []
    }

    static func validate(
        document: Document,
        operationName: String?,
        variables: [String: Map],
        allowMutations: Bool
    ) throws(BasaltError) {
        let fragments = fragmentMap(in: document)
        let operations = selectedOperations(in: document, named: operationName)
        var state = WalkState()
        for operation in operations {
            if operation.operation == .subscription {
                throw .invalidRequestStructure(details: "GraphQL subscriptions are not supported")
            }
            if operation.operation == .mutation {
                guard allowMutations else {
                    throw .invalidRequestStructure(details: "basalt_query accepts query operations only; use basalt_mutate for mutations")
                }
                var rootFields = 0
                var active: Set<String> = []
                try countRootFields(in: operation.selectionSet, fragments: fragments, active: &active, count: &rootFields)
            }
            let context = WalkContext(
                fragments: fragments,
                variables: variables,
                defaults: variableDefaults(in: operation)
            )
            try walk(selectionSet: operation.selectionSet, depth: 0, context: context, state: &state)
        }
    }

    static func fragmentMap(in document: Document) -> [String: FragmentDefinition] {
        var map: [String: FragmentDefinition] = [:]
        for definition in document.definitions {
            if let fragment = definition as? FragmentDefinition {
                map[fragment.name.value] = fragment
            }
        }
        return map
    }

    static func selectedOperations(in document: Document, named: String?) -> [OperationDefinition] {
        let all = document.definitions.compactMap { $0 as? OperationDefinition }
        guard let named, !named.isEmpty else { return all }
        let matched = all.filter { $0.name?.value == named }
        return matched.isEmpty ? all : matched
    }

    private static func variableDefaults(in operation: OperationDefinition) -> [String: Value] {
        var out: [String: Value] = [:]
        for definition in operation.variableDefinitions {
            if let defaultValue = definition.defaultValue {
                out[definition.variable.name.value] = defaultValue
            }
        }
        return out
    }

    private static func countRootFields(
        in selectionSet: SelectionSet,
        fragments: [String: FragmentDefinition],
        active: inout Set<String>,
        count: inout Int
    ) throws(BasaltError) {
        for selection in selectionSet.selections {
            if selection is Field {
                count += 1
                guard count <= 1 else {
                    throw .invalidRequestStructure(details: "GraphQL mutations allow at most 1 root field per request")
                }
            } else if let inline = selection as? InlineFragment {
                try countRootFields(in: inline.selectionSet, fragments: fragments, active: &active, count: &count)
            } else if let spread = selection as? FragmentSpread {
                let name = spread.name.value
                guard active.insert(name).inserted else {
                    throw .invalidRequestStructure(details: "GraphQL fragment cycle detected on '\(name)'")
                }
                defer { active.remove(name) }
                if let fragment = fragments[name] {
                    try countRootFields(in: fragment.selectionSet, fragments: fragments, active: &active, count: &count)
                }
            }
        }
    }

    private static func walk(
        selectionSet: SelectionSet,
        depth: Int,
        context: WalkContext,
        state: inout WalkState
    ) throws(BasaltError) {
        for selection in selectionSet.selections {
            if let field = selection as? Field {
                try visitField(field, depth: depth + 1, context: context, state: &state)
            } else if let inline = selection as? InlineFragment {
                try visitInlineFragment(inline, depth: depth + 1, context: context, state: &state)
            } else if let spread = selection as? FragmentSpread {
                try visitFragment(spread, depth: depth, context: context, state: &state)
            }
        }
    }

    private static func recordNode(depth: Int, state: inout WalkState) throws(BasaltError) {
        if depth > state.maxDepthSeen { state.maxDepthSeen = depth }
        guard state.maxDepthSeen <= maxDepth else {
            throw .invalidRequestStructure(details: "GraphQL query depth exceeds limit of \(maxDepth)")
        }
        state.fieldCount += 1
        guard state.fieldCount <= maxSelectedFields else {
            throw .invalidRequestStructure(details: "GraphQL query selected fields exceed limit of \(maxSelectedFields)")
        }
    }

    private static func visitField(
        _ field: Field,
        depth: Int,
        context: WalkContext,
        state: inout WalkState
    ) throws(BasaltError) {
        try recordNode(depth: depth, state: &state)
        try checkArguments(field.arguments, context: context)
        if let nested = field.selectionSet {
            try walk(selectionSet: nested, depth: depth, context: context, state: &state)
        }
    }

    private static func visitInlineFragment(
        _ inline: InlineFragment,
        depth: Int,
        context: WalkContext,
        state: inout WalkState
    ) throws(BasaltError) {
        try recordNode(depth: depth, state: &state)
        try walk(selectionSet: inline.selectionSet, depth: depth, context: context, state: &state)
    }

    private static func visitFragment(
        _ spread: FragmentSpread,
        depth: Int,
        context: WalkContext,
        state: inout WalkState
    ) throws(BasaltError) {
        let name = spread.name.value
        guard !state.activeFragments.contains(name) else {
            throw .invalidRequestStructure(details: "GraphQL fragment cycle detected on '\(name)'")
        }
        state.fieldCount += 1
        guard state.fieldCount <= maxSelectedFields else {
            throw .invalidRequestStructure(details: "GraphQL query selected fields exceed limit of \(maxSelectedFields)")
        }
        guard let fragment = context.fragments[name] else { return }
        state.activeFragments.insert(name)
        defer { state.activeFragments.remove(name) }
        try walk(selectionSet: fragment.selectionSet, depth: depth, context: context, state: &state)
    }
}

extension GraphQLQueryLimits {
    fileprivate static func checkArguments(_ arguments: [Argument], context: WalkContext) throws(BasaltError) {
        for arg in arguments {
            try checkArgumentValue(arg.name.value, value: arg.value, context: context)
        }
    }

    private static func checkArgumentValue(_ name: String, value: Value, context: WalkContext) throws(BasaltError) {
        if let list = value as? ListValue {
            guard list.values.count <= maxListArgument else {
                throw .invalidRequestStructure(details: "GraphQL list argument '\(name)' exceeds cap of \(maxListArgument)")
            }
        } else if let variable = value as? Variable {
            let varName = variable.name.value
            if let bound = context.variables[varName], !bound.isUndefined {
                try checkBoundVariable(name, bound: bound)
            } else if let defaultAst = context.defaults[varName] {
                let noDefaults = WalkContext(fragments: context.fragments, variables: context.variables, defaults: [:])
                try checkArgumentValue(name, value: defaultAst, context: noDefaults)
            }
        } else if name == "last", let intAst = value as? IntValue {
            guard let parsed = Int(intAst.value) else {
                throw .invalidRequestStructure(details: "GraphQL 'last' argument must be between 0 and \(maxListArgument)")
            }
            try checkLastLimit(parsed)
        }
    }

    private static func checkBoundVariable(_ name: String, bound: Map) throws(BasaltError) {
        if case .array(let items) = bound, items.count > maxListArgument {
            throw .invalidRequestStructure(details: "GraphQL list argument '\(name)' exceeds cap of \(maxListArgument)")
        }
        if name == "last", case .number(let num) = bound {
            let d = num.doubleValue
            guard d.isFinite, floor(d) == d, abs(d) < 9223372036854775808.0 else {
                throw .invalidRequestStructure(details: "GraphQL 'last' argument must be between 0 and \(maxListArgument)")
            }
            try checkLastLimit(num.intValue)
        }
    }

    private static func checkLastLimit(_ value: Int) throws(BasaltError) {
        guard (0...maxListArgument).contains(value) else {
            throw .invalidRequestStructure(details: "GraphQL 'last' argument must be between 0 and \(maxListArgument)")
        }
    }
}

extension GraphQLQueryLimits {
    private struct Budget {
        var nodes = 0
        var bytes = 0
        let maxBytes: Int

        mutating func consume(bytes addBytes: Int) throws(BasaltError) {
            nodes += 1
            bytes += addBytes
            guard nodes <= maxVariableNodes else {
                throw .invalidRequestStructure(details: "GraphQL variables exceed node limit of \(maxVariableNodes)")
            }
            guard bytes <= maxBytes else {
                throw .invalidRequestStructure(details: "GraphQL request exceeds \(maxBodyBytes) byte limit")
            }
        }
    }

    static func validateLexicalNesting(_ query: String) throws(BasaltError) {
        let bytes = Array(query.utf8)
        var i = 0
        var nesting = 0
        while i < bytes.count {
            let b = bytes[i]
            if b == 0x22 {
                i = skipGraphQLString(bytes, from: i)
                continue
            }
            if b == 0x23 {
                i = skipGraphQLComment(bytes, from: i)
                continue
            }
            if b == 0x7B || b == 0x28 || b == 0x5B {
                nesting += 1
                guard nesting <= maxLexicalNesting else {
                    throw .invalidRequestStructure(details: "GraphQL query nesting exceeds limit of \(maxLexicalNesting)")
                }
            } else if b == 0x7D || b == 0x29 || b == 0x5D, nesting > 0 {
                nesting -= 1
            }
            i += 1
        }
    }

    private static func skipGraphQLString(_ bytes: [UInt8], from start: Int) -> Int {
        if start + 2 < bytes.count, bytes[start + 1] == 0x22, bytes[start + 2] == 0x22 {
            var i = start + 3
            while i < bytes.count {
                if bytes[i] == 0x5C, i + 3 < bytes.count, bytes[i + 1] == 0x22, bytes[i + 2] == 0x22, bytes[i + 3] == 0x22 {
                    i += 4
                    continue
                }
                if i + 2 < bytes.count, bytes[i] == 0x22, bytes[i + 1] == 0x22, bytes[i + 2] == 0x22 {
                    return i + 3
                }
                i += 1
            }
            return bytes.count
        }
        var i = start + 1
        while i < bytes.count {
            if bytes[i] == 0x5C {
                i += 2
                continue
            }
            if bytes[i] == 0x22 || bytes[i] == 0x0A || bytes[i] == 0x0D {
                return i + 1
            }
            i += 1
        }
        return bytes.count
    }

    private static func skipGraphQLComment(_ bytes: [UInt8], from start: Int) -> Int {
        var i = start + 1
        while i < bytes.count, bytes[i] != 0x0A, bytes[i] != 0x0D {
            i += 1
        }
        return i
    }

    static func validateRawRequest(query: String, operationName: String?, variables: [String: Any]) throws(BasaltError) {
        let remaining = try validateQueryAndOperationName(query: query, operationName: operationName)
        var budget = Budget(maxBytes: remaining)
        for (key, value) in variables {
            try budget.consume(bytes: key.utf8.count)
            try measureRawValue(value, depth: 1, budget: &budget)
        }
    }

    static func validateMapRequest(query: String, operationName: String?, variables: [String: Map]) throws(BasaltError) {
        let remaining = try validateQueryAndOperationName(query: query, operationName: operationName)
        var budget = Budget(maxBytes: remaining)
        for (key, value) in variables {
            try budget.consume(bytes: key.utf8.count)
            try measureMapValue(value, depth: 1, budget: &budget)
        }
    }

    private static func validateQueryAndOperationName(query: String, operationName: String?) throws(BasaltError) -> Int {
        let queryBytes = query.utf8.count
        guard queryBytes <= maxBodyBytes else {
            throw .invalidRequestStructure(details: "GraphQL query exceeds \(maxBodyBytes) byte limit")
        }
        let opBytes = operationName?.utf8.count ?? 0
        guard opBytes <= maxOperationNameBytes else {
            throw .invalidRequestStructure(details: "GraphQL operationName exceeds \(maxOperationNameBytes) byte limit")
        }
        guard queryBytes + opBytes <= maxBodyBytes else {
            throw .invalidRequestStructure(details: "GraphQL request exceeds \(maxBodyBytes) byte limit")
        }
        return maxBodyBytes - queryBytes - opBytes
    }

    private static func measureRawValue(_ value: Any, depth: Int, budget: inout Budget) throws(BasaltError) {
        guard depth <= maxVariableDepth else {
            throw .invalidRequestStructure(details: "GraphQL variables nesting exceeds limit of \(maxVariableDepth)")
        }
        switch value {
        case let s as String:
            try budget.consume(bytes: s.utf8.count)
        case let arr as [Any]:
            try budget.consume(bytes: 2)
            for item in arr { try measureRawValue(item, depth: depth + 1, budget: &budget) }
        case let dict as [String: Any]:
            try budget.consume(bytes: 2)
            for (k, v) in dict {
                try budget.consume(bytes: k.utf8.count)
                try measureRawValue(v, depth: depth + 1, budget: &budget)
            }
        default:
            try budget.consume(bytes: 8)
        }
    }

    private static func measureMapValue(_ value: Map, depth: Int, budget: inout Budget) throws(BasaltError) {
        guard depth <= maxVariableDepth else {
            throw .invalidRequestStructure(details: "GraphQL variables nesting exceeds limit of \(maxVariableDepth)")
        }
        switch value {
        case .string(let s):
            try budget.consume(bytes: s.utf8.count)
        case .array(let items):
            try budget.consume(bytes: 2)
            for item in items { try measureMapValue(item, depth: depth + 1, budget: &budget) }
        case .dictionary(let dict):
            try budget.consume(bytes: 2)
            for (k, v) in dict {
                try budget.consume(bytes: k.utf8.count)
                try measureMapValue(v, depth: depth + 1, budget: &budget)
            }
        case .bool, .number, .null, .undefined:
            try budget.consume(bytes: 8)
        }
    }
}

extension GraphQLQueryLimits {
    static func requestsComposeSearches(in document: Document, operationName: String?) -> Bool {
        let fragments = fragmentMap(in: document)
        for operation in selectedOperations(in: document, named: operationName) where operation.operation == .query {
            var active: Set<String> = []
            if selectsField("compose", in: operation.selectionSet, fragments: fragments, active: &active, childField: "searches") {
                return true
            }
        }
        return false
    }

    private static func selectsField(
        _ target: String,
        in selectionSet: SelectionSet,
        fragments: [String: FragmentDefinition],
        active: inout Set<String>,
        childField: String?
    ) -> Bool {
        for selection in selectionSet.selections {
            if let field = selection as? Field, field.name.value == target {
                guard let childField else { return true }
                if let nested = field.selectionSet {
                    var nestedActive: Set<String> = []
                    if selectsField(childField, in: nested, fragments: fragments, active: &nestedActive, childField: nil) {
                        return true
                    }
                }
            } else if let inline = selection as? InlineFragment {
                if selectsField(target, in: inline.selectionSet, fragments: fragments, active: &active, childField: childField) {
                    return true
                }
            } else if let spread = selection as? FragmentSpread, let fragment = fragments[spread.name.value] {
                let name = spread.name.value
                guard active.insert(name).inserted else { continue }
                defer { active.remove(name) }
                if selectsField(target, in: fragment.selectionSet, fragments: fragments, active: &active, childField: childField) {
                    return true
                }
            }
        }
        return false
    }
}
