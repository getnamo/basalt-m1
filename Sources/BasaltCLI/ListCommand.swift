import ArgumentParser
import BasaltCore
import Foundation

@available(macOS 10.15, macCatalyst 13, iOS 13, tvOS 13, watchOS 6, *)
struct ListCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "list",
        abstract: "List locally downloaded models",
        aliases: ["ls"]
    )

    @Option(name: .shortAndLong, help: "Filter by repo ID substring")
    var search: String?

    @Flag(name: .long, help: "Output in machine-readable JSON format")
    var json: Bool = false

    mutating func run() async throws {
        try Self.runListing(search: search, json: json)
    }

    static func runListing(
        search: String?,
        json: Bool,
        root: URL = ModelCache.root
    ) throws {
        let models = ModelCache.localModels(in: root, search: search)
        if json {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            encoder.dateEncodingStrategy = .iso8601
            print(String(decoding: try encoder.encode(models), as: UTF8.self))
            return
        }

        if models.isEmpty {
            let trimmed = search?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            if trimmed.isEmpty {
                print("No locally downloaded models found.")
            } else {
                print("No locally downloaded models matching \"\(trimmed)\".")
            }
            print(dim("Cache: \(root.path)"))
            print(dim("Download one with: basalt models download <repo-id>"))
            return
        }

        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd HH:mm"

        let idWidth = max(48, min(72, models.map(\.id.count).max() ?? 48))
        print(bold("\nDownloaded models:\n"))
        print("  \(padded("MODEL", idWidth))  \(padded("SIZE", 10))  MODIFIED")
        print("  " + String(repeating: "─", count: idWidth + 30))

        var totalBytes: Int64 = 0
        for model in models {
            totalBytes += model.sizeBytes
            let modified = model.modifiedAt.map { formatter.string(from: $0) } ?? "—"
            print("  \(padded(model.id, idWidth))  \(padded(formatBytes(model.sizeBytes), 10))  \(dim(modified))")
        }

        print()
        let noun = models.count == 1 ? "model" : "models"
        print("  \(models.count) \(noun), \(formatBytes(totalBytes)) total")
        print(dim("  Cache: \(root.path)"))
    }
}
