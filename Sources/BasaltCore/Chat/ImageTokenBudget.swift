import Foundation

public enum ImageTokenBudget {
    public static let supported = [70, 140, 280, 560, 1120]
    public static let low = 70
    public static let defaultBudget = 280
    public static let high = 1120

    public static var supportedList: String { supported.map(String.init).joined(separator: ", ") }

    public static func estimatedScratchBytes(forBudget budget: Int, imageCount: Int = 1) -> Int64 {
        let baseMB: Int64
        switch budget {
        case ...70: baseMB = 600
        case 71 ... 140: baseMB = 750
        case 141 ... 280: baseMB = 950
        case 281 ... 560: baseMB = 1600
        default: baseMB = 2750
        }
        let extraMB = Int64(max(0, imageCount - 1)) * 128
        return (baseMB + extraMB) << 20
    }

    public static func fit(
        _ resolvedBudget: Int?, headroomBytes: Int64, imageCount: Int = 1
    ) throws(BasaltError) -> Int? {
        let target = resolvedBudget ?? defaultBudget
        if headroomBytes >= estimatedScratchBytes(forBudget: target, imageCount: imageCount) {
            return resolvedBudget
        }
        if let capped = supported.last(where: {
            $0 <= target && headroomBytes >= estimatedScratchBytes(forBudget: $0, imageCount: imageCount)
        }) {
            return capped
        }
        throw .memoryPressure(retryAfterSeconds: MemoryDirective.retryAfterSeconds)
    }

    public static func detail(_ detail: String?) throws(BasaltError) -> Int? {
        switch detail {
        case nil, "auto"?: return nil
        case "low"?: return low
        case "high"?: return high
        case let other?: throw .invalidRequestStructure(details: "image_url.detail must be low, high or auto, got '\(other)'")
        }
    }

    public static func check(_ budget: Int?) throws(BasaltError) {
        guard let budget, !supported.contains(budget) else { return }
        throw .invalidRequestStructure(details: "image_token_budget must be one of \(supportedList), got \(budget)")
    }

    public static func resolve(
        _ request: GenerationRequest, serveDefault: Int?, takesBudget: Bool, model: String
    ) throws(BasaltError) -> Int? {
        if takesBudget { return request.imageTokenBudget ?? request.imageDetailBudget ?? serveDefault }
        guard request.imageTokenBudget == nil else {
            throw .invalidRequestStructure(details: "image_token_budget applies to Gemma 4 vision models only; \(model) takes images at its own fixed size")
        }
        return nil
    }
}
