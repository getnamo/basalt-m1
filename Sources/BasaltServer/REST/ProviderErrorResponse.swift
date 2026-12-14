import Foundation
import Hummingbird
import HTTPTypes
import BasaltCore

package enum ProviderErrorShape: Sendable {
    case anthropic
    case openAI
    case native

    package static func forPath(_ path: String) -> ProviderErrorShape {
        if path == "/v1/messages" || path.hasPrefix("/v1/messages/") {
            return .anthropic
        } else if path.hasPrefix("/v1/") {
            return .openAI
        } else {
            return .native
        }
    }
}

package enum ProviderErrorResponse: Sendable {
    package static func response(
        for error: any Error,
        shape: ProviderErrorShape,
        overrideMessage: String? = nil,
        retryAfter: String? = nil
    ) -> Response {
        if shape == .anthropic, let tooLong = anthropicPromptTooLong(error) {
            return response(status: .badRequest, message: overrideMessage ?? tooLong, error: error, shape: shape, retryAfter: retryAfter)
        }
        let statusCode: Int
        if let basalt = error as? BasaltError {
            statusCode = basalt.httpStatus
        } else if error is DecodingError {
            statusCode = 400
        } else if let httpErr = error as? HTTPError {
            statusCode = httpErr.status.code
        } else {
            statusCode = 500
        }
        let status = HTTPResponse.Status(code: statusCode)
        let message = overrideMessage ?? ModelsController.publicMessage(for: error)
        return response(status: status, message: message, error: error, shape: shape, retryAfter: retryAfter)
    }

    package static func response(
        for error: any Error,
        path: String,
        overrideMessage: String? = nil,
        retryAfter: String? = nil
    ) -> Response {
        let shape = ProviderErrorShape.forPath(path)
        return response(for: error, shape: shape, overrideMessage: overrideMessage, retryAfter: retryAfter)
    }

    package static func response(
        status: HTTPResponse.Status,
        message: String,
        error: (any Error)? = nil,
        shape: ProviderErrorShape,
        retryAfter: String? = nil
    ) -> Response {
        var headers: HTTPFields = [.contentType: "application/json"]
        if status == .unauthorized {
            headers[.wwwAuthenticate] = "Bearer"
        }
        let effectiveRetry = resolveRetryAfter(status: status, error: error, explicit: retryAfter)
        if let effectiveRetry {
            headers[.retryAfter] = effectiveRetry
        }

        let bodyBytes: Data
        switch shape {
        case .anthropic:
            let errType = anthropicErrorType(status: status, error: error)
            let payload: [String: Any] = [
                "type": "error",
                "error": [
                    "type": errType,
                    "message": message
                ]
            ]
            bodyBytes = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data()

        case .openAI:
            let errType = openAIErrorType(status: status, error: error)
            let payload: [String: Any] = [
                "type": "error",
                "error": [
                    "type": errType,
                    "message": message
                ]
            ]
            bodyBytes = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data()

        case .native:
            let envelope = ErrorResponse(error: message, code: status.code)
            bodyBytes = (try? JSONEncoder().encode(envelope)) ?? Data()
        }

        var buffer = ByteBuffer()
        buffer.writeBytes(bodyBytes)
        return Response(status: status, headers: headers, body: ResponseBody(byteBuffer: buffer))
    }

    package static func response(
        status: HTTPResponse.Status,
        message: String,
        error: (any Error)? = nil,
        path: String,
        retryAfter: String? = nil
    ) -> Response {
        let shape = ProviderErrorShape.forPath(path)
        return response(status: status, message: message, error: error, shape: shape, retryAfter: retryAfter)
    }

    package static func anthropicPromptTooLong(_ error: any Error) -> String? {
        guard case .contextLengthExceeded(let maximum, let requested)? = error as? BasaltError else { return nil }
        return "prompt is too long: \(requested) tokens > \(maximum) maximum"
    }

    private static func resolveRetryAfter(
        status: HTTPResponse.Status,
        error: (any Error)?,
        explicit: String?
    ) -> String? {
        if let explicit { return explicit }
        if let retryAfter = (error as? BasaltError)?.wire.retryAfter { return retryAfter }
        if status == .tooManyRequests || status == .serviceUnavailable {
            return "1"
        }
        return nil
    }

    private static func anthropicErrorType(
        status: HTTPResponse.Status,
        error: (any Error)?
    ) -> String {
        if let basalt = error as? BasaltError { return basalt.wire.anthropicType }
        return anthropicStatusTypes[status.code] ?? (status.code >= 500 ? "api_error" : "invalid_request_error")
    }

    private static let anthropicStatusTypes = [
        401: "authentication_error", 403: "permission_error", 404: "not_found_error", 429: "rate_limit_error",
        503: "overloaded_error", 507: "overloaded_error", 529: "overloaded_error",
    ]

    private static func openAIErrorType(
        status: HTTPResponse.Status,
        error: (any Error)?
    ) -> String {
        if let basalt = error as? BasaltError { return basalt.wire.openAIType }
        switch status.code {
        case 401: return "authentication_error"
        case 429: return "rate_limit_error"
        default:
            return status.code >= 500 ? "server_error" : "invalid_request_error"
        }
    }
}

package extension HTTPResponse.Status {
    init(code: Int) {
        self = HTTPResponse.Status(code: code, reasonPhrase: "")
    }
}
