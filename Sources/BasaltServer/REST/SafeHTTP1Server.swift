import Hummingbird
import HummingbirdCore
import Logging
import NIOCore
import Synchronization

public final class SafeHTTP1ChildChannel: ServerChildChannelValue, Sendable {
    let inner: HTTP1Channel.Value
    private let handled = Mutex(false)

    public var channel: any Channel { inner.channel }

    init(_ inner: HTTP1Channel.Value) {
        self.inner = inner
    }

    func markHandled() {
        handled.withLock { $0 = true }
    }

    deinit {
        let needsClose = handled.withLock { !$0 }
        guard needsClose else { return }
        let asyncChannel = inner
        Task {
            _ = try? await asyncChannel.executeThenClose { _, _ in }
        }
    }
}

struct SafeHTTP1ServerChildChannel: ServerChildChannel {
    typealias Value = SafeHTTP1ChildChannel

    private let base: HTTP1Channel

    init(responder: @escaping HTTPChannelHandler.Responder, configuration: HTTP1Channel.Configuration) {
        self.base = HTTP1Channel(responder: responder, configuration: configuration)
    }

    func setup(channel: any Channel, logger: Logger) -> EventLoopFuture<SafeHTTP1ChildChannel> {
        base.setup(channel: channel, logger: logger).map(SafeHTTP1ChildChannel.init)
    }

    func handle(value: SafeHTTP1ChildChannel, logger: Logger) async {
        value.markHandled()
        await base.handle(value: value.inner, logger: logger)
    }
}

public enum BasaltHTTPServer {
    public static func http1(configuration: HTTP1Channel.Configuration = .init()) -> HTTPServerBuilder {
        HTTPServerBuilder { responder in
            SafeHTTP1ServerChildChannel(responder: responder, configuration: configuration)
        }
    }
}
