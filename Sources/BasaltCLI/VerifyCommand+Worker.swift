import ArgumentParser
import BasaltCore
import BasaltInference
import Darwin
import Foundation

extension VerifyCommand {
    struct Worker: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "worker",
            abstract: "Internal isolated tokenizer verification worker for basalt verify --isolate",
            shouldDisplay: false
        )

        @Option(name: .customLong("allowed-root"), help: "Additional allowed root directory")
        var allowedRoots: [String] = []

        mutating func run() async throws {
            let exitCode = await executeWorker(extraRoots: allowedRoots)
            if exitCode != 0 {
                throw ExitCode(exitCode)
            }
        }

        private func executeWorker(extraRoots: [String]) async -> Int32 {
            let rawInput = Self.readBoundedStdin(maxBytes: VerifyLimits.maxPipeFrameBytes + 4)
            let (exitCode, response) = await Self.handleFrame(rawInput, extraRoots: extraRoots)
            do {
                try Self.writeResponse(response)
                return exitCode
            } catch {
                return 1
            }
        }

        package static func handleFrame(
            _ rawInput: Data,
            extraRoots: [String]
        ) async -> (exitCode: Int32, response: VerifyTokenizerWorkerResponse) {
            var roots = VerifyPathPolicy.defaultAllowedRoots()
            for raw in extraRoots where !raw.isEmpty {
                roots.append(URL(fileURLWithPath: raw))
            }
            do {
                let framePayload = try VerifyPipeFraming.decodeFrame(from: rawInput)
                let request = try VerifyJSONCodec.makeDecoder().decode(VerifyTokenizerWorkerRequest.self, from: framePayload)
                let canonicalDir = try VerifyPathPolicy.validateCheckpointDirectory(request.modelPath, allowedRoots: roots)
                let dirURL = URL(fileURLWithPath: canonicalDir)
                let tokenizer = try await VerifyTokenizerWorker.loadTokenizer(at: dirURL)
                let configJSON = ModelCache.config(at: dirURL)
                let bosId = configJSON?["bos_token_id"] as? Int
                let eosId = configJSON?["eos_token_id"] as? Int
                let report = VerifyTokenizerChecker.check(
                    tokenizer: tokenizer,
                    vocabSize: request.vocabSize,
                    documents: request.documents,
                    options: VerifyTokenizerChecker.CheckOptions(
                        bosTokenId: bosId,
                        eosTokenId: eosId,
                        isolated: true,
                        seed: request.seed
                    )
                )
                return (0, VerifyTokenizerWorkerResponse(ok: true, report: report, error: nil))
            } catch {
                return (0, VerifyTokenizerWorkerResponse(ok: false, report: nil, error: error.localizedDescription))
            }
        }

        private static func readBoundedStdin(maxBytes: Int) -> Data {
            let fd = FileHandle.standardInput.fileDescriptor
            var out = Data()
            var buffer = [UInt8](repeating: 0, count: 8192)
            while out.count < maxBytes {
                let want = min(buffer.count, maxBytes - out.count)
                let count = buffer.withUnsafeMutableBytes { raw -> Int in
                    guard let base = raw.baseAddress else { return -1 }
                    return Darwin.read(fd, base, want)
                }
                if count > 0 {
                    out.append(buffer, count: count)
                } else if count == 0 {
                    break
                } else if errno == EINTR {
                    continue
                } else {
                    break
                }
            }
            return out
        }

        private static func writeResponse(_ response: VerifyTokenizerWorkerResponse) throws {
            let payload = try VerifyJSONCodec.encode(response)
            let frame = try VerifyPipeFraming.encodeFrame(payload)
            try FileHandle.standardOutput.write(contentsOf: frame)
            fflush(stdout)
        }
    }
}
