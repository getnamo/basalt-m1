@testable import BasaltCore
@testable import BasaltInference
import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing

private enum MirageCactTestBuilder {
    static func appendUInt16LE(_ value: UInt16, to data: inout Data) {
        data.append(UInt8(value & 0xFF))
        data.append(UInt8((value >> 8) & 0xFF))
    }

    static func appendUInt32LE(_ value: UInt32, to data: inout Data) {
        for shift in 0 ..< 4 {
            data.append(UInt8((value >> (shift * 8)) & 0xFF))
        }
    }

    static func appendUInt64LE(_ value: UInt64, to data: inout Data) {
        for shift in 0 ..< 8 {
            data.append(UInt8((value >> (shift * 8)) & 0xFF))
        }
    }

    struct PieceSpec {
        let piece: String
        let score: Float
        let type: UInt8
    }

    static func makeTokenizerBlob(
        pieces: [PieceSpec],
        addDummyPrefix: Bool = false,
        byteFallback: Bool = true
    ) -> Data {
        var blob = Data()
        appendUInt32LE(UInt32(pieces.count), to: &blob)
        appendUInt32LE(0, to: &blob)
        appendUInt32LE(1, to: &blob)
        appendUInt32LE(2, to: &blob)
        appendUInt32LE(3, to: &blob)
        blob.append(addDummyPrefix ? 1 : 0)
        blob.append(byteFallback ? 1 : 0)
        appendUInt16LE(0, to: &blob)
        for entry in pieces {
            appendUInt32LE(entry.score.bitPattern, to: &blob)
            blob.append(entry.type)
            let utf8 = Array(entry.piece.utf8)
            appendUInt16LE(UInt16(utf8.count), to: &blob)
            blob.append(contentsOf: utf8)
        }
        return blob
    }

    static func makeCactArchive(tokenizerBlob: Data) -> Data {
        var archive = Data()
        appendUInt32LE(MirageCactTokenizer.cactMagic, to: &archive)
        appendUInt32LE(2, to: &archive)
        appendUInt32LE(2, to: &archive)
        for _ in 3 ..< 49 { appendUInt32LE(0, to: &archive) }
        appendUInt32LE(Float(0.25).bitPattern, to: &archive)
        appendUInt32LE(Float(-0.25).bitPattern, to: &archive)
        let blobOffset = UInt64(archive.count + 2 * MirageCactTokenizer.cactRecordBytes + 16)
        archive.append(1)
        archive.append(contentsOf: [UInt8](repeating: 0, count: 19))
        appendUInt64LE(blobOffset - 16, to: &archive)
        appendUInt64LE(16, to: &archive)
        appendUInt32LE(0, to: &archive)
        appendUInt32LE(0, to: &archive)
        archive.append(MirageCactTokenizer.rawDType)
        archive.append(contentsOf: [UInt8](repeating: 0, count: 19))
        appendUInt64LE(blobOffset, to: &archive)
        appendUInt64LE(UInt64(tokenizerBlob.count), to: &archive)
        appendUInt32LE(0, to: &archive)
        appendUInt32LE(0, to: &archive)
        archive.append(contentsOf: [UInt8](repeating: 0, count: 16))
        archive.append(tokenizerBlob)
        return archive
    }

    static func samplePieces() -> [PieceSpec] {
        var list: [PieceSpec] = [
            PieceSpec(piece: "<pad>", score: 0, type: MirageCactTokenizer.typeControl),
            PieceSpec(piece: "</s>", score: 0, type: MirageCactTokenizer.typeControl),
            PieceSpec(piece: "<s>", score: 0, type: MirageCactTokenizer.typeControl),
            PieceSpec(piece: "<unk>", score: 0, type: MirageCactTokenizer.typeUnknown),
            PieceSpec(piece: "<think>", score: 0, type: MirageCactTokenizer.typeUserDefined),
            PieceSpec(piece: "</think>", score: 0, type: MirageCactTokenizer.typeUserDefined),
            PieceSpec(piece: "<|en|>", score: 0, type: MirageCactTokenizer.typeUserDefined),
            PieceSpec(piece: "<|de|>", score: 0, type: MirageCactTokenizer.typeUserDefined),
        ]
        for b in 0 ..< 256 {
            let hex = String(format: "<0x%02X>", b)
            list.append(PieceSpec(piece: hex, score: -100, type: MirageCactTokenizer.typeByte))
        }
        let normals: [(String, Float)] = [
            ("h", -5), ("e", -5), ("l", -5), ("o", -5), ("w", -5), ("r", -5), ("d", -5),
            ("\u{2581}", -5), ("he", -2), ("ll", -1), ("lo", -3), ("hel", -1.5), ("hello", -0.5),
            ("\u{2581}w", -2), ("\u{2581}world", -0.4), ("wo", -2.5), ("rl", -2.2), ("rld", -1.8), ("world", -1.0),
        ]
        for (p, s) in normals {
            list.append(PieceSpec(piece: p, score: s, type: MirageCactTokenizer.typeNormal))
        }
        return list
    }

    static func solidCIImage(width: Int, height: Int, r: CGFloat, g: CGFloat, b: CGFloat) -> CIImage {
        CIImage(color: CIColor(red: r, green: g, blue: b, alpha: 1))
            .cropped(to: CGRect(x: 0, y: 0, width: width, height: height))
    }
}

@Suite("Mirage .cact tokenizer, letterbox ImageNet preprocessing, vision masking, and real-weight describe (#1258)", .serialized)
struct MirageTokenizerAndVisionTests {
    @Test("MirageCactTokenizer parses .cact RAW blob, runs BPE merges, byte fallback, markers, and error checks")
    func cactTokenizerRoundTripAndErrors() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "mirage-cact-tok-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let blob = MirageCactTestBuilder.makeTokenizerBlob(pieces: MirageCactTestBuilder.samplePieces())
        let cactURL = dir.appending(component: "mirage.cact")
        try MirageCactTestBuilder.makeCactArchive(tokenizerBlob: blob).write(to: cactURL)

        let tok = try MirageCactTokenizer.loadFromCact(at: cactURL, vocabSize: 320)
        #expect(tok.bosToken == "<s>")
        #expect(tok.eosToken == "</s>")
        #expect(tok.unknownToken == "<unk>")
        #expect(tok.convertTokenToId("<|en|>") == 6)
        #expect(tok.convertTokenToId("<|de|>") == 7)
        #expect(tok.convertIdToToken(2) == "<s>")
        #expect(tok.convertIdToToken(9999) == nil)
        #expect(tok.encode(text: "", addSpecialTokens: true) == [2])
        #expect(tok.encode(text: "", addSpecialTokens: false).isEmpty)

        let encoded = tok.encode(text: "<think>hello world café</think>", addSpecialTokens: true)
        #expect(encoded.first == 2)
        #expect(encoded.contains(4))
        #expect(encoded.contains(5))
        #expect(tok.decode(tokenIds: encoded, skipSpecialTokens: true) == "<think>hello world café</think>")
        #expect(tok.decode(tokenIds: encoded, skipSpecialTokens: false) == "<s><think>hello world café</think>")

        let withLangAndSlot = [2, 6, 4, 5, 290, 1]
        #expect(tok.decode(tokenIds: withLangAndSlot, skipSpecialTokens: true) == "<think></think>")
        #expect(tok.decode(tokenIds: withLangAndSlot, skipSpecialTokens: false).contains("<slot_"))

        let chatIds = try tok.applyChatTemplate(messages: [["role": "user", "content": "hello"]], tools: nil, additionalContext: nil)
        #expect(tok.decode(tokenIds: chatIds, skipSpecialTokens: true) == "hello")

        let dummyBlob = MirageCactTestBuilder.makeTokenizerBlob(
            pieces: MirageCactTestBuilder.samplePieces(),
            addDummyPrefix: true,
            byteFallback: false
        )
        let dummyTok = try MirageCactTokenizer.parse(blob: dummyBlob)
        let fallbackIds = dummyTok.encode(text: "hello Z", addSpecialTokens: false)
        #expect(fallbackIds.contains(3))
        #expect(dummyTok.decode(tokenIds: dummyTok.encode(text: "world", addSpecialTokens: false), skipSpecialTokens: true) == "world")

        #expect(throws: BasaltError.self) {
            _ = try MirageCactTokenizer.extractTokenizerBlob(from: Data([0, 1, 2, 3]), path: "bad.cact")
        }
        #expect(throws: BasaltError.self) {
            _ = try MirageCactTokenizer.loadFromCact(at: dir.appending(component: "missing.cact"))
        }
        var noRaw = Data()
        MirageCactTestBuilder.appendUInt32LE(MirageCactTokenizer.cactMagic, to: &noRaw)
        MirageCactTestBuilder.appendUInt32LE(0, to: &noRaw)
        MirageCactTestBuilder.appendUInt32LE(0, to: &noRaw)
        for _ in 3 ..< 49 { MirageCactTestBuilder.appendUInt32LE(0, to: &noRaw) }
        #expect(throws: BasaltError.self) {
            _ = try MirageCactTokenizer.extractTokenizerBlob(from: noRaw, path: "empty.cact")
        }
    }

    @Test("MirageInputProcessor letterboxes aspect ratio top-left with ImageNet norm and selects language prompt tokens")
    func inputProcessorLetterboxAndLanguageTokens() async throws {
        let blob = MirageCactTestBuilder.makeTokenizerBlob(pieces: MirageCactTestBuilder.samplePieces())
        let tok = try MirageCactTokenizer.parse(blob: blob, vocabSize: 320)
        let processor = MirageInputProcessor(tokenizer: tok, canvas: 64, bosId: 2)

        let landscape = MirageCactTestBuilder.solidCIImage(width: 120, height: 60, r: 0.5, g: 0.5, b: 0.5)
        let (pixels, frame) = try MirageInputProcessor.letterboxCanvas(landscape, canvas: 64)
        eval(pixels)
        #expect(pixels.shape == [1, 64, 64, 3])
        #expect(frame.t == 1 && frame.h == 32 && frame.w == 64)

        let validPixel = pixels[0, 10, 10].asArray(Float.self)
        let expectedR = (0.5 - MirageInputProcessor.imageNetMean[0]) / MirageInputProcessor.imageNetStd[0]
        #expect(Swift.abs(validPixel[0] - expectedR) < 0.03)
        let padSlice = pixels[0, 32..., 0..., 0...]
        #expect(MLX.abs(padSlice).max().item(Float.self) == 0)

        let enInput = UserInput(chat: [.user("Describe this image", images: [.ciImage(landscape)])])
        let enPrepared = try await processor.prepare(input: enInput)
        #expect(enPrepared.text.tokens.asArray(Int32.self) == [2, 6])
        let enFrame = try #require(enPrepared.image?.frames?.first)
        #expect(enFrame.t == 1 && enFrame.h == 32 && enFrame.w == 64)

        let deInput = UserInput(chat: [.user("Describe <|de|>", images: [.ciImage(landscape)])])
        let dePrepared = try await processor.prepare(input: deInput)
        #expect(dePrepared.text.tokens.asArray(Int32.self) == [2, 7])
        #expect(MirageInputProcessor.languageCode(from: "hello", additionalContext: ["language": "de"]) == "de")
        #expect(MirageInputProcessor.languageCode(from: "hello", additionalContext: ["language": "zz"]) == "en")

        let model = try #require(try TinyModel.make(.mirage) as? MirageModel)
        let cache = try model.newCache(parameters: nil)
        let prep = try model.prepare(enPrepared, cache: cache, state: nil, prefill: PrefillParameters(stepSize: 64))
        guard case .logits(let firstOut) = prep else {
            Issue.record("expected .logits from letterboxed MirageModel.prepare")
            return
        }
        eval(firstOut.logits)
        #expect(MLX.isNaN(firstOut.logits).any().item(Bool.self) == false)
        let slotStart = model.configuration.architecture.text + 11
        let maxSlotLogit = firstOut.logits[0, 0, slotStart...].max().item(Float.self)
        #expect(maxSlotLogit < -1e8)
        let stepOut = model(LMInput.Text(tokens: MLXArray([Int32(4)]).reshaped(1, 1)), cache: cache, state: firstOut.state)
        eval(stepOut.logits)
        #expect(MLX.isNaN(stepOut.logits).any().item(Bool.self) == false)
    }

    @Test("MirageVisionEncoder level_memory blends pre-block inputs linearly and validMask zeroes padded cells")
    func visionLevelMemoryAndValidMask() throws {
        #expect(MirageVisionEncoder.validMask(validSize: nil, canvas: 64, gridSize: 8) == nil)
        #expect(MirageVisionEncoder.validMask(validSize: (64, 64), canvas: 64, gridSize: 8) == nil)
        let mask = try #require(MirageVisionEncoder.validMask(validSize: (32, 64), canvas: 64, gridSize: 8))
        #expect(mask.shape == [1, 8, 8, 1])
        #expect(mask[0, 0, 0, 0].item(Float.self) == 1)
        #expect(mask[0, 4, 0, 0].item(Float.self) == 0)

        let model = try #require(try TinyModel.make(.mirage) as? MirageModel)
        let img = MLXArray.ones([1, 64, 64, 3], dtype: .float32) * Float(0.2)
        let zeroGate = MLXArray.zeros(model.visionEncoder.levelGates.shape, dtype: .float32)
        let doubleGate = MLXArray.ones(model.visionEncoder.levelGates.shape, dtype: .float32) * Float(2)
        let oneGate = MLXArray.ones(model.visionEncoder.levelGates.shape, dtype: .float32)
        model.visionEncoder.update(parameters: ModuleParameters.unflattened(["level_gates": zeroGate]))
        let m0 = model.visionEncoder(img).memory
        model.visionEncoder.update(parameters: ModuleParameters.unflattened(["level_gates": oneGate]))
        let m1 = model.visionEncoder(img).memory
        model.visionEncoder.update(parameters: ModuleParameters.unflattened(["level_gates": doubleGate]))
        let m2 = model.visionEncoder(img).memory
        eval(m0, m1, m2)
        let linearityDiff = MLX.abs((m2 - m0) - Float(2) * (m1 - m0)).max().item(Float.self)
        #expect(linearityDiff < 1e-4)

        let hada = model.decoder.layers[0].block.hadamardMLP
        let sA = hada.w1a.shape
        let sB = hada.w1b.shape
        hada.update(parameters: ModuleParameters.unflattened([
            "w1a": MLXArray.full(sA, values: MLXArray(Float(1)), dtype: .float32),
            "w2a": MLXArray.full(sA, values: MLXArray(Float(2)), dtype: .float32),
            "w3a": MLXArray.full(sA, values: MLXArray(Float(3)), dtype: .float32),
            "w1b": MLXArray.full(sB, values: MLXArray(Float(4)), dtype: .float32),
            "w2b": MLXArray.full(sB, values: MLXArray(Float(5)), dtype: .float32),
            "w3b": MLXArray.full(sB, values: MLXArray(Float(6)), dtype: .float32),
        ]))
        eval(hada.w1a, hada.w2a, hada.w3a, hada.w1b, hada.w2b, hada.w3b)
        #expect(hada.w1a[0, 0].item(Float.self) == 1)
        #expect(hada.w2a[0, 0].item(Float.self) == 2)
        #expect(hada.w3a[0, 0].item(Float.self) == 3)
        #expect(hada.w1b[0, 0].item(Float.self) == 4)
        #expect(hada.w2b[0, 0].item(Float.self) == 5)
        #expect(hada.w3b[0, 0].item(Float.self) == 6)
    }

    @Test("MirageLoader prefers mirage.cact tokenizer over byte fallback when archive is present")
    func loaderResolvesCactTokenizer() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "mirage-loader-cact-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let base = try #require(try TinyModel.make(.mirage) as? MirageModel)
        let rawWeights = Dictionary(uniqueKeysWithValues: base.parameters().flattened())
        try Data(MirageModel.tinyConfigJSON.utf8).write(to: dir.appending(component: "config.json"))
        try save(arrays: rawWeights, metadata: ["format": "mirage"], url: dir.appending(component: "mirage.safetensors"))
        let blob = MirageCactTestBuilder.makeTokenizerBlob(pieces: MirageCactTestBuilder.samplePieces())
        try MirageCactTestBuilder.makeCactArchive(tokenizerBlob: blob).write(to: dir.appending(component: "custom.cact"))

        let container = try #require(try await MirageLoader.loadContainer(from: dir))
        let resolvedType = await container.perform { context in
            context.tokenizer is MirageCactTokenizer
        }
        #expect(resolvedType)
    }

    @Test(
        "Real Cactus-Compute/mirage weights describe an image in coherent English via MirageLoader",
        .enabled(
            if: ProcessInfo.processInfo.environment["BASALT_E2E"] == "1"
                && ProcessInfo.processInfo.environment["BASALT_E2E_MIRAGE_MODEL_PATH"] != nil,
            "set BASALT_E2E=1 and BASALT_E2E_MIRAGE_MODEL_PATH"
        )
    )
    func realMirageDescribeImageCoherentEnglish() async throws {
        let modelPath = try #require(ProcessInfo.processInfo.environment["BASALT_E2E_MIRAGE_MODEL_PATH"])
        let dir = URL(fileURLWithPath: modelPath)
        let imagePath = ProcessInfo.processInfo.environment["BASALT_E2E_MIRAGE_IMAGE_PATH"]
            ?? dir.appending(component: "assets/overview.png").path
        let imageURL = URL(fileURLWithPath: imagePath)
        let ciImage = try #require(CIImage(contentsOf: imageURL))

        let container = try #require(try await MirageLoader.loadContainer(from: dir))
        let result: (pieceCount: Int, output: String) = try await container.perform { context in
            let cactTok = try #require(context.tokenizer as? MirageCactTokenizer)
            let input = UserInput(chat: [.user("Describe this image.", images: [.ciImage(ciImage)])])
            let lmInput = try await context.processor.prepare(input: input)
            let cache = try context.model.newCache(parameters: nil)
            let prep = try context.model.prepare(lmInput, cache: cache, state: nil, prefill: PrefillParameters(stepSize: 64))
            guard case .logits(let first) = prep else {
                throw BasaltError.inferenceError("expected .logits from MirageModel.prepare")
            }
            var logits = first.logits
            eval(logits)
            let eosId = cactTok.header.eosId
            var generated: [Int] = []
            for _ in 0 ..< 220 {
                let nextId = Int(argMax(logits[0, -1], axis: -1).item(Int32.self))
                if nextId == eosId { break }
                generated.append(nextId)
                let step = context.model(
                    LMInput.Text(tokens: MLXArray([Int32(nextId)]).reshaped(1, 1)),
                    cache: cache,
                    state: first.state
                )
                logits = step.logits
                eval(logits)
            }
            return (cactTok.pieces.count, cactTok.decode(tokenIds: generated, skipSpecialTokens: true))
        }
        #expect(result.pieceCount == 8203)
        #expect(result.output.contains("lang: en"))
        #expect(!result.output.contains("\u{FFFD}"))
        #expect(result.output.count >= 40)
        print("REAL_MIRAGE_OUTPUT[\(imageURL.lastPathComponent)]:\n\(result.output)")
    }
}
