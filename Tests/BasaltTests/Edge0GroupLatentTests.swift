import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Edge0 group-latent expert mixer parity and quantization (#643)", .serialized)
struct Edge0GroupLatentMixerTests {
    private static func makeReference(
        config: GroupLatentExpertConfig,
        unfolded: (gate: MLXArray, up: MLXArray, down: MLXArray)
    ) throws -> SwitchGLU {
        let reference = SwitchGLU(
            inputDims: config.hiddenSize,
            hiddenDims: config.moeIntermediateSize,
            numExperts: config.numExperts,
            bias: false
        )
        try reference.update(
            parameters: ModuleParameters.unflattened([
                "gate_proj.weight": unfolded.gate,
                "up_proj.weight": unfolded.up,
                "down_proj.weight": unfolded.down,
            ]),
            verify: .all
        )
        return reference
    }

    private static func routedIndices(shape: [Int], numExperts: Int, seedOffset: Int) -> MLXArray {
        let total = shape.reduce(1, *)
        let values = (0 ..< total).map { index in
            Int32((index * 13 + seedOffset * 7 + index / 3) % numExperts)
        }
        return MLXArray(values, shape)
    }

    @Test(
        "GroupLatentExpertMixer matches unfolded dense SwitchGLU across G = 1, 4, 8 and K = 1, 2, 4 on batch+seq [2, 5, 32] and flat [6, 32]",
        arguments: [1, 4, 8], [1, 2, 4]
    )
    func matchesUnfoldedDenseSwitchGLU(numGroups: Int, topK: Int) throws {
        let config = GroupLatentExpertConfig(
            hiddenSize: 32,
            latentSize: 16,
            moeIntermediateSize: 24,
            numExperts: 16,
            numGroups: numGroups
        )
        try withRandomState(MLXRandom.RandomState(seed: UInt64(6430 + numGroups * 10 + topK))) {
            let mixer = GroupLatentExpertMixer(config: config)
            let unfolded = mixer.unfoldedDenseWeights()
            let reference = try Self.makeReference(config: config, unfolded: unfolded)

            let batchX = MLXRandom.normal([2, 5, 32], dtype: .float32)
            let batchIdx = Self.routedIndices(shape: [2, 5, topK], numExperts: config.numExperts, seedOffset: numGroups)
            let batchGot = mixer(batchX, indices: batchIdx)
            let batchRef = reference(batchX, batchIdx)

            let flatX = MLXRandom.normal([6, 32], dtype: .float32)
            let flatIdx = Self.routedIndices(shape: [6, topK], numExperts: config.numExperts, seedOffset: topK + 3)
            let flatGot = mixer(flatX, indices: flatIdx)
            let flatRef = reference(flatX, flatIdx)

            eval(batchGot, batchRef, flatGot, flatRef)

            #expect(batchGot.shape == [2, 5, topK, 32])
            #expect(flatGot.shape == [6, topK, 32])
            let batchDiff = abs(batchGot - batchRef).max().item(Float.self)
            let flatDiff = abs(flatGot - flatRef).max().item(Float.self)
            #expect(batchDiff < 1e-4, "batch+seq diff \(batchDiff) for G=\(numGroups) K=\(topK)")
            #expect(flatDiff < 1e-4, "flat diff \(flatDiff) for G=\(numGroups) K=\(topK)")
        }
    }

    @Test("GroupLatentExpertMixer sorted prefill path (indices.size >= 64) matches unfolded dense SwitchGLU within 1e-4")
    func sortedPrefillPathMatchesUnfoldedReference() throws {
        let config = GroupLatentExpertConfig(
            hiddenSize: 32,
            latentSize: 16,
            moeIntermediateSize: 24,
            numExperts: 32,
            numGroups: 8
        )
        try withRandomState(MLXRandom.RandomState(seed: 6439)) {
            let mixer = GroupLatentExpertMixer(config: config)
            let unfolded = mixer.unfoldedDenseWeights()
            let reference = try Self.makeReference(config: config, unfolded: unfolded)

            let x = MLXRandom.normal([4, 6, 32], dtype: .float32)
            let indices = Self.routedIndices(shape: [4, 6, 4], numExperts: config.numExperts, seedOffset: 11)
            let got = mixer(x, indices: indices)
            let expected = reference(x, indices)
            eval(got, expected)

            #expect(indices.size == 96)
            #expect(got.shape == [4, 6, 4, 32])
            let maxDiff = abs(got - expected).max().item(Float.self)
            #expect(maxDiff < 1e-4, "sorted prefill diff \(maxDiff)")
        }
    }

    @Test("GroupLatentExpertMixer exposes expected parameter keys, Edge0-120B 8-group mapping, and empty batch shape")
    func configGroupMappingAndParameterKeys() {
        let edge0Config = GroupLatentExpertConfig(
            hiddenSize: 64,
            latentSize: 32,
            moeIntermediateSize: 64,
            numExperts: 512,
            numGroups: 8
        )
        #expect(edge0Config.expertsPerGroup == 64)
        #expect(edge0Config.groupIndex(forExpert: 0) == 0)
        #expect(edge0Config.groupIndex(forExpert: 63) == 0)
        #expect(edge0Config.groupIndex(forExpert: 64) == 1)
        #expect(edge0Config.groupIndex(forExpert: 511) == 7)

        let smallConfig = GroupLatentExpertConfig(
            hiddenSize: 32,
            latentSize: 16,
            moeIntermediateSize: 24,
            numExperts: 8,
            numGroups: 4
        )
        let mixer = withRandomState(MLXRandom.RandomState(seed: 6431)) {
            GroupLatentExpertMixer(config: smallConfig)
        }
        let keys = Set(mixer.parameters().flattened().map(\.0))
        #expect(keys == [
            "down_proj_groups",
            "up_proj_groups",
            "gate_proj.weight",
            "up_proj.weight",
            "down_proj.weight",
        ])

        let emptyOut = mixer(
            MLXArray.zeros([0, 32], dtype: .float32),
            indices: MLXArray.zeros([0, 2], dtype: .int32)
        )
        eval(emptyOut)
        #expect(emptyOut.shape == [0, 2, 32])
    }

    @Test("GroupLatentExpertMixer with 4-bit quantized SwitchLinear experts produces finite outputs matching dequantized unfolded reference")
    func quantizedSwitchLinearForwardShapeAndParity() throws {
        let config = GroupLatentExpertConfig(
            hiddenSize: 64,
            latentSize: 32,
            moeIntermediateSize: 64,
            numExperts: 16,
            numGroups: 8
        )
        try withRandomState(MLXRandom.RandomState(seed: 6432)) {
            let mixer = GroupLatentExpertMixer(config: config)
            MLXNN.quantize(model: mixer, groupSize: 32, bits: 4)
            #expect(mixer.gateProj is QuantizedSwitchLinear)
            #expect(mixer.upProj is QuantizedSwitchLinear)
            #expect(mixer.downProj is QuantizedSwitchLinear)

            let x = MLXRandom.normal([2, 4, 64], dtype: .float32)
            let indices = Self.routedIndices(shape: [2, 4, 2], numExperts: config.numExperts, seedOffset: 5)
            let output = mixer(x, indices: indices)
            let unfolded = mixer.unfoldedDenseWeights()
            let reference = try Self.makeReference(config: config, unfolded: unfolded)
            let expected = reference(x, indices)
            eval(output, expected)

            #expect(output.shape == [2, 4, 2, 64])
            #expect(all(isFinite(output)).item(Bool.self))
            let maxDiff = abs(output - expected).max().item(Float.self)
            #expect(maxDiff < 1e-3, "quantized vs dequantized unfolded diff \(maxDiff)")
        }
    }

    @Test("GroupLatentExpertMixer unfoldedDenseWeights handles NVFP4 per-expert 1D globalScale without crashing")
    func nvfp4PerExpertGlobalScaleParity() throws {
        let config = GroupLatentExpertConfig(
            hiddenSize: 64, latentSize: 32, moeIntermediateSize: 32, numExperts: 8, numGroups: 2
        )
        try withRandomState(MLXRandom.RandomState(seed: 6433)) {
            let dense = GroupLatentExpertMixer(config: config)
            let scales = MLXArray([Float](arrayLiteral: 0.75, 1.25, 1.5, 2.0, 0.5, 1.75, 2.5, 1.0))
            let mixer = GroupLatentExpertMixer(
                config: config,
                downProjGroups: dense.downProjGroups,
                upProjGroups: dense.upProjGroups,
                gateProj: QuantizedSwitchLinear(dense.gateProj, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: scales),
                upProj: QuantizedSwitchLinear(dense.upProj, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: scales),
                downProj: QuantizedSwitchLinear(dense.downProj, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: scales)
            )
            let x = MLXRandom.normal([2, 3, 64], dtype: .float32)
            let indices = Self.routedIndices(shape: [2, 3, 2], numExperts: config.numExperts, seedOffset: 7)
            let output = mixer(x, indices: indices)
            let reference = try Self.makeReference(config: config, unfolded: mixer.unfoldedDenseWeights())
            let expected = reference(x, indices)
            eval(output, expected)
            #expect(all(isFinite(output)).item(Bool.self))
            let maxDiff = abs(output - expected).max().item(Float.self)
            #expect(maxDiff < 1e-2, "nvfp4 per-expert globalScale diff \(maxDiff)")
        }
    }
}

@Suite("Edge0 fixed-record aligned expert pack header and offset math (#643)")
struct Edge0FixedRecordExpertPackTests {
    private static func nineTensorFields() -> [FixedRecordFieldDescriptor] {
        var offset = 0
        let specs: [(FixedRecordFieldDescriptor.Kind, Int)] = [
            (.gateWeight, 512), (.gateScales, 64), (.gateBiases, 64),
            (.upWeight, 512), (.upScales, 64), (.upBiases, 64),
            (.downWeight, 512), (.downScales, 64), (.downBiases, 64),
        ]
        return specs.map { kind, count in
            defer { offset += count }
            return FixedRecordFieldDescriptor(kind: kind, byteOffset: offset, byteCount: count)
        }
    }

    private static func makeValidHeader(alignment: Int = 64) throws -> FixedRecordExpertPackHeader {
        let fields = nineTensorFields()
        let layout = try #require(FixedRecordExpertPackHeader.RecordLayout.aligned(fields: fields, alignment: alignment))
        return FixedRecordExpertPackHeader(
            geometry: .init(layerCount: 4, expertsPerLayer: 16),
            layout: layout,
            quantization: .init(bits: 4, groupSize: 32)
        )
    }

    private static func patchUInt32(_ value: UInt32, at offset: Int, in data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { bytes in
            data.replaceSubrange(offset ..< (offset + 4), with: bytes)
        }
    }

    private static func patchUInt64(_ value: UInt64, at offset: Int, in data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { bytes in
            data.replaceSubrange(offset ..< (offset + 8), with: bytes)
        }
    }

    @Test(
        "FixedRecordExpertPackHeader encode/decode round-trips deterministically with aligned record, payload, and field ranges",
        arguments: [64, 4096]
    )
    func headerRoundTripAndOffsetMath(alignment: Int) throws {
        let header = try Self.makeValidHeader(alignment: alignment)
        let encoded = header.encodeHeader()
        let expectedBytes = try #require(header.expectedFileBytes)

        #expect(encoded.prefix(4) == Data("BEXP".utf8))
        #expect(encoded.count == header.headerBytes)
        #expect(header.headerBytes.isMultiple(of: alignment))
        #expect(header.recordStrideBytes.isMultiple(of: alignment))
        #expect(encoded == header.encodeHeader())

        let decoded = try FixedRecordExpertPackHeader.decodeHeader(from: encoded, fileSize: expectedBytes)
        #expect(decoded == header)

        let r00 = try #require(decoded.recordRange(layer: 0, expert: 0))
        let r01 = try #require(decoded.recordRange(layer: 0, expert: 1))
        let r0Last = try #require(decoded.recordRange(layer: 0, expert: 15))
        let r10 = try #require(decoded.recordRange(layer: 1, expert: 0))
        let rLast = try #require(decoded.recordRange(layer: 3, expert: 15))
        let p10 = try #require(decoded.payloadRange(layer: 1, expert: 0))
        let downBiasesRange = try #require(decoded.fieldRange(.downBiases, layer: 1, expert: 0))

        #expect(r00.lowerBound == Int64(header.headerBytes))
        #expect(r00.upperBound == r01.lowerBound)
        #expect(r0Last.upperBound == r10.lowerBound)
        #expect(rLast.upperBound == expectedBytes)
        #expect(p10.lowerBound == r10.lowerBound)
        #expect(p10.upperBound == r10.lowerBound + Int64(header.payloadBytesPerRecord))
        #expect(downBiasesRange.upperBound == p10.upperBound)

        #expect(decoded.recordRange(layer: -1, expert: 0) == nil)
        #expect(decoded.recordRange(layer: 4, expert: 0) == nil)
        #expect(decoded.recordRange(layer: 0, expert: -1) == nil)
        #expect(decoded.recordRange(layer: 0, expert: 16) == nil)
    }

    @Test("FixedRecordExpertPackHeader rejects bad magic, unsupported version, truncated header, and truncated file")
    func rejectsCorruptEnvelopeAndTruncation() throws {
        let header = try Self.makeValidHeader()
        let encoded = header.encodeHeader()
        let expectedBytes = try #require(header.expectedFileBytes)

        var badMagic = encoded
        badMagic[0] = UInt8(ascii: "X")
        #expect(throws: FixedRecordPackError.badMagic) {
            _ = try FixedRecordExpertPackHeader.decodeHeader(from: badMagic, fileSize: expectedBytes)
        }

        var badVersion = encoded
        Self.patchUInt32(2, at: 4, in: &badVersion)
        #expect(throws: FixedRecordPackError.unsupportedVersion(2)) {
            _ = try FixedRecordExpertPackHeader.decodeHeader(from: badVersion, fileSize: expectedBytes)
        }

        let shortPrefix = Data(encoded.prefix(12))
        #expect(throws: FixedRecordPackError.truncatedHeader(expected: 64, actual: 12)) {
            _ = try FixedRecordExpertPackHeader.decodeHeader(from: shortPrefix, fileSize: expectedBytes)
        }

        let shortHeader = Data(encoded.prefix(header.headerBytes - 8))
        #expect(throws: FixedRecordPackError.truncatedHeader(expected: header.headerBytes, actual: header.headerBytes - 8)) {
            _ = try FixedRecordExpertPackHeader.decodeHeader(from: shortHeader, fileSize: expectedBytes)
        }

        #expect(throws: FixedRecordPackError.truncatedFile(expected: expectedBytes, actual: expectedBytes - 1)) {
            _ = try FixedRecordExpertPackHeader.decodeHeader(from: encoded, fileSize: expectedBytes - 1)
        }
    }

    @Test("FixedRecordExpertPackHeader rejects misaligned stride or header, bad metadata, bad fields, and integer overflow")
    func rejectsMisalignedLayoutBadFieldsAndOverflow() throws {
        let header = try Self.makeValidHeader()
        let encoded = header.encodeHeader()
        let expectedBytes = try #require(header.expectedFileBytes)

        var badStride = encoded
        Self.patchUInt64(2000, at: 16, in: &badStride)
        #expect(throws: FixedRecordPackError.misalignedStride(recordStrideBytes: 2000, alignment: 64)) {
            _ = try FixedRecordExpertPackHeader.decodeHeader(from: badStride, fileSize: expectedBytes)
        }

        var badHeaderBytes = encoded
        Self.patchUInt64(300, at: 24, in: &badHeaderBytes)
        #expect(throws: FixedRecordPackError.misalignedHeader(headerBytes: 300, alignment: 64)) {
            _ = try FixedRecordExpertPackHeader.decodeHeader(from: badHeaderBytes, fileSize: expectedBytes)
        }

        var zeroLayers = encoded
        Self.patchUInt32(0, at: 8, in: &zeroLayers)
        #expect(throws: FixedRecordPackError.invalidDimensions(layerCount: 0, expertsPerLayer: 16)) {
            _ = try FixedRecordExpertPackHeader.decodeHeader(from: zeroLayers, fileSize: expectedBytes)
        }

        var zeroBits = encoded
        Self.patchUInt32(0, at: 40, in: &zeroBits)
        #expect(throws: FixedRecordPackError.invalidQuantization(quantBits: 0, groupSize: 32)) {
            _ = try FixedRecordExpertPackHeader.decodeHeader(from: zeroBits, fileSize: expectedBytes)
        }

        var hugePayload = encoded
        Self.patchUInt64(UInt64(header.recordStrideBytes + 64), at: 32, in: &hugePayload)
        #expect(throws: FixedRecordPackError.invalidPayloadSize(payloadBytes: header.recordStrideBytes + 64, recordStrideBytes: header.recordStrideBytes)) {
            _ = try FixedRecordExpertPackHeader.decodeHeader(from: hugePayload, fileSize: expectedBytes)
        }

        var unknownKind = encoded
        Self.patchUInt32(99, at: FixedRecordExpertPackHeader.fixedPrefixBytes, in: &unknownKind)
        #expect(throws: FixedRecordPackError.self) {
            _ = try FixedRecordExpertPackHeader.decodeHeader(from: unknownKind, fileSize: expectedBytes)
        }

        var overflowed = encoded
        Self.patchUInt32(UInt32.max, at: 8, in: &overflowed)
        Self.patchUInt32(UInt32.max, at: 12, in: &overflowed)
        Self.patchUInt64(1 << 40, at: 16, in: &overflowed)
        #expect(throws: FixedRecordPackError.integerOverflow) {
            _ = try FixedRecordExpertPackHeader.decodeHeader(from: overflowed, fileSize: Int64.max)
        }

        let overlapping = FixedRecordExpertPackHeader(
            geometry: .init(layerCount: 1, expertsPerLayer: 2),
            layout: .init(
                headerBytes: 128,
                recordStrideBytes: 128,
                payloadBytesPerRecord: 128,
                fields: [
                    .init(kind: .gateWeight, byteOffset: 0, byteCount: 64),
                    .init(kind: .upWeight, byteOffset: 32, byteCount: 64),
                ]
            ),
            quantization: .init(bits: 4, groupSize: 32)
        )
        #expect(throws: FixedRecordPackError.self) { try overlapping.validate() }

        let duplicateKind = FixedRecordExpertPackHeader(
            geometry: .init(layerCount: 1, expertsPerLayer: 2),
            layout: .init(
                headerBytes: 128,
                recordStrideBytes: 128,
                payloadBytesPerRecord: 128,
                fields: [
                    .init(kind: .gateWeight, byteOffset: 0, byteCount: 32),
                    .init(kind: .gateWeight, byteOffset: 32, byteCount: 32),
                ]
            ),
            quantization: .init(bits: 4, groupSize: 32)
        )
        #expect(throws: FixedRecordPackError.self) { try duplicateKind.validate() }

        let overflowHeader = FixedRecordExpertPackHeader(
            geometry: .init(layerCount: Int.max, expertsPerLayer: Int.max),
            layout: header.layout,
            quantization: header.quantization
        )
        #expect(overflowHeader.recordRange(layer: 1, expert: 0) == nil)
        #expect(FixedRecordPackError.badMagic.errorDescription?.isEmpty == false)
        #expect(FixedRecordPackError.integerOverflow.errorDescription?.isEmpty == false)
    }
}

@Suite("Edge0 FP8 E4M3FN n-gram row codec (#643)", .serialized)
struct Edge0FP8NGramRowCodecTests {
    @Test("FP8 E4M3FN LUT decodes exact special values, matches MLX.fromFP8 across all 256 bytes, and round-trips every finite code")
    func specialValuesAndFull256ParityWithMLX() {
        #expect(FP8NGramRowCodec.decodeLUT.count == 256)
        #expect(FP8NGramRowCodec.decodeScalar(0x00) == 0.0)
        #expect(FP8NGramRowCodec.decodeScalar(0x00).sign == .plus)
        #expect(FP8NGramRowCodec.decodeScalar(0x80) == 0.0)
        #expect(FP8NGramRowCodec.decodeScalar(0x80).sign == .minus)
        #expect(FP8NGramRowCodec.decodeScalar(0x38) == 1.0)
        #expect(FP8NGramRowCodec.decodeScalar(0xB8) == -1.0)
        #expect(FP8NGramRowCodec.decodeScalar(0x7E) == 448.0)
        #expect(FP8NGramRowCodec.decodeScalar(0xFE) == -448.0)
        #expect(FP8NGramRowCodec.decodeScalar(0x01) == Float(1.0 / 512.0))
        #expect(FP8NGramRowCodec.decodeScalar(0x08) == Float(1.0 / 64.0))
        #expect(FP8NGramRowCodec.decodeScalar(0x7F).isNaN)
        #expect(FP8NGramRowCodec.decodeScalar(0xFF).isNaN)

        let allBytes = (0 ..< 256).map(UInt8.init)
        let mlxDecoded = MLX.fromFP8(MLXArray(allBytes), dtype: .float32)
        eval(mlxDecoded)
        let mlxFloats = mlxDecoded.asArray(Float.self)

        for byte in allBytes {
            let lutVal = FP8NGramRowCodec.decodeScalar(byte)
            let refVal = mlxFloats[Int(byte)]
            if byte == 0x7F || byte == 0xFF {
                #expect(lutVal.isNaN && refVal.isNaN)
            } else {
                #expect(lutVal == refVal, "mismatch at byte 0x\(String(byte, radix: 16)): \(lutVal) vs \(refVal)")
                #expect(FP8NGramRowCodec.encodeScalar(lutVal) == byte)
            }
        }

        #expect(FP8NGramRowCodec.encodeScalar(Float(1.0 / 1024.0)) == 0x00)
        #expect(FP8NGramRowCodec.encodeScalar(Float(3.0 / 1024.0)) == 0x02)
        #expect(FP8NGramRowCodec.encodeScalar(1000.0) == 0x7E)
        #expect(FP8NGramRowCodec.encodeScalar(-1000.0) == 0xFE)
        #expect(FP8NGramRowCodec.encodeScalar(.nan) == 0x7F)
    }

    @Test(
        "FP8NGramRowCodec encodeRows/decodeRows round-trip preserves accuracy across blockSize 32 and 64 and float32/float16/bfloat16 outputs",
        arguments: [32, 64], [DType.float32, .float16, .bfloat16]
    )
    func encodeDecodeRowsRoundTrip(blockSize: Int, outputDType: DType) {
        withRandomState(MLXRandom.RandomState(seed: UInt64(6435 + blockSize))) {
            let rowCount = 6
            let rowWidth = 128
            let rowScales = MLXArray([Float(0.01), 0.25, 1.0, 4.0, 0.0, 12.5], [rowCount, 1])
            let input = MLXRandom.normal([rowCount, rowWidth], dtype: .float32) * rowScales
            eval(input)

            let encoded = FP8NGramRowCodec.encodeRows(input, blockSize: blockSize)
            #expect(encoded.bytes.count == rowCount * rowWidth)
            #expect(encoded.scales.count == rowCount * (rowWidth / blockSize))

            let decoded = FP8NGramRowCodec.decodeRows(
                bytes: encoded.bytes,
                rowCount: rowCount,
                rowWidth: rowWidth,
                scales: encoded.scales,
                blockSize: blockSize,
                outputDType: outputDType
            )
            let fromRawSpan = FP8NGramRowCodec.decodeRows(
                bytes: Data(encoded.bytes).bytes,
                rowCount: rowCount,
                rowWidth: rowWidth,
                scales: encoded.scales,
                blockSize: blockSize,
                outputDType: outputDType
            )
            eval(decoded, fromRawSpan)

            #expect(decoded.shape == [rowCount, rowWidth])
            #expect(decoded.dtype == outputDType)
            #expect(all(isFinite(decoded)).item(Bool.self))
            #expect(abs(decoded.asType(.float32) - fromRawSpan.asType(.float32)).max().item(Float.self) == 0)

            let diff = decoded.asType(.float32) - input
            let rmse = sqrt(mean(diff * diff)).item(Float.self)
            let rms = sqrt(mean(input * input)).item(Float.self)
            let relRMSE = rmse / max(rms, 1e-8)
            #expect(relRMSE < 0.04, "relRMSE \(relRMSE) for blockSize=\(blockSize) dtype=\(outputDType)")
            #expect(abs(decoded[4].asType(.float32)).max().item(Float.self) == 0)
        }
    }

    @Test("FP8NGramRowCodec handles per-row scaling, tail blocks not divisible by blockSize, and empty tensors")
    func perRowTailBlocksAndEmptyRows() {
        let (rowCount, rowWidth) = (3, 80)
        let values = (0 ..< (rowCount * rowWidth)).map { idx -> Float in
            let row = idx / rowWidth
            if row == 1 { return 0 }
            return sin(Float(idx % rowWidth) * 0.25 + Float(row)) * (row == 0 ? 0.5 : 3.0)
        }

        let tail = FP8NGramRowCodec.encodeRows(values: values, rowCount: rowCount, rowWidth: rowWidth, blockSize: 32)
        let tailDecoded = FP8NGramRowCodec.decodeRows(
            bytes: tail.bytes, rowCount: rowCount, rowWidth: rowWidth,
            scales: tail.scales, blockSize: 32, outputDType: .float32
        )
        let perRow = FP8NGramRowCodec.encodeRows(values: values, rowCount: rowCount, rowWidth: rowWidth, blockSize: rowWidth)
        let perRowDecoded = FP8NGramRowCodec.decodeRows(
            bytes: perRow.bytes, rowCount: rowCount, rowWidth: rowWidth,
            scales: perRow.scales, blockSize: rowWidth, outputDType: .bfloat16
        )
        let empty = FP8NGramRowCodec.encodeRows(MLXArray.zeros([0, 64], dtype: .float32), blockSize: 32)
        let emptyDecoded = FP8NGramRowCodec.decodeRows(
            bytes: empty.bytes, rowCount: 0, rowWidth: 64,
            scales: empty.scales, blockSize: 32, outputDType: .float16
        )
        eval(tailDecoded, perRowDecoded, emptyDecoded)

        #expect(tail.scales.count == rowCount * 3)
        #expect(perRow.scales.count == rowCount)
        #expect(tailDecoded.shape == [rowCount, rowWidth])
        #expect(perRowDecoded.shape == [rowCount, rowWidth] && perRowDecoded.dtype == .bfloat16)
        #expect(emptyDecoded.shape == [0, 64] && emptyDecoded.dtype == .float16)
        let tailErr = abs(tailDecoded - MLXArray(values, [rowCount, rowWidth])).max().item(Float.self)
        #expect(tailErr < 0.25, "tail block max abs diff \(tailErr)")
    }
}
