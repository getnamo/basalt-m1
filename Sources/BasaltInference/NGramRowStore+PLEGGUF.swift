import BasaltCore
import Foundation
import MLX

extension NGramRowStore {
    public convenience init(
        directory: URL,
        config: NGramRowStoreConfig = NGramRowStoreConfig()
    ) throws(BasaltError) {
        let urls = ModelFitAnalyzer.safetensorsShards(in: directory)
        guard !urls.isEmpty else {
            throw .inferenceError("ngram row store: no safetensors shards in \(directory.lastPathComponent)")
        }
        try self.init(shards: urls, config: config)
    }

    public convenience init(
        shards urls: [URL],
        config: NGramRowStoreConfig = NGramRowStoreConfig()
    ) throws(BasaltError) {
        if urls.count == 1, urls[0].pathExtension.lowercased() == "gguf" {
            try self.init(pleGGUF: urls[0], config: config)
            return
        }
        guard !urls.isEmpty else {
            throw .inferenceError("ngram row store: shard list is empty")
        }
        var parsedShards: [SafetensorsShard] = []
        parsedShards.reserveCapacity(urls.count)
        for url in urls {
            parsedShards.append(try SafetensorsShard(url: url))
        }
        let tableIndex = try Self.buildIndex(from: parsedShards, config: config)
        try self.init(preindexed: tableIndex, urls: urls, config: config)
    }

    public convenience init(
        pleGGUF url: URL,
        config: NGramRowStoreConfig = NGramRowStoreConfig()
    ) throws(BasaltError) {
        if let header = try? Edge0PLEGGUFHeader.read(from: url) {
            let span = NGramShardSpan(
                logicalShard: 0,
                rowStart: 0,
                rowCount: header.totalRows,
                weightFileIndex: 0,
                weightOffset: header.dataOffset,
                scalesFileIndex: nil,
                scalesOffset: nil,
                biasesFileIndex: nil,
                biasesOffset: nil
            )
            let tableIndex = NGramTableIndex(
                tablePrefix: Edge0PLEGGUFHeader.tensorName,
                totalRows: header.totalRows,
                embedDim: header.embedDim,
                weightCols: header.embedDim,
                groupCount: 1,
                weightDType: .uint8,
                scalesDType: nil,
                biasesDType: nil,
                quantization: nil,
                rowWeightBytes: header.embedDim,
                rowScalesBytes: 0,
                rowBiasesBytes: 0,
                shards: [span],
                fp8Scale: header.scale
            )
            try self.init(preindexed: tableIndex, urls: [url], config: config)
            return
        }
        try self.init(quantizedPLEGGUF: url, config: config)
    }

    private convenience init(
        quantizedPLEGGUF url: URL,
        config: NGramRowStoreConfig
    ) throws(BasaltError) {
        let tableIndex = try Self.makeQuantizedPLEIndex(url: url)
        try self.init(preindexed: tableIndex, urls: [url], config: config)
    }

    private static func makeQuantizedPLEIndex(url: URL) throws(BasaltError) -> NGramTableIndex {
        let gguf = try GGUFFile(url: url)
        guard let tensor = gguf.tensors.first(where: {
            $0.dims.count == 2 && ($0.type == .iq4NL || $0.type == .q8_0)
        }) else {
            throw .inferenceError("ngram row store: \(url.lastPathComponent) has no FP8, IQ4_NL, or Q8_0 2D PLE tensor")
        }
        let embedDim = tensor.dims[0]
        let totalRows = tensor.dims[1]
        let (be, bb) = tensor.type.block
        guard embedDim > 0, totalRows > 0, embedDim.isMultiple(of: be) else {
            throw .inferenceError("ngram row store: invalid \(tensor.type.name) PLE dimensions [\(totalRows), \(embedDim)]")
        }
        let rowBytes = (embedDim / be) * bb
        let span = NGramShardSpan(
            logicalShard: 0,
            rowStart: 0,
            rowCount: totalRows,
            weightFileIndex: 0,
            weightOffset: Int64(tensor.offset),
            scalesFileIndex: nil,
            scalesOffset: nil,
            biasesFileIndex: nil,
            biasesOffset: nil
        )
        return NGramTableIndex(
            tablePrefix: tensor.name,
            totalRows: totalRows,
            embedDim: embedDim,
            weightCols: rowBytes,
            groupCount: 1,
            weightDType: .uint8,
            scalesDType: nil,
            biasesDType: nil,
            quantization: nil,
            rowWeightBytes: rowBytes,
            rowScalesBytes: 0,
            rowBiasesBytes: 0,
            shards: [span],
            fp8Scale: nil,
            ggmlType: tensor.type
        )
    }

    package static func decodeGGUFBatch(
        scratch: [UInt8],
        weightBytes: Int,
        uniqueCount: Int,
        index: NGramTableIndex,
        type: GGMLType
    ) -> MLXArray {
        let floats = GGUFDequant.floats(
            scratch.span.extracting(0 ..< weightBytes).bytes,
            type: type,
            count: uniqueCount * index.embedDim
        )
        return MLXArray(floats, [uniqueCount, index.embedDim]).asType(index.outputDType)
    }

    package static func decodeFP8Batch(
        scratch: [UInt8],
        weightBytes: Int,
        uniqueCount: Int,
        index: NGramTableIndex,
        fp8Scale: Float
    ) -> MLXArray {
        let scales = [Float](repeating: fp8Scale, count: uniqueCount)
        return FP8NGramRowCodec.decodeRows(
            bytes: scratch.span.extracting(0 ..< weightBytes),
            rowCount: uniqueCount,
            rowWidth: index.embedDim,
            scales: scales,
            blockSize: index.embedDim,
            outputDType: index.outputDType
        )
    }
}
