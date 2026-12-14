import Foundation

public struct VocabMatrixTableInput: Sendable {
    public let table: VocabAuditTable
    public let tensorName: String
    public let dtype: String
    public let rows: Int
    public let cols: Int
    public let values: [Float]

    public init(
        table: VocabAuditTable,
        tensorName: String,
        dtype: String,
        rows: Int,
        cols: Int,
        values: [Float]
    ) {
        self.table = table
        self.tensorName = tensorName
        self.dtype = dtype
        self.rows = rows
        self.cols = cols
        self.values = values
    }

    public func validate() throws(BasaltError) {
        guard rows > 0, cols > 0 else {
            throw .invalidRequestStructure(details: "vocab matrix '\(tensorName)' must have positive dimensions")
        }
        let (expected, overflow) = rows.multipliedReportingOverflow(by: cols)
        guard !overflow, values.count == expected else {
            throw .invalidRequestStructure(
                details: "vocab matrix '\(tensorName)' element count \(values.count) does not match \(rows)x\(cols)"
            )
        }
    }
}

enum VocabRowReader {
    case dense(location: VocabTensorLocation, data: Data)
    case quantizedAffine(location: VocabQuantizedTableLocation, weightData: Data, scalesData: Data, biasesData: Data)
    case matrix(rows: Int, cols: Int, values: [Float])

    func scanAllNorms() -> VocabNormScan {
        switch self {
        case .dense(let loc, let data):
            return VocabRowMath.scanAllNorms(raw: data.bytes, location: loc)
        case .quantizedAffine(let loc, let wData, let sData, let bData):
            return VocabQuantizedIO.scanNorms(loc: loc, wRaw: wData.bytes, sRaw: sData.bytes, bRaw: bData.bytes)
        case .matrix(let rows, let cols, let values):
            return scanMatrixNorms(rows: rows, cols: cols, values: values)
        }
    }

    func decodeUnitRow(row: Int, norm: Double) -> [Float] {
        switch self {
        case .dense(let loc, let data):
            return VocabRowMath.decodeUnitRow(raw: data.bytes, row: row, norm: norm, location: loc)
        case .quantizedAffine(let loc, let wData, let sData, let bData):
            let decoded = VocabQuantizedIO.decodeRow(loc: loc, row: row, wRaw: wData.bytes, sRaw: sData.bytes, bRaw: bData.bytes)
            return scaleToUnit(decoded, norm: norm)
        case .matrix(_, let cols, let values):
            let start = row * cols
            let inv = Float(1.0 / norm)
            var out = [Float](repeating: 0, count: cols)
            for col in 0 ..< cols { out[col] = values[start + col] * inv }
            return out
        }
    }

    func unitSketch(row: Int) -> InlineArray<16, Float> {
        switch self {
        case .dense(let loc, let data):
            return VocabRowMath.unitSketch(raw: data.bytes, row: row, location: loc)
        case .quantizedAffine(let loc, let wData, let sData, let bData):
            let decoded = VocabQuantizedIO.decodeRow(loc: loc, row: row, wRaw: wData.bytes, sRaw: sData.bytes, bRaw: bData.bytes)
            return VocabRowMath.unitSketchFromValues(decoded)
        case .matrix(_, let cols, let values):
            let start = row * cols
            return VocabRowMath.unitSketchFromValues(Array(values[start ..< (start + cols)]))
        }
    }

    private func scaleToUnit(_ values: [Float], norm: Double) -> [Float] {
        let inv = Float(1.0 / norm)
        var out = [Float](repeating: 0, count: values.count)
        for idx in 0 ..< values.count { out[idx] = values[idx] * inv }
        return out
    }

    private func scanMatrixNorms(rows: Int, cols: Int, values: [Float]) -> VocabNormScan {
        var norms = [Double](repeating: 0, count: rows)
        var finite = [Bool](repeating: true, count: rows)
        for row in 0 ..< rows {
            let start = row * cols
            var sumSq = 0.0
            var ok = true
            for col in 0 ..< cols {
                let value = values[start + col]
                if !value.isFinite {
                    ok = false
                    break
                }
                let d = Double(value)
                sumSq += d * d
            }
            if ok && sumSq.isFinite {
                norms[row] = sumSq.squareRoot()
            } else {
                norms[row] = 0
                finite[row] = false
            }
        }
        return VocabNormScan(norms: norms, finite: finite)
    }
}

extension VocabAuditCore {
    public static func auditMatrices(
        modelLabel: String,
        embed: VocabMatrixTableInput,
        head: VocabMatrixTableInput? = nil,
        addedTokens: [Int: String] = [:],
        excludedIDs: Set<Int> = [],
        options: VocabAuditOptions = VocabAuditOptions()
    ) throws(BasaltError) -> VocabAuditReport {
        try options.validate()
        try embed.validate()
        if let head { try head.validate() }
        let tied = head == nil
        let metadata = VocabAuditMetadata(
            tieWordEmbeddings: tied,
            excludedIDs: excludedIDs,
            addedTokens: addedTokens
        )
        let embedReader = VocabRowReader.matrix(rows: embed.rows, cols: embed.cols, values: embed.values)
        let embedInput = VocabTableAuditInput(
            table: .embed,
            tensorName: embed.tensorName,
            dtype: embed.dtype,
            rows: embed.rows,
            cols: embed.cols,
            metadata: metadata,
            options: options,
            directory: nil
        )
        let embedResult = auditTable(embedInput, reader: embedReader)
        var headSummary: VocabTableSummary?
        var headFindings: [VocabRowFinding] = []
        if let head {
            let headReader = VocabRowReader.matrix(rows: head.rows, cols: head.cols, values: head.values)
            let headInput = VocabTableAuditInput(
                table: .head,
                tensorName: head.tensorName,
                dtype: head.dtype,
                rows: head.rows,
                cols: head.cols,
                metadata: metadata,
                options: options,
                directory: nil
            )
            let headResult = auditTable(headInput, reader: headReader)
            headSummary = headResult.summary
            headFindings = headResult.findings
        }
        return VocabAuditReport(
            modelDir: modelLabel,
            vocabSize: embed.rows,
            hiddenSize: embed.cols,
            tied: tied,
            embedDType: embed.dtype,
            headDType: headSummary?.dtype,
            textNormMean: embedResult.summary.textNormMean,
            embedSummary: embedResult.summary,
            headSummary: headSummary,
            findings: embedResult.findings + headFindings
        )
    }
}
