import ArgumentParser
import BasaltCore

struct ChunkedTrainingCLIOptions: ParsableArguments {
    @Flag(name: .customLong("chunked-ce"), help: "Stream linear-head cross-entropy in vocabulary chunks to reduce peak training memory")
    var chunkedCrossEntropy = false

    @Flag(name: .customLong("pack-varlen"), help: "Pack variable-length training sequences with cumulative cu_seqlens block-diagonal masks")
    var packVarlen = false

    @Option(name: .customLong("ce-chunk-size"), help: "Sequence chunk size for chunked cross-entropy (128, 256, or 512; default 256)")
    var chunkSize: Int = 256

    @Option(name: .customLong("z-loss-weight"), help: "Optional router/logit z-loss regularization weight in [0, 1] (default 0)")
    var zLossWeight: Float = 0

    var rawOptions: ChunkedTrainingOptions {
        ChunkedTrainingOptions(
            chunkedCrossEntropy: chunkedCrossEntropy,
            packVarlen: packVarlen,
            chunkSize: chunkSize,
            zLossWeight: zLossWeight
        )
    }

    func validate() throws {
        do {
            try rawOptions.validate(prefix: "train")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }
}
