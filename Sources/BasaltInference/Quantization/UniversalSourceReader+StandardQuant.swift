import Foundation

extension UniversalSourceReader {
    static func detectFloatingOrFourBitQuant(
        quantMethod: String,
        mode: String,
        group: Int,
        quant: [String: Any],
        at directory: URL,
        bytes: Int64
    ) -> DetectedSourceCheckpoint? {
        if isMXFP8Quant(quantMethod: quantMethod, mode: mode, at: directory) {
            let isHF = hasWeightScaleInv(in: directory)
                || ((quantMethod == "mxfp8" || quantMethod == "fp8") && quant["mode"] == nil)
            return DetectedSourceCheckpoint(
                format: isHF ? "hf:mxfp8" : "mxfp8",
                effectiveBPW: 8.25,
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        if quantMethod == "mxfp4" || mode == "mxfp4" {
            return DetectedSourceCheckpoint(
                format: "mxfp4",
                effectiveBPW: 4.25,
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        if mode == "nf4" {
            return DetectedSourceCheckpoint(
                format: "nf4:\(group)",
                effectiveBPW: 4.0 + 16.0 / Double(max(1, group)),
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        if mode == "nvfp4" {
            let hasGlobal = hasGlobalScale(in: directory, quant: quant)
            return DetectedSourceCheckpoint(
                format: hasGlobal ? "nvfp4+global" : "nvfp4",
                effectiveBPW: 4.5,
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        return nil
    }

    static func isMXFP8Quant(quantMethod: String, mode: String, at directory: URL) -> Bool {
        quantMethod == "mxfp8" || mode == "mxfp8" || (quantMethod == "fp8" && hasWeightScaleInv(in: directory))
    }
}
