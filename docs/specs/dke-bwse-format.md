# `.bwse` Binary Format Specification

Basalt Store Edit (`.bwse`) files store portable fact-edit rules alongside optional model- and quantization-specific compiled DKE keys, calibrated thresholds, and target token sequences.

## Page Alignment and Header (`0 ..< 16384`)

Every section begins on a 16 KiB (`16384`-byte) APFS/Apple Silicon page boundary:

- Offset `0`: Magic `"BWSE\0\0\0\1"` (8 bytes)
- Offset `8`: Little-endian `UInt32` flags (`0` when uncompiled rule-only portable bundle; `1` when compiled payloads are present)
- Offset `12`: Little-endian `UInt32` header JSON length
- Offset `16`: Little-endian `UInt64` rules JSON offset (aligned to `16384`)
- Offset `24`: Little-endian `UInt64` rules JSON length
- Offset `32`: Little-endian `UInt64` compiled payload offset (`0` if uncompiled)
- Offset `40`: Little-endian `UInt64` keys byte length (`ruleCount * projectedDim * 2`, IEEE FP16 LE)
- Offset `48`: Little-endian `UInt64` thresholds byte length (`ruleCount * 4`, IEEE Float32 LE)
- Offset `56`: Little-endian `UInt64` target-counts byte length (`ruleCount * 4`, `UInt32` LE)
- Offset `64`: Little-endian `UInt64` concatenated target-tokens byte length (`totalTargetTokens * 4`, `Int32` LE)
- Offset `72`: IEEE CRC32C of bytes `0 ..< 72` (`UInt32`) + reserved `0` (`UInt32`)
- Offset `80`: Full-file SHA-256 digest (`32` bytes) computed with bytes `80 ..< 112` zeroed
- Offset `112`: Compact `BWSEHeaderMetadata` UTF-8 JSON (`overlayFP`, `defaultPrecedence`, `shape`, `cacheKey`)

## Cache Key and Recompilation

A `.bwse` file serves zero-recompute loads whenever its stored `BWSECacheKey` `(modelFP, overlayFP, tokSHA256, calibSHA256, layer, d_p)` matches the resident model, tokenizer, and `.dke-calib`. On any mismatch (e.g. BF16 -> 4-bit MACaQ/MLX), `basalt dke recompile` (or startup recompile) recomputes only keys, EVT thresholds, and tokenized targets from the canonical `FactEditRule` ruleset using `PartialForwardCapable` (`0..l*`).
