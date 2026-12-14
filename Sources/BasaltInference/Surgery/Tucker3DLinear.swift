import BasaltCore
import CryptoKit
import Foundation
import MLX
import MLXNN

package final class Tucker3DLinear: Linear {
    @ParameterInfo(key: "p_in") package var pIn: MLXArray

    package init(core: MLXArray, pIn: MLXArray, bias: MLXArray? = nil) {
        self._pIn.wrappedValue = pIn
        super.init(weight: core, bias: bias)
    }

    package static func placeholder(
        outFeatures: Int,
        inFeatures: Int,
        inputRank: Int,
        hasBias: Bool,
        dtype: DType
    ) -> Tucker3DLinear {
        let core = MLXArray.zeros([outFeatures, inputRank], dtype: dtype)
        let pIn = MLXArray.zeros([inputRank, inFeatures], dtype: dtype)
        let bias = hasBias ? MLXArray.zeros([outFeatures], dtype: dtype) : nil
        return Tucker3DLinear(core: core, pIn: pIn, bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let targetType = pIn.dtype
        let xCast = x.dtype == targetType ? x : x.asType(targetType)
        let latent = matmul(xCast, pIn.T)
        let out = matmul(latent, weight.T)
        let biased = bias.map { out + ($0.dtype == out.dtype ? $0 : $0.asType(out.dtype)) } ?? out
        return biased.dtype == x.dtype ? biased : biased.asType(x.dtype)
    }

    package func unfactoredDenseWeight() -> MLXArray {
        matmul(weight.asType(.float32), pIn.asType(.float32))
    }
}

package struct Tucker3DLayerCodec: Sendable {
    package let layerIndex: Int
    package let kvHeads: Int
    package let attentionHeads: Int
    package let headDim: Int
    package let rotaryDims: Int
    package let ropeBase: Float
    package let keptPairIndices: [Int]
    package let uHKRe: MaterializedArray
    package let uHKIm: MaterializedArray
    package let uKHNope: MaterializedArray?
    package let uKCNope: MaterializedArray?
    package let uHV: MaterializedArray
    package let uCV: MaterializedArray

    package var rH: Int { uHKRe.dim(1) }
    package var rF: Int { keptPairIndices.count }
    package var rR: Int { rF * 2 }
    package var rHNope: Int { uKHNope?.dim(1) ?? 0 }
    package var rNope: Int { uKCNope?.dim(1) ?? 0 }
    package var rHv: Int { uHV.dim(1) }
    package var rCv: Int { uCV.dim(1) }
    package var keyRopeLatentDim: Int { rH * rR }
    package var keyNopeLatentDim: Int { rHNope * rNope }
    package var keyLatentDim: Int { keyRopeLatentDim + keyNopeLatentDim }
    package var valueLatentDim: Int { rHv * rCv }

    package func encodeKeys(_ keysTokenMajor: MLXArray) -> MLXArray {
        let n = keysTokenMajor.dim(0)
        let half = rotaryDims / 2
        let pairIdx = MLXArray(keptPairIndices.map(Int32.init))
        let kRe = keysTokenMajor[0..., 0..., 0 ..< half].take(pairIdx, axis: 2).asType(.float32)
        let kIm = keysTokenMajor[0..., 0..., half ..< rotaryDims].take(pairIdx, axis: 2).asType(.float32)
        let kReMat = kRe.transposed(1, 0, 2).reshaped([kvHeads, n * rF])
        let kImMat = kIm.transposed(1, 0, 2).reshaped([kvHeads, n * rF])
        let (cRe, cIm) = Tucker3DMath.complexHermitianMatmul(uHKRe, uHKIm, kReMat, kImMat)
        let cReTok = cRe.reshaped([rH, n, rF]).transposed(1, 0, 2)
        let cImTok = cIm.reshaped([rH, n, rF]).transposed(1, 0, 2)
        let ropeLat = concatenated([cReTok, cImTok], axis: 2).reshaped([n, keyRopeLatentDim])
        guard let uKHNope, let uKCNope, headDim > rotaryDims else { return ropeLat }
        let kNope = keysTokenMajor[0..., 0..., rotaryDims...].asType(.float32)
        let kChan = matmul(kNope, uKCNope)
        let kHead = matmul(uKHNope.T, kChan.transposed(1, 0, 2).reshaped([kvHeads, n * rNope]))
            .reshaped([rHNope, n, rNope]).transposed(1, 0, 2).reshaped([n, keyNopeLatentDim])
        return concatenated([ropeLat, kHead], axis: -1)
    }

    package func encodeValues(_ valuesTokenMajor: MLXArray) -> MLXArray {
        let n = valuesTokenMajor.dim(0)
        let vChan = matmul(valuesTokenMajor.asType(.float32), uCV)
        return matmul(uHV.T, vChan.transposed(1, 0, 2).reshaped([kvHeads, n * rCv]))
            .reshaped([rHv, n, rCv]).transposed(1, 0, 2).reshaped([n, valueLatentDim])
    }

    package func decodeValues(_ vLat: MLXArray) -> MLXArray {
        let n = vLat.dim(0)
        let vH = vLat.asType(.float32).reshaped([n, rHv, rCv]).transposed(1, 0, 2).reshaped([rHv, n * rCv])
        let vExpandedH = matmul(uHV, vH).reshaped([kvHeads, n, rCv]).transposed(1, 0, 2)
        return matmul(vExpandedH, uCV.T)
    }

    package func transformQueries(_ queriesHeadMajor: MLXArray) -> MLXArray {
        let (qHeads, qLen) = (queriesHeadMajor.dim(0), queriesHeadMajor.dim(1))
        let group = qHeads / kvHeads
        let half = rotaryDims / 2
        let pairIdx = MLXArray(keptPairIndices.map(Int32.init))
        let qGrouped = queriesHeadMajor.asType(.float32).reshaped([kvHeads, group, qLen, headDim])
        let qRe = qGrouped[0..., 0..., 0..., 0 ..< half].take(pairIdx, axis: 3).expandedDimensions(axis: 3)
        let qIm = qGrouped[0..., 0..., 0..., half ..< rotaryDims].take(pairIdx, axis: 3).expandedDimensions(axis: 3)
        let uRe = uHKRe.reshaped([kvHeads, 1, 1, rH, 1])
        let uIm = uHKIm.reshaped([kvHeads, 1, 1, rH, 1])
        let qTildeRe = qRe * uRe + qIm * uIm
        let qTildeIm = qIm * uRe - qRe * uIm
        let ropeLat = concatenated([qTildeRe, qTildeIm], axis: 4).reshaped([qHeads, qLen, keyRopeLatentDim])
        guard let uKHNope, let uKCNope, headDim > rotaryDims else { return ropeLat }
        let qNope = qGrouped[0..., 0..., 0..., rotaryDims...]
        let qChan = matmul(qNope, uKCNope)
        let uHN = uKHNope.reshaped([kvHeads, 1, 1, rHNope, 1])
        let nopeLat = (qChan.expandedDimensions(axis: 3) * uHN).reshaped([qHeads, qLen, keyNopeLatentDim])
        return concatenated([ropeLat, nopeLat], axis: -1)
    }

    package func expandValues(_ zOutHeadMajor: MLXArray) -> MLXArray {
        let (qHeads, qLen) = (zOutHeadMajor.dim(0), zOutHeadMajor.dim(1))
        let group = qHeads / kvHeads
        let zGrouped = zOutHeadMajor.asType(.float32).reshaped([kvHeads, group, qLen, rHv, rCv])
        let uHVView = uHV.reshaped([kvHeads, 1, 1, rHv, 1])
        let zHead = MLX.sum(zGrouped * uHVView, axis: 3)
        return matmul(zHead, uCV.T).reshaped([qHeads, qLen, headDim])
    }
}

package enum Tucker3DCodecStore {
    package static let formatVersion = "1"

    package static func save(
        _ codecs: [Int: Tucker3DLayerCodec],
        manifest: Tucker3DManifest,
        to directory: URL
    ) throws(BasaltError) {
        let url = directory.appending(component: Tucker3DGaugeConfig.codecFileName)
        guard !codecs.isEmpty else {
            throw .modelConfigurationInvalid(path: url.path, reason: "tucker3d-gaugerope: no attention layer codec to save")
        }
        var arrays: [String: MLXArray] = [:]
        for (index, codec) in codecs {
            arrays["layers.\(index).u_h_k_re"] = codec.uHKRe
            arrays["layers.\(index).u_h_k_im"] = codec.uHKIm
            if let uKHNope = codec.uKHNope { arrays["layers.\(index).u_k_h_nope"] = uKHNope }
            if let uKCNope = codec.uKCNope { arrays["layers.\(index).u_k_c_nope"] = uKCNope }
            arrays["layers.\(index).u_h_v"] = codec.uHV
            arrays["layers.\(index).u_c_v"] = codec.uCV
            arrays["layers.\(index).kept_pair_indices"] = MLXArray(codec.keptPairIndices.map(Int32.init))
        }
        let metadata = [
            "format_version": formatVersion,
            "surgery_type": manifest.surgeryType,
            "latent_heads": String(manifest.latentHeads),
            "rope_base": String(manifest.ropeBase),
        ]
        do {
            try MLX.save(arrays: arrays, metadata: metadata, url: url)
        } catch {
            throw .modelConfigurationInvalid(path: url.path, reason: "tucker3d-gaugerope codec save failed: \(error.localizedDescription)")
        }
    }

    package static func load(
        from directory: URL,
        manifest: Tucker3DManifest
    ) throws(BasaltError) -> [Int: Tucker3DLayerCodec]? {
        let url = directory.appending(component: Tucker3DGaugeConfig.codecFileName)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        guard let (arrays, metadata) = try? loadArraysAndMetadata(url: url),
              metadata["format_version"] == formatVersion else {
            throw .modelConfigurationInvalid(path: url.path, reason: "tucker3d-gaugerope codec file is unreadable or version mismatch")
        }
        var codecs: [Int: Tucker3DLayerCodec] = [:]
        for layer in manifest.layers.values {
            let idx = layer.layerIndex
            guard let uHKRe = arrays["layers.\(idx).u_h_k_re"],
                  let uHKIm = arrays["layers.\(idx).u_h_k_im"],
                  let uHV = arrays["layers.\(idx).u_h_v"],
                  let uCV = arrays["layers.\(idx).u_c_v"],
                  uHKRe.ndim == 2, uHKIm.ndim == 2, uHV.ndim == 2, uCV.ndim == 2,
                  uHKRe.shape == [layer.kvHeads, layer.ranks.rH],
                  uHKIm.shape == [layer.kvHeads, layer.ranks.rH],
                  uHV.shape == [layer.kvHeads, layer.ranks.rHv],
                  uCV.shape == [layer.headDim, layer.ranks.rCv] else {
                throw .modelConfigurationInvalid(path: url.path, reason: "tucker3d-gaugerope codec layer \(idx) shape mismatch")
            }
            let uKHNope = arrays["layers.\(idx).u_k_h_nope"]
            let uKCNope = arrays["layers.\(idx).u_k_c_nope"]
            if layer.ranks.rNope > 0 {
                guard let uKHNope, let uKCNope,
                      uKHNope.shape == [layer.kvHeads, layer.ranks.rHNope],
                      uKCNope.shape == [layer.headDim - layer.rotaryDims, layer.ranks.rNope] else {
                    throw .modelConfigurationInvalid(path: url.path, reason: "tucker3d-gaugerope codec layer \(idx) nope shape mismatch")
                }
            }
            codecs[idx] = Tucker3DLayerCodec(
                layerIndex: idx,
                kvHeads: layer.kvHeads,
                attentionHeads: layer.attentionHeads,
                headDim: layer.headDim,
                rotaryDims: layer.rotaryDims,
                ropeBase: manifest.ropeBase,
                keptPairIndices: layer.keptPairIndices,
                uHKRe: uHKRe.asType(.float32).materialized(),
                uHKIm: uHKIm.asType(.float32).materialized(),
                uKHNope: uKHNope?.asType(.float32).materialized(),
                uKCNope: uKCNope?.asType(.float32).materialized(),
                uHV: uHV.asType(.float32).materialized(),
                uCV: uCV.asType(.float32).materialized()
            )
        }
        guard !codecs.isEmpty else {
            throw .modelConfigurationInvalid(path: url.path, reason: "tucker3d-gaugerope codec holds no layers")
        }
        return codecs
    }
}
