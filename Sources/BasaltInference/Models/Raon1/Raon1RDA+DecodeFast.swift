import MLX
import MLXLMCommon
import MLXNN

private let compiledRDAOEpilogueFast: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile(
    shapeless: true
) { args in
    let (out, weight, gateRaw, epsArr, gateScale, outScale) = (
        args[0], args[1], args[2], args[3], args[4], args[5]
    )
    let o32 = out.asType(.float32)
    let inv = rsqrt((o32 * o32).mean(axis: -1, keepDims: true) + epsArr)
    let normed = o32 * inv * weight.asType(.float32)
    let activated = normed * sigmoid(gateRaw.asType(.float32) * gateScale)
    return [(activated * outScale).asType(gateRaw.dtype)]
}

extension Raon1RDA {
    package func canRunDecodeStepFast(
        steps: Int,
        resolvedMask: MLXArray?,
        cache: ArraysCache?,
        dtype: DType
    ) -> Bool {
        useFusedDecodePreKernel
            && !training
            && steps == 1
            && resolvedMask == nil
            && cache?.currentLengths == nil
            && headDim == 128
            && qkvConv1d.kernelSize == 4
            && Device.defaultDevice() == .gpu
            && Raon1RDADecodePreKernel.supportedDTypes.contains(dtype)
            && fBProj.bias == nil
    }

    package func decodeStepFast(hidden: MLXArray, cache: ArraysCache?) -> MLXArray {
        let batch = hidden.dim(0)
        let dtype = hidden.dtype
        let updateDType: DType = dtype == .float16 ? .float32 : dtype
        let prevConv = cache?[0]?.asType(dtype) ?? MLXArray.zeros([batch, 3, 3 * projSize], dtype: dtype)
        let (aExp, dt32) = resolvedDecayConstants()
        let (preOut, gateRaw, gateScale) = runPreDecode(
            hidden: hidden,
            prevConv: prevConv,
            dtBias: dt32,
            aExp: aExp,
            updateDType: updateDType
        )
        let (out, nextState) = Raon1RDAKernel.run(
            Raon1RDAInputs(q: preOut.q, k: preOut.k, v: preOut.v, g: preOut.g, beta: preOut.beta),
            state: cache?[1],
            mask: nil,
            isTraining: false
        )
        if let cache {
            cache[0] = preOut.convState
            cache[1] = nextState
            cache.offset += 1
            cache.advance(1)
        }
        let gateReshaped = gateRaw.reshaped(batch, 1, numHeads, headDim)
        let foldO = Raon1GlobalScaledLinear.canFoldOutputScale(oProj, dtype: dtype)
        let oScale = foldO ? (Raon1GlobalScaledLinear.globalScaleArray(for: oProj) ?? unitScale.array) : unitScale.array
        let gated = compiledRDAOEpilogueFast([
            out,
            oNorm.weight,
            gateReshaped,
            MLXArray(oNorm.eps, dtype: .float32),
            gateScale,
            oScale,
        ])[0].reshaped(batch, 1, projSize)
        return foldO ? (oProj as! Raon1GlobalScaledLinear).callUnscaled(gated) : oProj(gated)
    }

    private func runPreDecode(
        hidden: MLXArray,
        prevConv: MLXArray,
        dtBias: MLXArray,
        aExp: MLXArray,
        updateDType: DType
    ) -> (
        preOut: (convState: MLXArray, q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray),
        gateRaw: MLXArray,
        gateScale: MLXArray
    ) {
        if let qkvgFused = resolvedQKVG(), let bwfFused = resolvedBWF() {
            let qkvg = qkvgFused.callUnscaled(hidden)
            let bwfa = bwfFused.callUnscaled(hidden)
            let fa = bwfa[0..., 0..., (2 * numHeads)...]
            let (fbOut, sFB) = callMaybeUnscaled(fBProj, fa)
            let params = resolvedParams(
                scales: [
                    qkvgFused.scale(at: 0), qkvgFused.scale(at: 1), qkvgFused.scale(at: 2),
                    bwfFused.scale(at: 0), bwfFused.scale(at: 1), bwfFused.scale(at: 2) * sFB,
                ]
            )
            let out = Raon1RDADecodePreKernel.run(
                Raon1RDADecodePreArgs(
                    qkvg: qkvg, prevConv: prevConv, convWeight: qkvConv1d.flatWeightF32(),
                    bwfa: bwfa, fbOut: fbOut, dtBias: dtBias, aExp: aExp, params: params,
                    numHeads: numHeads, updateDType: updateDType, bounded: lowerBound != nil
                )
            )
            return (out, qkvg[0..., 0..., (3 * projSize)...], qkvgFused.scale(at: 3))
        }
        return runSeparatePreDecode(
            hidden: hidden, prevConv: prevConv, dtBias: dtBias, aExp: aExp, updateDType: updateDType
        )
    }
}

extension Raon1RDA {
    private func runSeparatePreDecode(
        hidden: MLXArray,
        prevConv: MLXArray,
        dtBias: MLXArray,
        aExp: MLXArray,
        updateDType: DType
    ) -> (
        preOut: (convState: MLXArray, q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray),
        gateRaw: MLXArray,
        gateScale: MLXArray
    ) {
        let (qIn, sQ, kIn, sK, vIn, sV, gateRaw, sG) = projectQKVG(hidden)
        let (betaIn, sB, deltaIn, sDelta, faIn, sFA) = projectBWF(hidden)
        let (fbOut, sFB) = callMaybeUnscaled(fBProj, faIn)
        let params = resolvedParams(scales: [sQ, sK, sV, sB, sDelta, sFA * sFB])
        let out = Raon1RDADecodePreKernel.runSeparate(
            Raon1RDADecodePreSeparateArgs(
                qIn: qIn, kIn: kIn, vIn: vIn, prevConv: prevConv, convWeight: qkvConv1d.flatWeightF32(),
                betaIn: betaIn, deltaIn: deltaIn, fbOut: fbOut, dtBias: dtBias, aExp: aExp,
                params: params, numHeads: numHeads, updateDType: updateDType, bounded: lowerBound != nil
            )
        )
        return (out, gateRaw, sG)
    }

    private func callMaybeUnscaled(_ linear: Linear, _ x: MLXArray) -> (MLXArray, MLXArray) {
        if let rgs = linear as? Raon1GlobalScaledLinear, rgs.bias == nil {
            return (rgs.callUnscaled(x), rgs.globalScale.asType(.float32).reshaped([]))
        }
        return (linear(x), unitScale.array)
    }

    private func projectQKVG(
        _ hidden: MLXArray
    ) -> (q: MLXArray, sQ: MLXArray, k: MLXArray, sK: MLXArray, v: MLXArray, sV: MLXArray, g: MLXArray, sG: MLXArray) {
        if let qkvgFused = resolvedQKVG() {
            let stacked = qkvgFused.callUnscaled(hidden)
            let parts = MLX.split(stacked, parts: 4, axis: -1)
            return (
                parts[0], qkvgFused.scale(at: 0),
                parts[1], qkvgFused.scale(at: 1),
                parts[2], qkvgFused.scale(at: 2),
                parts[3], qkvgFused.scale(at: 3)
            )
        }
        let (q, sQ) = callMaybeUnscaled(qProj, hidden)
        let (k, sK) = callMaybeUnscaled(kProj, hidden)
        let (v, sV) = callMaybeUnscaled(vProj, hidden)
        let (g, sG) = callMaybeUnscaled(gProj, hidden)
        return (q, sQ, k, sK, v, sV, g, sG)
    }

    private func projectBWF(
        _ hidden: MLXArray
    ) -> (beta: MLXArray, sB: MLXArray, delta: MLXArray, sDelta: MLXArray, fa: MLXArray, sFA: MLXArray) {
        if let bwfFused = resolvedBWF() {
            let bwfa = bwfFused.callUnscaled(hidden)
            let chunks = MLX.split(bwfa, indices: [numHeads, 2 * numHeads], axis: -1)
            return (
                chunks[0], bwfFused.scale(at: 0),
                chunks[1], bwfFused.scale(at: 1),
                chunks[2], bwfFused.scale(at: 2)
            )
        }
        let (beta, sB) = callMaybeUnscaled(bProj, hidden)
        let (delta, sDelta) = callMaybeUnscaled(rdaWProj, hidden)
        let (fa, sFA) = callMaybeUnscaled(fAProj, hidden)
        return (beta, sB, delta, sDelta, fa, sFA)
    }

    private func resolvedParams(scales: [MLXArray]) -> MLXArray {
        if !training, let cachedDecodePreParams {
            return cachedDecodePreParams
        }
        let built = concatenated(
            scales.map { $0.reshaped([1]) } + [MLXArray([invSqrtD, lowerBound ?? 0])],
            axis: 0
        )
        if !training {
            cachedDecodePreParams = built
        }
        return built
    }
}
