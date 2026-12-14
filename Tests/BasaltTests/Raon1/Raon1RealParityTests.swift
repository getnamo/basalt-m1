import Foundation
import Testing
import MLX
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference

extension Raon1ParityTests {
    @Test("Golden parity against verify_raon1_python_parity.py safetensors passes strict FP32 and quantized bfloat16 gates",
          .enabled(if: Raon1ParitySupport.parityDir != nil && Raon1ParitySupport.parityModelPath != nil,
                   "set BASALT_E2E=1 and BASALT_RAON1_PARITY_DIR (plus BASALT_E2E_RAON1_MODEL_PATH if non-synthetic)"))
    func pythonParityMatchesReference() async throws {
        let modelPath = try #require(Raon1ParitySupport.parityModelPath)
        let parityDir = try #require(Raon1ParitySupport.parityDir)
        let dirURL = URL(fileURLWithPath: parityDir)
        let inputs = try MLX.loadArrays(url: dirURL.appending(component: "inputs.safetensors"))
        let expected = try MLX.loadArrays(url: dirURL.appending(component: "expected_logits.safetensors"))
        let inputIds = try #require(inputs["prompt_tokens"] ?? inputs["input_ids"]).asArray(Int32.self)
        let alpha = inputs["reasoning_effort_alpha"]?.item(Float.self)
        let expectedPrefill = try #require(expected["prefill_last_logits"]).asArray(Float.self)
        let expectedDecode1 = try #require(expected["decode1_logits"]).asArray(Float.self)
        let expectedGreedy = try #require(expected["greedy_next_tokens"]).asArray(Int32.self)
        let gate = Raon1ParitySupport.parityTolerance(modelPath: modelPath)

        let log = try await ModelRunLog("raon1-py-parity", modelPath: modelPath)
        defer { log.releaseGPU() }
        let engine = MLXInferenceEngine()
        try await log.step("load") { try await engine.load(modelPath: modelPath) }
        let container = try #require(await engine.container)

        let hasLayerTaps = expected["layer.0.prefill_hidden"] != nil
        let (prefillDiff, decode1Diff, prefillCos, decode1Cos, prefillTop1Match, decode1Top1Match, greedy) = try await container.perform { context in
            let cache = try context.model.newCache(parameters: nil)
            if let alpha, let mini = context.model as? Raon1MiniModel { mini.setEffortAlpha(alpha, cache: cache) }
            let prefillLogits = context.model(MLXArray(inputIds)[.newAxis], cache: cache)[0, -1].reshaped(-1)
            let firstTok = argMax(prefillLogits, axis: -1).item(Int32.self)
            var nextTok = firstTok
            var tokens = [firstTok]
            let decode1Logits = context.model(MLXArray([firstTok])[.newAxis], cache: cache)[0, -1].reshaped(-1)
            eval(prefillLogits, decode1Logits)
            try Raon1ParityTapSupport.logLayerwiseIfPresent(dirURL: dirURL, model: context.model, inputs: Raon1TapInputs(inputIds: inputIds, firstTok: firstTok, alpha: alpha, enabled: hasLayerTaps), log: log)
            if expectedGreedy.count > 1 {
                nextTok = argMax(decode1Logits, axis: -1).item(Int32.self)
                tokens.append(nextTok)
            }
            while tokens.count < expectedGreedy.count {
                let step = context.model(MLXArray([nextTok])[.newAxis], cache: cache)[0, -1]
                nextTok = argMax(step, axis: -1).item(Int32.self)
                tokens.append(nextTok)
            }
            let refPrefill = MLXArray(expectedPrefill).reshaped(-1)
            let refDecode1 = MLXArray(expectedDecode1).reshaped(-1)
            let pTop1 = argMax(prefillLogits, axis: -1).item(Int32.self) == argMax(refPrefill, axis: -1).item(Int32.self)
            let dTop1 = argMax(decode1Logits, axis: -1).item(Int32.self) == argMax(refDecode1, axis: -1).item(Int32.self)
            return (
                Raon1ParitySupport.maxAbsDiff(prefillLogits, refPrefill),
                Raon1ParitySupport.maxAbsDiff(decode1Logits, refDecode1),
                Raon1ParitySupport.cosineSimilarity(prefillLogits, refPrefill),
                Raon1ParitySupport.cosineSimilarity(decode1Logits, refDecode1),
                pTop1,
                dTop1,
                tokens
            )
        }
        log.record("result", "prefill_max_diff=\(prefillDiff) decode1_max_diff=\(decode1Diff) cos=(\(prefillCos),\(decode1Cos)) top1=(\(prefillTop1Match),\(decode1Top1Match)) limit=\(gate.maxDiff) greedy=\(greedy)")
        #expect(prefillDiff <= gate.maxDiff && decode1Diff <= gate.maxDiff && greedy == expectedGreedy)
        #expect(prefillTop1Match && decode1Top1Match)
        if let minCos = gate.minCosine {
            #expect(prefillCos >= minCos && decode1Cos >= minCos)
        }
    }

    @Test("5-depth passkey across long contexts (4K to 64K+) succeeds with reasoning effort none",
          .enabled(if: Raon1ParitySupport.modelPath != nil, "set BASALT_E2E=1 and BASALT_E2E_RAON1_MODEL_PATH"))
    func raon1PasskeyLongContext() async throws {
        let path = try #require(Raon1ParitySupport.modelPath)
        let log = try await ModelRunLog("raon1-passkey", modelPath: path)
        defer { log.releaseGPU() }
        let engine = MLXInferenceEngine()
        try await log.step("load") { try await engine.load(modelPath: path) }
        let container = try #require(await engine.container)
        let fillerSample = Array(repeating: Raon1ParitySupport.filler, count: 16).joined(separator: "\n")
        let sampleTokens = await container.perform { max(1, $0.tokenizer.encode(text: fillerSample, addSpecialTokens: false).count) }
        let tokensPerLine = Double(sampleTokens) / 16.0

        for targetLength in Raon1ParitySupport.passkeyLengths {
            var found = 0
            let lineCount = max(16, Int(Double(targetLength) / max(tokensPerLine, 1.0)))
            for (index, depth) in [0.1, 0.3, 0.5, 0.7, 0.9].enumerated() {
                let key = 100_000 + (index * 137_911 + targetLength) % 900_000
                var lines = Array(repeating: Raon1ParitySupport.filler, count: lineCount)
                lines.insert("The pass key is \(key). Remember it. \(key) is the pass key.", at: Int(Double(lines.count) * depth))
                let prompt = lines.joined(separator: "\n") + "\nWhat is the pass key? Reply with the number only."
                Memory.peakMemory = 0
                let response = try await log.step("passkey len=\(targetLength) depth=\(depth)") {
                    var request = GenerationRequest(prompt: prompt, maxTokens: 128, temperature: 0)
                    request.reasoningEffort = "none"
                    return try await engine.generate(request: request)
                }
                let ok = response.generatedText.contains(String(key))
                found += ok ? 1 : 0
                log.record("result", "target=\(targetLength) depth=\(depth) prompt_tokens=\(response.promptTokens) ok=\(ok) peak_mb=\(Memory.peakMemory / 1_048_576)")
            }
            #expect(found == 5, "Expected 5/5 passkey hits at \(targetLength) tokens")
        }
    }
}
