import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension ExpertPlan {
    init(model: any LanguageModel, ggufURLs: [URL], modelType: String) throws(BasaltError) {
        var tensorsByTarget: [String: (fileIndex: Int, tensor: GGUFTensor)] = [:]
        let prefix = model is Qwen4MoeVLModel ? "model.language_model." : "model."
        let layout: any GGUFTensorLayout = GGUFQwen3NextLayout.matches(architecture: modelType)
            ? GGUFQwen3NextLayout(keyHeads: 1, valueHeads: 1, keyHeadDim: 1, valueHeadDim: 1, prefix: prefix)
            : GGUFQwen4ExpLayout(prefix: prefix)
        for (idx, url) in ggufURLs.enumerated() {
            let file = try GGUFFile(url: url)
            for tensor in file.tensors {
                if let planned = layout.plan(tensor) {
                    tensorsByTarget[planned.target] = (idx, tensor)
                }
            }
        }
        for (path, module) in model.namedModules() where module is SwitchLinear {
            let key = "\(path).weight"
            guard let found = tensorsByTarget[key],
                  found.tensor.dims.count == 3 else {
                throw .inferenceError("expert streaming gguf: missing 3D expert tensor for \(key)")
            }
            let t = found.tensor
            let experts = t.dims[2]
            let outDim = t.dims[1]
            let (be, bb) = t.type.block
            let rowBytes = (t.rowLength / be) * bb
            let expertBytes = outDim * rowBytes
            let totalOffset = Int64(t.offset)
            let weightTensor = ExpertTensor(
                file: found.fileIndex,
                offset: totalOffset,
                expertBytes: expertBytes,
                shape: [outDim, rowBytes],
                dtype: .uint8
            )
            var layoutEntry = ExpertLayout(path: path, numExperts: experts, weight: weightTensor)
            layoutEntry.ggmlType = t.type
            layouts.append(layoutEntry)
        }
    }
}
