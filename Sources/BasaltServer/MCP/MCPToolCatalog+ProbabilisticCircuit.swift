import BasaltCore
import Foundation

extension MCPToolCatalog {
    static var circuitInferDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: "circuit_infer",
            description: "Experiment: Exact (Causal) Probabilistic Circuit inference (eval, marginal, conditional, MPE, and Pearl truncated-factorization do-interventions) over categorical, Gaussian, geometric, product, sum, and Monarch sum layers. Validates DAG acyclicity, smoothness, decomposability, causal DAG acyclicity, and duplicate-key rejection (2 MiB payload cap). Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "circuit": [
                    "type": "object",
                    "description": "ProbabilisticCircuitSpec object ({variables, nodes, root, causal?})",
                ],
                "circuitJSON": [
                    "type": "string",
                    "description": "Alternative raw JSON string encoding a ProbabilisticCircuitSpec (enforces duplicate-key rejection)",
                ],
                "operation": [
                    "type": "string",
                    "enum": CircuitInferOperation.allCases.map(\.rawValue),
                    "description": "Inference operation: eval, marginal, conditional, mpe, or intervene (default marginal)",
                ],
                "evidence": [
                    "type": "object",
                    "description": "Map of variable ID to CircuitValue ({kind: discrete|continuous, value} or bare number)",
                ],
                "query": [
                    "type": "object",
                    "description": "Query variable assignment map for conditional or intervene operations",
                ],
                "interventions": [
                    "type": "object",
                    "description": "Pearl do(X_I = x_I) intervention assignment map for intervene operations",
                ],
            ])
        )
    }

    static var klDecomposeDescriptor: MCPToolDescriptor {
        MCPToolDescriptor(
            name: "kl_decompose",
            description: "Experiment: Additive EBM KL-divergence mode decomposition (orders 0..3 via log-space IPF m-projection, exact telescoping & Pythagorean gains/residuals, and next-mode interaction selection) or live-model concept co-occurrence distillation when prompts and concepts are supplied. Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "requestJSON": [
                    "type": "string",
                    "description": "Optional raw JSON string encoding an AdditiveKLDecompositionRequest (enforces duplicate-key rejection)",
                ],
                "variables": [
                    "type": "array",
                    "description": "Discrete variables [{id, cardinality, labels?}] (up to 12 variables, <= 4096 total states)",
                    "items": ["type": "object"],
                ],
                "factors": [
                    "type": "array",
                    "description": "Additive energy factors [{scope: [varIdx], energies: [Double]}]",
                    "items": ["type": "object"],
                ],
                "targetProbabilities": [
                    "type": "array",
                    "description": "Optional exact target probability table over all states in row-major order",
                    "items": ["type": "number"],
                ],
                "targetLogProbabilities": [
                    "type": "array",
                    "description": "Optional exact target log-probability table over all states in row-major order",
                    "items": ["type": "number"],
                ],
                "maxOrder": [
                    "type": "integer",
                    "minimum": 1,
                    "maximum": AdditiveKLLimits.maxKLOrder,
                    "description": "Maximum interaction order to project (1..3, default 3)",
                ],
                "topCandidateCount": [
                    "type": "integer",
                    "minimum": 1,
                    "maximum": AdditiveKLLimits.maxCandidateModes,
                    "description": "Maximum next-mode interaction candidates to return (1..256, default 16)",
                ],
                "ipfIterations": [
                    "type": "integer",
                    "minimum": 1,
                    "maximum": AdditiveKLLimits.maxIPFIterations,
                    "description": "Maximum IPF iterations per order (default 200)",
                ],
                "ipfTolerance": [
                    "type": "number",
                    "description": "IPF marginal convergence tolerance (default 1e-12)",
                ],
                "prompts": [
                    "type": "array",
                    "items": ["type": "string"],
                    "description": "Live-model distillation prompts (triggers ModelLab concept co-occurrence distillation)",
                ],
                "concepts": [
                    "type": "array",
                    "items": ["type": "object"],
                    "description": "Concept probes [{id, positiveTokens?, negativeTokens?, positiveTokenIDs?, negativeTokenIDs?}] for live-model distillation",
                ],
                "temperature": [
                    "type": "number",
                    "description": "Logit temperature for live-model concept distillation (default 1.0)",
                ],
                "smoothing": [
                    "type": "number",
                    "description": "Laplace smoothing for live-model joint distribution (default 1e-4)",
                ],
            ])
        )
    }
}
