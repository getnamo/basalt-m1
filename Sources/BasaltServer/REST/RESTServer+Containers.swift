import Foundation
import Hummingbird

extension RESTServer {
    package func withContainerOperations(_ operations: ContainerOperations) -> RESTServer {
        var server = self
        server.containerOps = operations
        return server
    }

    func addNativeSubcontrollers(to v1: RouterGroup<BasicRequestContext>, readModel: ReadModelSource? = nil) {
        ModelsConvertController(operations: modelHub).add(to: v1)
        ModelsComposeController(operations: modelHub).add(to: v1)
        ModelsRubricController().add(to: v1)
        ContainersController(operations: containerOps).add(to: v1)
        XrayTokensController(orchestrator: orchestrator).add(to: v1)
        XrayController(
            orchestrator: orchestrator,
            researchTools: researchTools,
            toolFilter: toolFilter,
            readModel: readModel,
            allowedHeadRoots: SARMHeadPathPolicy.defaultAllowedRoots(),
            embeddings: embeddings
        ).add(to: v1)
        AdditiveController1203(
            researchTools: researchTools,
            toolFilter: toolFilter
        ).add(to: v1)
        AdditiveNeuralController1204(
            researchTools: researchTools,
            toolFilter: toolFilter
        ).add(to: v1)
        TrainingValuationController(
            orchestrator: orchestrator,
            researchTools: researchTools,
            toolFilter: toolFilter
        ).add(to: v1)
    }

    func addModelSubcontrollers(to oai: RouterGroup<BasicRequestContext>, readModel: ReadModelSource? = nil) {
        ModelsConvertController(operations: modelHub).add(to: oai)
        ModelsComposeController(operations: modelHub).add(to: oai)
        ModelsRubricController().add(to: oai)
        ModelsHubController(orchestrator: orchestrator, operations: modelHub).add(to: oai)
        ContainersController(operations: containerOps).add(to: oai)
        MCPApprovalsController(approvals: hitlApprovals, clock: hitlClock).add(to: oai)
        XrayController(
            orchestrator: orchestrator,
            researchTools: researchTools,
            toolFilter: toolFilter,
            readModel: readModel,
            allowedHeadRoots: SARMHeadPathPolicy.defaultAllowedRoots(),
            embeddings: embeddings
        ).add(to: oai)
        AdditiveController1203(
            researchTools: researchTools,
            toolFilter: toolFilter
        ).add(to: oai)
        AdditiveNeuralController1204(
            researchTools: researchTools,
            toolFilter: toolFilter
        ).add(to: oai)
        TrainingValuationController(
            orchestrator: orchestrator,
            researchTools: researchTools,
            toolFilter: toolFilter
        ).add(to: oai)
    }
}
