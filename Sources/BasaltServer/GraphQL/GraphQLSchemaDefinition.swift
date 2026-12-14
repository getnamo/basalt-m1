import Foundation
import GraphQL
import BasaltCore

struct GraphQLRuntimeContext: Sendable {
    let applyCompose: @Sendable (ComposeApply) async throws(BasaltError) -> ComposeDiff
    let runPipeline: @Sendable (String, String?, String?) async throws(BasaltError) -> ComposeRunReceipt
}

enum GraphQLSchemaDefinition {
    static let sdl = """
    schema {
      query: Query
      mutation: Mutation
    }

    type Query {
      schemaVersion: Int!
      telemetry: Telemetry!
      model: ModelFacts!
      compose: Compose
    }

    type Mutation {
      composeApply(yaml: String!, base: String): ComposeDiffResult!
      runPipeline(graph: String = "default", text: String, task: String): Run!
    }

    type ComposeDiffResult {
      added: [String!]!
      removed: [String!]!
      reloaded: [String!]!
      kept: [String!]!
      pipelines: [String!]!
      lines: [String!]!
      restart: String
      refusal: String
    }

    type Telemetry {
      timestamp: String!
      totals: Totals!
      slo: ServingSLO
      cache: CacheTelemetry
      experts: ExpertTelemetry
      stateHealth: StateHealth
      reasoning: Reasoning
      memory: MemoryTelemetry
      health: Health
      umaOracle: UMAOracle
      windows(seconds: [Int!]): [Window!]!
    }

    type Totals {
      requests: Int!
      tokens: Int!
      activeRequests: Int!
      gpuActiveBytes: Float!
      tokensPerSecond: Float!
      ttftSeconds: Float!
    }

    type Window {
      seconds: Int!
      requests: Int!
      ttftP50: Float
      ttftP95: Float
      tpsP50: Float
      tpsP95: Float
      cacheHitRatio: Float
    }

    type ServingSLO {
      sampleCount: Int!
      itlSampleCount: Int!
      ttftP50Seconds: Float!
      ttftP95Seconds: Float!
      ttftP99Seconds: Float!
      itlP50Seconds: Float!
      itlP95Seconds: Float!
      itlP99Seconds: Float!
      tpotMeanSeconds: Float!
      prefillTokensPerSecond: Float!
      decodeTokensPerSecond: Float!
      queueWaitP50Seconds: Float!
      queueWaitP95Seconds: Float!
      achievedMemoryBandwidthGBps: Float!
      peakMemoryBandwidthGBps: Float!
      memoryBandwidthUtilization: Float!
      bandwidthAbovePeakRequests: Int!
      regime: String!
    }

    type CacheTelemetry {
      hits: Int!
      misses: Int!
      evictions: Int!
      cachedEntries: Int!
      cachedTokens: Int!
      cachedBytes: Float!
      hitRatio: Float
      retokenizedPrefixMismatches: Int
      tiered: TieredKVMetrics
      sharedALoRA: SharedALoRACacheMetrics
    }

    type TieredKVMetrics {
      l0Hits: Int!
      l1Hits: Int!
      l2Hits: Int!
      misses: Int!
      demotions: Int!
      evictions: Int!
      l0Bytes: Float!
      l1Bytes: Float!
      l2Bytes: Float!
      zeroCopyPromotions: Int!
      hitRate: Float!
    }

    type SharedALoRACacheMetrics {
      hits: Int!
      misses: Int!
      sharedEntries: Int!
      sharedBytes: Float!
      perTenantSavedBytes: Float!
      evictions: Int!
      rejectedMismatches: Int!
    }

    type ExpertTelemetry {
      cache: ExpertCacheStats!
      capacityBytes: Float!
      layers: [ExpertLayerRouting!]!
      placement: ExpertPlacementStats
    }

    type ExpertCacheStats {
      hits: Int!
      misses: Int!
      evictions: Int!
      warmed: Int!
      prefetched: Int!
      prefetchHits: Int!
      bytesRead: Float!
      hitRate: Float!
      prefetchHitRate: Float!
    }

    type ExpertLayerRouting {
      layer: Int!
      routed: Int!
      distinct: Int!
      top: [ExpertCount!]!
      topShare: Float!
      loadBalance: MoELoadBalanceMetrics
    }

    type ExpertCount {
      expert: Int!
      count: Int!
    }

    type MoELoadBalanceMetrics {
      expertCount: Int!
      totalDispatches: Int!
      routerEntropy: Float!
      normalizedRouterEntropy: Float!
      cvSquared: Float!
      gini: Float!
      maxToMeanRatio: Float!
      deadExpertCount: Int!
      deadExpertFraction: Float!
      collapseAlert: Boolean!
    }

    type ExpertPlacementStats {
      steps: Int!
      swaps: Int!
      swapsPerStep: Float!
      hitRate: Float!
      profileLoaded: Boolean!
      profileWarmed: Int!
      profileSaved: Boolean!
    }

    type StateHealth {
      layerCount: Int!
      recurrentLayerCount: Int!
      maxFrobeniusNorm: Float!
      maxAbsEntry: Float!
      totalNonFiniteCount: Int!
      saturatedLayerCount: Int!
      meanBetaGuardRate: Float
      layers: [LayerStateHealth!]!
    }

    type LayerStateHealth {
      layerIndex: Int!
      cacheKind: String!
      stateTensorCount: Int!
      frobeniusNorm: Float!
      maxAbsEntry: Float!
      relativeGrowthVsBaseline: Float
      nonFiniteCount: Int!
      saturated: Boolean!
      betaGuardTriggerRate: Float
    }

    type Reasoning {
      sampleCount: Int!
      thinkingToAnswerRatio: Float
      meanNGramLoopRate: Float!
      budgetTruncationRate: Float!
      meanPostThinkEntropyDrop: Float
      totalThinkingTokens: Int!
      totalAnswerTokens: Int!
    }

    type MemoryTelemetry {
      pressure: String!
      availableBytes: Float!
      step: Int!
      limits: MemoryLimits
      refusedAdmissions: Int!
    }

    type MemoryLimits {
      cacheLimitBytes: Float
      promptCacheBudgetBytes: Float!
      promptCacheBytes: Float!
      promptCacheEvictions: Int!
    }

    type Health {
      degenerateOutputs: [KeyIntEntry!]!
      canary: CanaryTelemetry
      belnap: BelnapDistribution!
    }

    type KeyIntEntry {
      key: String!
      value: Int!
    }

    type CanaryTelemetry {
      passed: Int!
      failed: Int!
      lastPassed: Boolean
      lastRun: String
    }

    type BelnapDistribution {
      neither: Int!
      trueCount: Int!
      falseCount: Int!
      both: Int!
    }

    type ModelFacts {
      id: String!
      loaded: Boolean!
      ramMB: Int!
      chip: String!
      totalRAMGB: Int!
    }

    type Compose {
      name: String!
      pipelines: [String!]!
      spentToday: Float!
      models: [ComposeModel!]!
      graphs: [Graph!]!
      runs(graph: String, last: Int = 20): [Run!]!
      searches(last: Int = 5): [SearchRun!]!
      pilotWave: PilotWaveSummary
    }
    type PilotWaveSummary {
      enabled: Boolean!
      baseWidth: Int!
      width: Int!
      widthMultiplier: Float!
      totalSteps: Int!
      trunkCount: Int!
      branchCount: Int!
      lawaWindowSize: Int!
      currentStep: Int!
      activePhase: String!
    }

    type ComposeModel {
      name: String!
      source: String!
      keep: String!
      state: String!
      lastUsed: String
      idleUnload: Int
      spentToday: Float
      limit: Float
      refusal: String
    }

    type Graph {
      name: String!
      steps: [Step!]!
      edges: [Edge!]!
      output: String!
    }

    type Step {
      id: String!
      type: String!
      model: String
      tool: String
      out: String!
    }

    type Edge {
      from: String!
      to: String!
    }

    type Run {
      id: ID!
      graph: String!
      startedAt: String!
      ms: Int!
      status: String!
      steps: [StepReceipt!]!
    }

    type StepReceipt {
      step: String!
      status: String!
      model: String
      ms: Int!
      tokens: Int!
      cost: Float
      attempt: Int!
      error: String
    }

    type SearchRun {
      id: ID!
      graph: String!
      status: String!
      createdAt: String
      entries: [LedgerEntry!]!
    }

    type LedgerEntry {
      candidateId: String!
      score: Float
      admitted: Boolean!
      reasons: [String!]!
    }
    \(umaOracleSDL)
    """
}

extension GraphQLSchemaDefinition {
    static func makeSchema() throws -> GraphQLSchema {
        let schema = try buildSchema(source: sdl)
        try attachTelemetryResolvers(on: schema)
        try attachComposeResolvers(on: schema)
        try attachMutationResolvers(on: schema)
        return schema
    }

    private static func attachTelemetryResolvers(on schema: GraphQLSchema) throws {
        guard let telemetry = schema.getType(name: "Telemetry") as? GraphQLObjectType else { return }
        let fields = try telemetry.fields()
        fields["windows"]?.resolve = { source, args, _, _ in
            guard let map = source as? [String: any Sendable],
                  let all = map["windows"] as? [any Sendable] else {
                return [any Sendable]()
            }
            guard case .array(let wanted) = args["seconds"] else { return all }
            guard wanted.count <= GraphQLQueryLimits.maxListArgument else {
                throw BasaltError.invalidRequestStructure(details: "GraphQL list argument 'seconds' exceeds cap of \(GraphQLQueryLimits.maxListArgument)")
            }
            let allowed = Set(wanted.compactMap(\.int))
            return all.filter { item in
                guard let dict = item as? [String: any Sendable], let sec = dict["seconds"] as? Int else { return false }
                return allowed.contains(sec)
            }
        }
        let updated = fields
        telemetry.fields = { updated }
    }

    private static func attachComposeResolvers(on schema: GraphQLSchema) throws {
        guard let compose = schema.getType(name: "Compose") as? GraphQLObjectType else { return }
        let fields = try compose.fields()
        fields["runs"]?.resolve = { source, args, _, _ in
            guard let map = source as? [String: any Sendable],
                  let all = map["runs"] as? [any Sendable] else {
                return [any Sendable]()
            }
            let graphFilter = args["graph"].string
            let last = args["last"].int ?? 20
            guard (0...GraphQLQueryLimits.maxListArgument).contains(last) else {
                throw BasaltError.invalidRequestStructure(details: "GraphQL 'last' argument must be between 0 and \(GraphQLQueryLimits.maxListArgument)")
            }
            let filtered = all.filter { item in
                guard let graphFilter else { return true }
                return (item as? [String: any Sendable])?["graph"] as? String == graphFilter
            }
            return Array(filtered.suffix(last))
        }
        fields["searches"]?.resolve = { source, args, _, _ in
            guard let map = source as? [String: any Sendable],
                  let all = map["searches"] as? [any Sendable] else {
                return [any Sendable]()
            }
            let last = args["last"].int ?? 5
            guard (0...GraphQLQueryLimits.maxListArgument).contains(last) else {
                throw BasaltError.invalidRequestStructure(details: "GraphQL 'last' argument must be between 0 and \(GraphQLQueryLimits.maxListArgument)")
            }
            return Array(all.suffix(last))
        }
        let updated = fields
        compose.fields = { updated }
    }

    private static func attachMutationResolvers(on schema: GraphQLSchema) throws {
        guard let mutation = schema.getType(name: "Mutation") as? GraphQLObjectType else { return }
        let fields = try mutation.fields()
        fields["composeApply"]?.resolve = { _, args, context, _ in
            guard let runtime = context as? GraphQLRuntimeContext else {
                throw BasaltError.invalidRequestStructure(details: "GraphQL runtime context missing")
            }
            guard let yaml = args["yaml"].string else {
                throw BasaltError.invalidRequestStructure(details: "composeApply requires yaml")
            }
            let diff = try await runtime.applyCompose(ComposeApply(yaml: yaml, base: args["base"].string))
            return GraphQLReadModelProjection.projectDiff(diff)
        }
        fields["runPipeline"]?.resolve = { _, args, context, _ in
            guard let runtime = context as? GraphQLRuntimeContext else {
                throw BasaltError.invalidRequestStructure(details: "GraphQL runtime context missing")
            }
            let graph = args["graph"].string ?? ComposeSpec.defaultPipeline
            let receipt = try await runtime.runPipeline(graph, args["text"].string, args["task"].string)
            return GraphQLReadModelProjection.projectRun(receipt)
        }
        let updated = fields
        mutation.fields = { updated }
    }
}
