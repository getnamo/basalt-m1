import Foundation

public enum VideoArchitectureFamily: String, Sendable, Codable, Equatable, CaseIterable {
    case ltx25AV = "ltx_2_5_av"
    case kandinskyCrossDiT = "kandinsky_cross_dit"
    case moeVideoDiT = "moe_video_dit"
    case viduS3 = "vidu_s3"
}

public enum VideoExecutionStrategy24GB: String, Sendable, Codable, Equatable {
    case resident4Bit = "resident_4bit"
    case expertStreamingSSD = "expert_streaming_ssd"
    case cascadeLiteToCloudPro = "cascade_lite_to_cloud_pro"
}

public struct VideoModelDescriptor: Sendable, Codable, Equatable {
    public var id: String
    public var family: VideoArchitectureFamily
    public var licenseName: String
    public var activeBillionParams: Double
    public var totalBillionParams: Double
    public var supportsJointAudio: Bool
    public var supportsExpertStreaming: Bool
    public var defaultSteps: Int
    public var defaultFrames: Int
    public var defaultGuidanceScale: Double
    public var defaultFPS: Int
    public var strategy24GB: VideoExecutionStrategy24GB

    public var identifier: String {
        get { id }
        set { id = newValue }
    }

    public var supportsAudio: Bool {
        get { supportsJointAudio }
        set { supportsJointAudio = newValue }
    }

    public var isUnsupportedForExecution: Bool {
        family == .viduS3
    }

    public var unsupportedExecutionReason: String? {
        family == .viduS3 ? ViduS3Scope.unsupportedReason(identifier: id) : nil
    }

    public init(
        id: String,
        family: VideoArchitectureFamily,
        licenseName: String,
        activeBillionParams: Double,
        totalBillionParams: Double? = nil
    ) {
        self.id = id
        self.family = family
        self.licenseName = licenseName
        self.activeBillionParams = activeBillionParams
        self.totalBillionParams = totalBillionParams ?? activeBillionParams
        self.supportsJointAudio = true
        self.supportsExpertStreaming = false
        self.defaultSteps = 8
        self.defaultFrames = 25
        self.defaultGuidanceScale = 1.0
        self.defaultFPS = 24
        self.strategy24GB = .resident4Bit
    }

    public init(
        identifier: String,
        defaultSteps: Int = 20,
        defaultFrames: Int = 25,
        defaultFPS: Int = 24,
        supportsAudio: Bool = true
    ) {
        var detected = Self.detect(identifier: identifier)
        detected.defaultSteps = defaultSteps
        detected.defaultFrames = defaultFrames
        detected.defaultFPS = defaultFPS
        detected.supportsJointAudio = supportsAudio
        self = detected
    }
}

extension VideoModelDescriptor {
    public static func ltx25Distilled(id: String = "Lightricks/LTX-2.5-22B-Distilled") -> VideoModelDescriptor {
        var d = VideoModelDescriptor(
            id: id,
            family: .ltx25AV,
            licenseName: "LTX Open",
            activeBillionParams: 22.0
        )
        d.supportsJointAudio = true
        d.defaultSteps = 8
        d.defaultGuidanceScale = 1.0
        d.strategy24GB = .resident4Bit
        return d
    }

    public static func ltx25Dev(id: String = "Lightricks/LTX-2.5") -> VideoModelDescriptor {
        var d = VideoModelDescriptor(
            id: id,
            family: .ltx25AV,
            licenseName: "LTX Open",
            activeBillionParams: 22.0
        )
        d.supportsJointAudio = true
        d.defaultSteps = 40
        d.defaultGuidanceScale = 4.0
        d.strategy24GB = .resident4Bit
        return d
    }

    public static func viduS3Scope(
        id: String = "GensPI/Vidu-S3",
        variant: ViduS3Variant = .avatarMini
    ) -> VideoModelDescriptor {
        let isPro = variant == .avatarPro || variant == .editingPro
        var d = VideoModelDescriptor(
            id: id,
            family: .viduS3,
            licenseName: "Vidu S3 Community",
            activeBillionParams: isPro ? 14.0 : 19.2,
            totalBillionParams: isPro ? 112.0 : 19.2
        )
        d.supportsJointAudio = variant == .avatarMini || variant == .avatarPro
        d.supportsExpertStreaming = isPro
        d.defaultSteps = 4
        d.defaultGuidanceScale = 1.0
        d.strategy24GB = isPro ? .expertStreamingSSD : .resident4Bit
        return d
    }

    public static func kandinsky60Lite3B(id: String = "ai-forever/Kandinsky-6.0-3B-Lite") -> VideoModelDescriptor {
        var d = VideoModelDescriptor(
            id: id,
            family: .kandinskyCrossDiT,
            licenseName: "MIT",
            activeBillionParams: 3.0
        )
        d.supportsJointAudio = true
        d.defaultSteps = 12
        d.defaultGuidanceScale = 3.5
        d.strategy24GB = .resident4Bit
        return d
    }

    public static func kandinsky60Pro29B(id: String = "ai-forever/Kandinsky-6.0-29B-Pro") -> VideoModelDescriptor {
        var d = VideoModelDescriptor(
            id: id,
            family: .kandinskyCrossDiT,
            licenseName: "MIT",
            activeBillionParams: 29.0
        )
        d.supportsJointAudio = true
        d.defaultSteps = 20
        d.defaultGuidanceScale = 4.0
        d.strategy24GB = .cascadeLiteToCloudPro
        return d
    }

    public static func lingBotVideo30BA3B(id: String = "inclusionAI/LingBot-Video-30B-A3B") -> VideoModelDescriptor {
        var d = VideoModelDescriptor(
            id: id,
            family: .moeVideoDiT,
            licenseName: "Apache-2.0",
            activeBillionParams: 3.0,
            totalBillionParams: 30.0
        )
        d.supportsJointAudio = true
        d.supportsExpertStreaming = true
        d.defaultSteps = 16
        d.defaultGuidanceScale = 3.0
        d.strategy24GB = .expertStreamingSSD
        return d
    }

    public static func wan22A14B(id: String = "Wan-Video/Wan2.2-A14B") -> VideoModelDescriptor {
        var d = VideoModelDescriptor(
            id: id,
            family: .moeVideoDiT,
            licenseName: "Apache-2.0",
            activeBillionParams: 14.0,
            totalBillionParams: 27.0
        )
        d.supportsJointAudio = false
        d.supportsExpertStreaming = true
        d.defaultSteps = 20
        d.defaultGuidanceScale = 3.5
        d.strategy24GB = .expertStreamingSSD
        return d
    }

    public static func detect(identifier: String, configJSON: [String: Any]? = nil) -> VideoModelDescriptor {
        if ViduS3Scope.isViduS3(identifier: identifier, configJSON: configJSON) {
            let variant = ViduS3Scope.detectVariant(identifier: identifier, configJSON: configJSON)
            return viduS3Scope(id: identifier, variant: variant)
        }
        let modelType = (configJSON?["model_type"] as? String)?.lowercased() ?? ""
        let cls = (configJSON?["_class_name"] as? String)?.lowercased() ?? ""
        let lower = "\(identifier.lowercased()) \(modelType) \(cls)"
        if lower.contains("kandinsky") {
            return (lower.contains("29b") || lower.contains("pro"))
                ? kandinsky60Pro29B(id: identifier)
                : kandinsky60Lite3B(id: identifier)
        }
        if lower.contains("lingbot") || lower.contains("moe_video") {
            return lingBotVideo30BA3B(id: identifier)
        }
        if lower.contains("wan") {
            return wan22A14B(id: identifier)
        }
        if isLTX25DevMarker(lower) {
            return ltx25Dev(id: identifier)
        }
        return ltx25Distilled(id: identifier)
    }

    private static func isLTX25DevMarker(_ lower: String) -> Bool {
        guard !lower.contains("distilled") else { return false }
        return lower.contains("dev")
            || lower.contains("ltx-2.5")
            || lower.contains("ltx_2_5")
            || lower.contains("ltx2.5")
    }

    public static func detect(identifier: String, modelType: String?) -> VideoModelDescriptor {
        detect(identifier: identifier, configJSON: modelType.map { ["model_type": $0] })
    }

    public static func selectKandinskyCascade(availableRAMBytes: Int64) -> VideoModelDescriptor {
        availableRAMBytes >= 42_000_000_000 ? kandinsky60Pro29B() : kandinsky60Lite3B()
    }
}
