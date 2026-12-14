#!/usr/bin/env swift
import Foundation

struct ScriptRunOutput {
    let status: Int32
    let stdout: String
    let stderr: String
}

let scriptPath = URL(fileURLWithPath: CommandLine.arguments[0])
    .deletingLastPathComponent()
    .appending(path: "hf_model_coverage.swift")
    .path

func runCoverage(_ arguments: [String]) throws -> ScriptRunOutput {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    process.arguments = ["swift", scriptPath] + arguments
    let outPipe = Pipe()
    let errPipe = Pipe()
    process.standardOutput = outPipe
    process.standardError = errPipe
    try process.run()
    let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
    let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    try outPipe.fileHandleForReading.close()
    try errPipe.fileHandleForReading.close()
    return ScriptRunOutput(
        status: process.terminationStatus,
        stdout: String(decoding: outData, as: UTF8.self),
        stderr: String(decoding: errData, as: UTF8.self)
    )
}

var failures = 0

func expect(_ condition: Bool, _ name: String, _ details: String = "") {
    if condition {
        print("ok   \(name)")
    } else {
        failures += 1
        print("FAIL \(name)\(details.isEmpty ? "" : ": \(details)")")
    }
}

func entryDict(id: String, downloads: Int, pipeline: String, modelType: String, sha: String) -> [String: Any] {
    [
        "id": id, "downloads": downloads, "likes": 100,
        "pipeline_tag": pipeline, "modality": pipeline, "model_type": modelType,
        "last_modified": "2026-12-10T10:00:00Z", "sha": sha,
        "tags": ["safetensors"], "readiness": ["status": "go"],
    ]
}

func writeFixtureSnapshot(to path: URL) throws {
    let payload: [String: Any] = [
        "author": "mlx-community",
        "generated_at": "2026-12-11T00:00:00Z",
        "schema_version": 1,
        "entries": [
            entryDict(id: "goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX", downloads: 5000, pipeline: "text-generation", modelType: "qwen4_moe", sha: "aaa111"),
            entryDict(id: "facebook/sam3", downloads: 9000, pipeline: "image-segmentation", modelType: "sam3", sha: "bbb222"),
            entryDict(id: "kandinskylab/Kandinsky-ImageSR-2.0", downloads: 3200, pipeline: "image-to-image", modelType: "kandinsky_image_sr_2", sha: "ccc333"),
            entryDict(id: "google/magenta-realtime-3", downloads: 2800, pipeline: "text-to-audio", modelType: "magenta_realtime_3", sha: "ddd444"),
            entryDict(id: "Lightricks/LTX-2.5", downloads: 4100, pipeline: "text-to-video", modelType: "ltx_2_5_av", sha: "eee555"),
            entryDict(id: "ideogram/Ideogram-4.6-dev", downloads: 3900, pipeline: "text-to-image", modelType: "ideogram_4_6", sha: "fff666"),
        ],
    ]
    let data = try JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: path)
}

func checkHelp() throws {
    let helpOut = try runCoverage(["--help"])
    let required = ["--incremental", "image-to-image", "image-segmentation", "text-to-audio", "text-to-video", "audio-text-to-text"]
    let hasAll = required.allSatisfy { helpOut.stdout.contains($0) }
    expect(helpOut.status == 0 && hasAll, "help prints incremental usage and multi-modality pipelines", helpOut.stdout + helpOut.stderr)
}

func checkOfflineSnapshots(in tempDir: URL) throws {
    let snapPath = tempDir.appending(path: "snapshot.json")
    let savedPath = tempDir.appending(path: "saved.json")
    try writeFixtureSnapshot(to: snapPath)

    let offlineJSON = try runCoverage([
        "--offline", "--snapshot", snapPath.path, "--save-snapshot", savedPath.path, "--json", "--top", "6",
    ])
    let decoded = (try? JSONSerialization.jsonObject(with: Data(offlineJSON.stdout.utf8)) as? [String: Any]) ?? [:]
    let jsonOK = offlineJSON.status == 0 && (decoded["total_entries"] as? Int) == 6
        && (decoded["top_go"] as? Int) == 6 && (decoded["diff_unchanged"] as? Int) == 6
        && FileManager.default.fileExists(atPath: savedPath.path)
    expect(jsonOK, "offline multi-modality snapshot report and re-save", offlineJSON.stdout + offlineJSON.stderr)

    let filtered = try runCoverage([
        "--offline", "--snapshot", snapPath.path, "--pipelines", "image-segmentation,image-to-image,text-to-audio", "--json",
    ])
    let filteredDecoded = (try? JSONSerialization.jsonObject(with: Data(filtered.stdout.utf8)) as? [String: Any]) ?? [:]
    expect(filtered.status == 0 && (filteredDecoded["total_entries"] as? Int) == 3, "pipelines filter honors new multi-modality tags", filtered.stdout)

    let textReport = try runCoverage(["--offline", "--snapshot", snapPath.path, "--top", "6"])
    let textTokens = ["image-segmentation=1(go:1", "image-to-image=1(go:1", "text-to-audio=1(go:1", "incremental diff:"]
    expect(textReport.status == 0 && textTokens.allSatisfy { textReport.stdout.contains($0) }, "text report prints new modality buckets and incremental diff", textReport.stdout)

    let missingSnap = try runCoverage(["--offline", "--snapshot", tempDir.appending(path: "missing.json").path])
    expect(missingSnap.status != 0, "offline mode fails cleanly when snapshot is missing")
}

func runTests() throws -> Int32 {
    try checkHelp()
    let tempDir = FileManager.default.temporaryDirectory.appending(path: "hf-coverage-test-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tempDir) }
    try checkOfflineSnapshots(in: tempDir)
    if failures > 0 {
        print("\(failures) failure(s)")
        return 1
    }
    print("All hf_model_coverage tests passed.")
    return 0
}

exit(try runTests())
