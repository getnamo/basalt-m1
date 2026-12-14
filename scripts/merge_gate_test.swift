#!/usr/bin/env swift
import Foundation

let gate = URL(fileURLWithPath: CommandLine.arguments[0])
    .deletingLastPathComponent()
    .appendingPathComponent("merge_gate.swift").path

func run(_ arguments: [String]) throws -> (status: Int32, output: String) {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    process.arguments = ["swift", gate] + arguments
    let pipe = Pipe()
    process.standardOutput = pipe
    process.standardError = pipe
    try process.run()
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    return (process.terminationStatus, String(decoding: data, as: UTF8.self))
}

var failed = 0
func expect(_ label: String, _ condition: Bool, _ detail: String = "") {
    if !condition {
        failed += 1
        print("FAIL \(label)\n\(detail)")
    }
}

do {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("merge-gate-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let fake = root.appendingPathComponent("basalt")
    try "#!/bin/sh\necho 'scanning'\necho '{\"intact\":false,\"errors\":[\"missing model-00002.safetensors\"]}'\nexit 1\n"
        .write(to: fake, atomically: true, encoding: .utf8)
    chmod(fake.path, 0o755)
    let logPath = root.appendingPathComponent("gate.log").path

    let noModel = try run(["--binary", fake.path])
    expect("missing --model prints usage and exits 2", noModel.status == 2 && noModel.output.contains("Usage"), noModel.output)

    let badLabel = try run(["--model", "org/broken", "--label", "a/b"])
    expect("a label with a slash is refused", badLabel.status == 2, badLabel.output)

    let broken = try run(["--model", "org/broken", "--binary", fake.path, "--label", "t", "--log", logPath,
                          "--out", root.appendingPathComponent("out").path])
    let text = (try? String(contentsOfFile: logPath, encoding: .utf8)) ?? ""
    expect("a model that is not intact exits 1", broken.status == 1, broken.output)
    expect("the not-intact failure is logged per step", text.contains(" org/broken t FAIL inspect not intact"), text)
    expect("the header line is written", text.contains(" org/broken t header commit="), text)
    expect("the GPU lock is never taken for a broken model", !text.contains(" t lock "), text)
    expect("the run ends with a done line", text.contains(" t done failures=1"), text)
}

print(failed == 0 ? "merge_gate: 7 cases pass" : "merge_gate: \(failed) case(s) failed")
exit(failed == 0 ? 0 : 1)
