import Testing
import Foundation
import ArgumentParser
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltCloud
@testable import BasaltServer
@testable import BasaltUI
@testable import BasaltCLI

@Suite("CLI Command Parsing")
struct CLITests {

    @Test("ServeCommand default values")
    func testServeDefaults() throws {
        let cmd = try ServeCommand.parse([])
        #expect(cmd.port == nil)
        #expect(cmd.host == nil)
        let network = try ServeCommand.resolveNetwork(NetworkSettings.Flags(port: cmd.port, host: cmd.host, apiKey: cmd.apiKey), configFile: nil)
        #expect(network.port == 8080)
        #expect(network.host == "127.0.0.1")
        #expect(cmd.maxTokens == 65536)
        #expect(cmd.mcp == false)
        #expect(cmd.rest == false)
    }

    @Test("ServeCommand custom flags")
    func testServeCustom() throws {
        let cmd = try ServeCommand.parse([
            "--port", "9090",
            "--host", "0.0.0.0",
            "--mcp",
            "--max-tokens", "1024"
        ])
        #expect(cmd.port == 9090)
        #expect(cmd.host == "0.0.0.0")
        #expect(cmd.mcp == true)
        #expect(cmd.maxTokens == 1024)
    }

    @Test("--kv-bits takes auto, a bit width or k8v4, on serve and on models check")
    func kvBitsSetting() throws {
        #expect(try ServeCommand.parse([]).kvBits == nil)
        #expect(try ServeCommand.parse(["--kv-bits", "auto"]).kvBits == .auto)
        #expect(try ServeCommand.parse(["--kv-bits", "8"]).kvBits == .fixed(.q8))
        #expect(try ServeCommand.parse(["--kv-bits", "k8v4", "--kv-zones"]).kvBits == .fixed(.k8v4))
        #expect(try CheckSubcommand.parse(["m", "--kv-bits", "k8v4", "--kv-zones"]).kvBits == .fixed(.k8v4))
        #expect(try ServeCommand.parse(["--kv-bits", "k8v4h", "--kv-zones"]).kvBits == .fixed(.k8v4h))
        #expect(KVPrecision.k8v4h.rotatesValues && !KVPrecision.k8v4.rotatesValues)
        #expect(try CheckSubcommand.parse(["m", "--kv-bits", "auto"]).kvBits == .auto)
        for invalid in ["fp8", "k9v4", "k4v8", "k8v4H", "8h", "0", "7", "16"] {
            #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--kv-bits", invalid]) }
        }
        #expect(KVBitsSetting.auto.fixedPrecision == nil)
        #expect(KVBitsSetting.auto.budgetPrecision == .q4)
        #expect(KVBitsSetting.fixed(.q8).fixedPrecision == .q8)
        #expect(KVBitsSetting.fixed(.k8v4).budgetPrecision == .k8v4)
        #expect(KVPrecision.k8v4.uniform == .q8)
    }

    @Test("--kv-bits gaugerope parses on serve and models check as the experimental GaugeRoPE format and refuses --kv-zones (#647)")
    func kvBitsGaugeRoPE() throws {
        #expect(try ServeCommand.parse(["--kv-bits", "gaugerope"]).kvBits == .fixed(.gaugeRoPE))
        #expect(try CheckSubcommand.parse(["m", "--kv-bits", "gaugerope"]).kvBits == .fixed(.gaugeRoPE))
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--kv-bits", "gaugerope", "--kv-zones"]) }
        #expect(KVPrecision(argument: "gaugerope")?.isGaugeRoPE == true)
        #expect(KVPrecision.gaugeRoPE.description == "gaugerope")
        #expect(!KVPrecision.gaugeRoPE.isUniformAffine && !KVPrecision.q4.isGaugeRoPE)
        #expect(KVPrecision.flagConflict(kvBitsSet: true, fixed: .gaugeRoPE, zones: false) == nil)
    }

    @Test("--experimental-kv-shared-row parses, takes uniform --kv-bits and auto, and refuses other KV formats, --quest-top-k, --attention-backend and --kv-head-split (#645, #938)")
    func kvSharedRowFlag() throws {
        #expect(try ServeCommand.parse(["--experimental-kv-shared-row"]).experimental.kvSharedRow)
        for bits in ["4", "8", "auto"] {
            #expect(try ServeCommand.parse(["--experimental-kv-shared-row", "--kv-bits", bits]).kvCache.bits != nil)
        }
        for other in [["--kv-bits", "turbo4"], ["--kv-bits", "gaugerope"], ["--quest-top-k", "8"], ["--attention-backend", "sagemx"], ["--kv-head-split", "0.5"]] {
            #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--experimental-kv-shared-row"] + other) }
        }
    }

    @Test("--experimental-kv-unrotated-key parses and refuses --kv-bits, --experimental-kv-shared-row and --kv-head-split (#938)")
    func kvUnrotatedKeyFlag() throws {
        #expect(try ServeCommand.parse(["--experimental-kv-unrotated-key"]).experimental.kvUnrotatedKey)
        for other in [["--kv-bits", "4"], ["--kv-bits", "auto"], ["--experimental-kv-shared-row"], ["--kv-head-split", "0.5"]] {
            #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--experimental-kv-unrotated-key"] + other) }
        }
    }

    @Test("--experimental-ple-on-disk defaults to false and parses on serve and models check (#940)")
    func pleOnDiskFlagOnServeAndModelsCheck() throws {
        #expect(try ServeCommand.parse([]).experimental.pleOnDisk == false)
        #expect(try ServeCommand.parse(["--experimental-ple-on-disk"]).experimental.pleOnDisk)
        #expect(try CheckSubcommand.parse(["m"]).pleOnDisk == false)
        #expect(try CheckSubcommand.parse(["m", "--experimental-ple-on-disk"]).pleOnDisk)
    }

    @Test("--kv-zones is off by default, parses on serve and models check, and needs --kv-bits; --kv-bits k8v4 needs --kv-zones")
    func kvZonesFlag() throws {
        #expect(try ServeCommand.parse([]).kvZones == false)
        #expect(try ServeCommand.parse(["--kv-bits", "4", "--kv-zones"]).kvZones)
        #expect(try ServeCommand.parse(["--kv-bits", "auto", "--kv-zones"]).kvZones)
        #expect(try CheckSubcommand.parse(["m", "--kv-bits", "8", "--kv-zones"]).kvZones)
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--kv-zones"]) }
        #expect(throws: (any Error).self) { _ = try CheckSubcommand.parse(["m", "--kv-zones"]) }
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--kv-bits", "k8v4"]) }
        #expect(throws: (any Error).self) { _ = try CheckSubcommand.parse(["m", "--kv-bits", "k8v4"]) }
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--kv-bits", "k8v4h"]) }
        #expect(KVPrecision.accepted == "2, 3, 4, 5, 6, 8, k8v4, k8v4h, turbo3, turbo4, turbo8v4, polar4, kvarn, kvarn-qjl, gaugerope")
        #expect(KVPrecision.flagConflict(kvBitsSet: false, fixed: nil, zones: true) != nil)
        #expect(KVPrecision.flagConflict(kvBitsSet: true, fixed: .k8v4h, zones: false) != nil)
        #expect(KVPrecision.flagConflict(kvBitsSet: true, fixed: .k8v4, zones: true) == nil)
        #expect(KVPrecision.flagConflict(kvBitsSet: true, fixed: nil, zones: true) == nil)
        #expect(KVPrecision.flagConflict(kvBitsSet: true, fixed: .q4, zones: false) == nil)
        #expect(KVBitsSetting.zones(true) == .standard)
        #expect(KVBitsSetting.zones(false) == nil)
    }

    @Test("--kv-evict takes a fraction of the zoned middle on serve and models check, needs --kv-zones and stays within 0...0.9")
    func kvEvictFlag() throws {
        #expect(try ServeCommand.parse([]).kvEvict == nil)
        #expect(try ServeCommand.parse(["--kv-bits", "k8v4", "--kv-zones", "--kv-evict", "0.5"]).kvEvict == 0.5)
        #expect(try CheckSubcommand.parse(["m", "--kv-bits", "8", "--kv-zones", "--kv-evict", "0.25"]).kvEvict == 0.25)
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--kv-bits", "8", "--kv-evict", "0.5"]) }
        #expect(throws: (any Error).self) { _ = try CheckSubcommand.parse(["m", "--kv-bits", "8", "--kv-evict", "0.5"]) }
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--kv-bits", "8", "--kv-zones", "--kv-evict", "0.95"]) }
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--kv-bits", "8", "--kv-zones", "--kv-evict", "-0.1"]) }
        #expect(throws: (any Error).self) { _ = try ServeCommand.parse(["--kv-bits", "8", "--kv-zones", "--kv-evict", "nan"]) }
        #expect(KVBitsSetting.zones(true, evicting: 0.5) == KVZones.standard.evicting(0.5))
        #expect(KVBitsSetting.zones(true, evicting: 0.5)?.evictedMiddleFraction == 0.5)
        #expect(KVBitsSetting.zones(false, evicting: 0.5) == nil)
        #expect(KVBitsSetting.evictionSizing(0.25)?.hasPrefix("budget sized with 25% of each full-attention layer's quantized middle evicted") == true)
        #expect(KVBitsSetting.evictionSizing(0) == nil)
        #expect(KVBitsSetting.evictionSizing(nil) == nil)
    }

    @Test("ServeCommand model options")
    func testServeModel() throws {
        let cmd = try ServeCommand.parse(["--model", "google/gemma-7b"])
        #expect(cmd.model == "google/gemma-7b")
        #expect(cmd.modelPath == nil)
        
        let cmd2 = try ServeCommand.parse(["--model-path", "/tmp/model"])
        #expect(cmd2.modelPath == "/tmp/model")
    }
}
