import { describe, expect, it } from "@effect/vitest";
import type { LocalHostHardware } from "@t3tools/contracts";

import {
  engineBaseUrl,
  engineServerId,
  getLocalEngineAdapter,
  isEngineUpdateAvailable,
  LOCAL_ENGINE_ADAPTERS,
  LOCAL_ENGINE_NO_TELEMETRY_ENV,
  parseCudaComputeCapability,
  parseExtraArgs,
  parseHumanSizeToBytes,
  parseOllamaList,
  parseOllamaPs,
  parseVersionOutput,
  withNoTelemetryEnv,
} from "./LocalEngineAdapters.ts";

const appleSiliconHardware: LocalHostHardware = {
  platform: "darwin",
  arch: "arm64",
  cpuModel: "Apple M4 Max",
  cpuCores: 16,
  totalMemoryBytes: 128 * 1024 ** 3,
  freeMemoryBytes: 96 * 1024 ** 3,
  gpuName: "Apple M4 Max (Unified Memory)",
  gpuVendor: "apple",
  vramTotalBytes: 128 * 1024 ** 3,
  vramUsedBytes: 32 * 1024 ** 3,
  unifiedMemory: true,
};

const linuxBlackwellHardware: LocalHostHardware = {
  platform: "linux",
  arch: "x64",
  cpuCores: 32,
  totalMemoryBytes: 128 * 1024 ** 3,
  freeMemoryBytes: 96 * 1024 ** 3,
  gpuName: "NVIDIA GeForce RTX 5090",
  gpuVendor: "nvidia",
  cudaComputeCapability: "12.0",
  vramTotalBytes: 32 * 1024 ** 3,
  vramUsedBytes: 1 * 1024 ** 3,
  unifiedMemory: false,
};

const linuxAdaHardware: LocalHostHardware = {
  ...linuxBlackwellHardware,
  gpuName: "NVIDIA GeForce RTX 4090",
  cudaComputeCapability: "8.9",
  vramTotalBytes: 24 * 1024 ** 3,
};

const linuxAmpereHardware: LocalHostHardware = {
  ...linuxBlackwellHardware,
  gpuName: "NVIDIA GeForce RTX 3090",
  cudaComputeCapability: "8.6",
  vramTotalBytes: 24 * 1024 ** 3,
};

const linuxAmdHardware: LocalHostHardware = {
  platform: "linux",
  arch: "x64",
  cpuCores: 16,
  totalMemoryBytes: 64 * 1024 ** 3,
  freeMemoryBytes: 48 * 1024 ** 3,
  gpuVendor: "amd",
  unifiedMemory: false,
};

describe("LocalEngineAdapters", () => {
  it("registers all expected pluggable engine kinds including Strata, Basalt, and TensorFold", () => {
    const kinds = LOCAL_ENGINE_ADAPTERS.map((a) => a.kind);
    expect(kinds).toEqual([
      "ollama",
      "llama-cpp",
      "strata",
      "basalt",
      "mlx",
      "lm-studio",
      "vllm",
      "sglang",
      "tensorfold",
      "omega",
    ]);
  });

  it("enforces zero-telemetry env overrides for all engine subprocesses", () => {
    const merged = withNoTelemetryEnv(
      {
        PATH: "/usr/bin",
        VLLM_NO_USAGE_STATS: "0",
        DO_NOT_TRACK: "0",
        HF_HUB_DISABLE_TELEMETRY: "0",
        HOMEBREW_NO_ANALYTICS: "0",
      },
      { CUSTOM_FLAG: "1" },
    );
    expect(merged.VLLM_NO_USAGE_STATS).toBe("1");
    expect(merged.DO_NOT_TRACK).toBe("1");
    expect(merged.HF_HUB_DISABLE_TELEMETRY).toBe("1");
    expect(merged.HOMEBREW_NO_ANALYTICS).toBe("1");
    expect(merged.PIP_DISABLE_PIP_VERSION_CHECK).toBe("1");
    expect(merged.CUSTOM_FLAG).toBe("1");
    expect(LOCAL_ENGINE_NO_TELEMETRY_ENV.VLLM_NO_USAGE_STATS).toBe("1");
  });

  it("parses extraArgs safely without a shell", () => {
    expect(parseExtraArgs(undefined)).toEqual([]);
    expect(parseExtraArgs("   ")).toEqual([]);
    expect(parseExtraArgs("--cache-reuse 256 --chat-template \"chatml v2\" -k 'a b'")).toEqual([
      "--cache-reuse",
      "256",
      "--chat-template",
      "chatml v2",
      "-k",
      "a b",
    ]);
  });

  it("extracts version tags from CLI output and compares versions accurately", () => {
    expect(parseVersionOutput("ollama version is 0.6.2\n")).toBe("0.6.2");
    expect(parseVersionOutput("version: 5123 (abc1234)\nbuilt with clang")).toBe("5123");
    expect(parseVersionOutput("vllm 0.8.3-rc1")).toBe("0.8.3-rc1");
    expect(parseVersionOutput("   \n")).toBeUndefined();

    expect(isEngineUpdateAvailable("0.6.2", "v0.6.3")).toBe(true);
    expect(isEngineUpdateAvailable("0.6.3", "v0.6.3")).toBe(false);
    expect(isEngineUpdateAvailable("0.6.4", "v0.6.3")).toBe(false);
    expect(isEngineUpdateAvailable("0.8.3-rc1", "0.8.3")).toBe(true);
    expect(isEngineUpdateAvailable("5123", "b13171")).toBe(true);
    expect(isEngineUpdateAvailable("b13171", "b13171")).toBe(false);
    expect(isEngineUpdateAvailable(undefined, "1.0.0")).toBe(false);
    expect(parseCudaComputeCapability("12.0")).toBe(12.0);
    expect(parseCudaComputeCapability("8.9")).toBe(8.9);
    expect(parseCudaComputeCapability("invalid")).toBeUndefined();
  });

  it("gates engine compatibility by OS, architecture, GPU vendor, and CUDA compute capability", () => {
    const mlx = getLocalEngineAdapter("mlx");
    const vllm = getLocalEngineAdapter("vllm");
    const sglang = getLocalEngineAdapter("sglang");
    const basalt = getLocalEngineAdapter("basalt");
    const strata = getLocalEngineAdapter("strata");
    const tensorfold = getLocalEngineAdapter("tensorfold");

    // Apple Silicon: MLX, Strata, TensorFold supported; vLLM, SGLang, Basalt unsupported
    expect(mlx.checkCompatibility(appleSiliconHardware).supported).toBe(true);
    expect(strata.checkCompatibility(appleSiliconHardware).supported).toBe(true);
    expect(tensorfold.checkCompatibility(appleSiliconHardware).supported).toBe(true);
    expect(vllm.checkCompatibility(appleSiliconHardware).supported).toBe(false);
    expect(sglang.checkCompatibility(appleSiliconHardware).supported).toBe(false);
    expect(basalt.checkCompatibility(appleSiliconHardware).supported).toBe(false);

    // Linux NVIDIA Blackwell (sm_120): vLLM, SGLang, Basalt, Strata, TensorFold supported; MLX unsupported
    expect(mlx.checkCompatibility(linuxBlackwellHardware).supported).toBe(false);
    expect(vllm.checkCompatibility(linuxBlackwellHardware).supported).toBe(true);
    expect(sglang.checkCompatibility(linuxBlackwellHardware).supported).toBe(true);
    expect(basalt.checkCompatibility(linuxBlackwellHardware).supported).toBe(true);
    expect(strata.checkCompatibility(linuxBlackwellHardware).supported).toBe(true);
    expect(tensorfold.checkCompatibility(linuxBlackwellHardware).supported).toBe(true);

    // Linux NVIDIA Ada (cc 8.9): TensorFold supported, Basalt unsupported
    expect(tensorfold.checkCompatibility(linuxAdaHardware).supported).toBe(true);
    expect(basalt.checkCompatibility(linuxAdaHardware).supported).toBe(false);

    // Linux NVIDIA Ampere (cc 8.6): both TensorFold and Basalt unsupported
    expect(tensorfold.checkCompatibility(linuxAmpereHardware).supported).toBe(false);
    expect(basalt.checkCompatibility(linuxAmpereHardware).supported).toBe(false);

    // Linux AMD: Strata supported; vLLM, SGLang, Basalt, TensorFold unsupported
    expect(strata.checkCompatibility(linuxAmdHardware).supported).toBe(true);
    expect(vllm.checkCompatibility(linuxAmdHardware).supported).toBe(false);
    expect(sglang.checkCompatibility(linuxAmdHardware).supported).toBe(false);
    expect(basalt.checkCompatibility(linuxAmdHardware).supported).toBe(false);
    expect(tensorfold.checkCompatibility(linuxAmdHardware).supported).toBe(false);
  });

  it("builds official install specs for Strata, Basalt, llama.cpp, MLX, vLLM, and SGLang", () => {
    const strata = getLocalEngineAdapter("strata");
    const strataLinux = strata.buildInstall?.({
      platform: "linux",
      arch: "x64",
      hardware: linuxBlackwellHardware,
      hasBrew: false,
      hasUv: true,
      hasWinget: false,
    });
    expect(strataLinux?.kind).toBe("command");
    if (strataLinux?.kind === "command") {
      expect(strataLinux.command).toBe("sh");
      expect(strataLinux.args[1]).toContain("Niko1221/Strata/releases/latest/download/install.sh");
    }

    const strataWin = strata.buildInstall?.({
      platform: "win32",
      arch: "x64",
      hardware: { ...linuxBlackwellHardware, platform: "win32" },
      hasBrew: false,
      hasUv: false,
      hasWinget: true,
    });
    expect(strataWin?.kind).toBe("command");
    if (strataWin?.kind === "command") {
      expect(strataWin.command).toBe("powershell");
      expect(strataWin.args.join(" ")).toContain("install.ps1");
    }

    const basalt = getLocalEngineAdapter("basalt");
    const basaltSpec = basalt.buildInstall?.({
      platform: "linux",
      arch: "x64",
      hardware: linuxBlackwellHardware,
      hasBrew: false,
      hasUv: true,
      hasWinget: false,
    });
    expect(basaltSpec?.kind).toBe("github-archive");
    if (basaltSpec?.kind === "github-archive") {
      expect(basaltSpec.repo).toBe("jesdga95/basalt");
      const selected = basaltSpec.selectAsset(
        [
          { name: "basalt-v0.7.3-linux-arm64.tar.gz", downloadUrl: "https://example/arm64" },
          { name: "basalt-v0.7.3-linux-x64.tar.gz", downloadUrl: "https://example/x64" },
        ],
        {
          platform: "linux",
          arch: "x64",
          hardware: linuxBlackwellHardware,
          hasBrew: false,
          hasUv: true,
          hasWinget: false,
        },
      );
      expect(selected?.name).toBe("basalt-v0.7.3-linux-x64.tar.gz");
      expect(
        basaltSpec.postInstallCommand?.("/tmp/basalt", {
          platform: "linux",
          arch: "x64",
          hardware: linuxBlackwellHardware,
          hasBrew: false,
          hasUv: true,
          hasWinget: false,
        }),
      ).toEqual({ command: "uv", args: ["sync"], cwd: "/tmp/basalt" });
    }

    const llamaCpp = getLocalEngineAdapter("llama-cpp");
    const llamaLinuxNoBrew = llamaCpp.buildInstall?.({
      platform: "linux",
      arch: "x64",
      hardware: linuxBlackwellHardware,
      hasBrew: false,
      hasUv: false,
      hasWinget: false,
    });
    expect(llamaLinuxNoBrew?.kind).toBe("github-archive");
    if (llamaLinuxNoBrew?.kind === "github-archive") {
      const selected = llamaLinuxNoBrew.selectAsset(
        [
          { name: "llama-b13171-bin-ubuntu-x64.tar.gz", downloadUrl: "https://example/cpu" },
          {
            name: "llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz",
            downloadUrl: "https://example/cuda",
          },
        ],
        {
          platform: "linux",
          arch: "x64",
          hardware: linuxBlackwellHardware,
          hasBrew: false,
          hasUv: false,
          hasWinget: false,
        },
      );
      expect(selected?.name).toBe("llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz");
    }

    const vllm = getLocalEngineAdapter("vllm");
    const vllmUv = vllm.buildInstall?.({
      platform: "linux",
      arch: "x64",
      hardware: linuxBlackwellHardware,
      hasBrew: false,
      hasUv: true,
      hasWinget: false,
    });
    expect(vllmUv).toMatchObject({
      kind: "command",
      command: "uv",
      args: ["tool", "install", "--upgrade", "vllm"],
    });

    const tensorfold = getLocalEngineAdapter("tensorfold");
    expect(tensorfold.capabilities.canInstall).toBe(false);
    expect(tensorfold.buildInstall).toBeUndefined();
  });

  it("parses ollama list and ps tables", () => {
    const listOut = [
      "NAME                      ID              SIZE      MODIFIED",
      "qwen3:32b                 a1b2c3d4e5f6    19.8 GB   2 days ago",
      "nomic-embed-text:latest   9876543210ab    274 MB    3 weeks ago",
    ].join("\n");
    expect(parseOllamaList(listOut)).toEqual([
      { id: "qwen3:32b", sizeBytes: Math.round(19.8 * 1024 ** 3) },
      { id: "nomic-embed-text:latest", sizeBytes: 274 * 1024 ** 2 },
    ]);

    const psOut = [
      "NAME         ID              SIZE     PROCESSOR   UNTIL",
      "qwen3:32b    a1b2c3d4e5f6    22 GB    100% GPU    4 minutes from now",
    ].join("\n");
    expect(parseOllamaPs(psOut)).toEqual(["qwen3:32b"]);
    expect(parseHumanSizeToBytes("1.5 GB")).toBe(Math.round(1.5 * 1024 ** 3));
    expect(parseHumanSizeToBytes("invalid")).toBeUndefined();
  });

  it("builds llama-cpp launch args for both local GGUF and HuggingFace repos", () => {
    const adapter = getLocalEngineAdapter("llama-cpp");
    const hfSpec = adapter.buildStart("/opt/homebrew/bin/llama-server", {
      host: "127.0.0.1",
      port: 8088,
      model: "bartowski/Qwen3-32B-GGUF",
      contextLength: 65536,
      gpuLayers: 999,
      kvCacheQuant: "q8_0",
      parallelSlots: 4,
      flashAttention: true,
      extraArgs: "--jinja",
    });
    expect(hfSpec).toEqual({
      command: "/opt/homebrew/bin/llama-server",
      args: [
        "--host",
        "127.0.0.1",
        "--port",
        "8088",
        "-hf",
        "bartowski/Qwen3-32B-GGUF",
        "-c",
        "65536",
        "-ngl",
        "999",
        "--parallel",
        "4",
        "-fa",
        "on",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "--jinja",
      ],
    });

    const fileSpec = adapter.buildStart("/opt/homebrew/bin/llama-server", {
      model: "/models/qwen3.gguf",
    });
    expect(fileSpec.args).toContain("-m");
    expect(fileSpec.args).toContain("/models/qwen3.gguf");
  });

  it("builds Ollama env vars and MLX CLI flags", () => {
    const ollama = getLocalEngineAdapter("ollama");
    const ollamaSpec = ollama.buildStart("/opt/homebrew/bin/ollama", {
      host: "0.0.0.0",
      port: 11435,
      contextLength: 32768,
      parallelSlots: 2,
      flashAttention: true,
      kvCacheQuant: "q8_0",
    });
    expect(ollamaSpec.args).toEqual(["serve"]);
    expect(ollamaSpec.env).toEqual({
      OLLAMA_HOST: "0.0.0.0:11435",
      OLLAMA_CONTEXT_LENGTH: "32768",
      OLLAMA_NUM_PARALLEL: "2",
      OLLAMA_FLASH_ATTENTION: "1",
      OLLAMA_KV_CACHE_TYPE: "q8_0",
    });
    // Wildcard bind address normalizes to 127.0.0.1 for gateway client URL.
    expect(engineBaseUrl(ollama, { host: "0.0.0.0", port: 11435 })).toBe(
      "http://127.0.0.1:11435/v1",
    );
    expect(engineServerId("ollama")).toBe("local-ollama");

    const mlx = getLocalEngineAdapter("mlx");
    const mlxSpec = mlx.buildStart("/usr/local/bin/mlx_lm.server", {
      model: "mlx-community/Qwen3-32B-4bit",
      port: 8081,
      contextLength: 16384,
      kvCacheQuant: "q4_0",
    });
    expect(mlxSpec.args).toEqual([
      "--host",
      "127.0.0.1",
      "--port",
      "8081",
      "--model",
      "mlx-community/Qwen3-32B-4bit",
      "--max-tokens",
      "16384",
      "--kv-bits",
      "4",
    ]);
  });
});
