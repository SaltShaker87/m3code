import {
  InferenceServerId,
  type LocalEngineCapabilities,
  type LocalEngineCompatibility,
  type LocalEngineKind,
  type LocalEngineLaunchConfig,
  type LocalEngineModel,
  type LocalHostHardware,
} from "@t3tools/contracts";

/**
 * Environment variables always injected when M3 Code launches, installs, updates, or probes
 * local inference engines so no opt-out telemetry leaves the user's machine.
 */
export const LOCAL_ENGINE_NO_TELEMETRY_ENV: Readonly<Record<string, string>> = {
  VLLM_NO_USAGE_STATS: "1",
  DO_NOT_TRACK: "1",
  HF_HUB_DISABLE_TELEMETRY: "1",
  HOMEBREW_NO_ANALYTICS: "1",
  PIP_DISABLE_PIP_VERSION_CHECK: "1",
  SCARF_NO_ANALYTICS: "1",
};

export function withNoTelemetryEnv(
  baseEnv: NodeJS.ProcessEnv,
  extraEnv?: Readonly<Record<string, string>>,
): Record<string, string | undefined> {
  return {
    ...baseEnv,
    ...extraEnv,
    ...LOCAL_ENGINE_NO_TELEMETRY_ENV,
  };
}

export interface LocalEngineLaunchSpec {
  readonly command: string;
  readonly args: ReadonlyArray<string>;
  readonly env?: Readonly<Record<string, string>>;
  readonly cwd?: string;
}

export interface LocalEngineInstallContext {
  readonly platform: NodeJS.Platform;
  readonly arch: NodeJS.Architecture;
  readonly hardware: LocalHostHardware;
  readonly hasBrew: boolean;
  readonly hasUv: boolean;
  readonly hasWinget: boolean;
}

export interface GitHubReleaseAssetInfo {
  readonly name: string;
  readonly downloadUrl: string;
}

export type LocalEngineInstallSpec =
  | {
      readonly kind: "command";
      readonly command: string;
      readonly args: ReadonlyArray<string>;
      readonly env?: Readonly<Record<string, string>>;
      readonly summary: string;
    }
  | {
      readonly kind: "github-archive";
      readonly repo: string;
      /** Optional rolling prerelease tag prefix (e.g. "b" for ggml-org/llama.cpp bXXXX tags). */
      readonly prereleasePrefix?: string;
      readonly selectAsset: (
        assets: ReadonlyArray<GitHubReleaseAssetInfo>,
        context: LocalEngineInstallContext,
      ) => GitHubReleaseAssetInfo | undefined;
      readonly installSubdir: string;
      readonly symlinkBinaries: ReadonlyArray<{
        readonly binaryName: string;
        readonly linkName: string;
      }>;
      readonly postInstallCommand?: (
        installDir: string,
        context: LocalEngineInstallContext,
      ) => LocalEngineLaunchSpec | undefined;
      readonly summary: string;
    };

export type LocalEngineUpdateSource =
  | {
      readonly kind: "github-release";
      readonly repo: string;
      readonly prereleasePrefix?: string;
    }
  | {
      readonly kind: "pypi";
      readonly packageName: string;
    };

export interface LocalEngineAdapter {
  readonly kind: LocalEngineKind;
  readonly displayName: string;
  readonly description: string;
  readonly defaultPort: number;
  /** Candidate executable names/paths searched in order. */
  readonly binaries: ReadonlyArray<string>;
  readonly versionArgs: ReadonlyArray<string>;
  readonly capabilities: LocalEngineCapabilities;
  readonly supportedPlatforms: ReadonlyArray<NodeJS.Platform>;
  readonly hardwareRequirement?: string;
  readonly checkCompatibility: (hardware: LocalHostHardware) => LocalEngineCompatibility;
  readonly installHint: (platform: NodeJS.Platform) => string;
  readonly buildInstall?: (
    context: LocalEngineInstallContext,
  ) => LocalEngineInstallSpec | undefined;
  readonly updateSource?: LocalEngineUpdateSource;
  readonly buildStart: (
    binaryPath: string,
    config: LocalEngineLaunchConfig,
  ) => LocalEngineLaunchSpec;
  readonly buildUpdate?: (
    binaryPath: string,
    platform: NodeJS.Platform,
    context?: Partial<Pick<LocalEngineInstallContext, "hasBrew" | "hasUv" | "hasWinget">>,
  ) => LocalEngineLaunchSpec | undefined;
}

/**
 * Quote-aware CLI argument splitter so user `extraArgs` never pass through a shell.
 * Supports single quotes, double quotes, and backslash escapes.
 */
export function parseExtraArgs(raw: string | undefined): ReadonlyArray<string> {
  if (!raw || raw.trim().length === 0) return [];
  const args: string[] = [];
  let current = "";
  let quote: "'" | '"' | null = null;
  let escaping = false;

  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i]!;
    if (escaping) {
      current += ch;
      escaping = false;
      continue;
    }
    if (ch === "\\" && quote !== "'") {
      escaping = true;
      continue;
    }
    if (quote !== null) {
      if (ch === quote) {
        quote = null;
      } else {
        current += ch;
      }
      continue;
    }
    if (ch === "'" || ch === '"') {
      quote = ch;
      continue;
    }
    if (/\s/.test(ch)) {
      if (current.length > 0) {
        args.push(current);
        current = "";
      }
      continue;
    }
    current += ch;
  }
  if (current.length > 0) args.push(current);
  return args;
}

function engineHost(config: LocalEngineLaunchConfig): string {
  const host = config.host?.trim();
  return host && host.length > 0 ? host : "127.0.0.1";
}

export function enginePort(
  adapter: Pick<LocalEngineAdapter, "defaultPort">,
  config: LocalEngineLaunchConfig,
): number {
  return config.port && config.port > 0 ? config.port : adapter.defaultPort;
}

export function engineBaseUrl(
  adapter: Pick<LocalEngineAdapter, "defaultPort">,
  config: LocalEngineLaunchConfig,
): string {
  const rawHost = engineHost(config);
  const clientHost = rawHost === "0.0.0.0" || rawHost === "::" ? "127.0.0.1" : rawHost;
  return `http://${clientHost}:${enginePort(adapter, config)}/v1`;
}

export function engineServerId(kind: LocalEngineKind): InferenceServerId {
  return InferenceServerId.make(`local-${kind}`);
}

export function parseVersionOutput(stdout: string): string | undefined {
  const trimmed = stdout.trim();
  if (trimmed.length === 0) return undefined;
  const firstLine = trimmed.split(/\r?\n/)[0]?.trim() ?? "";
  if (firstLine.length === 0) return undefined;
  // Extract semver or build tag if embedded in a banner (e.g. "ollama version is 0.6.2" or "version: 5123 (abc123)").
  const semver = firstLine.match(/\bv?(\d+\.\d+(?:\.\d+)?(?:-[a-zA-Z0-9._-]+)?)\b/);
  if (semver?.[1]) return semver[1];
  const build = firstLine.match(/version:\s*([^\s(]+)/i);
  if (build?.[1]) return build[1];
  return firstLine.slice(0, 64);
}

/** Parse a CUDA compute capability string like "8.9" or "12.0" into a numeric value. */
export function parseCudaComputeCapability(raw: string | undefined): number | undefined {
  if (!raw) return undefined;
  const match = raw.trim().match(/^(\d+)(?:\.(\d+))?$/);
  if (!match) return undefined;
  const major = Number(match[1]);
  const minor = match[2] ? Number(match[2]) : 0;
  if (!Number.isFinite(major) || !Number.isFinite(minor)) return undefined;
  return major + minor / 10;
}

function normalizeVersionToken(raw: string): string {
  return raw.trim().replace(/^v(?=\d)/i, "");
}

/**
 * Returns true when `latest` is strictly newer than `current`.
 * Handles semver (`0.6.2` vs `v0.6.3`), prereleases (`0.8.3-rc1` vs `0.8.3`),
 * and llama.cpp rolling build numbers (`5123` vs `b13171`).
 */
export function isEngineUpdateAvailable(
  current: string | undefined,
  latest: string | undefined,
): boolean {
  if (!current || !latest) return false;
  const cur = normalizeVersionToken(current);
  const lat = normalizeVersionToken(latest);
  if (cur === lat) return false;

  // Rolling build numbers (e.g. llama.cpp "5123" vs "b13171")
  const curBuild = cur.match(/^b?(\d+)$/i);
  const latBuild = lat.match(/^b?(\d+)$/i);
  if (curBuild?.[1] && latBuild?.[1]) {
    return Number(latBuild[1]) > Number(curBuild[1]);
  }

  const semverRe = /^(\d+)\.(\d+)(?:\.(\d+))?(?:-([0-9A-Za-z.-]+))?/;
  const curM = cur.match(semverRe);
  const latM = lat.match(semverRe);
  if (curM && latM) {
    const curParts = [Number(curM[1]), Number(curM[2]), Number(curM[3] ?? 0)];
    const latParts = [Number(latM[1]), Number(latM[2]), Number(latM[3] ?? 0)];
    for (let i = 0; i < 3; i++) {
      if (latParts[i]! !== curParts[i]!) {
        return latParts[i]! > curParts[i]!;
      }
    }
    // Same major.minor.patch: stable release is newer than prerelease.
    if (curM[4] && !latM[4]) return true;
    if (!curM[4] && latM[4]) return false;
    if (curM[4] && latM[4]) return latM[4] > curM[4];
    return false;
  }

  return cur !== lat;
}

/** Parse `ollama list` tabular output into structured LocalEngineModel entries. */
export function parseOllamaList(stdout: string): ReadonlyArray<LocalEngineModel> {
  const lines = stdout.split(/\r?\n/).map((line) => line.trim());
  const models: LocalEngineModel[] = [];
  for (const line of lines) {
    if (!line || line.startsWith("NAME")) continue;
    // Columns are separated by 2+ spaces: NAME   ID   SIZE   MODIFIED
    const cols = line.split(/\s{2,}/);
    const id = cols[0]?.trim();
    if (!id) continue;
    const sizeStr = cols[2]?.trim();
    const sizeBytes = parseHumanSizeToBytes(sizeStr);
    models.push({
      id,
      ...(sizeBytes === undefined ? {} : { sizeBytes }),
    });
  }
  return models;
}

/** Parse `ollama ps` tabular output into active model IDs. */
export function parseOllamaPs(stdout: string): ReadonlyArray<string> {
  const lines = stdout.split(/\r?\n/).map((line) => line.trim());
  const active: string[] = [];
  for (const line of lines) {
    if (!line || line.startsWith("NAME")) continue;
    const cols = line.split(/\s{2,}/);
    const id = cols[0]?.trim();
    if (id) active.push(id);
  }
  return active;
}

export function parseHumanSizeToBytes(raw: string | undefined): number | undefined {
  if (!raw) return undefined;
  const match = raw.trim().match(/^(\d+(?:\.\d+)?)\s*(B|KB|MB|GB|TB)$/i);
  if (!match) return undefined;
  const value = Number(match[1]);
  if (!Number.isFinite(value) || value < 0) return undefined;
  const unit = match[2]!.toUpperCase();
  const multipliers: Record<string, number> = {
    B: 1,
    KB: 1024,
    MB: 1024 ** 2,
    GB: 1024 ** 3,
    TB: 1024 ** 4,
  };
  return Math.round(value * (multipliers[unit] ?? 1));
}

function platformLabels(platforms: ReadonlyArray<NodeJS.Platform>): ReadonlyArray<string> {
  return platforms.map((p) => {
    switch (p) {
      case "darwin":
        return "macOS";
      case "linux":
        return "Linux";
      case "win32":
        return "Windows";
      default:
        return p;
    }
  });
}

function selectLlamaCppAsset(
  assets: ReadonlyArray<GitHubReleaseAssetInfo>,
  context: LocalEngineInstallContext,
): GitHubReleaseAssetInfo | undefined {
  const archTag = context.arch === "arm64" ? "arm64" : "x64";
  const matchFirst = (patterns: ReadonlyArray<RegExp>) => {
    for (const pattern of patterns) {
      const found = assets.find((asset) => pattern.test(asset.name));
      if (found) return found;
    }
    return undefined;
  };

  if (context.platform === "darwin") {
    return matchFirst([new RegExp(`^llama-b\\d+-bin-macos-${archTag}\\.tar\\.gz$`)]);
  }
  if (context.platform === "linux") {
    const patterns: RegExp[] = [];
    if (context.hardware.gpuVendor === "nvidia") {
      patterns.push(
        new RegExp(`^llama-b\\d+-bin-ubuntu-cuda-12\\.\\d+-${archTag}\\.tar\\.gz$`),
        new RegExp(`^llama-b\\d+-bin-ubuntu-cuda-\\d+\\.\\d+-${archTag}\\.tar\\.gz$`),
      );
    } else if (context.hardware.gpuVendor === "amd") {
      patterns.push(new RegExp(`^llama-b\\d+-bin-ubuntu-rocm-[\\d.]+-${archTag}\\.tar\\.gz$`));
    }
    patterns.push(
      new RegExp(`^llama-b\\d+-bin-ubuntu-vulkan-${archTag}\\.tar\\.gz$`),
      new RegExp(`^llama-b\\d+-bin-ubuntu-${archTag}\\.tar\\.gz$`),
    );
    return matchFirst(patterns);
  }
  if (context.platform === "win32") {
    const patterns: RegExp[] = [];
    if (context.hardware.gpuVendor === "nvidia") {
      patterns.push(
        new RegExp(`^llama-b\\d+-bin-win-cuda-12\\.\\d+-${archTag}\\.zip$`),
        new RegExp(`^llama-b\\d+-bin-win-cuda-\\d+\\.\\d+-${archTag}\\.zip$`),
      );
    }
    patterns.push(
      new RegExp(`^llama-b\\d+-bin-win-vulkan-${archTag}\\.zip$`),
      new RegExp(`^llama-b\\d+-bin-win-cpu-${archTag}\\.zip$`),
    );
    return matchFirst(patterns);
  }
  return undefined;
}

function selectBasaltAsset(
  assets: ReadonlyArray<GitHubReleaseAssetInfo>,
  context: LocalEngineInstallContext,
): GitHubReleaseAssetInfo | undefined {
  const archTag = context.arch === "arm64" ? "arm64" : "x64";
  if (context.platform === "linux") {
    const pattern = new RegExp(`^basalt-v[\\d.]+-linux-${archTag}\\.tar\\.gz$`);
    return assets.find((asset) => pattern.test(asset.name));
  }
  if (context.platform === "win32") {
    const pattern = new RegExp(`^basalt-v[\\d.]+-windows-${archTag}\\.zip$`);
    return assets.find((asset) => pattern.test(asset.name));
  }
  return undefined;
}

function pythonPackageSpec(pkg: string, hasUv: boolean, isUpdate: boolean): LocalEngineLaunchSpec {
  if (hasUv) {
    return isUpdate
      ? { command: "uv", args: ["tool", "install", "--upgrade", pkg] }
      : { command: "uv", args: ["tool", "install", "--upgrade", pkg] };
  }
  return { command: "pip3", args: ["install", "-U", pkg] };
}

export const LOCAL_ENGINE_ADAPTERS: ReadonlyArray<LocalEngineAdapter> = [
  {
    kind: "ollama",
    displayName: "Ollama",
    description: "One-command local model runner with built-in model registry and OpenAI API.",
    defaultPort: 11434,
    binaries: ["ollama"],
    versionArgs: ["--version"],
    capabilities: {
      canInstall: true,
      canStartStop: true,
      canUpdate: true,
      canCheckUpdates: true,
      canPullModels: true,
      canLoadUnload: true,
      canDeleteModels: true,
    },
    supportedPlatforms: ["linux", "darwin", "win32"],
    checkCompatibility: (hardware) => ({
      supported:
        hardware.platform === "linux" ||
        hardware.platform === "darwin" ||
        hardware.platform === "win32",
      platforms: [...platformLabels(["linux", "darwin", "win32"])],
    }),
    installHint: (platform) =>
      platform === "darwin"
        ? "brew install ollama"
        : platform === "win32"
          ? "winget install --id Ollama.Ollama -e"
          : "curl -fsSL https://ollama.com/install.sh | sh",
    buildInstall: (context) => {
      if (context.platform === "darwin") {
        return {
          kind: "command",
          command: "brew",
          args: ["install", "ollama"],
          summary: "Installing Ollama via Homebrew",
        };
      }
      if (context.platform === "win32") {
        return {
          kind: "command",
          command: "winget",
          args: [
            "install",
            "--id",
            "Ollama.Ollama",
            "-e",
            "--accept-source-agreements",
            "--accept-package-agreements",
          ],
          summary: "Installing Ollama via winget",
        };
      }
      if (context.platform === "linux") {
        return {
          kind: "command",
          command: "sh",
          args: ["-c", "curl -fsSL https://ollama.com/install.sh | sh"],
          summary: "Running Ollama official install script",
        };
      }
      return undefined;
    },
    updateSource: {
      kind: "github-release",
      repo: "ollama/ollama",
    },
    buildStart: (binaryPath, config) => {
      const host = engineHost(config);
      const port = enginePort({ defaultPort: 11434 }, config);
      const env: Record<string, string> = {
        OLLAMA_HOST: `${host}:${port}`,
      };
      if (config.contextLength) env.OLLAMA_CONTEXT_LENGTH = String(config.contextLength);
      if (config.parallelSlots) env.OLLAMA_NUM_PARALLEL = String(config.parallelSlots);
      if (config.flashAttention !== undefined) {
        env.OLLAMA_FLASH_ATTENTION = config.flashAttention ? "1" : "0";
      }
      if (config.kvCacheQuant && config.kvCacheQuant !== "auto") {
        env.OLLAMA_KV_CACHE_TYPE = config.kvCacheQuant;
      }
      return {
        command: binaryPath,
        args: ["serve", ...parseExtraArgs(config.extraArgs)],
        env,
      };
    },
    buildUpdate: (_binaryPath, platform) => {
      if (platform === "darwin") return { command: "brew", args: ["upgrade", "ollama"] };
      if (platform === "linux") {
        return { command: "sh", args: ["-c", "curl -fsSL https://ollama.com/install.sh | sh"] };
      }
      if (platform === "win32") {
        return {
          command: "winget",
          args: [
            "upgrade",
            "--id",
            "Ollama.Ollama",
            "-e",
            "--accept-source-agreements",
            "--accept-package-agreements",
          ],
        };
      }
      return undefined;
    },
  },
  {
    kind: "llama-cpp",
    displayName: "llama.cpp",
    description:
      "High-performance GGUF server (llama-server) with fine-grained KV cache, GPU offload, and context control.",
    defaultPort: 8080,
    binaries: ["llama-server"],
    versionArgs: ["--version"],
    capabilities: {
      canInstall: true,
      canStartStop: true,
      canUpdate: true,
      canCheckUpdates: true,
      canPullModels: false,
      canLoadUnload: false,
      canDeleteModels: false,
    },
    supportedPlatforms: ["linux", "darwin", "win32"],
    checkCompatibility: (hardware) => ({
      supported:
        hardware.platform === "linux" ||
        hardware.platform === "darwin" ||
        hardware.platform === "win32",
      platforms: [...platformLabels(["linux", "darwin", "win32"])],
    }),
    installHint: (platform) =>
      platform === "darwin"
        ? "brew install llama.cpp"
        : platform === "win32"
          ? "winget install --id ggml.llamacpp -e"
          : "Install prebuilt release from https://github.com/ggml-org/llama.cpp or brew install llama.cpp",
    buildInstall: (context) => {
      if ((context.platform === "darwin" || context.platform === "linux") && context.hasBrew) {
        return {
          kind: "command",
          command: "brew",
          args: ["install", "llama.cpp"],
          summary: "Installing llama.cpp via Homebrew",
        };
      }
      if (context.platform === "win32" && context.hasWinget) {
        return {
          kind: "command",
          command: "winget",
          args: [
            "install",
            "--id",
            "ggml.llamacpp",
            "-e",
            "--accept-source-agreements",
            "--accept-package-agreements",
          ],
          summary: "Installing llama.cpp via winget",
        };
      }
      return {
        kind: "github-archive",
        repo: "ggml-org/llama.cpp",
        prereleasePrefix: "b",
        selectAsset: selectLlamaCppAsset,
        installSubdir: "llama.cpp",
        symlinkBinaries: [
          {
            binaryName: context.platform === "win32" ? "llama-server.exe" : "llama-server",
            linkName: context.platform === "win32" ? "llama-server.exe" : "llama-server",
          },
        ],
        summary: "Downloading official llama.cpp release archive",
      };
    },
    updateSource: {
      kind: "github-release",
      repo: "ggml-org/llama.cpp",
      prereleasePrefix: "b",
    },
    buildStart: (binaryPath, config) => {
      const args: string[] = [
        "--host",
        engineHost(config),
        "--port",
        String(enginePort({ defaultPort: 8080 }, config)),
      ];
      if (config.model?.trim()) {
        // Support either local GGUF path (-m) or HuggingFace repo (-hf).
        const m = config.model.trim();
        if (m.includes("/") && !m.startsWith("/") && !m.startsWith(".") && !m.endsWith(".gguf")) {
          args.push("-hf", m);
        } else {
          args.push("-m", m);
        }
      }
      if (config.contextLength) args.push("-c", String(config.contextLength));
      if (config.gpuLayers !== undefined) args.push("-ngl", String(config.gpuLayers));
      if (config.parallelSlots) args.push("--parallel", String(config.parallelSlots));
      if (config.flashAttention) args.push("-fa", "on");
      if (config.kvCacheQuant && config.kvCacheQuant !== "auto" && config.kvCacheQuant !== "fp8") {
        args.push("-ctk", config.kvCacheQuant, "-ctv", config.kvCacheQuant);
      }
      args.push(...parseExtraArgs(config.extraArgs));
      return { command: binaryPath, args };
    },
    buildUpdate: (_binaryPath, platform, context) => {
      if (
        (platform === "darwin" || platform === "linux") &&
        (context?.hasBrew ?? platform === "darwin")
      ) {
        return { command: "brew", args: ["upgrade", "llama.cpp"] };
      }
      if (platform === "win32" && context?.hasWinget) {
        return {
          command: "winget",
          args: [
            "upgrade",
            "--id",
            "ggml.llamacpp",
            "-e",
            "--accept-source-agreements",
            "--accept-package-agreements",
          ],
        };
      }
      return undefined;
    },
  },
  {
    kind: "strata",
    displayName: "Strata",
    description:
      "Cross-platform local inference engine with automatic GPU backend selection (NVIDIA, AMD, Intel, Apple).",
    defaultPort: 8095,
    binaries: ["strata"],
    versionArgs: ["--version"],
    capabilities: {
      canInstall: true,
      canStartStop: true,
      canUpdate: true,
      canCheckUpdates: true,
      canPullModels: false,
      canLoadUnload: false,
      canDeleteModels: false,
    },
    supportedPlatforms: ["linux", "darwin", "win32"],
    hardwareRequirement: "NVIDIA, AMD, Intel, or Apple Silicon GPU",
    checkCompatibility: (hardware) => ({
      supported:
        hardware.platform === "linux" ||
        hardware.platform === "darwin" ||
        hardware.platform === "win32",
      platforms: [...platformLabels(["linux", "darwin", "win32"])],
      hardwareRequirement: "NVIDIA, AMD, Intel, or Apple Silicon GPU",
    }),
    installHint: (platform) =>
      platform === "win32"
        ? "irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex"
        : "curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh",
    buildInstall: (context) => {
      if (context.platform === "win32") {
        return {
          kind: "command",
          command: "powershell",
          args: [
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            "irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex",
          ],
          summary: "Running Strata official Windows installer",
        };
      }
      if (context.platform === "linux" || context.platform === "darwin") {
        return {
          kind: "command",
          command: "sh",
          args: [
            "-c",
            'tmp=$(mktemp) && trap \'rm -f "$tmp"\' EXIT && curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o "$tmp" && sh "$tmp"',
          ],
          summary: "Running Strata official install script",
        };
      }
      return undefined;
    },
    updateSource: {
      kind: "github-release",
      repo: "Niko1221/Strata",
    },
    buildStart: (binaryPath, config) => {
      const args: string[] = ["serve"];
      if (config.model?.trim()) {
        args.push("--profile", config.model.trim());
      }
      args.push("--port", String(enginePort({ defaultPort: 8095 }, config)));
      args.push(...parseExtraArgs(config.extraArgs));
      return { command: binaryPath, args };
    },
    buildUpdate: (_binaryPath, platform) => {
      if (platform === "win32") {
        return {
          command: "powershell",
          args: [
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            "irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex",
          ],
        };
      }
      return {
        command: "sh",
        args: [
          "-c",
          'tmp=$(mktemp) && trap \'rm -f "$tmp"\' EXIT && curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o "$tmp" && sh "$tmp"',
        ],
      };
    },
  },
  {
    kind: "basalt",
    displayName: "Basalt",
    description:
      "NVIDIA Blackwell-native local inference engine (sm_120 / sm_121) for MoE and dense models with OpenAI & Anthropic APIs.",
    defaultPort: 8082,
    binaries: ["basalt"],
    versionArgs: ["--version"],
    capabilities: {
      canInstall: true,
      canStartStop: true,
      canUpdate: true,
      canCheckUpdates: true,
      canPullModels: false,
      canLoadUnload: false,
      canDeleteModels: false,
    },
    supportedPlatforms: ["linux", "win32"],
    hardwareRequirement: "NVIDIA Blackwell GPU (sm_120 / sm_121), CUDA 13 cuBLAS, and uv",
    checkCompatibility: (hardware) => {
      const platforms = [...platformLabels(["linux", "win32"])];
      const requirement = "NVIDIA Blackwell GPU (sm_120 / sm_121), CUDA 13 cuBLAS, and uv";
      if (hardware.platform !== "linux" && hardware.platform !== "win32") {
        return {
          supported: false,
          reason:
            "Basalt requires Linux or Windows with an NVIDIA Blackwell GPU (sm_120 / sm_121).",
          platforms,
          hardwareRequirement: requirement,
        };
      }
      if (hardware.gpuVendor !== "nvidia") {
        return {
          supported: false,
          reason: "Basalt requires an NVIDIA Blackwell GPU (sm_120 / sm_121).",
          platforms,
          hardwareRequirement: requirement,
        };
      }
      const cc = parseCudaComputeCapability(hardware.cudaComputeCapability);
      if (cc !== undefined && cc < 12.0) {
        return {
          supported: false,
          reason: `Basalt requires NVIDIA Blackwell (CUDA compute capability 12.0+), detected ${hardware.cudaComputeCapability}.`,
          platforms,
          hardwareRequirement: requirement,
        };
      }
      return {
        supported: true,
        platforms,
        hardwareRequirement: requirement,
      };
    },
    installHint: () =>
      "Download release archive from https://github.com/jesdga95/basalt/releases and run `uv sync`",
    buildInstall: (context) => {
      if (context.platform !== "linux" && context.platform !== "win32") return undefined;
      return {
        kind: "github-archive",
        repo: "jesdga95/basalt",
        selectAsset: selectBasaltAsset,
        installSubdir: "basalt",
        symlinkBinaries: [
          {
            binaryName: context.platform === "win32" ? "basalt.exe" : "basalt",
            linkName: context.platform === "win32" ? "basalt.exe" : "basalt",
          },
        ],
        postInstallCommand: (installDir) => ({
          command: "uv",
          args: ["sync"],
          cwd: installDir,
        }),
        summary: "Downloading Basalt release archive and setting up Python environment with uv",
      };
    },
    updateSource: {
      kind: "github-release",
      repo: "jesdga95/basalt",
    },
    buildStart: (binaryPath, config) => {
      const args: string[] = ["serve"];
      if (config.model?.trim()) {
        args.push("--config", config.model.trim());
      }
      args.push(...parseExtraArgs(config.extraArgs));
      return { command: binaryPath, args };
    },
  },
  {
    kind: "mlx",
    displayName: "MLX (Apple Silicon)",
    description:
      "Native Apple Silicon MLX inference server (mlx_lm.server) with unified-memory efficiency.",
    defaultPort: 8081,
    binaries: ["mlx_lm.server", "mlx-lm"],
    versionArgs: ["--help"],
    capabilities: {
      canInstall: true,
      canStartStop: true,
      canUpdate: true,
      canCheckUpdates: true,
      canPullModels: false,
      canLoadUnload: false,
      canDeleteModels: false,
    },
    supportedPlatforms: ["darwin"],
    hardwareRequirement: "Apple Silicon (macOS arm64)",
    checkCompatibility: (hardware) => {
      const supported = hardware.platform === "darwin" && hardware.arch === "arm64";
      return {
        supported,
        ...(supported ? {} : { reason: "MLX requires macOS on Apple Silicon (arm64)." }),
        platforms: ["macOS (Apple Silicon)"],
        hardwareRequirement: "Apple Silicon (macOS arm64)",
      };
    },
    installHint: () => "uv tool install --upgrade mlx-lm  (or pip3 install -U mlx-lm)",
    buildInstall: (context) => {
      if (context.platform !== "darwin" || context.arch !== "arm64") return undefined;
      const spec = pythonPackageSpec("mlx-lm", context.hasUv, false);
      return {
        kind: "command",
        command: spec.command,
        args: spec.args,
        summary: context.hasUv ? "Installing mlx-lm via uv tool" : "Installing mlx-lm via pip3",
      };
    },
    updateSource: {
      kind: "pypi",
      packageName: "mlx-lm",
    },
    buildStart: (binaryPath, config) => {
      const args: string[] = [
        "--host",
        engineHost(config),
        "--port",
        String(enginePort({ defaultPort: 8081 }, config)),
      ];
      if (config.model?.trim()) {
        args.push("--model", config.model.trim());
      }
      if (config.contextLength) {
        args.push("--max-tokens", String(config.contextLength));
      }
      if (config.kvCacheQuant === "q8_0") args.push("--kv-bits", "8");
      if (config.kvCacheQuant === "q4_0") args.push("--kv-bits", "4");
      args.push(...parseExtraArgs(config.extraArgs));
      return { command: binaryPath, args };
    },
    buildUpdate: (_binaryPath, _platform, context) =>
      pythonPackageSpec("mlx-lm", context?.hasUv ?? false, true),
  },
  {
    kind: "lm-studio",
    displayName: "LM Studio",
    description: "Desktop & headless local model manager (lms CLI) with GGUF and MLX runtimes.",
    defaultPort: 1234,
    binaries: ["lms"],
    versionArgs: ["version"],
    capabilities: {
      canInstall: false,
      canStartStop: true,
      canUpdate: false,
      canCheckUpdates: false,
      canPullModels: true,
      canLoadUnload: true,
      canDeleteModels: false,
    },
    supportedPlatforms: ["linux", "darwin", "win32"],
    checkCompatibility: (hardware) => ({
      supported:
        hardware.platform === "linux" ||
        hardware.platform === "darwin" ||
        hardware.platform === "win32",
      platforms: [...platformLabels(["linux", "darwin", "win32"])],
    }),
    installHint: () => "Install LM Studio from https://lmstudio.ai and enable the `lms` CLI",
    buildStart: (binaryPath, config) => {
      const args: string[] = [
        "server",
        "start",
        "--port",
        String(enginePort({ defaultPort: 1234 }, config)),
        ...parseExtraArgs(config.extraArgs),
      ];
      return { command: binaryPath, args };
    },
  },
  {
    kind: "vllm",
    displayName: "vLLM",
    description: "High-throughput PagedAttention inference server for NVIDIA / Linux GPU hosts.",
    defaultPort: 8000,
    binaries: ["vllm"],
    versionArgs: ["--version"],
    capabilities: {
      canInstall: true,
      canStartStop: true,
      canUpdate: true,
      canCheckUpdates: true,
      canPullModels: false,
      canLoadUnload: false,
      canDeleteModels: false,
    },
    supportedPlatforms: ["linux"],
    hardwareRequirement: "Linux with NVIDIA CUDA GPU",
    checkCompatibility: (hardware) => {
      const platforms = ["Linux"];
      const requirement = "Linux with NVIDIA CUDA GPU";
      if (hardware.platform !== "linux") {
        return {
          supported: false,
          reason: "vLLM GPU serving requires Linux with an NVIDIA CUDA GPU.",
          platforms,
          hardwareRequirement: requirement,
        };
      }
      if (hardware.gpuVendor !== "nvidia") {
        return {
          supported: false,
          reason: "vLLM requires an NVIDIA CUDA GPU on Linux.",
          platforms,
          hardwareRequirement: requirement,
        };
      }
      return {
        supported: true,
        platforms,
        hardwareRequirement: requirement,
      };
    },
    installHint: () => "uv tool install --upgrade vllm  (or pip3 install -U vllm)",
    buildInstall: (context) => {
      if (context.platform !== "linux") return undefined;
      const spec = pythonPackageSpec("vllm", context.hasUv, false);
      return {
        kind: "command",
        command: spec.command,
        args: spec.args,
        summary: context.hasUv ? "Installing vLLM via uv tool" : "Installing vLLM via pip3",
      };
    },
    updateSource: {
      kind: "pypi",
      packageName: "vllm",
    },
    buildStart: (binaryPath, config) => {
      const args: string[] = ["serve"];
      if (config.model?.trim()) args.push(config.model.trim());
      args.push(
        "--host",
        engineHost(config),
        "--port",
        String(enginePort({ defaultPort: 8000 }, config)),
      );
      if (config.contextLength) args.push("--max-model-len", String(config.contextLength));
      if (config.kvCacheQuant === "fp8") args.push("--kv-cache-dtype", "fp8");
      if (
        config.memoryLimitGb !== undefined &&
        config.memoryLimitGb > 0 &&
        config.memoryLimitGb <= 1
      ) {
        args.push("--gpu-memory-utilization", String(config.memoryLimitGb));
      }
      args.push(...parseExtraArgs(config.extraArgs));
      return { command: binaryPath, args };
    },
    buildUpdate: (_binaryPath, _platform, context) =>
      pythonPackageSpec("vllm", context?.hasUv ?? false, true),
  },
  {
    kind: "sglang",
    displayName: "SGLang",
    description:
      "RadixAttention serving engine for fast prefix-cached multi-turn coding workloads.",
    defaultPort: 30000,
    binaries: ["sglang"],
    versionArgs: ["--version"],
    capabilities: {
      canInstall: true,
      canStartStop: true,
      canUpdate: true,
      canCheckUpdates: true,
      canPullModels: false,
      canLoadUnload: false,
      canDeleteModels: false,
    },
    supportedPlatforms: ["linux"],
    hardwareRequirement: "Linux with NVIDIA CUDA GPU",
    checkCompatibility: (hardware) => {
      const platforms = ["Linux"];
      const requirement = "Linux with NVIDIA CUDA GPU";
      if (hardware.platform !== "linux") {
        return {
          supported: false,
          reason: "SGLang requires Linux with an NVIDIA CUDA GPU.",
          platforms,
          hardwareRequirement: requirement,
        };
      }
      if (hardware.gpuVendor !== "nvidia") {
        return {
          supported: false,
          reason: "SGLang requires an NVIDIA CUDA GPU on Linux.",
          platforms,
          hardwareRequirement: requirement,
        };
      }
      return {
        supported: true,
        platforms,
        hardwareRequirement: requirement,
      };
    },
    installHint: () =>
      "uv tool install --upgrade 'sglang[all]'  (or pip3 install -U 'sglang[all]')",
    buildInstall: (context) => {
      if (context.platform !== "linux") return undefined;
      const spec = pythonPackageSpec("sglang[all]", context.hasUv, false);
      return {
        kind: "command",
        command: spec.command,
        args: spec.args,
        summary: context.hasUv ? "Installing SGLang via uv tool" : "Installing SGLang via pip3",
      };
    },
    updateSource: {
      kind: "pypi",
      packageName: "sglang",
    },
    buildStart: (binaryPath, config) => {
      const args: string[] = [
        "launch_server",
        "--host",
        engineHost(config),
        "--port",
        String(enginePort({ defaultPort: 30000 }, config)),
      ];
      if (config.model?.trim()) args.push("--model-path", config.model.trim());
      if (config.contextLength) args.push("--context-length", String(config.contextLength));
      args.push(...parseExtraArgs(config.extraArgs));
      return { command: binaryPath, args };
    },
    buildUpdate: (_binaryPath, _platform, context) =>
      pythonPackageSpec("sglang", context?.hasUv ?? false, true),
  },
  {
    kind: "tensorfold",
    displayName: "TensorFold",
    description:
      "High-throughput local serving engine used by Mia AI recipes (currently built and run via Docker).",
    defaultPort: 8030,
    binaries: ["tensorfold", "tensorfold-serve"],
    versionArgs: ["--version"],
    capabilities: {
      canInstall: false,
      canStartStop: true,
      canUpdate: false,
      canCheckUpdates: false,
      canPullModels: false,
      canLoadUnload: false,
      canDeleteModels: false,
    },
    supportedPlatforms: ["linux", "darwin", "win32"],
    hardwareRequirement: "NVIDIA CUDA compute capability 8.9+ or macOS",
    checkCompatibility: (hardware) => {
      const platforms = ["Linux", "macOS", "Windows"];
      const requirement = "NVIDIA CUDA compute capability 8.9+ or macOS";
      if (hardware.platform === "darwin") {
        return {
          supported: true,
          platforms,
          hardwareRequirement: requirement,
        };
      }
      if (hardware.platform !== "linux" && hardware.platform !== "win32") {
        return {
          supported: false,
          reason: "TensorFold requires macOS or an NVIDIA GPU (CUDA compute capability 8.9+).",
          platforms,
          hardwareRequirement: requirement,
        };
      }
      if (hardware.gpuVendor !== "nvidia") {
        return {
          supported: false,
          reason:
            "TensorFold requires an NVIDIA GPU (CUDA compute capability 8.9+) on Linux/Windows.",
          platforms,
          hardwareRequirement: requirement,
        };
      }
      const cc = parseCudaComputeCapability(hardware.cudaComputeCapability);
      if (cc !== undefined && cc < 8.9) {
        return {
          supported: false,
          reason: `TensorFold requires NVIDIA CUDA compute capability 8.9+ (Ada/Hopper/Blackwell), detected ${hardware.cudaComputeCapability}.`,
          platforms,
          hardwareRequirement: requirement,
        };
      }
      return {
        supported: true,
        platforms,
        hardwareRequirement: requirement,
      };
    },
    installHint: () =>
      "No standalone installer published yet. Build and run via Docker using Mia AI recipes at https://mia-ai.net/models",
    buildStart: (binaryPath, config) => {
      const args: string[] = [
        "--host",
        engineHost(config),
        "--port",
        String(enginePort({ defaultPort: 8030 }, config)),
      ];
      if (config.model?.trim()) {
        args.push("--model", config.model.trim());
      }
      args.push(...parseExtraArgs(config.extraArgs));
      return { command: binaryPath, args };
    },
  },
  {
    kind: "omega",
    displayName: "Omega Stack",
    description: "Pure seeded-Omega native serving stack (omega-router / q36-serve / ollm).",
    defaultPort: 18090,
    binaries: ["omega-router", "q36-35b", "q36-serve", "ollm"],
    versionArgs: ["--version"],
    capabilities: {
      canInstall: false,
      canStartStop: true,
      canUpdate: false,
      canCheckUpdates: false,
      canPullModels: false,
      canLoadUnload: false,
      canDeleteModels: false,
    },
    supportedPlatforms: ["linux", "darwin"],
    checkCompatibility: (hardware) => {
      const supported = hardware.platform === "linux" || hardware.platform === "darwin";
      return {
        supported,
        ...(supported ? {} : { reason: "Omega Stack is supported on Linux and macOS." }),
        platforms: ["Linux", "macOS"],
      };
    },
    installHint: () => "Install omega-router or ollm into ~/.local/bin",
    buildStart: (binaryPath, config) => {
      const args: string[] = [];
      if (binaryPath.endsWith("ollm")) {
        args.push("serve", "--port", String(enginePort({ defaultPort: 18090 }, config)));
      }
      args.push(...parseExtraArgs(config.extraArgs));
      return { command: binaryPath, args };
    },
  },
];

export function getLocalEngineAdapter(kind: LocalEngineKind): LocalEngineAdapter {
  const found = LOCAL_ENGINE_ADAPTERS.find((adapter) => adapter.kind === kind);
  if (!found) {
    throw new Error(`Unknown local engine kind: ${String(kind)}`);
  }
  return found;
}
