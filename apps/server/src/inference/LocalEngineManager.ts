// @effect-diagnostics nodeBuiltinImport:off -- manages long-lived local inference engine child processes with PID tracking and stdout/stderr ring buffers.
// @effect-diagnostics globalTimers:off -- bounded process-exit kill timers inside Promise wrappers for Node ChildProcess.
import * as NodeChildProcess from "node:child_process";
import * as NodeFS from "node:fs";
import * as NodeOS from "node:os";
import * as NodePath from "node:path";

import * as HostProcess from "@t3tools/shared/HostProcess";

import {
  InferenceServerId,
  LocalEngineError,
  type LocalEngineCheckUpdatesInput,
  type LocalEngineCheckUpdatesResult,
  type LocalEngineControlInput,
  type LocalEngineControlResult,
  type LocalEngineGetLogsInput,
  type LocalEngineGetLogsResult,
  type LocalEngineGpuVendor,
  type LocalEngineInstallCancelInput,
  type LocalEngineInstallSnapshot,
  type LocalEngineInstallStartInput,
  type LocalEngineInstallState,
  type LocalEngineInstallSubscribeInput,
  type LocalEngineKind,
  type LocalEngineLaunchConfig,
  type LocalEngineManageModelInput,
  type LocalEngineManageModelResult,
  type LocalEngineModel,
  type LocalEngineSaveConfigInput,
  type LocalEngineSaveConfigResult,
  type LocalEnginesListInput,
  type LocalEnginesListResult,
  type LocalEngineStatus,
  type LocalEngineUpdateCheckEntry,
  type LocalEngineUpdateInput,
  type LocalEngineUpdateResult,
  type LocalEngineUpdateStatus,
  type LocalHostHardware,
} from "@t3tools/contracts";
import * as Clock from "effect/Clock";
import * as Context from "effect/Context";
import * as DateTime from "effect/DateTime";
import * as Duration from "effect/Duration";
import * as Effect from "effect/Effect";
import * as Fiber from "effect/Fiber";
import * as Layer from "effect/Layer";
import * as Option from "effect/Option";
import * as Schedule from "effect/Schedule";
import * as Schema from "effect/Schema";
import * as Stream from "effect/Stream";
import * as SubscriptionRef from "effect/SubscriptionRef";
import { HttpClient, HttpClientRequest } from "effect/http";

import { ServerConfig } from "../config.ts";
import * as Settings from "../serverSettings.ts";
import * as InferenceServerRegistry from "./InferenceServerRegistry.ts";
import {
  LOCAL_ENGINE_ADAPTERS,
  engineBaseUrl,
  enginePort,
  engineServerId,
  getLocalEngineAdapter,
  isEngineUpdateAvailable,
  parseOllamaList,
  parseOllamaPs,
  parseVersionOutput,
  withNoTelemetryEnv,
  type GitHubReleaseAssetInfo,
  type LocalEngineAdapter,
  type LocalEngineInstallContext,
  type LocalEngineInstallSpec,
  type LocalEngineUpdateSource,
} from "./LocalEngineAdapters.ts";

const MAX_LOG_LINES = 200;
const MAX_INSTALL_LOG_LINES = 250;
const PROBE_TIMEOUT = Duration.millis(1200);
const UPDATE_CHECK_HTTP_TIMEOUT = Duration.seconds(12);
const ARCHIVE_DOWNLOAD_TIMEOUT = Duration.minutes(15);
const CMD_TIMEOUT_MS = 8_000;
const UPDATE_TIMEOUT_MS = 300_000;
const INSTALL_TIMEOUT_MS = 900_000;
const MODEL_OP_TIMEOUT_MS = 300_000;
const UPDATE_CACHE_TTL_MS = 6 * 60 * 60_000;
const PERIODIC_UPDATE_CHECK_INTERVAL = Duration.hours(6);

const LmStudioListItem = Schema.Struct({
  modelKey: Schema.optional(Schema.String),
  path: Schema.optional(Schema.String),
  sizeBytes: Schema.optional(Schema.Number),
  quantization: Schema.optional(Schema.Struct({ name: Schema.optional(Schema.String) })),
});
const decodeLmStudioList = Schema.decodeUnknownOption(
  Schema.fromJsonString(Schema.Array(LmStudioListItem)),
);
const OllamaLoadBody = Schema.fromJsonString(
  Schema.Struct({
    model: Schema.String,
    prompt: Schema.String,
    keep_alive: Schema.String,
  }),
);
const encodeOllamaLoadBody = Schema.encodeSync(OllamaLoadBody);
const decodeSavedConfigs = Schema.decodeUnknownOption(Schema.fromJsonString(Schema.Unknown));
const encodeJsonUnknown = Schema.encodeUnknownOption(Schema.fromJsonString(Schema.Unknown));

const GitHubReleaseAssetSchema = Schema.Struct({
  name: Schema.String,
  browser_download_url: Schema.String,
});
const GitHubReleaseSchema = Schema.Struct({
  tag_name: Schema.String,
  html_url: Schema.optional(Schema.String),
  assets: Schema.optional(Schema.Array(GitHubReleaseAssetSchema)),
});
const decodeGitHubRelease = Schema.decodeUnknownOption(Schema.fromJsonString(GitHubReleaseSchema));
const decodeGitHubReleaseList = Schema.decodeUnknownOption(
  Schema.fromJsonString(Schema.Array(GitHubReleaseSchema)),
);
const PyPiPackageSchema = Schema.Struct({
  info: Schema.Struct({
    version: Schema.String,
    project_url: Schema.optional(Schema.String),
    home_page: Schema.optional(Schema.String),
  }),
});
const decodePyPiPackage = Schema.decodeUnknownOption(Schema.fromJsonString(PyPiPackageSchema));
const isLocalEngineError = Schema.is(LocalEngineError);

interface ManagedProcess {
  readonly child: NodeChildProcess.ChildProcess;
  readonly pid: number;
  readonly logs: string[];
  lastError?: string;
}

interface ActiveInstall {
  readonly fiber: Fiber.Fiber<void, never>;
}

type SavedConfigs = Partial<Record<LocalEngineKind, LocalEngineLaunchConfig>>;

export class LocalEngineManager extends Context.Service<
  LocalEngineManager,
  {
    readonly list: (
      input: LocalEnginesListInput,
    ) => Effect.Effect<LocalEnginesListResult, LocalEngineError>;
    readonly control: (
      input: LocalEngineControlInput,
    ) => Effect.Effect<LocalEngineControlResult, LocalEngineError>;
    readonly update: (
      input: LocalEngineUpdateInput,
    ) => Effect.Effect<LocalEngineUpdateResult, LocalEngineError>;
    readonly checkUpdates: (
      input: LocalEngineCheckUpdatesInput,
    ) => Effect.Effect<LocalEngineCheckUpdatesResult, LocalEngineError>;
    readonly installStart: (
      input: LocalEngineInstallStartInput,
    ) => Effect.Effect<LocalEngineInstallState, LocalEngineError>;
    readonly installCancel: (
      input: LocalEngineInstallCancelInput,
    ) => Effect.Effect<LocalEngineInstallState, LocalEngineError>;
    readonly installSubscribe: (
      input: LocalEngineInstallSubscribeInput,
    ) => Stream.Stream<LocalEngineInstallSnapshot, LocalEngineError>;
    readonly manageModel: (
      input: LocalEngineManageModelInput,
    ) => Effect.Effect<LocalEngineManageModelResult, LocalEngineError>;
    readonly saveConfig: (
      input: LocalEngineSaveConfigInput,
    ) => Effect.Effect<LocalEngineSaveConfigResult, LocalEngineError>;
    readonly getLogs: (
      input: LocalEngineGetLogsInput,
    ) => Effect.Effect<LocalEngineGetLogsResult, LocalEngineError>;
  }
>()("t3/inference/LocalEngineManager") {}

function extraSearchDirs(): ReadonlyArray<string> {
  const home = NodeOS.homedir();
  return [
    NodePath.join(home, ".local", "bin"),
    NodePath.join(home, ".local", "share", "strata", "bin"),
    NodePath.join(home, ".local", "share", "basalt", "bin"),
    NodePath.join(home, ".local", "share", "llama.cpp"),
    NodePath.join(home, ".local", "opt", "q36"),
    NodePath.join(home, ".lmstudio", "bin"),
    NodePath.join(home, ".cargo", "bin"),
    "/opt/homebrew/bin",
    "/usr/local/bin",
    "/usr/bin",
  ];
}

function isExecutableFile(filePath: string, platform: NodeJS.Platform): boolean {
  try {
    const stat = NodeFS.statSync(filePath);
    if (!stat.isFile()) return false;
    if (platform === "win32") return true;
    NodeFS.accessSync(filePath, NodeFS.constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

function binaryCandidatesForPlatform(
  name: string,
  platform: NodeJS.Platform,
): ReadonlyArray<string> {
  if (platform !== "win32") return [name];
  if (/\.(exe|cmd|bat)$/i.test(name)) return [name];
  return [`${name}.exe`, `${name}.cmd`, `${name}.bat`, name];
}

function findBinary(
  candidates: ReadonlyArray<string>,
  platform: NodeJS.Platform,
): string | undefined {
  const pathDirs = (process.env.PATH ?? "").split(NodePath.delimiter).filter(Boolean);
  const dirs = [...new Set([...pathDirs, ...extraSearchDirs()])];
  for (const name of candidates) {
    if (NodePath.isAbsolute(name) && isExecutableFile(name, platform)) return name;
    const expanded = binaryCandidatesForPlatform(name, platform);
    for (const dir of dirs) {
      for (const candidate of expanded) {
        const full = NodePath.join(dir, candidate);
        if (isExecutableFile(full, platform)) return full;
      }
    }
  }
  return undefined;
}

function runCommandAsync(
  command: string,
  args: ReadonlyArray<string>,
  timeoutMs: number,
  options?: {
    readonly env?: Readonly<Record<string, string>>;
    readonly cwd?: string;
    readonly onOutput?: (chunk: string) => void;
    readonly signal?: AbortSignal;
  },
): Promise<{
  readonly exitCode: number;
  readonly stdout: string;
  readonly stderr: string;
  readonly cancelled: boolean;
}> {
  return new Promise((resolve) => {
    let stdout = "";
    let stderr = "";
    let settled = false;
    let cancelled = false;
    const finish = (exitCode: number) => {
      if (settled) return;
      settled = true;
      resolve({ exitCode, stdout, stderr, cancelled });
    };
    if (options?.signal?.aborted) {
      cancelled = true;
      finish(130);
      return;
    }
    let child: NodeChildProcess.ChildProcess;
    try {
      child = NodeChildProcess.spawn(command, [...args], {
        cwd: options?.cwd,
        env: withNoTelemetryEnv(process.env, options?.env),
        stdio: ["ignore", "pipe", "pipe"],
      });
    } catch (error) {
      stderr = error instanceof Error ? error.message : String(error);
      finish(1);
      return;
    }

    const terminate = () => {
      try {
        child.kill("SIGTERM");
      } catch {
        // Already exited.
      }
      setTimeout(() => {
        if (child.exitCode === null) {
          try {
            child.kill("SIGKILL");
          } catch {
            // Ignore.
          }
        }
      }, 2000);
    };

    const onAbort = () => {
      cancelled = true;
      terminate();
      finish(130);
    };
    options?.signal?.addEventListener("abort", onAbort, { once: true });

    const timer = setTimeout(() => {
      terminate();
      stderr += `\nTimed out after ${Math.round(timeoutMs / 1000)}s.`;
      finish(124);
    }, timeoutMs);

    const cleanup = () => {
      clearTimeout(timer);
      options?.signal?.removeEventListener("abort", onAbort);
    };

    child.stdout?.on("data", (chunk: Buffer | string) => {
      const text = chunk.toString();
      if (stdout.length < 256_000) stdout += text;
      options?.onOutput?.(text);
    });
    child.stderr?.on("data", (chunk: Buffer | string) => {
      const text = chunk.toString();
      if (stderr.length < 256_000) stderr += text;
      options?.onOutput?.(text);
    });
    child.on("error", (err) => {
      cleanup();
      stderr += err.message;
      finish(1);
    });
    child.on("close", (code) => {
      cleanup();
      finish(code ?? 1);
    });
  });
}

function detectLinuxDrmGpuVendor(): LocalEngineGpuVendor | undefined {
  try {
    const entries = NodeFS.readdirSync("/sys/class/drm");
    for (const entry of entries) {
      if (!/^card\d+$/.test(entry)) continue;
      const vendorPath = NodePath.join("/sys/class/drm", entry, "device", "vendor");
      if (!NodeFS.existsSync(vendorPath)) continue;
      const vendor = NodeFS.readFileSync(vendorPath, "utf8").trim().toLowerCase();
      if (vendor === "0x10de") return "nvidia";
      if (vendor === "0x1002") return "amd";
      if (vendor === "0x8086") return "intel";
    }
  } catch {
    // Non-fatal: sysfs may be unavailable in containers.
  }
  return undefined;
}

async function detectHardware(
  platform: NodeJS.Platform,
  arch: NodeJS.Architecture,
): Promise<LocalHostHardware> {
  const cpus = NodeOS.cpus();
  const cpuModel = cpus[0]?.model?.trim() || undefined;
  const totalMemoryBytes = NodeOS.totalmem();
  const freeMemoryBytes = NodeOS.freemem();
  const unifiedMemory = platform === "darwin" && arch === "arm64";

  let gpuName: string | undefined;
  let gpuVendor: LocalEngineGpuVendor | undefined;
  let cudaComputeCapability: string | undefined;
  let vramTotalBytes: number | undefined;
  let vramUsedBytes: number | undefined;

  if (unifiedMemory) {
    gpuName = cpuModel ? `${cpuModel} (Unified Memory)` : "Apple Silicon (Unified Memory)";
    gpuVendor = "apple";
    vramTotalBytes = totalMemoryBytes;
    vramUsedBytes = Math.max(0, totalMemoryBytes - freeMemoryBytes);
  } else {
    const nvidia = await runCommandAsync(
      "nvidia-smi",
      ["--query-gpu=name,memory.total,memory.used,compute_cap", "--format=csv,noheader,nounits"],
      2500,
    );
    if (nvidia.exitCode === 0 && nvidia.stdout.trim().length > 0) {
      const firstLine = nvidia.stdout.trim().split(/\r?\n/)[0] ?? "";
      const parts = firstLine.split(",").map((p) => p.trim());
      if (parts[0]) gpuName = parts[0];
      gpuVendor = "nvidia";
      const totalMiB = Number(parts[1]);
      const usedMiB = Number(parts[2]);
      if (Number.isFinite(totalMiB) && totalMiB > 0) {
        vramTotalBytes = Math.round(totalMiB * 1024 * 1024);
      }
      if (Number.isFinite(usedMiB) && usedMiB >= 0) {
        vramUsedBytes = Math.round(usedMiB * 1024 * 1024);
      }
      if (parts[3] && /^\d+(?:\.\d+)?$/.test(parts[3])) {
        cudaComputeCapability = parts[3];
      }
    } else if (platform === "linux") {
      gpuVendor = detectLinuxDrmGpuVendor();
    }
  }

  return {
    platform,
    arch,
    ...(cpuModel ? { cpuModel } : {}),
    cpuCores: cpus.length,
    totalMemoryBytes,
    freeMemoryBytes,
    ...(gpuName ? { gpuName } : {}),
    ...(gpuVendor ? { gpuVendor } : {}),
    ...(cudaComputeCapability ? { cudaComputeCapability } : {}),
    ...(vramTotalBytes !== undefined ? { vramTotalBytes } : {}),
    ...(vramUsedBytes !== undefined ? { vramUsedBytes } : {}),
    unifiedMemory,
  };
}

/** Scan Hugging Face cache for local MLX / GGUF repos (best-effort, fast). */
function scanHuggingFaceCacheModels(filterMlx: boolean): ReadonlyArray<LocalEngineModel> {
  const hubDir = NodePath.join(NodeOS.homedir(), ".cache", "huggingface", "hub");
  try {
    const entries = NodeFS.readdirSync(hubDir, { withFileTypes: true });
    const models: LocalEngineModel[] = [];
    for (const entry of entries) {
      if (!entry.isDirectory() || !entry.name.startsWith("models--")) continue;
      const repoId = entry.name.slice("models--".length).replace(/--/g, "/");
      if (filterMlx && !repoId.toLowerCase().includes("mlx")) continue;
      models.push({ id: repoId });
    }
    return models.slice(0, 64);
  } catch {
    return [];
  }
}

function appendLogLines(buffer: string[], chunk: string, maxLines = MAX_LOG_LINES) {
  const lines = chunk.split(/\r?\n/);
  for (const line of lines) {
    if (line.length === 0) continue;
    buffer.push(line);
    if (buffer.length > maxLines) {
      buffer.splice(0, buffer.length - maxLines);
    }
  }
}

function loadSavedConfigsFromDisk(configPath: string): SavedConfigs {
  try {
    const raw = NodeFS.readFileSync(configPath, "utf8");
    const decoded = decodeSavedConfigs(raw);
    if (Option.isSome(decoded) && typeof decoded.value === "object" && decoded.value !== null) {
      return decoded.value as SavedConfigs;
    }
    return {};
  } catch {
    return {};
  }
}

function writeSavedConfigsToDisk(configPath: string, configs: SavedConfigs): void {
  const encoded = encodeJsonUnknown(configs);
  if (Option.isNone(encoded)) return;
  try {
    NodeFS.mkdirSync(NodePath.dirname(configPath), { recursive: true });
    NodeFS.writeFileSync(configPath, encoded.value, "utf8");
  } catch {
    // Non-fatal: keep in-memory config if disk write fails.
  }
}

function findFileRecursively(
  rootDir: string,
  targetName: string,
  maxDepth = 4,
): string | undefined {
  if (maxDepth < 0) return undefined;
  let entries: NodeFS.Dirent[];
  try {
    entries = NodeFS.readdirSync(rootDir, { withFileTypes: true });
  } catch {
    return undefined;
  }
  for (const entry of entries) {
    if (entry.isFile() && entry.name === targetName) {
      return NodePath.join(rootDir, entry.name);
    }
  }
  for (const entry of entries) {
    if (entry.isDirectory()) {
      const nested = findFileRecursively(
        NodePath.join(rootDir, entry.name),
        targetName,
        maxDepth - 1,
      );
      if (nested) return nested;
    }
  }
  return undefined;
}

function resolveUnpackedProjectRoot(installDir: string): string {
  try {
    const topEntries = NodeFS.readdirSync(installDir, { withFileTypes: true }).filter(
      (e) => e.isDirectory() && !e.name.startsWith("."),
    );
    if (topEntries.length === 1 && topEntries[0]) {
      const candidate = NodePath.join(installDir, topEntries[0].name);
      if (NodeFS.existsSync(NodePath.join(candidate, "pyproject.toml"))) {
        return candidate;
      }
    }
  } catch {
    // Use installDir as root.
  }
  return installDir;
}

function linkInstalledBinaries(
  installDir: string,
  binDir: string,
  symlinkBinaries: ReadonlyArray<{ readonly binaryName: string; readonly linkName: string }>,
  platform: NodeJS.Platform,
  logs: string[],
): void {
  NodeFS.mkdirSync(binDir, { recursive: true });
  for (const bin of symlinkBinaries) {
    const located = findFileRecursively(installDir, bin.binaryName);
    if (!located) continue;
    if (platform !== "win32") {
      try {
        NodeFS.chmodSync(located, 0o755);
      } catch {
        // Ignore chmod failures.
      }
    }
    const linkPath = NodePath.join(binDir, bin.linkName);
    try {
      NodeFS.rmSync(linkPath, { force: true });
    } catch {
      // Ignore if missing.
    }
    try {
      NodeFS.symlinkSync(located, linkPath);
      appendLogLines(logs, `[m3] linked ${linkPath} -> ${located}`, MAX_INSTALL_LOG_LINES);
    } catch {
      // Windows without symlink privilege: keep binary in share/bin search path.
    }
  }
}

function removeDirBestEffort(dir: string): void {
  try {
    NodeFS.rmSync(dir, { recursive: true, force: true });
  } catch {
    // Best-effort cleanup.
  }
}

const make = Effect.gen(function* () {
  const config = yield* ServerConfig;
  const httpClient = yield* HttpClient.HttpClient;
  const settingsService = yield* Settings.ServerSettingsService;
  const inferenceServers = yield* InferenceServerRegistry.InferenceServerRegistry;
  const hostPlatform = yield* HostProcess.Platform;
  const hostArch = yield* HostProcess.Architecture;
  const serviceScope = yield* Effect.scope;
  const currentContext = yield* Effect.context<never>();
  const runForkWithContext = Effect.runForkWith(currentContext);

  const configPath = NodePath.join(config.stateDir, "local-engines.json");
  const managed = new Map<LocalEngineKind, ManagedProcess>();
  const versionCache = new Map<string, string | undefined>();
  const updateStatusCache = new Map<LocalEngineKind, LocalEngineUpdateStatus>();
  const activeInstalls = new Map<LocalEngineKind, ActiveInstall>();
  const installStatesRef = yield* SubscriptionRef.make<
    ReadonlyMap<LocalEngineKind, LocalEngineInstallState>
  >(new Map());
  const savedConfigs: SavedConfigs = loadSavedConfigsFromDisk(configPath);

  const persistConfigs = () => writeSavedConfigsToDisk(configPath, savedConfigs);

  // Clean up any child processes or active installs we spawned when the server shuts down.
  yield* Effect.addFinalizer(() =>
    Effect.gen(function* () {
      for (const active of activeInstalls.values()) {
        yield* Fiber.interrupt(active.fiber).pipe(Effect.ignore);
      }
      activeInstalls.clear();
      yield* Effect.sync(() => {
        for (const proc of managed.values()) {
          try {
            proc.child.kill("SIGTERM");
          } catch {
            // Process already exited.
          }
        }
        managed.clear();
      });
    }),
  );

  const setInstallState = Effect.fn("LocalEngineManager.setInstallState")(function* (
    state: LocalEngineInstallState,
  ) {
    yield* SubscriptionRef.update(installStatesRef, (current) => {
      const next = new Map(current);
      next.set(state.kind, state);
      return next;
    });
  });

  const getInstallState = Effect.fn("LocalEngineManager.getInstallState")(function* (
    kind: LocalEngineKind,
  ) {
    const map = yield* SubscriptionRef.get(installStatesRef);
    return map.get(kind);
  });

  const fetchTextWithHeaders = Effect.fn("LocalEngineManager.fetchTextWithHeaders")(function* (
    url: string,
    timeout: Duration.Duration,
  ) {
    const request = HttpClientRequest.get(url).pipe(
      HttpClientRequest.setHeader("User-Agent", "m3code"),
      HttpClientRequest.setHeader("Accept", "application/vnd.github+json, application/json"),
    );
    return yield* httpClient.execute(request).pipe(
      Effect.mapError((err) => new LocalEngineError({ message: String(err) })),
      Effect.flatMap((response) => {
        if (response.status < 200 || response.status >= 300) {
          return Effect.fail(
            new LocalEngineError({ message: `HTTP ${response.status} fetching ${url}` }),
          );
        }
        return response.stream.pipe(
          Stream.decodeText(),
          Stream.mkString,
          Effect.mapError((err) => new LocalEngineError({ message: String(err) })),
        );
      }),
      Effect.timeout(timeout),
      Effect.mapError((err) =>
        isLocalEngineError(err) ? err : new LocalEngineError({ message: String(err) }),
      ),
    );
  });

  const fetchGitHubReleaseInfo = Effect.fn("LocalEngineManager.fetchGitHubReleaseInfo")(function* (
    repo: string,
    prereleasePrefix?: string,
  ) {
    if (prereleasePrefix) {
      const body = yield* fetchTextWithHeaders(
        `https://api.github.com/repos/${repo}/releases?per_page=10`,
        UPDATE_CHECK_HTTP_TIMEOUT,
      );
      const decoded = decodeGitHubReleaseList(body);
      if (Option.isNone(decoded)) {
        return yield* new LocalEngineError({
          message: `Could not parse GitHub releases for ${repo}`,
        });
      }
      const match = decoded.value.find((rel) => rel.tag_name.startsWith(prereleasePrefix));
      if (!match) {
        return yield* new LocalEngineError({
          message: `No release matching prefix "${prereleasePrefix}" found for ${repo}`,
        });
      }
      return {
        tagName: match.tag_name,
        releaseUrl: match.html_url ?? `https://github.com/${repo}/releases/tag/${match.tag_name}`,
        assets: (match.assets ?? []).map((asset): GitHubReleaseAssetInfo => ({
          name: asset.name,
          downloadUrl: asset.browser_download_url,
        })),
      };
    }

    const body = yield* fetchTextWithHeaders(
      `https://api.github.com/repos/${repo}/releases/latest`,
      UPDATE_CHECK_HTTP_TIMEOUT,
    );
    const decoded = decodeGitHubRelease(body);
    if (Option.isNone(decoded)) {
      return yield* new LocalEngineError({
        message: `Could not parse GitHub latest release for ${repo}`,
      });
    }
    return {
      tagName: decoded.value.tag_name,
      releaseUrl:
        decoded.value.html_url ??
        `https://github.com/${repo}/releases/tag/${decoded.value.tag_name}`,
      assets: (decoded.value.assets ?? []).map((asset): GitHubReleaseAssetInfo => ({
        name: asset.name,
        downloadUrl: asset.browser_download_url,
      })),
    };
  });

  const fetchLatestVersionFromSource = Effect.fn("LocalEngineManager.fetchLatestVersionFromSource")(
    function* (source: LocalEngineUpdateSource) {
      if (source.kind === "github-release") {
        const release = yield* fetchGitHubReleaseInfo(source.repo, source.prereleasePrefix);
        return {
          latestVersion: release.tagName.replace(/^v(?=\d)/i, ""),
          releaseUrl: release.releaseUrl,
        };
      }
      const body = yield* fetchTextWithHeaders(
        `https://pypi.org/pypi/${source.packageName}/json`,
        UPDATE_CHECK_HTTP_TIMEOUT,
      );
      const decoded = decodePyPiPackage(body);
      if (Option.isNone(decoded)) {
        return yield* new LocalEngineError({
          message: `Could not parse PyPI metadata for ${source.packageName}`,
        });
      }
      return {
        latestVersion: decoded.value.info.version,
        releaseUrl: `https://pypi.org/project/${source.packageName}/${decoded.value.info.version}/`,
      };
    },
  );

  const downloadToFile = Effect.fn("LocalEngineManager.downloadToFile")(function* (
    kind: LocalEngineKind,
    url: string,
    destination: string,
    onProgress: (percent: number) => void,
  ) {
    const request = HttpClientRequest.get(url).pipe(
      HttpClientRequest.setHeader("User-Agent", "m3code"),
    );
    yield* httpClient.execute(request).pipe(
      Effect.mapError((err) => new LocalEngineError({ kind, message: String(err) })),
      Effect.flatMap((response) => {
        if (response.status < 200 || response.status >= 300) {
          return Effect.fail(
            new LocalEngineError({
              kind,
              message: `Download failed with HTTP ${response.status}`,
            }),
          );
        }
        const totalBytes = Number(response.headers["content-length"] ?? "0");
        NodeFS.mkdirSync(NodePath.dirname(destination), { recursive: true });
        const writer = NodeFS.createWriteStream(destination);
        let receivedBytes = 0;
        return response.stream.pipe(
          Stream.runForEach((chunk) =>
            Effect.sync(() => {
              receivedBytes += chunk.byteLength;
              writer.write(chunk);
              if (totalBytes > 0) {
                const pct = Math.min(
                  70,
                  Math.max(30, Math.round(30 + (receivedBytes / totalBytes) * 40)),
                );
                onProgress(pct);
              }
            }),
          ),
          Effect.mapError((err) => new LocalEngineError({ kind, message: String(err) })),
          Effect.ensuring(
            Effect.promise(
              () =>
                new Promise<void>((resolve) => {
                  writer.end(() => resolve());
                }),
            ),
          ),
        );
      }),
      Effect.timeout(ARCHIVE_DOWNLOAD_TIMEOUT),
      Effect.mapError((err) =>
        isLocalEngineError(err) ? err : new LocalEngineError({ kind, message: String(err) }),
      ),
    );
  });

  const probeModelsEndpoint = Effect.fnUntraced(function* (baseUrl: string) {
    return yield* httpClient.execute(HttpClientRequest.get(`${baseUrl}/models`)).pipe(
      Effect.flatMap((response) => {
        if (response.status < 200 || response.status >= 300) {
          return Effect.succeed({
            ok: response.status === 401 || response.status === 403,
            models: [] as string[],
          });
        }
        return response.stream.pipe(
          Stream.decodeText(),
          Stream.mkString,
          Effect.map((body) => {
            const parsed = InferenceServerRegistry.readModelList(body);
            return {
              ok: true,
              models: parsed ? parsed.models.map((m) => m.id) : [],
            };
          }),
        );
      }),
      Effect.timeoutOption(PROBE_TIMEOUT),
      Effect.map(Option.getOrUndefined),
      Effect.orElseSucceed(() => undefined),
    );
  });

  const getVersion = (binaryPath: string, versionArgs: ReadonlyArray<string>, fresh: boolean) =>
    Effect.promise(async () => {
      if (!fresh && versionCache.has(binaryPath)) {
        return versionCache.get(binaryPath);
      }
      const res = await runCommandAsync(binaryPath, versionArgs, 3500);
      const parsed = parseVersionOutput(res.stdout || res.stderr);
      versionCache.set(binaryPath, parsed);
      return parsed;
    });

  const buildInstallContext = (hardware: LocalHostHardware): LocalEngineInstallContext => ({
    platform: hostPlatform,
    arch: hostArch,
    hardware,
    hasBrew: findBinary(["brew"], hostPlatform) !== undefined,
    hasUv: findBinary(["uv"], hostPlatform) !== undefined,
    hasWinget: hostPlatform === "win32" && findBinary(["winget"], hostPlatform) !== undefined,
  });

  const inspectEngine = Effect.fnUntraced(function* (
    adapter: LocalEngineAdapter,
    hardware: LocalHostHardware,
    fresh: boolean,
    registeredServers: Readonly<
      Record<string, { readonly baseUrl: string; readonly enabled: boolean }>
    >,
  ) {
    const launchConfig: LocalEngineLaunchConfig = savedConfigs[adapter.kind] ?? {
      port: adapter.defaultPort,
      host: "127.0.0.1",
      autoRegister: true,
    };
    const baseUrl = engineBaseUrl(adapter, launchConfig);
    const binaryPath = findBinary(adapter.binaries, hostPlatform);
    const installed = binaryPath !== undefined;
    const version = installed
      ? yield* getVersion(binaryPath, adapter.versionArgs, fresh)
      : undefined;
    const compatibility = adapter.checkCompatibility(hardware);
    const updateStatus = updateStatusCache.get(adapter.kind);
    const installState = yield* getInstallState(adapter.kind);

    const proc = managed.get(adapter.kind);
    const managedAlive = proc !== undefined && proc.child.exitCode === null && !proc.child.killed;
    const httpProbe = yield* probeModelsEndpoint(baseUrl);
    const running = managedAlive || (httpProbe?.ok ?? false);

    let localModels: LocalEngineModel[] = [];
    let activeModels: string[] = [...(httpProbe?.models ?? [])];

    if (installed && binaryPath) {
      if (adapter.kind === "ollama") {
        const [listRes, psRes] = yield* Effect.promise(() =>
          Promise.all([
            runCommandAsync(binaryPath, ["list"], CMD_TIMEOUT_MS),
            running
              ? runCommandAsync(binaryPath, ["ps"], CMD_TIMEOUT_MS)
              : Promise.resolve({ exitCode: 1, stdout: "", stderr: "", cancelled: false }),
          ]),
        );
        if (listRes.exitCode === 0) {
          const parsedActive = psRes.exitCode === 0 ? parseOllamaPs(psRes.stdout) : [];
          if (parsedActive.length > 0) {
            activeModels = [...new Set([...parsedActive, ...activeModels])];
          }
          const activeSet = new Set(activeModels);
          localModels = parseOllamaList(listRes.stdout).map((m) => ({
            ...m,
            loaded: activeSet.has(m.id),
          }));
        }
      } else if (adapter.kind === "lm-studio") {
        const lsRes = yield* Effect.promise(() =>
          runCommandAsync(binaryPath, ["ls", "--json"], CMD_TIMEOUT_MS),
        );
        if (lsRes.exitCode === 0) {
          const decoded = decodeLmStudioList(lsRes.stdout);
          if (Option.isSome(decoded)) {
            const activeSet = new Set(activeModels);
            localModels = decoded.value
              .filter((item) => Boolean(item.modelKey || item.path))
              .map((item) => {
                const id = (item.modelKey ?? item.path)!;
                return {
                  id,
                  ...(typeof item.sizeBytes === "number" ? { sizeBytes: item.sizeBytes } : {}),
                  ...(item.quantization?.name ? { quantization: item.quantization.name } : {}),
                  loaded: activeSet.has(id),
                };
              });
          }
        }
      } else if (adapter.kind === "mlx") {
        const activeSet = new Set(activeModels);
        localModels = scanHuggingFaceCacheModels(true).map((m) => ({
          ...m,
          loaded: activeSet.has(m.id),
        }));
      }
    }

    // Include any actively served models from /v1/models that weren't in localModels.
    const seen = new Set(localModels.map((m) => m.id));
    for (const id of activeModels) {
      if (!seen.has(id)) {
        localModels.push({ id, loaded: true });
        seen.add(id);
      }
    }

    const normalizedBase = baseUrl.replace(/\/+$/, "");
    const registeredMatch = Object.entries(registeredServers).find(
      ([, cfg]) => cfg.baseUrl.replace(/\/+$/, "") === normalizedBase,
    );
    const registeredServerId = registeredMatch
      ? (registeredMatch[0] as LocalEngineStatus["registeredServerId"])
      : undefined;

    return {
      kind: adapter.kind,
      displayName: adapter.displayName,
      description: adapter.description,
      defaultPort: adapter.defaultPort,
      baseUrl,
      installed,
      ...(binaryPath ? { binaryPath } : {}),
      ...(version ? { version } : {}),
      installHint: adapter.installHint(hostPlatform),
      compatibility,
      ...(updateStatus ? { updateStatus } : {}),
      ...(installState ? { installState } : {}),
      running,
      managedByServer: managedAlive,
      ...(managedAlive && proc ? { pid: proc.pid } : {}),
      activeModels,
      localModels,
      launchConfig,
      capabilities: adapter.capabilities,
      ...(registeredServerId ? { registeredServerId } : {}),
      recentLogs: proc ? [...proc.logs] : [],
      ...(proc?.lastError ? { lastError: proc.lastError } : {}),
    } satisfies LocalEngineStatus;
  });

  const getRegisteredServers = Effect.fnUntraced(function* () {
    const settings = yield* settingsService.getSettings.pipe(Effect.option);
    return Option.isSome(settings) ? settings.value.inferenceServers : {};
  });

  const autoRegisterInGateway = Effect.fnUntraced(function* (
    adapter: LocalEngineAdapter,
    launchConfig: LocalEngineLaunchConfig,
  ) {
    if (launchConfig.autoRegister === false) return;
    const baseUrl = engineBaseUrl(adapter, launchConfig);
    const existing = yield* getRegisteredServers();
    const normalizedBase = baseUrl.replace(/\/+$/, "");
    const already = Object.entries(existing).find(
      ([, cfg]) => cfg.baseUrl.replace(/\/+$/, "") === normalizedBase,
    );
    if (already) {
      const [id, cfg] = already;
      if (!cfg.enabled) {
        yield* settingsService
          .updateSettings({ inferenceServers: { [id]: { ...cfg, enabled: true } } })
          .pipe(Effect.ignore);
      }
      yield* inferenceServers.refresh(InferenceServerId.make(id)).pipe(Effect.ignore);
      return;
    }
    const id = engineServerId(adapter.kind);
    yield* settingsService
      .updateSettings({
        inferenceServers: {
          [id]: {
            displayName: `${adapter.displayName} (Local)`,
            baseUrl,
            apiKey: "",
            enabled: true,
          },
        },
      })
      .pipe(Effect.ignore);
    yield* inferenceServers.refresh(id).pipe(Effect.ignore);
  });

  const stopManagedProcess = (kind: LocalEngineKind, binaryPath?: string) =>
    Effect.promise(async () => {
      const proc = managed.get(kind);
      if (proc) {
        try {
          proc.child.kill("SIGTERM");
        } catch {
          // Ignore already exited.
        }
        await new Promise<void>((resolve) => {
          if (proc.child.exitCode !== null) {
            resolve();
            return;
          }
          const timer = setTimeout(() => {
            try {
              proc.child.kill("SIGKILL");
            } catch {
              // Ignore.
            }
            resolve();
          }, 3000);
          proc.child.once("exit", () => {
            clearTimeout(timer);
            resolve();
          });
        });
        managed.delete(kind);
        return true;
      }
      if (kind === "lm-studio" && binaryPath) {
        const res = await runCommandAsync(binaryPath, ["server", "stop"], CMD_TIMEOUT_MS);
        return res.exitCode === 0;
      }
      return false;
    });

  const startManagedProcess = (
    adapter: LocalEngineAdapter,
    binaryPath: string,
    launchConfig: LocalEngineLaunchConfig,
  ) =>
    Effect.tryPromise({
      try: async () => {
        const spec = adapter.buildStart(binaryPath, launchConfig);
        if (adapter.kind === "lm-studio") {
          const res = await runCommandAsync(spec.command, spec.args, CMD_TIMEOUT_MS, {
            ...(spec.env ? { env: spec.env } : {}),
            ...(spec.cwd ? { cwd: spec.cwd } : {}),
          });
          if (res.exitCode !== 0) {
            throw new Error(
              res.stderr.trim() || res.stdout.trim() || "Failed to start LM Studio server.",
            );
          }
          return;
        }

        const child = NodeChildProcess.spawn(spec.command, [...spec.args], {
          cwd: spec.cwd,
          env: withNoTelemetryEnv(process.env, spec.env),
          stdio: ["ignore", "pipe", "pipe"],
        });
        if (!child.pid) {
          throw new Error(`Failed to spawn ${spec.command}`);
        }
        const entry: ManagedProcess = {
          child,
          pid: child.pid,
          logs: [`[m3] started ${spec.command} ${spec.args.join(" ")} (pid ${child.pid})`],
        };
        managed.set(adapter.kind, entry);
        child.stdout?.on("data", (chunk: Buffer | string) => {
          appendLogLines(entry.logs, chunk.toString());
        });
        child.stderr?.on("data", (chunk: Buffer | string) => {
          appendLogLines(entry.logs, chunk.toString());
        });
        child.on("error", (err) => {
          entry.lastError = err.message;
          appendLogLines(entry.logs, `[m3] process error: ${err.message}`);
        });
        child.on("exit", (code, signal) => {
          appendLogLines(
            entry.logs,
            `[m3] exited (code=${code ?? "null"}, signal=${signal ?? "null"})`,
          );
          if (code && code !== 0) {
            entry.lastError = `Exited with code ${code}`;
          }
        });
        // Give the server a brief moment to bind or fail immediately on bad flags.
        await new Promise((r) => setTimeout(r, 600));
        if (child.exitCode !== null && child.exitCode !== 0) {
          const tail = entry.logs.slice(-4).join("\n");
          throw new Error(tail || `${adapter.displayName} exited with code ${child.exitCode}.`);
        }
      },
      catch: (error) =>
        new LocalEngineError({
          kind: adapter.kind,
          message: error instanceof Error ? error.message : String(error),
        }),
    });

  const runInstallSpec = Effect.fn("LocalEngineManager.runInstallSpec")(function* (
    adapter: LocalEngineAdapter,
    spec: LocalEngineInstallSpec,
    context: LocalEngineInstallContext,
    startedAt: string,
  ) {
    const logs: string[] = [`[m3] ${spec.summary}`];
    let currentPercent = 10;
    let currentOperation = spec.summary;

    const publish = (
      phase: LocalEngineInstallState["phase"],
      extra?: Partial<Omit<LocalEngineInstallState, "kind" | "phase" | "logs">>,
    ) => {
      if (extra?.percent !== undefined) currentPercent = extra.percent;
      if (extra?.operation !== undefined) currentOperation = extra.operation;
      return setInstallState({
        kind: adapter.kind,
        phase,
        operation: currentOperation,
        percent: currentPercent,
        logs: [...logs],
        startedAt,
        ...extra,
      });
    };

    const failInstall = Effect.fnUntraced(function* (message: string) {
      const now = yield* DateTime.now;
      appendLogLines(logs, `[m3] install failed: ${message}`, MAX_INSTALL_LOG_LINES);
      yield* publish("failed", {
        finishedAt: DateTime.formatIso(now),
        error: message,
        message,
      });
    });

    const cancelInstall = Effect.fnUntraced(function* () {
      const now = yield* DateTime.now;
      appendLogLines(logs, "[m3] installation cancelled by user.", MAX_INSTALL_LOG_LINES);
      yield* publish("cancelled", {
        finishedAt: DateTime.formatIso(now),
        message: `Cancelled ${adapter.displayName} installation.`,
      });
    });

    if (spec.kind === "command") {
      yield* publish("running", { operation: spec.summary, percent: 20 });
      let chunkCount = 0;
      const pushOutput = (chunk: string) => {
        appendLogLines(logs, chunk, MAX_INSTALL_LOG_LINES);
        chunkCount += 1;
        if (chunkCount === 1 || chunkCount % 4 === 0) {
          runForkWithContext(publish("running"));
        }
      };

      const res = yield* Effect.promise((signal) =>
        runCommandAsync(spec.command, spec.args, INSTALL_TIMEOUT_MS, {
          ...(spec.env ? { env: spec.env } : {}),
          onOutput: pushOutput,
          signal,
        }),
      );

      if (res.cancelled) {
        yield* cancelInstall();
        return;
      }

      if (res.exitCode !== 0) {
        const tail = logs.slice(-6).join("\n");
        yield* failInstall(tail || `Installer exited with code ${res.exitCode}.`);
        return;
      }
    } else {
      // GitHub release archive installer (Basalt, non-brew llama.cpp)
      yield* publish("running", {
        operation: `Checking latest ${adapter.displayName} release`,
        percent: 15,
      });
      const releaseEither = yield* fetchGitHubReleaseInfo(spec.repo, spec.prereleasePrefix).pipe(
        Effect.result,
      );
      if (releaseEither._tag === "Failure") {
        yield* failInstall(releaseEither.failure.message);
        return;
      }
      const release = releaseEither.success;
      const asset = spec.selectAsset(release.assets, context);
      if (!asset) {
        yield* failInstall(
          `No compatible release archive found in ${spec.repo} (${release.tagName}) for ${context.platform}/${context.arch}.`,
        );
        return;
      }

      appendLogLines(
        logs,
        `[m3] selected ${asset.name} (${release.tagName})`,
        MAX_INSTALL_LOG_LINES,
      );
      yield* publish("running", {
        operation: `Downloading ${asset.name}`,
        percent: 30,
      });

      const home = NodeOS.homedir();
      const shareBase = NodePath.join(home, ".local", "share");
      const binDir = NodePath.join(home, ".local", "bin");
      const installDir = NodePath.join(shareBase, spec.installSubdir);
      const tmpDir = NodeFS.mkdtempSync(NodePath.join(NodeOS.tmpdir(), `m3-${adapter.kind}-`));
      const archivePath = NodePath.join(tmpDir, asset.name);

      const archiveFlow = Effect.gen(function* () {
        let lastPct = 30;
        const downloadEither = yield* downloadToFile(
          adapter.kind,
          asset.downloadUrl,
          archivePath,
          (pct) => {
            if (pct - lastPct >= 5) {
              lastPct = pct;
              runForkWithContext(publish("running", { percent: pct }));
            }
          },
        ).pipe(Effect.result);

        if (downloadEither._tag === "Failure") {
          yield* failInstall(downloadEither.failure.message);
          return false;
        }

        yield* publish("running", {
          operation: `Extracting ${asset.name}`,
          percent: 75,
        });
        NodeFS.mkdirSync(installDir, { recursive: true });
        const extractCmd = asset.name.endsWith(".zip")
          ? hostPlatform === "win32"
            ? {
                command: "powershell",
                args: [
                  "-NoProfile",
                  "-Command",
                  `Expand-Archive -Force -Path '${archivePath.replace(/'/g, "''")}' -DestinationPath '${installDir.replace(/'/g, "''")}'`,
                ],
              }
            : { command: "unzip", args: ["-o", archivePath, "-d", installDir] }
          : { command: "tar", args: ["-xzf", archivePath, "-C", installDir] };

        const extractRes = yield* Effect.promise((signal) =>
          runCommandAsync(extractCmd.command, extractCmd.args, UPDATE_TIMEOUT_MS, {
            onOutput: (chunk) => appendLogLines(logs, chunk, MAX_INSTALL_LOG_LINES),
            signal,
          }),
        );
        if (extractRes.cancelled) {
          yield* cancelInstall();
          return false;
        }
        if (extractRes.exitCode !== 0) {
          yield* failInstall(
            extractRes.stderr.trim() ||
              `Failed to extract ${asset.name} (exit ${extractRes.exitCode}).`,
          );
          return false;
        }

        const effectiveRoot = resolveUnpackedProjectRoot(installDir);

        if (spec.postInstallCommand) {
          const postSpec = spec.postInstallCommand(effectiveRoot, context);
          if (postSpec) {
            if (!findBinary([postSpec.command], hostPlatform)) {
              yield* failInstall(
                `Required tool '${postSpec.command}' was not found on PATH. Install ${postSpec.command} first and retry.`,
              );
              return false;
            }
            yield* publish("running", {
              operation: `Running ${postSpec.command} ${postSpec.args.join(" ")}`,
              percent: 85,
            });
            const postRes = yield* Effect.promise((signal) =>
              runCommandAsync(postSpec.command, postSpec.args, INSTALL_TIMEOUT_MS, {
                ...(postSpec.cwd ? { cwd: postSpec.cwd } : {}),
                ...(postSpec.env ? { env: postSpec.env } : {}),
                onOutput: (chunk) => {
                  appendLogLines(logs, chunk, MAX_INSTALL_LOG_LINES);
                  runForkWithContext(publish("running"));
                },
                signal,
              }),
            );
            if (postRes.cancelled) {
              yield* cancelInstall();
              return false;
            }
            if (postRes.exitCode !== 0) {
              yield* failInstall(
                postRes.stderr.trim() ||
                  `${postSpec.command} ${postSpec.args.join(" ")} failed (exit ${postRes.exitCode}).`,
              );
              return false;
            }
          }
        }

        yield* publish("running", {
          operation: `Linking ${adapter.displayName} binaries`,
          percent: 95,
        });
        linkInstalledBinaries(installDir, binDir, spec.symlinkBinaries, hostPlatform, logs);
        return true;
      }).pipe(Effect.ensuring(Effect.sync(() => removeDirBestEffort(tmpDir))));

      const ok = yield* archiveFlow;
      if (!ok) return;
    }

    // Clear version cache and verify installation.
    versionCache.clear();
    const detected = findBinary(adapter.binaries, hostPlatform);
    const now = yield* DateTime.now;
    const message = detected
      ? `Installed ${adapter.displayName} (${detected}).`
      : `Completed ${adapter.displayName} installer. Click Refresh if your shell PATH updates in a new session.`;
    appendLogLines(logs, `[m3] ${message}`, MAX_INSTALL_LOG_LINES);
    yield* publish("installed", {
      operation: `Installed ${adapter.displayName}`,
      percent: 100,
      finishedAt: DateTime.formatIso(now),
      message,
    });
  });

  const list = Effect.fn("LocalEngineManager.list")(function* (input: LocalEnginesListInput) {
    const fresh = input.fresh ?? false;
    const [hardware, registered, now] = yield* Effect.all([
      Effect.promise(() => detectHardware(hostPlatform, hostArch)),
      getRegisteredServers(),
      DateTime.now,
    ]);
    const engines = yield* Effect.forEach(
      LOCAL_ENGINE_ADAPTERS,
      (adapter) => inspectEngine(adapter, hardware, fresh, registered),
      { concurrency: "unbounded" },
    );
    return {
      hardware,
      engines,
      checkedAt: DateTime.formatIso(now),
    } satisfies LocalEnginesListResult;
  });

  const saveConfig = Effect.fn("LocalEngineManager.saveConfig")(function* (
    input: LocalEngineSaveConfigInput,
  ) {
    const adapter = getLocalEngineAdapter(input.kind);
    savedConfigs[input.kind] = {
      ...savedConfigs[input.kind],
      ...input.launchConfig,
    };
    persistConfigs();
    const [hardware, registered] = yield* Effect.all([
      Effect.promise(() => detectHardware(hostPlatform, hostArch)),
      getRegisteredServers(),
    ]);
    const engine = yield* inspectEngine(adapter, hardware, false, registered);
    return { engine } satisfies LocalEngineSaveConfigResult;
  });

  const control = Effect.fn("LocalEngineManager.control")(function* (
    input: LocalEngineControlInput,
  ) {
    const adapter = getLocalEngineAdapter(input.kind);
    if (input.launchConfig) {
      savedConfigs[input.kind] = {
        ...savedConfigs[input.kind],
        ...input.launchConfig,
      };
      persistConfigs();
    }
    const launchConfig: LocalEngineLaunchConfig = savedConfigs[input.kind] ?? {
      port: adapter.defaultPort,
      host: "127.0.0.1",
      autoRegister: true,
    };
    const binaryPath = findBinary(adapter.binaries, hostPlatform);
    if (!binaryPath) {
      return yield* new LocalEngineError({
        kind: input.kind,
        message: `${adapter.displayName} is not installed. Install it with: ${adapter.installHint(hostPlatform)}`,
      });
    }

    let message = "";
    if (input.action === "stop") {
      const stopped = yield* stopManagedProcess(input.kind, binaryPath);
      message = stopped
        ? `Stopped ${adapter.displayName}.`
        : `${adapter.displayName} is running externally (not started by M3 Code): stop it from its own service manager.`;
    } else if (input.action === "restart") {
      yield* stopManagedProcess(input.kind, binaryPath);
      yield* startManagedProcess(adapter, binaryPath, launchConfig);
      yield* autoRegisterInGateway(adapter, launchConfig);
      message = `Restarted ${adapter.displayName} on port ${enginePort(adapter, launchConfig)}.`;
    } else {
      if (managed.has(input.kind)) {
        yield* stopManagedProcess(input.kind, binaryPath);
      }
      yield* startManagedProcess(adapter, binaryPath, launchConfig);
      yield* autoRegisterInGateway(adapter, launchConfig);
      message = `Started ${adapter.displayName} on port ${enginePort(adapter, launchConfig)}.`;
    }

    const [hardware, registered] = yield* Effect.all([
      Effect.promise(() => detectHardware(hostPlatform, hostArch)),
      getRegisteredServers(),
    ]);
    const engine = yield* inspectEngine(adapter, hardware, false, registered);
    return { engine, message } satisfies LocalEngineControlResult;
  });

  const installStart = Effect.fn("LocalEngineManager.installStart")(function* (
    input: LocalEngineInstallStartInput,
  ) {
    const adapter = getLocalEngineAdapter(input.kind);
    const existing = yield* getInstallState(input.kind);
    if (existing?.phase === "running" && activeInstalls.has(input.kind)) {
      return existing;
    }

    const hardware = yield* Effect.promise(() => detectHardware(hostPlatform, hostArch));
    const compatibility = adapter.checkCompatibility(hardware);
    if (!compatibility.supported) {
      return yield* new LocalEngineError({
        kind: input.kind,
        message:
          compatibility.reason ??
          `${adapter.displayName} is not supported on ${hardware.platform}/${hardware.arch}.`,
      });
    }

    const context = buildInstallContext(hardware);
    const spec = adapter.buildInstall?.(context);
    if (!adapter.capabilities.canInstall || !spec) {
      return yield* new LocalEngineError({
        kind: input.kind,
        message: `Automatic installation is not available for ${adapter.displayName}. ${adapter.installHint(hostPlatform)}`,
      });
    }

    const now = yield* DateTime.now;
    const startedAt = DateTime.formatIso(now);
    const initialState: LocalEngineInstallState = {
      kind: input.kind,
      phase: "running",
      operation: spec.summary,
      percent: 5,
      logs: [`[m3] ${spec.summary}`],
      startedAt,
    };
    yield* setInstallState(initialState);

    const fiber = yield* runInstallSpec(adapter, spec, context, startedAt).pipe(
      Effect.ensuring(
        Effect.sync(() => {
          activeInstalls.delete(input.kind);
        }),
      ),
      Effect.forkIn(serviceScope),
    );
    activeInstalls.set(input.kind, { fiber });
    return initialState;
  });

  const installCancel = Effect.fn("LocalEngineManager.installCancel")(function* (
    input: LocalEngineInstallCancelInput,
  ) {
    const active = activeInstalls.get(input.kind);
    if (active) {
      activeInstalls.delete(input.kind);
      yield* Fiber.interrupt(active.fiber).pipe(Effect.ignore);
    }
    const now = yield* DateTime.now;
    const prev = yield* getInstallState(input.kind);
    const nextState: LocalEngineInstallState = {
      kind: input.kind,
      phase: "cancelled",
      operation: prev?.operation,
      percent: prev?.percent,
      logs: [...(prev?.logs ?? []), "[m3] installation cancelled by user."],
      ...(prev?.startedAt ? { startedAt: prev.startedAt } : {}),
      finishedAt: DateTime.formatIso(now),
      message: `Cancelled ${getLocalEngineAdapter(input.kind).displayName} installation.`,
    };
    yield* setInstallState(nextState);
    return nextState;
  });

  const installSubscribe = (
    input: LocalEngineInstallSubscribeInput,
  ): Stream.Stream<LocalEngineInstallSnapshot, LocalEngineError> =>
    SubscriptionRef.changes(installStatesRef).pipe(
      Stream.map((map) => {
        const states = input.kind
          ? (() => {
              const found = map.get(input.kind);
              return found ? [found] : [];
            })()
          : [...map.values()];
        return { states } satisfies LocalEngineInstallSnapshot;
      }),
    );

  const checkUpdates = Effect.fn("LocalEngineManager.checkUpdates")(function* (
    input: LocalEngineCheckUpdatesInput,
  ) {
    const force = input.force ?? false;
    const now = yield* DateTime.now;
    const nowIso = DateTime.formatIso(now);
    const nowMs = yield* Clock.currentTimeMillis;

    const targets = input.kind
      ? [getLocalEngineAdapter(input.kind)]
      : LOCAL_ENGINE_ADAPTERS.filter(
          (adapter) =>
            adapter.updateSource !== undefined &&
            findBinary(adapter.binaries, hostPlatform) !== undefined,
        );

    const updates = yield* Effect.forEach(
      targets,
      Effect.fnUntraced(function* (adapter) {
        const cached = updateStatusCache.get(adapter.kind);
        if (!force && cached) {
          const cachedMs = Date.parse(cached.checkedAt);
          if (Number.isFinite(cachedMs) && nowMs - cachedMs < UPDATE_CACHE_TTL_MS) {
            return { kind: adapter.kind, status: cached } satisfies LocalEngineUpdateCheckEntry;
          }
        }

        const binaryPath = findBinary(adapter.binaries, hostPlatform);
        const currentVersion = binaryPath
          ? yield* getVersion(binaryPath, adapter.versionArgs, true)
          : undefined;

        if (!adapter.updateSource) {
          const status: LocalEngineUpdateStatus = {
            checkedAt: nowIso,
            ...(currentVersion ? { currentVersion } : {}),
            updateAvailable: false,
          };
          updateStatusCache.set(adapter.kind, status);
          return { kind: adapter.kind, status } satisfies LocalEngineUpdateCheckEntry;
        }

        const result = yield* fetchLatestVersionFromSource(adapter.updateSource).pipe(
          Effect.result,
        );
        if (result._tag === "Failure") {
          const status: LocalEngineUpdateStatus = {
            checkedAt: nowIso,
            ...(currentVersion ? { currentVersion } : {}),
            updateAvailable: false,
            error: result.failure.message,
          };
          updateStatusCache.set(adapter.kind, status);
          return { kind: adapter.kind, status } satisfies LocalEngineUpdateCheckEntry;
        }

        const { latestVersion, releaseUrl } = result.success;
        const status: LocalEngineUpdateStatus = {
          checkedAt: nowIso,
          ...(currentVersion ? { currentVersion } : {}),
          latestVersion,
          updateAvailable: isEngineUpdateAvailable(currentVersion, latestVersion),
          releaseUrl,
        };
        updateStatusCache.set(adapter.kind, status);
        return { kind: adapter.kind, status } satisfies LocalEngineUpdateCheckEntry;
      }),
      { concurrency: 4 },
    );

    return {
      updates,
      checkedAt: nowIso,
    } satisfies LocalEngineCheckUpdatesResult;
  });

  // Periodic background update check fiber: strictly opt-in via enableLocalEngineUpdateChecks (off by default).
  yield* Effect.gen(function* () {
    const settings = yield* settingsService.getSettings.pipe(Effect.option);
    if (Option.isSome(settings) && settings.value.enableLocalEngineUpdateChecks) {
      yield* checkUpdates({ force: false }).pipe(Effect.ignore);
    }
  }).pipe(
    Effect.repeat(Schedule.spaced(PERIODIC_UPDATE_CHECK_INTERVAL)),
    Effect.delay(Duration.minutes(2)),
    Effect.forkIn(serviceScope),
  );

  const update = Effect.fn("LocalEngineManager.update")(function* (input: LocalEngineUpdateInput) {
    const adapter = getLocalEngineAdapter(input.kind);
    const binaryPath = findBinary(adapter.binaries, hostPlatform);
    if (!binaryPath) {
      return yield* new LocalEngineError({
        kind: input.kind,
        message: `${adapter.displayName} is not installed. Install with: ${adapter.installHint(hostPlatform)}`,
      });
    }
    const hardware = yield* Effect.promise(() => detectHardware(hostPlatform, hostArch));
    const installContext = buildInstallContext(hardware);
    const updateSpec = adapter.buildUpdate?.(binaryPath, hostPlatform, installContext);
    if (!updateSpec) {
      const installSpec = adapter.buildInstall?.(installContext);
      if (installSpec?.kind === "github-archive") {
        const previousVersion = yield* getVersion(binaryPath, adapter.versionArgs, true);
        const now = yield* DateTime.now;
        yield* runInstallSpec(adapter, installSpec, installContext, DateTime.formatIso(now));
        const finalState = yield* getInstallState(input.kind);
        if (finalState?.phase === "failed") {
          return yield* new LocalEngineError({
            kind: input.kind,
            message: finalState.error ?? `Failed to update ${adapter.displayName}.`,
          });
        }
        const refreshedBinary = findBinary(adapter.binaries, hostPlatform) ?? binaryPath;
        const newVersion = yield* getVersion(refreshedBinary, adapter.versionArgs, true);
        const changed = previousVersion !== newVersion;
        updateStatusCache.delete(input.kind);
        return {
          kind: input.kind,
          updated: changed || finalState?.phase === "installed",
          ...(previousVersion ? { previousVersion } : {}),
          ...(newVersion ? { newVersion } : {}),
          message: changed
            ? `Updated ${adapter.displayName} from ${previousVersion ?? "unknown"} to ${newVersion ?? "latest"}.`
            : `${adapter.displayName} is up to date (${newVersion ?? previousVersion ?? "installed"}).`,
          ...(finalState?.logs.length ? { output: finalState.logs.join("\n").slice(0, 8000) } : {}),
        } satisfies LocalEngineUpdateResult;
      }

      return yield* new LocalEngineError({
        kind: input.kind,
        message: `Automatic updates for ${adapter.displayName} are not configured on ${hostPlatform}. Update it using: ${adapter.installHint(hostPlatform)}`,
      });
    }

    const previousVersion = yield* getVersion(binaryPath, adapter.versionArgs, true);
    const res = yield* Effect.promise(() =>
      runCommandAsync(updateSpec.command, updateSpec.args, UPDATE_TIMEOUT_MS, {
        ...(updateSpec.env ? { env: updateSpec.env } : {}),
        ...(updateSpec.cwd ? { cwd: updateSpec.cwd } : {}),
      }),
    );
    const combinedOutput = [res.stdout.trim(), res.stderr.trim()].filter(Boolean).join("\n");
    if (res.exitCode !== 0) {
      return yield* new LocalEngineError({
        kind: input.kind,
        message: combinedOutput || `Update command failed with exit code ${res.exitCode}.`,
      });
    }
    const refreshedBinary = findBinary(adapter.binaries, hostPlatform) ?? binaryPath;
    const newVersion = yield* getVersion(refreshedBinary, adapter.versionArgs, true);
    const changed = previousVersion !== newVersion;
    updateStatusCache.delete(input.kind);
    return {
      kind: input.kind,
      updated: changed || res.exitCode === 0,
      ...(previousVersion ? { previousVersion } : {}),
      ...(newVersion ? { newVersion } : {}),
      message: changed
        ? `Updated ${adapter.displayName} from ${previousVersion ?? "unknown"} to ${newVersion ?? "latest"}.`
        : `${adapter.displayName} is up to date (${newVersion ?? previousVersion ?? "installed"}).`,
      ...(combinedOutput ? { output: combinedOutput.slice(0, 8000) } : {}),
    } satisfies LocalEngineUpdateResult;
  });

  const manageModel = Effect.fn("LocalEngineManager.manageModel")(function* (
    input: LocalEngineManageModelInput,
  ) {
    const adapter = getLocalEngineAdapter(input.kind);
    const binaryPath = findBinary(adapter.binaries, hostPlatform);
    if (!binaryPath) {
      return yield* new LocalEngineError({
        kind: input.kind,
        message: `${adapter.displayName} is not installed.`,
      });
    }

    let args: string[] | undefined;
    if (adapter.kind === "ollama") {
      switch (input.action) {
        case "pull":
          args = ["pull", input.model];
          break;
        case "delete":
          args = ["rm", input.model];
          break;
        case "unload":
          args = ["stop", input.model];
          break;
        case "load": {
          // Warm the model via Ollama's /api/generate with empty prompt so it stays loaded in memory.
          const launchConfig = savedConfigs.ollama ?? {
            port: adapter.defaultPort,
            host: "127.0.0.1",
          };
          const rootUrl = engineBaseUrl(adapter, launchConfig).replace(/\/v1$/, "");
          const payload = encodeOllamaLoadBody({
            model: input.model,
            prompt: "",
            keep_alive: "10m",
          });
          yield* httpClient
            .execute(
              HttpClientRequest.post(`${rootUrl}/api/generate`).pipe(
                HttpClientRequest.bodyText(payload, "application/json"),
              ),
            )
            .pipe(
              Effect.timeout(Duration.seconds(60)),
              Effect.mapError(
                (err) =>
                  new LocalEngineError({
                    kind: input.kind,
                    message: `Failed to load ${input.model} in Ollama: ${String(err)}`,
                  }),
              ),
            );
          const [hardware, registered] = yield* Effect.all([
            Effect.promise(() => detectHardware(hostPlatform, hostArch)),
            getRegisteredServers(),
          ]);
          const engine = yield* inspectEngine(adapter, hardware, false, registered);
          return {
            ok: true,
            message: `Loaded ${input.model} in Ollama.`,
            engine,
          } satisfies LocalEngineManageModelResult;
        }
      }
    } else if (adapter.kind === "lm-studio") {
      switch (input.action) {
        case "pull":
          args = ["get", input.model, "--yes"];
          break;
        case "load":
          args = ["load", input.model];
          break;
        case "unload":
          args = ["unload", input.model];
          break;
        case "delete":
          return yield* new LocalEngineError({
            kind: input.kind,
            message:
              "LM Studio CLI does not support deleting models via CLI; remove it in LM Studio.",
          });
      }
    }

    if (!args) {
      return yield* new LocalEngineError({
        kind: input.kind,
        message: `${adapter.displayName} does not support '${input.action}' directly. Set the model in Launch Options and restart the engine.`,
      });
    }

    const res = yield* Effect.promise(() => runCommandAsync(binaryPath, args, MODEL_OP_TIMEOUT_MS));
    const output = [res.stdout.trim(), res.stderr.trim()].filter(Boolean).join("\n");
    if (res.exitCode !== 0) {
      return yield* new LocalEngineError({
        kind: input.kind,
        message: output || `${adapter.displayName} ${input.action} failed (exit ${res.exitCode}).`,
      });
    }

    const [hardware, registered] = yield* Effect.all([
      Effect.promise(() => detectHardware(hostPlatform, hostArch)),
      getRegisteredServers(),
    ]);
    const engine = yield* inspectEngine(adapter, hardware, false, registered);
    return {
      ok: true,
      message: `${input.action} succeeded for ${input.model}.`,
      ...(output ? { output: output.slice(0, 8000) } : {}),
      engine,
    } satisfies LocalEngineManageModelResult;
  });

  const getLogs = (
    input: LocalEngineGetLogsInput,
  ): Effect.Effect<LocalEngineGetLogsResult, LocalEngineError> =>
    Effect.sync(() => {
      const proc = managed.get(input.kind);
      const limit = input.limit ?? MAX_LOG_LINES;
      const lines = proc ? proc.logs.slice(-limit) : [];
      return {
        kind: input.kind,
        lines,
      } satisfies LocalEngineGetLogsResult;
    });

  return LocalEngineManager.of({
    list,
    control,
    update,
    checkUpdates,
    installStart,
    installCancel,
    installSubscribe,
    manageModel,
    saveConfig,
    getLogs,
  });
});

export const layer = Layer.effect(LocalEngineManager, make);
