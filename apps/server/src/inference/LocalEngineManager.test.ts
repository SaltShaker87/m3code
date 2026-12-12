// @effect-diagnostics nodeBuiltinImport:off -- constructs an isolated temporary directory path for ServerConfig test state.
import * as NodeOS from "node:os";
import * as NodePath from "node:path";

import { DEFAULT_SERVER_SETTINGS } from "@t3tools/contracts";
import * as HostProcess from "@t3tools/shared/HostProcess";
import { describe, expect, it } from "@effect/vitest";
import * as Effect from "effect/Effect";
import * as Layer from "effect/Layer";
import * as Stream from "effect/Stream";
import { HttpClient, HttpClientResponse } from "effect/http";

import { ServerConfig } from "../config.ts";
import * as Settings from "../serverSettings.ts";
import * as InferenceServerRegistry from "./InferenceServerRegistry.ts";
import * as LocalEngineManager from "./LocalEngineManager.ts";

let testCounter = 0;

function makeTestLayer(options?: {
  readonly platform?: NodeJS.Platform;
  readonly arch?: NodeJS.Architecture;
  readonly httpHandler?: (url: string) => { readonly status: number; readonly body: string };
  readonly requestedUrls?: string[];
}) {
  const platform = options?.platform ?? "linux";
  const arch = options?.arch ?? "x64";
  const httpLayer = Layer.succeed(
    HttpClient.HttpClient,
    HttpClient.make((request) => {
      options?.requestedUrls?.push(request.url);
      const reply = options?.httpHandler?.(request.url) ?? { status: 404, body: "{}" };
      return Effect.succeed(
        HttpClientResponse.fromWeb(
          request,
          new Response(reply.body, {
            status: reply.status,
            headers: { "content-type": "application/json" },
          }),
        ),
      );
    }),
  );

  testCounter += 1;
  const serverConfigLayer = Layer.succeed(ServerConfig, {
    stateDir: NodePath.join(NodeOS.tmpdir(), `m3-local-engine-test-${testCounter}`),
  } as unknown as ServerConfig["Service"]);

  const settingsLayer = Layer.mock(Settings.ServerSettingsService)({
    getSettings: Effect.succeed(DEFAULT_SERVER_SETTINGS),
  });

  const registryLayer = Layer.mock(InferenceServerRegistry.InferenceServerRegistry)({
    refresh: () => Effect.succeed([]),
  });

  const hostLayer = Layer.mergeAll(
    Layer.succeed(HostProcess.Platform, platform),
    Layer.succeed(HostProcess.Architecture, arch),
  );

  return LocalEngineManager.layer.pipe(
    Layer.provide(
      Layer.mergeAll(httpLayer, serverConfigLayer, settingsLayer, registryLayer, hostLayer),
    ),
  );
}

describe("LocalEngineManager", () => {
  it.effect(
    "defaults enableLocalEngineUpdateChecks to false and makes no outbound update checks on list",
    () =>
      Effect.gen(function* () {
        expect(DEFAULT_SERVER_SETTINGS.enableLocalEngineUpdateChecks).toBe(false);
        const requestedUrls: string[] = [];
        const layer = makeTestLayer({ requestedUrls });
        const result = yield* LocalEngineManager.LocalEngineManager.pipe(
          Effect.flatMap((mgr) => mgr.list({ fresh: false })),
          Effect.provide(layer),
        );

        expect(result.engines.map((e) => e.kind)).toContain("strata");
        expect(result.engines.map((e) => e.kind)).toContain("basalt");
        expect(result.engines.map((e) => e.kind)).toContain("tensorfold");
        // Only local loopback /v1/models probes happen on list; no GitHub/PyPI requests.
        const outbound = requestedUrls.filter(
          (url) => !url.startsWith("http://127.0.0.1:") && !url.startsWith("http://localhost:"),
        );
        expect(outbound).toEqual([]);
      }),
  );

  it.effect("rejects installing TensorFold (no standalone installer) and MLX on Linux", () =>
    Effect.gen(function* () {
      const layer = makeTestLayer({ platform: "linux", arch: "x64" });

      const mlxErr = yield* LocalEngineManager.LocalEngineManager.pipe(
        Effect.flatMap((mgr) => mgr.installStart({ kind: "mlx" })),
        Effect.flip,
        Effect.provide(layer),
      );
      expect(mlxErr._tag).toBe("LocalEngineError");
      expect(mlxErr.message).toContain("Apple Silicon");

      const tfErr = yield* LocalEngineManager.LocalEngineManager.pipe(
        Effect.flatMap((mgr) => mgr.installStart({ kind: "tensorfold" })),
        Effect.flip,
        Effect.provide(layer),
      );
      expect(tfErr._tag).toBe("LocalEngineError");
      expect(tfErr.message.length).toBeGreaterThan(0);
    }),
  );

  it.effect("checks GitHub releases and PyPI metadata when checkUpdates is explicitly called", () =>
    Effect.gen(function* () {
      const layer = makeTestLayer({
        platform: "linux",
        arch: "x64",
        httpHandler: (url) => {
          if (url.includes("Niko1221/Strata/releases/latest")) {
            return {
              status: 200,
              body: JSON.stringify({
                tag_name: "v0.2.30",
                html_url: "https://github.com/Niko1221/Strata/releases/tag/v0.2.30",
                assets: [],
              }),
            };
          }
          if (url.includes("pypi.org/pypi/vllm/json")) {
            return {
              status: 200,
              body: JSON.stringify({
                info: { version: "0.9.1" },
              }),
            };
          }
          return { status: 404, body: "{}" };
        },
      });

      const strataCheck = yield* LocalEngineManager.LocalEngineManager.pipe(
        Effect.flatMap((mgr) => mgr.checkUpdates({ kind: "strata", force: true })),
        Effect.provide(layer),
      );
      expect(strataCheck.updates).toHaveLength(1);
      expect(strataCheck.updates[0]?.status.latestVersion).toBe("0.2.30");
      expect(strataCheck.updates[0]?.status.releaseUrl).toContain("Niko1221/Strata");

      const vllmCheck = yield* LocalEngineManager.LocalEngineManager.pipe(
        Effect.flatMap((mgr) => mgr.checkUpdates({ kind: "vllm", force: true })),
        Effect.provide(layer),
      );
      expect(vllmCheck.updates).toHaveLength(1);
      expect(vllmCheck.updates[0]?.status.latestVersion).toBe("0.9.1");
    }),
  );

  it.effect("streams install snapshots via installSubscribe and records cancellation", () =>
    Effect.gen(function* () {
      const layer = makeTestLayer({ platform: "linux", arch: "x64" });
      const { initial, cancelled, afterCancel } = yield* LocalEngineManager.LocalEngineManager.pipe(
        Effect.flatMap((mgr) =>
          Effect.gen(function* () {
            const initialSnapshot = yield* mgr
              .installSubscribe({})
              .pipe(Stream.take(1), Stream.runCollect);
            const cancelledState = yield* mgr.installCancel({ kind: "strata" });
            const nextSnapshot = yield* mgr
              .installSubscribe({ kind: "strata" })
              .pipe(Stream.take(1), Stream.runCollect);
            return {
              initial: [...initialSnapshot],
              cancelled: cancelledState,
              afterCancel: [...nextSnapshot],
            };
          }),
        ),
        Effect.provide(layer),
      );

      expect(initial[0]?.states).toEqual([]);
      expect(cancelled.phase).toBe("cancelled");
      expect(afterCancel[0]?.states[0]?.kind).toBe("strata");
      expect(afterCancel[0]?.states[0]?.phase).toBe("cancelled");
    }),
  );
});
