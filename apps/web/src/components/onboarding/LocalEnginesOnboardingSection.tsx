import type {
  EnvironmentId,
  LocalEngineInstallState,
  LocalEngineKind,
  LocalEnginesListResult,
} from "@t3tools/contracts";
import { useAtomValue } from "@effect/atom-react";
import { T, useGT, useMessages, Var } from "gt-react";
import {
  CheckIcon,
  ChevronDownIcon,
  ChevronRightIcon,
  CpuIcon,
  DownloadIcon,
  XIcon,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { useEnvironmentQuery } from "../../state/query";
import { serverEnvironment } from "../../state/server";
import { useAtomCommand } from "../../state/use-atom-command";
import { Badge } from "../ui/badge";
import { Button } from "../ui/button";
import { Collapsible, CollapsiblePanel, CollapsibleTrigger } from "../ui/collapsible";
import { RefreshIcon } from "../ui/refresh-icon";

function formatCommandError(
  result: { readonly _tag: string; readonly error?: unknown },
  fallback: string,
): string {
  if (
    result._tag === "Failure" &&
    result.error &&
    typeof result.error === "object" &&
    "message" in result.error &&
    typeof result.error.message === "string"
  ) {
    return result.error.message;
  }
  return fallback;
}

function formatGb(bytes: number | undefined): string | undefined {
  if (bytes === undefined || !Number.isFinite(bytes) || bytes <= 0) return undefined;
  const gb = bytes / 1024 ** 3;
  return `${gb.toFixed(gb >= 100 ? 0 : 1)} GB`;
}

export function LocalEnginesOnboardingSection({
  environmentId,
}: {
  readonly environmentId: EnvironmentId;
}) {
  const gt = useGT();
  const messages = useMessages();
  const canList = useAtomValue(serverEnvironment.listLocalEngines.permissionAtom(environmentId));
  const canInstall = useAtomValue(
    serverEnvironment.startLocalEngineInstall.permissionAtom(environmentId),
  );
  const listEngines = useAtomCommand(serverEnvironment.listLocalEngines, {
    label: "list local engines for onboarding",
  });
  const startInstall = useAtomCommand(serverEnvironment.startLocalEngineInstall, {
    label: "install local engine from onboarding",
  });
  const cancelInstall = useAtomCommand(serverEnvironment.cancelLocalEngineInstall, {
    label: "cancel local engine install from onboarding",
  });

  const installQuery = useEnvironmentQuery(
    serverEnvironment.localEngineInstallState({ environmentId, input: {} }),
    messages,
  );
  const installStateByKind = new Map<LocalEngineKind, LocalEngineInstallState>();
  for (const state of installQuery.data?.states ?? []) {
    installStateByKind.set(state.kind, state);
  }

  const [data, setData] = useState<LocalEnginesListResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showUnsupported, setShowUnsupported] = useState(false);
  const completedRef = useRef<Set<string>>(new Set());

  const refresh = async (fresh = false) => {
    if (!canList) return;
    setLoading(true);
    setError(null);
    const result = await listEngines({ environmentId, input: { fresh } });
    if (result._tag === "Success") {
      setData(result.value);
    } else {
      setError(formatCommandError(result, gt("Could not inspect local inference engines.")));
    }
    setLoading(false);
  };

  // oxlint-disable-next-line t3code/no-unreasoned-state-sync -- loads compatible local engines once on mount or environment change
  useEffect(() => {
    if (!canList) return;
    let cancelled = false;
    void listEngines({ environmentId, input: { fresh: false } }).then((result) => {
      if (cancelled) return;
      if (result._tag === "Success") {
        setData(result.value);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [canList, environmentId, listEngines]);

  // oxlint-disable-next-line t3code/no-unreasoned-state-sync -- refreshes detected engines after a live install finishes
  useEffect(() => {
    const states = installQuery.data?.states ?? [];
    let shouldRefresh = false;
    for (const state of states) {
      if (state.phase === "installed" && state.finishedAt) {
        const key = `${state.kind}:${state.finishedAt}`;
        if (!completedRef.current.has(key)) {
          completedRef.current.add(key);
          shouldRefresh = true;
        }
      }
    }
    if (shouldRefresh && canList) {
      void listEngines({ environmentId, input: { fresh: true } }).then((result) => {
        if (result._tag === "Success") {
          setData(result.value);
        }
      });
    }
  }, [canList, environmentId, installQuery.data, listEngines]);

  if (!canList) return null;

  const engines = data?.engines ?? [];
  const supportedEngines = engines.filter((engine) => engine.compatibility.supported);
  const unsupportedEngines = engines.filter((engine) => !engine.compatibility.supported);
  const hardware = data?.hardware;
  const memLabel = hardware?.unifiedMemory
    ? formatGb(hardware.totalMemoryBytes)
    : formatGb(hardware?.vramTotalBytes ?? hardware?.totalMemoryBytes);

  const handleInstall = async (kind: LocalEngineKind) => {
    if (!canInstall) return;
    setError(null);
    const res = await startInstall({ environmentId, input: { kind } });
    if (res._tag === "Failure") {
      setError(formatCommandError(res, gt("Failed to start installation for {kind}.", { kind })));
    }
  };

  const handleCancel = async (kind: LocalEngineKind) => {
    if (!canInstall) return;
    const res = await cancelInstall({ environmentId, input: { kind } });
    if (res._tag === "Failure") {
      setError(formatCommandError(res, gt("Failed to cancel installation for {kind}.", { kind })));
    }
  };

  return (
    <section className="grid gap-x-10 border-b border-border/60 py-4 sm:grid-cols-[6rem_minmax(0,1fr)]">
      <h2 className="text-sm leading-10 text-muted-foreground">
        <T>Local engines</T>
      </h2>
      <div className="min-w-0 space-y-2">
        <div className="flex min-h-9 flex-wrap items-center justify-between gap-2">
          <span className="flex min-w-0 items-center gap-2 text-xs text-muted-foreground">
            <CpuIcon className="size-3.5 shrink-0" aria-hidden />
            {hardware ? (
              <span className="truncate">
                {hardware.gpuName ?? hardware.cpuModel ?? `${hardware.platform} (${hardware.arch})`}
                {hardware.cudaComputeCapability ? (
                  <>
                    {" · "}
                    <T>
                      CUDA CC <Var>{hardware.cudaComputeCapability}</Var>
                    </T>
                  </>
                ) : null}
                {memLabel ? ` · ${memLabel}` : ""}
              </span>
            ) : (
              <T>Install local inference engines matched to this machine.</T>
            )}
          </span>
          <Button
            size="xs"
            variant="ghost-muted"
            disabled={loading}
            aria-busy={loading}
            onClick={() => void refresh(true)}
          >
            <RefreshIcon refreshing={loading} />
            {loading ? <T>Scanning</T> : <T>Refresh</T>}
          </Button>
        </div>

        {error ? (
          <p role="alert" className="text-xs text-destructive">
            {error}
          </p>
        ) : null}

        <div className="divide-y divide-border/50 rounded-md border border-border/60">
          {supportedEngines.length === 0 ? (
            <div className="px-3 py-2.5 text-xs text-muted-foreground">
              {loading ? (
                <T>Scanning compatible local engines...</T>
              ) : (
                <T>No compatible local engines detected yet.</T>
              )}
            </div>
          ) : (
            supportedEngines.map((engine) => {
              const liveInstall = installStateByKind.get(engine.kind) ?? engine.installState;
              const isInstalling = liveInstall?.phase === "running";
              return (
                <div key={engine.kind} className="px-3 py-2">
                  <div className="flex items-center justify-between gap-3">
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="text-sm font-medium text-foreground">
                          {engine.displayName}
                        </span>
                        {engine.running ? (
                          <Badge variant="success" size="sm">
                            <T>Running</T>
                          </Badge>
                        ) : engine.installed ? (
                          <Badge variant="outline" size="sm">
                            <CheckIcon className="size-3" aria-hidden />
                            <T>Installed</T>
                          </Badge>
                        ) : null}
                        {engine.version ? (
                          <Badge variant="outline" size="sm">
                            {`v${engine.version}`}
                          </Badge>
                        ) : null}
                      </div>
                      <p className="mt-0.5 text-xs text-muted-foreground">{engine.description}</p>
                      {!engine.installed &&
                      !engine.capabilities.canInstall &&
                      engine.installHint ? (
                        <p className="mt-0.5 font-mono text-2xs text-muted-foreground">
                          {engine.installHint}
                        </p>
                      ) : null}
                    </div>
                    <div className="shrink-0">
                      {engine.installed ? null : isInstalling ? (
                        canInstall ? (
                          <Button
                            size="xs"
                            variant="outline"
                            onClick={() => void handleCancel(engine.kind)}
                          >
                            <XIcon className="size-3" aria-hidden />
                            <T>Cancel</T>
                          </Button>
                        ) : null
                      ) : canInstall && engine.capabilities.canInstall ? (
                        <Button
                          size="xs"
                          variant="outline"
                          onClick={() => void handleInstall(engine.kind)}
                        >
                          <DownloadIcon className="size-3" aria-hidden />
                          <T>Install</T>
                        </Button>
                      ) : null}
                    </div>
                  </div>
                  {isInstalling && liveInstall ? (
                    <div className="mt-2 space-y-1">
                      <div className="flex items-center justify-between gap-2 text-2xs text-muted-foreground">
                        <span className="truncate">
                          {liveInstall.operation ?? gt("Installing...")}
                        </span>
                        {liveInstall.percent !== undefined ? (
                          <span className="font-mono">{`${Math.round(liveInstall.percent)}%`}</span>
                        ) : null}
                      </div>
                      <div className="h-1 w-full overflow-hidden rounded-full bg-muted">
                        <div
                          className="h-full bg-primary transition-all"
                          style={{ width: `${Math.max(8, liveInstall.percent ?? 15)}%` }}
                        />
                      </div>
                    </div>
                  ) : liveInstall?.phase === "failed" && liveInstall.error ? (
                    <p className="mt-1 text-2xs text-destructive">{liveInstall.error}</p>
                  ) : null}
                </div>
              );
            })
          )}
        </div>

        {unsupportedEngines.length > 0 ? (
          <Collapsible open={showUnsupported} onOpenChange={setShowUnsupported}>
            <CollapsibleTrigger className="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground">
              {showUnsupported ? (
                <ChevronDownIcon className="size-3.5" aria-hidden />
              ) : (
                <ChevronRightIcon className="size-3.5" aria-hidden />
              )}
              <T>
                <Var>{unsupportedEngines.length}</Var> engines unavailable on this OS/hardware
              </T>
            </CollapsibleTrigger>
            <CollapsiblePanel>
              <div className="mt-1.5 space-y-1 pl-4 text-xs text-muted-foreground">
                {unsupportedEngines.map((engine) => (
                  <div key={engine.kind} className="flex flex-wrap items-baseline gap-1.5">
                    <span className="font-medium text-foreground/80">{engine.displayName}:</span>
                    <span>
                      {engine.compatibility.reason ??
                        engine.compatibility.hardwareRequirement ??
                        gt("Not supported on this host.")}
                    </span>
                  </div>
                ))}
              </div>
            </CollapsiblePanel>
          </Collapsible>
        ) : null}
      </div>
    </section>
  );
}
