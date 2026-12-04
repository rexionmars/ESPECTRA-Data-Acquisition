import { useCallback, useEffect, useState } from "react";
import { toast } from "sonner";
import { ImagePlus, Play, Loader2, RefreshCw, Trash2 } from "lucide-react";
import { api, type MarblingSample } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/ui/empty-state";
import { cn } from "@/lib/utils";

// Módulo Marbling AUTÔNOMO: recebe uma imagem de CORTE (ribeye/loin/beef)
// avulsa — sem batch, sem carcaça — roda rembg + segmentação de IMF e guarda
// as métricas na tabela marbling_samples. Não é BMS comercial.
export function MarblingPage({ onChanged }: { onChanged?: () => void }) {
  const [samples, setSamples] = useState<MarblingSample[]>([]);
  const [loading, setLoading] = useState(true);
  const [importing, setImporting] = useState(false);
  const [busyId, setBusyId] = useState<number | null>(null);
  const [analyzingAll, setAnalyzingAll] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);
  const bridged = api.isBridged();

  const refresh = useCallback(async () => {
    if (!bridged) {
      setLoading(false);
      return;
    }
    setLoading(true);
    try {
      const rows = await api.listMarblingSamples();
      setSamples(rows);
      setSelected((prev) => (prev != null && rows.some((r) => r.id === prev) ? prev : rows[0]?.id ?? null));
    } catch (e) {
      toast.error(String(e));
    } finally {
      setLoading(false);
    }
  }, [bridged]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  async function importCut() {
    setImporting(true);
    try {
      const path = await api.chooseImageFile();
      if (!path) return;
      const s = await api.createMarblingSample(path, "");
      toast.success("Cut imported.");
      setSelected(s.id);
      onChanged?.();
      await refresh();
    } catch (e) {
      toast.error(String(e));
    } finally {
      setImporting(false);
    }
  }

  async function analyzeOne(id: number) {
    setBusyId(id);
    try {
      const s = await api.analyzeMarblingSample(id);
      setSamples((prev) => prev.map((x) => (x.id === id ? s : x)));
      setSelected(id);
      toast.success(`IMF ${s.imfAreaPercent?.toFixed(1) ?? "—"}%`);
      onChanged?.();
    } catch (e) {
      toast.error(String(e));
    } finally {
      setBusyId(null);
    }
  }

  async function analyzeAll() {
    const pending = samples.filter((s) => !s.analyzed);
    const list = pending.length ? pending : samples;
    if (!list.length) {
      toast.error("No cuts to analyze.");
      return;
    }
    setAnalyzingAll(true);
    let ok = 0;
    try {
      for (const s of list) {
        setBusyId(s.id);
        try {
          const r = await api.analyzeMarblingSample(s.id);
          setSamples((prev) => prev.map((x) => (x.id === s.id ? r : x)));
          ok++;
        } catch (e) {
          toast.error(`${s.label}: ${String(e)}`);
        }
      }
      toast.success(`${ok} cut(s) analyzed.`);
      onChanged?.();
    } finally {
      setBusyId(null);
      setAnalyzingAll(false);
    }
  }

  async function removeSample(id: number) {
    try {
      await api.deleteMarblingSample(id);
      setSamples((prev) => prev.filter((x) => x.id !== id));
      onChanged?.();
    } catch (e) {
      toast.error(String(e));
    }
  }

  const current = samples.find((s) => s.id === selected) ?? null;

  return (
    <div className="flex h-full flex-col gap-4 p-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="eyebrow">Marbling module (standalone)</div>
          <p className="mt-1 max-w-xl text-xs text-muted-foreground">
            Upload a loose cut photo (ribeye / loin / beef). rembg removes the background, then a
            Campos/Jackman intramuscular-fat segmentation runs on the cutout. Independent of
            batches and carcasses. Not a commercial BMS grade.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button size="sm" variant="secondary" onClick={() => refresh()} disabled={analyzingAll}>
            <RefreshCw className="size-3.5" /> Refresh
          </Button>
          <Button size="sm" variant="secondary" onClick={analyzeAll} disabled={analyzingAll || samples.length === 0}>
            {analyzingAll ? <Loader2 className="size-3.5 animate-spin" /> : <Play className="size-3.5" />}
            Analyze all
          </Button>
          <Button size="sm" onClick={importCut} disabled={importing}>
            {importing ? <Loader2 className="size-3.5 animate-spin" /> : <ImagePlus className="size-3.5" />}
            Upload cut image
          </Button>
        </div>
      </div>

      {loading ? (
        <div className="px-1 py-2">
          <div className="loading-line" />
        </div>
      ) : samples.length === 0 ? (
        <EmptyState
          eyebrow="No cuts yet"
          action={
            <Button size="sm" variant="outline" onClick={importCut}>
              <ImagePlus className="size-3.5" /> Upload cut image
            </Button>
          }
        >
          Upload a ribeye/loin cut photo to measure intramuscular fat. No batch or carcass needed.
        </EmptyState>
      ) : (
        <div className="grid min-h-0 flex-1 grid-cols-1 gap-4 lg:grid-cols-[minmax(0,20rem)_minmax(0,1fr)]">
          {/* Sample list */}
          <div className="flex min-h-0 flex-col gap-2">
            <div className="eyebrow">Cuts ({samples.length})</div>
            <div className="panel-scroll flex flex-col gap-2 overflow-auto pr-1">
              {samples.map((s) => {
                const busy = busyId === s.id;
                return (
                  <div
                    key={s.id}
                    onClick={() => setSelected(s.id)}
                    className={cn(
                      "panel group flex cursor-pointer items-center gap-3 rounded-md p-2 transition-colors",
                      selected === s.id ? "ring-1 ring-primary" : "hover:bg-secondary/40"
                    )}
                  >
                    <div className="h-14 w-14 shrink-0 overflow-hidden rounded-sm bg-black/40">
                      {s.rgbUrl ? <img src={s.rgbUrl} className="h-full w-full object-cover" alt="" /> : null}
                    </div>
                    <div className="min-w-0 flex-1">
                      <div className="telemetry truncate text-sm">{s.label || `cut #${s.id}`}</div>
                      <div className="text-[11px] text-muted-foreground">
                        {s.analyzed ? `IMF ${s.imfAreaPercent?.toFixed(1) ?? "—"}%` : "not analyzed"}
                      </div>
                    </div>
                    <div className="flex items-center gap-1">
                      <Button
                        size="sm"
                        variant="secondary"
                        disabled={busy || analyzingAll}
                        onClick={(e) => {
                          e.stopPropagation();
                          analyzeOne(s.id);
                        }}
                      >
                        {busy ? <Loader2 className="size-3.5 animate-spin" /> : <Play className="size-3.5" />}
                      </Button>
                      <button
                        type="button"
                        title="Delete"
                        className="flex size-7 items-center justify-center rounded-sm text-muted-foreground opacity-0 transition-opacity hover:bg-alert/15 hover:text-alert group-hover:opacity-100"
                        onClick={(e) => {
                          e.stopPropagation();
                          removeSample(s.id);
                        }}
                      >
                        <Trash2 className="size-3.5" />
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Detail */}
          <div className="flex min-h-0 flex-col gap-2">
            <div className="eyebrow">Result</div>
            {current == null ? (
              <EmptyState eyebrow="Select a cut">Pick a cut on the left to see its map and metrics.</EmptyState>
            ) : (
              <div className="panel flex min-h-0 flex-1 flex-col gap-3 overflow-auto rounded-md p-3">
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <figure className="flex flex-col gap-1">
                    <figcaption className="eyebrow">Cut</figcaption>
                    <div className="aspect-square overflow-hidden rounded-sm bg-black/40">
                      {current.rgbUrl ? (
                        <img src={current.rgbUrl} className="h-full w-full object-contain" alt="" />
                      ) : null}
                    </div>
                  </figure>
                  <figure className="flex flex-col gap-1">
                    <figcaption className="eyebrow">IMF map</figcaption>
                    <div className="aspect-square overflow-hidden rounded-sm bg-black/40">
                      {current.mapUrl ? (
                        <img src={current.mapUrl} className="h-full w-full object-contain" alt="" />
                      ) : (
                        <div className="flex h-full items-center justify-center text-[11px] text-muted-foreground">
                          {current.analyzed ? "no map" : "not analyzed"}
                        </div>
                      )}
                    </div>
                  </figure>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  {current.experimental && <span className="status-pill text-alert">experimental</span>}
                  <Button
                    size="sm"
                    disabled={busyId === current.id || analyzingAll}
                    onClick={() => analyzeOne(current.id)}
                  >
                    {busyId === current.id ? (
                      <Loader2 className="size-3.5 animate-spin" />
                    ) : (
                      <Play className="size-3.5" />
                    )}
                    {current.analyzed ? "Re-analyze" : "Analyze"}
                  </Button>
                </div>

                <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                  <Metric label="IMF area" value={fmtPct(current.imfAreaPercent)} accent />
                  <Metric label="Particles" value={current.particleN != null ? String(current.particleN) : "—"} />
                  <Metric label="Mean area (mm²)" value={fmt(current.meanParticleArea)} />
                  <Metric label="Uniformity" value={fmt(current.spatialUniformity, 2)} />
                </div>
                <p className="text-[11px] text-muted-foreground">
                  Objective particle statistics on the fat mask. Not a commercial marbling score (BMS/USDA).
                </p>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

function Metric({ label, value, accent }: { label: string; value: string; accent?: boolean }) {
  return (
    <div className="panel rounded-md p-2.5">
      <div className="text-[10px] uppercase tracking-wide text-muted-foreground">{label}</div>
      <div className={cn("telemetry text-lg font-semibold", accent && "text-primary")}>{value}</div>
    </div>
  );
}

function fmt(n: number | null, digits = 1): string {
  return n != null ? n.toFixed(digits) : "—";
}
function fmtPct(n: number | null): string {
  return n != null ? `${n.toFixed(1)}%` : "—";
}
