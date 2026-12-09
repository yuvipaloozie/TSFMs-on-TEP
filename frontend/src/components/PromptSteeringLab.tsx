import { useEffect, useMemo, useState } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Code2, Cpu, Loader2, Play, VolumeX } from "lucide-react";
import { cn } from "../lib/utils";

interface SignalMeta {
  col: string;
  label: string;
  unit_op: string;
  quantity: string;
  role: string;
}

interface FaultMeta {
  prefix: string;
  name: string;
  archetype: string;
}

interface SteeringPreset {
  id: string;
  label: string;
  fault_id: number;
  sensor: string;
  cutoff: number;
  raw_log: string;
}

interface SteeringResult {
  fault_id: number;
  sensor: string;
  sensor_label: string;
  cutoff: number;
  latency_ms: number;
  router: {
    top_intent: string;
    top_cosine: number;
    margin: number;
    gated_to_silence: boolean;
    embedding_dim: number;
    embedding_preview: number[];
    top_matches: Array<{ intent: string; score: number }>;
  };
  statement: {
    type: string;
    sentence: string;
    episodes: number[][];
    value_hints: number[];
  } | null;
  metrics: {
    rmse_l0: number;
    rmse_steered: number;
    rmse_delta_pct: number;
    rmse_raw: number | null;
    rmse_raw_delta_pct: number | null;
    picp_l0: number;
    picp_steered: number;
  };
  series: {
    history: number[];
    actual: number[];
    l0_q50: number[];
    st_q10: number[];
    st_q50: number[];
    st_q90: number[];
    raw_q50: number[] | null;
  };
}

interface Props {
  signals: SignalMeta[];
  faults: Record<string, FaultMeta>;
}

const EXAMPLE_PROMPTS: SteeringPreset[] = [
  {
    id: "idv6_isolation",
    label: "Drop to 0",
    fault_id: 6,
    sensor: "XMEAS_1",
    cutoff: 160,
    raw_log: "isolating A-feed block valve at shift change, flow drops to 0",
  },
  {
    id: "idv4_cooling",
    label: "Brief +T spike",
    fault_id: 4,
    sensor: "XMEAS_9",
    cutoff: 160,
    raw_log: "cooling water header swap, expect a brief temperature spike over 8 steps",
  },
  {
    id: "idv14_stiction",
    label: "6x noise",
    fault_id: 14,
    sensor: "XMEAS_9",
    cutoff: 160,
    raw_log: "cooling valve sticking and hunting, expect 6x higher volatility",
  },
  {
    id: "normal_handover",
    label: "Steady (silence)",
    fault_id: 0,
    sensor: "XMEAS_7",
    cutoff: 240,
    raw_log: "all units nominal and steady, no planned interventions",
  },
];

const INTENT_LABELS: Record<string, string> = {
  LEVEL_SHIFT_DOWN: "Level shift down",
  LEVEL_SHIFT_UP: "Level shift up",
  IMPULSE_UP: "Positive impulse",
  IMPULSE_DOWN: "Negative impulse",
  DRIFT_DOWN: "Downward drift",
  DRIFT_UP: "Upward drift",
  VOLATILITY_UP: "High volatility",
  ROUTINE_SILENCE: "Routine silence",
};

export function PromptSteeringLab({ signals, faults }: Props) {
  const [activePresetId, setActivePresetId] = useState<string>("idv6_isolation");
  const [faultId, setFaultId] = useState<number>(6);
  const [sensor, setSensor] = useState<string>("XMEAS_1");
  const [cutoff, setCutoff] = useState<number>(160);
  const [rawLog, setRawLog] = useState<string>(EXAMPLE_PROMPTS[0].raw_log);
  const [useValueHints, setUseValueHints] = useState<boolean>(true);
  const [silenceGateEnabled, setSilenceGateEnabled] = useState<boolean>(true);
  const [compareRawProse, setCompareRawProse] = useState<boolean>(true);

  const [running, setRunning] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SteeringResult | null>(null);

  const runPipeline = async (override?: Partial<{
    fault_id: number;
    sensor: string;
    cutoff: number;
    raw_log: string;
    use_value_hints: boolean;
    silence_gate_enabled: boolean;
    compare_raw_prose: boolean;
  }>) => {
    setRunning(true);
    setError(null);
    try {
      const res = await fetch("/api/steering/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          fault_id: override?.fault_id ?? faultId,
          sensor: override?.sensor ?? sensor,
          cutoff: override?.cutoff ?? cutoff,
          raw_log: override?.raw_log ?? rawLog,
          use_value_hints: override?.use_value_hints ?? useValueHints,
          silence_gate_enabled: override?.silence_gate_enabled ?? silenceGateEnabled,
          compare_raw_prose: override?.compare_raw_prose ?? compareRawProse,
          confidence_margin: 0.015,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setResult(await res.json());
    } catch (e) {
      setError(e instanceof Error ? e.message : "Forecast failed");
    } finally {
      setRunning(false);
    }
  };

  useEffect(() => {
    runPipeline();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleSelectPreset = (p: SteeringPreset) => {
    setActivePresetId(p.id);
    setFaultId(p.fault_id);
    setSensor(p.sensor);
    setCutoff(p.cutoff);
    setRawLog(p.raw_log);
    runPipeline({
      fault_id: p.fault_id,
      sensor: p.sensor,
      cutoff: p.cutoff,
      raw_log: p.raw_log,
    });
  };

  const chartData = useMemo(() => {
    if (!result) return [];
    const hist = result.series.history;
    const nHist = hist.length;
    const rows: Array<Record<string, number | [number, number] | null>> = [];
    for (let i = 0; i < nHist; i++) {
      rows.push({
        step: i - nHist,
        history: hist[i],
        actual: null,
        l0: null,
        raw: null,
        steered: null,
        band: null,
      });
    }
    for (let h = 0; h < result.series.actual.length; h++) {
      rows.push({
        step: h,
        history: h === 0 ? hist[nHist - 1] : null,
        actual: result.series.actual[h],
        l0: result.series.l0_q50[h],
        raw: result.series.raw_q50 ? result.series.raw_q50[h] : null,
        steered: result.series.st_q50[h],
        band: [result.series.st_q10[h], result.series.st_q90[h]],
      });
    }
    return rows;
  }, [result]);

  const isSilence = result?.router.gated_to_silence ?? false;
  const deltaPct = result?.metrics.rmse_delta_pct ?? 0;

  return (
    <div className="px-6 pb-8">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Left: Natural Language Prompter -> Qwen3 Embedding -> Chronos-3 v1 */}
        <section className="lg:col-span-5 glass-panel rounded-2xl p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[13px] font-semibold text-[#161716]">
              1. Natural language prompt
            </span>
            <div className="flex flex-wrap gap-1">
              {EXAMPLE_PROMPTS.map((p) => (
                <button
                  key={p.id}
                  onClick={() => handleSelectPreset(p)}
                  className={cn(
                    "px-2 py-0.5 rounded-full text-[11px] font-medium transition-colors cursor-pointer",
                    activePresetId === p.id
                      ? "bg-[#18181b] text-white"
                      : "bg-white/60 text-[#525552] border border-white/80 hover:bg-white"
                  )}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          <textarea
            value={rawLog}
            onChange={(e) => {
              setActivePresetId("custom");
              setRawLog(e.target.value);
            }}
            onKeyDown={(e) => {
              if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                e.preventDefault();
                runPipeline();
              }
            }}
            rows={3}
            placeholder='Type any prompt, e.g. "drop feed by 50% at step 6" or "rise to 2740 over 20 steps"...'
            className="w-full rounded-xl bg-white/75 border border-white/90 shadow-inner px-3.5 py-2.5 text-[13px] text-[#161716] leading-relaxed focus:outline-none focus:ring-2 focus:ring-[#18181b]/15 resize-none"
          />

          <div className="grid grid-cols-2 gap-2.5">
            <select
              value={faultId}
              onChange={(e) => setFaultId(Number(e.target.value))}
              aria-label="Fault regime"
              className="h-9 rounded-lg bg-white/70 border border-white/90 px-2.5 text-[12px] text-[#161716] focus:outline-none"
            >
              {Object.entries(faults).map(([id, f]) => (
                <option key={id} value={Number(id)}>
                  IDV({id}) {f.name}
                </option>
              ))}
            </select>

            <select
              value={sensor}
              onChange={(e) => setSensor(e.target.value)}
              aria-label="Target sensor"
              className="h-9 rounded-lg bg-white/70 border border-white/90 px-2.5 text-[12px] text-[#161716] focus:outline-none"
            >
              {signals.map((s) => (
                <option key={s.col} value={s.col}>
                  {s.label}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-3.5 text-[11.5px] text-[#525552]">
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={useValueHints}
                  onChange={(e) => setUseValueHints(e.target.checked)}
                  className="accent-[#0f5c4d]"
                />
                <span>value_hints</span>
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={silenceGateEnabled}
                  onChange={(e) => setSilenceGateEnabled(e.target.checked)}
                  className="accent-[#0f5c4d]"
                />
                <span>Silence gate</span>
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={compareRawProse}
                  onChange={(e) => setCompareRawProse(e.target.checked)}
                  className="accent-[#d97706]"
                />
                <span>Compare raw</span>
              </label>
            </div>

            <button
              onClick={() => runPipeline()}
              disabled={running}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#18181b] text-white text-[12.5px] font-medium hover:bg-[#27272a] disabled:opacity-50 cursor-pointer transition-colors"
            >
              {running ? <Loader2 className="size-3.5 animate-spin" /> : <Play className="size-3.5" />}
              {running ? "Running..." : "Run"}
            </button>
          </div>

          {error && (
            <p className="text-[12px] text-[#c83737] bg-[#fef2f2]/80 border border-[#fecaca] rounded-lg px-3 py-2">
              {error}
            </p>
          )}

          {/* Step 2: Embedded Representation */}
          <div className="pt-3 border-t border-black/[0.06] space-y-2">
            <div className="flex items-center justify-between text-[12px]">
              <span className="inline-flex items-center gap-1.5 font-semibold text-[#161716]">
                <Cpu className="size-3.5 text-[#525552]" />
                2. Qwen3-Embedding
              </span>
              {result && (
                <span className="font-mono-num text-[11px] text-[#525552]">
                  {result.router.embedding_dim}d ·{" "}
                  {INTENT_LABELS[result.router.top_intent] ?? result.router.top_intent} (
                  {result.router.top_cosine.toFixed(2)})
                </span>
              )}
            </div>

            {result && (
              <div className="rounded-xl bg-white/55 border border-white/80 px-3 py-2 font-mono-num text-[11px] text-[#525552] truncate">
                vec: [{result.router.embedding_preview.map((v) => v.toFixed(3)).join(", ")}, …]
              </div>
            )}
          </div>

          {/* Step 3: Chronos-3 v1 Adapted Prompt */}
          <div className="pt-2 space-y-2">
            <div className="flex items-center justify-between text-[12px]">
              <span className="inline-flex items-center gap-1.5 font-semibold text-[#161716]">
                {isSilence ? (
                  <VolumeX className="size-3.5 text-[#737673]" />
                ) : (
                  <Code2 className="size-3.5 text-[#0f5c4d]" />
                )}
                3. {isSilence ? "Silence gate" : "Chronos-3 v1 prompt"}
              </span>
              {result?.statement && (
                <span className="font-mono-num text-[11px] text-[#0f5c4d]">
                  {result.statement.type}
                  {result.statement.value_hints.length > 0 &&
                    ` · hints (${result.statement.value_hints.join(", ")})`}
                </span>
              )}
            </div>

            {result?.statement ? (
              <div className="rounded-xl bg-[#ecfdf5]/65 border border-[#a7f3d0]/70 p-3 font-mono-num text-[11.5px] text-[#14332a] leading-relaxed">
                "{result.statement.sentence}"
              </div>
            ) : (
              <div className="rounded-xl bg-white/50 border border-dashed border-[#cbd5e1] px-3 py-2.5 font-mono-num text-[12px] text-[#64748b]">
                text = None (steady-state protected)
              </div>
            )}
          </div>
        </section>

        {/* Right: Clean Frosted Hero Forecast Chart */}
        <section className="lg:col-span-7 glass-panel rounded-2xl p-5">
          <div className="flex flex-wrap items-baseline justify-between gap-4 mb-5">
            <div>
              <h2 className="text-[15px] font-semibold text-[#161716]">
                {result ? `IDV(${result.fault_id}) · ${result.sensor_label}` : "Chronos-3 Forecast"}
              </h2>
              <div className="flex flex-wrap items-center gap-4 mt-1.5 text-[11.5px] text-[#525552]">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-0.5 bg-[#0f172a]" /> Actual
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-0 border-t-2 border-dashed border-[#94a3b8]" /> No text
                </span>
                {compareRawProse && result?.series.raw_q50 && (
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-3 h-0.5 bg-[#d97706]" /> Raw prose
                  </span>
                )}
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-0.5 bg-[#0f5c4d]" /> Chronos-3 v1
                </span>
              </div>
            </div>

            {result && (
              <div className="flex items-baseline gap-5 font-mono-num">
                {result.metrics.rmse_raw !== null && (
                  <div className="text-right">
                    <div className="text-[11px] text-[#737673]">Raw prose</div>
                    <div className="text-[13.5px] font-medium text-[#b45309]">
                      {result.metrics.rmse_raw.toFixed(3)}{" "}
                      <span className="text-[11.5px]">
                        ({(result.metrics.rmse_raw_delta_pct ?? 0) > 0 ? "+" : ""}
                        {(result.metrics.rmse_raw_delta_pct ?? 0).toFixed(1)}%)
                      </span>
                    </div>
                  </div>
                )}
                <div className="text-right">
                  <div className="text-[11px] text-[#737673]">v1 RMSE</div>
                  <div className="text-[14px] font-medium text-[#161716]">
                    {result.metrics.rmse_l0.toFixed(3)} → {result.metrics.rmse_steered.toFixed(3)}{" "}
                    <span
                      className={cn(
                        "text-[12px]",
                        deltaPct < -0.5
                          ? "text-[#0f5c4d]"
                          : deltaPct > 5
                          ? "text-[#c83737]"
                          : "text-[#737673]"
                      )}
                    >
                      ({deltaPct > 0 ? "+" : ""}
                      {deltaPct.toFixed(1)}%)
                    </span>
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-[11px] text-[#737673]">80% PICP</div>
                  <div className="text-[14px] font-medium text-[#161716]">
                    {result.metrics.picp_l0.toFixed(0)}% → {result.metrics.picp_steered.toFixed(0)}%
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="h-[410px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={chartData} margin={{ top: 8, right: 16, left: 4, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(15,23,42,0.07)" vertical={false} />
                <XAxis
                  dataKey="step"
                  tick={{ fontSize: 11, fill: "#64748b" }}
                  tickLine={false}
                  axisLine={{ stroke: "rgba(15,23,42,0.10)" }}
                />
                <YAxis
                  domain={["auto", "auto"]}
                  tick={{ fontSize: 11, fill: "#64748b" }}
                  tickLine={false}
                  axisLine={false}
                  width={56}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "rgba(255,255,255,0.88)",
                    backdropFilter: "blur(12px)",
                    border: "1px solid rgba(255,255,255,0.9)",
                    borderRadius: "12px",
                    fontSize: "11.5px",
                  }}
                />
                <ReferenceLine x={0} stroke="#94a3b8" strokeDasharray="3 3" />
                <Area
                  type="monotone"
                  dataKey="band"
                  stroke="none"
                  fill="#0f5c4d"
                  fillOpacity={0.14}
                  isAnimationActive={false}
                  name="v1 p10–p90"
                />
                <Line
                  type="monotone"
                  dataKey="history"
                  stroke="#94a3b8"
                  strokeWidth={1.6}
                  dot={false}
                  isAnimationActive={false}
                  name="History"
                />
                <Line
                  type="monotone"
                  dataKey="actual"
                  stroke="#0f172a"
                  strokeWidth={2.1}
                  dot={false}
                  isAnimationActive={false}
                  name="Actual"
                />
                <Line
                  type="monotone"
                  dataKey="l0"
                  stroke="#94a3b8"
                  strokeWidth={1.7}
                  strokeDasharray="4 4"
                  dot={false}
                  isAnimationActive={false}
                  name="No text"
                />
                {compareRawProse && (
                  <Line
                    type="monotone"
                    dataKey="raw"
                    stroke="#d97706"
                    strokeWidth={1.8}
                    dot={false}
                    isAnimationActive={false}
                    name="Raw prose"
                  />
                )}
                <Line
                  type="monotone"
                  dataKey="steered"
                  stroke="#0f5c4d"
                  strokeWidth={2.4}
                  dot={false}
                  isAnimationActive={false}
                  name="Chronos-3 v1"
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>
    </div>
  );
}
