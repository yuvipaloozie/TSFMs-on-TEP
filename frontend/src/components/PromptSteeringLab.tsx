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
import {
  ArrowRight,
  Code2,
  Cpu,
  FileText,
  GitBranch,
  Loader2,
  Play,
  VolumeX,
} from "lucide-react";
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
  sensor_name: string;
  unit: string;
  cutoff: number;
  raw_log: string;
  expected_gate: string;
}

interface RegimeRow {
  Case: string;
  Group: string;
  Sensor: string;
  Level: string;
  RMSE_Phys: number;
  RMSE_vs_L0_Pct?: number;
  "RMSE_vs_L0_%": number;
  "PICP_80%": number;
}

interface PresetsPayload {
  presets: SteeringPreset[];
  regime_benchmark: RegimeRow[];
}

interface SteeringResult {
  fault_id: number;
  sensor: string;
  sensor_label: string;
  cutoff: number;
  latency_ms: number;
  router: {
    scores: Record<string, number>;
    top_intent: string;
    top_cosine: number;
    margin: number;
    gated_to_silence: boolean;
    gate_reason: string;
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
    picp_l0: number;
    picp_steered: number;
  };
  series: {
    history: number[];
    actual: number[];
    l0_q10: number[];
    l0_q50: number[];
    l0_q90: number[];
    st_q10: number[];
    st_q50: number[];
    st_q90: number[];
  };
}

interface Props {
  signals: SignalMeta[];
  faults: Record<string, FaultMeta>;
}

const INTENT_LABELS: Record<string, string> = {
  FEED_ISOLATION: "Feed isolation",
  FEED_STEP_UP: "Feed step-up",
  COOLING_IMPULSE: "Cooling impulse",
  VOLATILITY_WARNING: "Volatility regime",
  ROUTINE_SILENCE: "Routine silence",
};

export function PromptSteeringLab({ signals, faults }: Props) {
  const [presets, setPresets] = useState<SteeringPreset[]>([]);
  const [regimeRows, setRegimeRows] = useState<RegimeRow[]>([]);
  const [activePresetId, setActivePresetId] = useState<string>("idv6_isolation");

  const [faultId, setFaultId] = useState<number>(6);
  const [sensor, setSensor] = useState<string>("XMEAS_1");
  const [cutoff, setCutoff] = useState<number>(160);
  const [rawLog, setRawLog] = useState<string>(
    "isolating A-fd blk vlv @ shift chg; flow going to 0"
  );
  const [useValueHints, setUseValueHints] = useState<boolean>(true);
  const [silenceGateEnabled, setSilenceGateEnabled] = useState<boolean>(true);

  const [running, setRunning] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SteeringResult | null>(null);

  const runPipeline = async (override?: {
    fault_id?: number;
    sensor?: string;
    cutoff?: number;
    raw_log?: string;
    use_value_hints?: boolean;
    silence_gate_enabled?: boolean;
  }) => {
    setRunning(true);
    setError(null);
    try {
      const payload = {
        fault_id: override?.fault_id ?? faultId,
        sensor: override?.sensor ?? sensor,
        cutoff: override?.cutoff ?? cutoff,
        raw_log: override?.raw_log ?? rawLog,
        use_value_hints: override?.use_value_hints ?? useValueHints,
        silence_gate_enabled: override?.silence_gate_enabled ?? silenceGateEnabled,
        confidence_margin: 0.02,
      };
      const res = await fetch("/api/steering/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data: SteeringResult = await res.json();
      setResult(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to run Chronos-3 pipeline");
    } finally {
      setRunning(false);
    }
  };

  useEffect(() => {
    fetch("/api/steering/presets")
      .then((r) => r.json())
      .then((d: PresetsPayload) => {
        setPresets(d.presets ?? []);
        setRegimeRows(d.regime_benchmark ?? []);
      })
      .catch(() => {});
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
        steered: null,
        band: null,
      });
    }
    const H = result.series.actual.length;
    for (let h = 0; h < H; h++) {
      rows.push({
        step: h,
        history: h === 0 ? hist[nHist - 1] : null,
        actual: result.series.actual[h],
        l0: result.series.l0_q50[h],
        steered: result.series.st_q50[h],
        band: [result.series.st_q10[h], result.series.st_q90[h]],
      });
    }
    return rows;
  }, [result]);

  const regimeSummary = useMemo(() => {
    const byCase: Record<
      string,
      {
        caseName: string;
        sensor: string;
        l0Rmse: number;
        l1Pct: number;
        l2Pct: number;
        picp0: number;
        picpBest: number;
      }
    > = {};
    for (const r of regimeRows) {
      if (!byCase[r.Case]) {
        byCase[r.Case] = {
          caseName: r.Case,
          sensor: r.Sensor,
          l0Rmse: 0,
          l1Pct: 0,
          l2Pct: 0,
          picp0: 0,
          picpBest: 0,
        };
      }
      if (r.Level === "L0: No Text") {
        byCase[r.Case].l0Rmse = r.RMSE_Phys;
        byCase[r.Case].picp0 = r["PICP_80%"];
      } else if (r.Level === "L1: v1 Canonical") {
        byCase[r.Case].l1Pct = r["RMSE_vs_L0_%"];
        byCase[r.Case].picpBest = Math.max(byCase[r.Case].picpBest, r["PICP_80%"]);
      } else {
        byCase[r.Case].l2Pct = r["RMSE_vs_L0_%"];
        byCase[r.Case].picpBest = Math.max(byCase[r.Case].picpBest, r["PICP_80%"]);
      }
    }
    return Object.values(byCase);
  }, [regimeRows]);

  const isSilence = result?.router.gated_to_silence ?? false;
  const deltaPct = result?.metrics.rmse_delta_pct ?? 0;

  return (
    <div className="px-6 pb-8 space-y-4">
      {/* Live 4-Stage Pipeline Schematic Strip */}
      <section className="bg-white border border-[#e6e6e2] rounded-2xl px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5 text-[12.5px]">
            <div className="flex items-center gap-2 px-3 py-1.5 rounded-xl bg-[#f7f7f5] border border-[#e6e6e2]">
              <FileText className="size-3.5 text-[#525552]" />
              <span className="font-medium text-[#161716]">Plant log</span>
              <span className="font-mono-num text-[11px] text-[#737673]">t ≤ {cutoff}</span>
            </div>
            <ArrowRight className="size-3.5 text-[#a1a1aa]" />
            <div className="flex items-center gap-2 px-3 py-1.5 rounded-xl bg-[#f7f7f5] border border-[#e6e6e2]">
              <GitBranch className="size-3.5 text-[#525552]" />
              <span className="font-medium text-[#161716]">Qwen3-Embed</span>
              {result && (
                <span className="font-mono-num text-[11px] text-[#525552]">
                  {INTENT_LABELS[result.router.top_intent] ?? result.router.top_intent} ({result.router.top_cosine.toFixed(2)})
                </span>
              )}
            </div>
            <ArrowRight className="size-3.5 text-[#a1a1aa]" />
            <div
              className={cn(
                "flex items-center gap-2 px-3 py-1.5 rounded-xl border",
                isSilence
                  ? "bg-[#fafafa] border-dashed border-[#d4d4d8] text-[#525552]"
                  : "bg-[#ecfdf5] border-[#a7f3d0] text-[#0f5c4d]"
              )}
            >
              {isSilence ? <VolumeX className="size-3.5" /> : <Code2 className="size-3.5" />}
              <span className="font-medium">{isSilence ? "Silence gate" : "v1 grammar"}</span>
              <span className="font-mono-num text-[11px]">
                {isSilence ? "text = None" : result?.statement?.type ?? "level_shift"}
              </span>
            </div>
            <ArrowRight className="size-3.5 text-[#a1a1aa]" />
            <div className="flex items-center gap-2 px-3 py-1.5 rounded-xl bg-[#18181b] text-white">
              <Cpu className="size-3.5 text-[#a7f3d0]" />
              <span className="font-medium">Chronos-3</span>
              {result && (
                <span className="font-mono-num text-[11px] text-[#a7f3d0]">
                  {deltaPct > 0 ? "+" : ""}
                  {deltaPct.toFixed(1)}% RMSE
                </span>
              )}
            </div>
          </div>

          <span className="font-mono-num text-[11px] text-[#737673]">
            Zero future leakage · 0 MB extra router VRAM
          </span>
        </div>
      </section>

      {/* Main 2-Column Interactive Lab */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        {/* Left Column: Pre-Event Log Input, Router Scores, v1 Statement */}
        <div className="lg:col-span-5 space-y-4">
          <div className="bg-white border border-[#e6e6e2] rounded-2xl p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-[14px] font-semibold text-[#161716]">
                Pre-event operator log
              </h2>
              <span className="font-mono-num text-[11px] text-[#737673]">
                Physical units
              </span>
            </div>

            {/* Presets */}
            <div className="flex flex-wrap gap-1.5">
              {presets.map((p) => (
                <button
                  key={p.id}
                  onClick={() => handleSelectPreset(p)}
                  className={cn(
                    "px-2.5 py-1 rounded-lg text-[11.5px] font-medium border transition-colors cursor-pointer",
                    activePresetId === p.id
                      ? "bg-[#18181b] text-white border-[#18181b]"
                      : "bg-[#f7f7f5] text-[#525552] border-[#e6e6e2] hover:text-[#161716]"
                  )}
                >
                  {p.label}
                </button>
              ))}
            </div>

            {/* Raw Prose Textarea */}
            <div>
              <textarea
                value={rawLog}
                onChange={(e) => {
                  setActivePresetId("custom");
                  setRawLog(e.target.value);
                }}
                rows={3}
                placeholder="Type any pre-event plant shift note (e.g., isolating A-feed block valve at shift boundary)..."
                className="w-full rounded-xl border border-[#e2e2dd] bg-[#fafaf8] px-3.5 py-2.5 text-[12.5px] text-[#161716] leading-relaxed focus:outline-none focus:border-[#18181b] resize-none"
              />
            </div>

            {/* Compact Selectors */}
            <div className="grid grid-cols-3 gap-2">
              <label className="block">
                <span className="text-[11px] text-[#737673] block mb-1">Fault regime</span>
                <select
                  value={faultId}
                  onChange={(e) => setFaultId(Number(e.target.value))}
                  className="w-full h-8 rounded-lg border border-[#e2e2dd] bg-white px-2 text-[12px] text-[#161716]"
                >
                  {Object.entries(faults).map(([id, f]) => (
                    <option key={id} value={Number(id)}>
                      IDV({id}) {f.name.slice(0, 14)}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block">
                <span className="text-[11px] text-[#737673] block mb-1">Target sensor</span>
                <select
                  value={sensor}
                  onChange={(e) => setSensor(e.target.value)}
                  className="w-full h-8 rounded-lg border border-[#e2e2dd] bg-white px-2 text-[12px] text-[#161716]"
                >
                  {signals.map((s) => (
                    <option key={s.col} value={s.col}>
                      {s.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block">
                <span className="text-[11px] text-[#737673] block mb-1">Cutoff step t₀</span>
                <input
                  type="number"
                  min={128}
                  max={900}
                  value={cutoff}
                  onChange={(e) => setCutoff(Number(e.target.value))}
                  className="w-full h-8 rounded-lg border border-[#e2e2dd] bg-white px-2 font-mono-num text-[12px] text-[#161716]"
                />
              </label>
            </div>

            {/* Toggles + Run Button */}
            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <div className="flex items-center gap-4 text-[12px] text-[#525552]">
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
              </div>

              <button
                onClick={() => runPipeline()}
                disabled={running}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-[#18181b] text-white text-[12px] font-medium hover:bg-[#27272a] disabled:opacity-50 cursor-pointer transition-colors"
              >
                {running ? <Loader2 className="size-3.5 animate-spin" /> : <Play className="size-3.5" />}
                {running ? "Running Chronos-3..." : "Run steered forecast"}
              </button>
            </div>

            {error && (
              <p className="text-[12px] text-[#c83737] bg-[#fef2f2] border border-[#fecaca] rounded-lg px-3 py-2">
                {error}
              </p>
            )}
          </div>

          {/* Qwen3-Embedding Router Cosine Scores */}
          <div className="bg-white border border-[#e6e6e2] rounded-2xl p-5 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-[13px] font-semibold text-[#161716]">
                Qwen3-Embedding-0.6B intent scores
              </h3>
              {result && (
                <span className="font-mono-num text-[11px] text-[#737673]">
                  margin {result.router.margin.toFixed(3)}
                </span>
              )}
            </div>

            <div className="space-y-2">
              {result &&
                Object.entries(result.router.scores).map(([intent, score]) => {
                  const isTop = intent === result.router.top_intent;
                  const pct = Math.max(4, Math.min(100, score * 100));
                  return (
                    <div key={intent} className="space-y-1">
                      <div className="flex justify-between text-[11.5px]">
                        <span className={cn(isTop ? "font-medium text-[#161716]" : "text-[#737673]")}>
                          {INTENT_LABELS[intent] ?? intent}
                        </span>
                        <span className="font-mono-num text-[#525552]">{score.toFixed(3)}</span>
                      </div>
                      <div className="h-1.5 w-full rounded-full bg-[#f1f1ee] overflow-hidden">
                        <div
                          className={cn(
                            "h-full rounded-full transition-all",
                            isTop
                              ? intent === "ROUTINE_SILENCE"
                                ? "bg-[#525552]"
                                : "bg-[#0f5c4d]"
                              : "bg-[#cbd5e1]"
                          )}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
            </div>
          </div>

          {/* Translated Official v1 Statement Inspector */}
          <div className="bg-white border border-[#e6e6e2] rounded-2xl p-5 space-y-2.5">
            <div className="flex items-center justify-between">
              <h3 className="text-[13px] font-semibold text-[#161716]">
                Translated Chronos-3 v1 payload
              </h3>
              <span className="font-mono-num text-[11px] text-[#737673]">
                {result?.router.gate_reason ?? "Waiting for run"}
              </span>
            </div>

            {result?.statement ? (
              <div className="rounded-xl bg-[#fafaf8] border border-[#e6e6e2] p-3.5 font-mono-num text-[11.5px] space-y-1.5 text-[#18181b]">
                <div>
                  <span className="text-[#737673]">type: </span>
                  <span className="text-[#0f5c4d] font-medium">"{result.statement.type}"</span>
                  {"  "}
                  <span className="text-[#737673]">episodes: </span>
                  <span>{JSON.stringify(result.statement.episodes)}</span>
                </div>
                {result.statement.value_hints.length > 0 && (
                  <div>
                    <span className="text-[#737673]">value_hints: </span>
                    <span className="text-[#0f5c4d] font-medium">
                      ({result.statement.value_hints.join(", ")})
                    </span>
                  </div>
                )}
                <div className="text-[#3f3f46] leading-relaxed pt-1 border-t border-[#ecece8]">
                  "{result.statement.sentence}"
                </div>
              </div>
            ) : (
              <div className="rounded-xl bg-[#fafaf8] border border-dashed border-[#d4d4d8] p-3.5 font-mono-num text-[12px] text-[#525552]">
                text = None  // Silence gate active; numeric-only forecast preserved
              </div>
            )}
          </div>
        </div>

        {/* Right Column: Live Forecast Chart + Metrics + 9-Regime Reference */}
        <div className="lg:col-span-7 space-y-4">
          {/* 4 KPI Metric Cards */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="bg-white border border-[#e6e6e2] rounded-2xl p-4">
              <div className="text-[11.5px] text-[#737673]">No-text RMSE</div>
              <div className="font-mono-num text-[20px] font-semibold text-[#161716] mt-1">
                {result ? result.metrics.rmse_l0.toFixed(4) : "—"}
              </div>
            </div>
            <div className="bg-white border border-[#e6e6e2] rounded-2xl p-4">
              <div className="text-[11.5px] text-[#737673]">Steered RMSE</div>
              <div className="flex items-baseline gap-2 mt-1">
                <span className="font-mono-num text-[20px] font-semibold text-[#161716]">
                  {result ? result.metrics.rmse_steered.toFixed(4) : "—"}
                </span>
                {result && (
                  <span
                    className={cn(
                      "font-mono-num text-[11px] font-medium",
                      deltaPct < -0.5
                        ? "text-[#0f5c4d]"
                        : deltaPct > 5
                        ? "text-[#c83737]"
                        : "text-[#737673]"
                    )}
                  >
                    {deltaPct > 0 ? "+" : ""}
                    {deltaPct.toFixed(1)}%
                  </span>
                )}
              </div>
            </div>
            <div className="bg-white border border-[#e6e6e2] rounded-2xl p-4">
              <div className="text-[11.5px] text-[#737673]">80% PICP coverage</div>
              <div className="font-mono-num text-[20px] font-semibold text-[#161716] mt-1">
                {result
                  ? `${result.metrics.picp_l0.toFixed(0)}% → ${result.metrics.picp_steered.toFixed(0)}%`
                  : "—"}
              </div>
            </div>
            <div className="bg-white border border-[#e6e6e2] rounded-2xl p-4">
              <div className="text-[11.5px] text-[#737673]">End-to-end latency</div>
              <div className="font-mono-num text-[20px] font-semibold text-[#161716] mt-1">
                {result ? `${result.latency_ms.toFixed(0)} ms` : "—"}
              </div>
            </div>
          </div>

          {/* Live Physical-Unit Forecast Chart */}
          <div className="bg-white border border-[#e6e6e2] rounded-2xl p-5">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
              <div>
                <h2 className="text-[14px] font-semibold text-[#161716]">
                  Live Chronos-3 forecast{" "}
                  {result ? `— IDV(${result.fault_id}) · ${result.sensor_label}` : ""}
                </h2>
                <p className="text-[12px] text-[#737673]">
                  32-step horizon (96 min) in physical units with p10–p90 interval
                </p>
              </div>
              <div className="flex items-center gap-3 text-[11.5px] text-[#525552]">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-0.5 bg-[#0f172a]" /> Actual
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-0 border-t-2 border-dashed border-[#94a3b8]" /> No text
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-0.5 bg-[#0f5c4d]" /> Steered (v1)
                </span>
              </div>
            </div>

            <div className="h-[310px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={chartData} margin={{ top: 8, right: 16, left: 4, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ecece8" vertical={false} />
                  <XAxis
                    dataKey="step"
                    tick={{ fontSize: 11, fill: "#737673" }}
                    tickLine={false}
                    axisLine={{ stroke: "#e6e6e2" }}
                  />
                  <YAxis
                    domain={["auto", "auto"]}
                    tick={{ fontSize: 11, fill: "#737673" }}
                    tickLine={false}
                    axisLine={false}
                    width={56}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#ffffff",
                      border: "1px solid #e6e6e2",
                      borderRadius: "10px",
                      fontSize: "11.5px",
                    }}
                  />
                  <ReferenceLine x={0} stroke="#94a3b8" strokeDasharray="3 3" />
                  <Area
                    type="monotone"
                    dataKey="band"
                    stroke="none"
                    fill="#0f5c4d"
                    fillOpacity={0.13}
                    isAnimationActive={false}
                    name="Steered p10–p90"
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
                    strokeWidth={2}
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
                    name="L0: No Text"
                  />
                  <Line
                    type="monotone"
                    dataKey="steered"
                    stroke="#0f5c4d"
                    strokeWidth={2.3}
                    dot={false}
                    isAnimationActive={false}
                    name="Steered (v1)"
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* 9-Regime Reference Table */}
          {regimeSummary.length > 0 && (
            <div className="bg-white border border-[#e6e6e2] rounded-2xl p-5">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-[13px] font-semibold text-[#161716]">
                  Verified 9-regime Braatz TEP benchmark
                </h3>
                <span className="font-mono-num text-[11px] text-[#737673]">
                  Notebook 3 · amazon/chronos-3-small
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-[12px]">
                  <thead>
                    <tr className="border-b border-[#ecece8] text-[#737673]">
                      <th className="py-2 font-medium">Regime</th>
                      <th className="py-2 font-medium">Sensor</th>
                      <th className="py-2 font-medium text-right">L0 RMSE</th>
                      <th className="py-2 font-medium text-right">L1 v1</th>
                      <th className="py-2 font-medium text-right">L2 + hints</th>
                      <th className="py-2 font-medium text-right">80% PICP</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#f3f3ef]">
                    {regimeSummary.map((r) => (
                      <tr key={r.caseName} className="hover:bg-[#fafaf8]">
                        <td className="py-2 font-medium text-[#161716]">{r.caseName}</td>
                        <td className="py-2 text-[#737673]">{r.sensor}</td>
                        <td className="py-2 text-right font-mono-num text-[#525552]">
                          {r.l0Rmse.toFixed(3)}
                        </td>
                        <td
                          className={cn(
                            "py-2 text-right font-mono-num",
                            r.l1Pct < -5 ? "text-[#0f5c4d]" : r.l1Pct > 5 ? "text-[#c83737]" : "text-[#525552]"
                          )}
                        >
                          {r.l1Pct > 0 ? "+" : ""}
                          {r.l1Pct.toFixed(1)}%
                        </td>
                        <td
                          className={cn(
                            "py-2 text-right font-mono-num font-medium",
                            r.l2Pct < -5 ? "text-[#0f5c4d]" : r.l2Pct > 5 ? "text-[#c83737]" : "text-[#525552]"
                          )}
                        >
                          {r.l2Pct > 0 ? "+" : ""}
                          {r.l2Pct.toFixed(1)}%
                        </td>
                        <td className="py-2 text-right font-mono-num text-[#525552]">
                          {r.picp0.toFixed(0)}% → {r.picpBest.toFixed(0)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
