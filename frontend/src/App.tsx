import { useEffect, useMemo, useRef, useState } from "react";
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
  Activity,
  BarChart3,
  Cpu,
  Layers,
  MessageSquareCode,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
} from "lucide-react";
import { TepFlowsheet, type UnitState } from "./components/TepFlowsheet";
import { BenchmarkAnalytics, type BenchmarkPayload } from "./components/BenchmarkAnalytics";
import { PromptSteeringLab } from "./components/PromptSteeringLab";
import { cn } from "./lib/utils";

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

interface MetaResponse {
  device: string;
  signals: SignalMeta[];
  faults: Record<string, FaultMeta>;
  models: string[];
  ablation_summary: {
    mean?: Record<string, Record<string, number>>;
    std?: Record<string, Record<string, number>>;
  };
  step_min: number;
  step_max: number;
  fault_onset: number;
}

interface Trajectory {
  history: number[];
  actual: number[];
  pred: number[];
  q10: number[];
  q90: number[];
}

interface Snapshot {
  step: number;
  fault_id: number;
  fault_active_ground_truth: boolean;
  model: string;
  latency_ms: number;
  anomaly_score: number;
  threshold_tau: number;
  alarm_active: boolean;
  dp_actual_kpa: number;
  dp_pred_kpa: number;
  dp_nominal_kpa: number;
  dp_err_kpa: number;
  units: Record<string, UnitState>;
  trajectories: Record<string, Trajectory>;
  anomaly_trace: Array<{ step: number; score: number; tau: number }>;
}

function BrandMark() {
  return (
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <rect x="4" y="4" width="7" height="16" rx="3.5" stroke="#161716" strokeWidth="1.8" />
      <path d="M11 9H19V15H11" stroke="#525552" strokeWidth="1.6" />
      <circle cx="19" cy="12" r="2.2" fill="#e07a38" />
    </svg>
  );
}

function DottedBandTrack({ zValue, isFault }: { zValue: number; isFault: boolean }) {
  const dots = 14;
  const activeCount = Math.max(1, Math.round(Math.min(1, Math.abs(zValue) / 4.0) * dots));
  return (
    <div className="flex items-center gap-2.5 w-full">
      <div className="flex items-center gap-1.5 flex-1">
        {Array.from({ length: dots }).map((_, idx) => (
          <span
            key={idx}
            className={cn(
              "size-1.5 rounded-full",
              idx < activeCount
                ? isFault
                  ? "bg-[#c83737]"
                  : "bg-[#18181b]"
                : "bg-[#dcded9]"
            )}
          />
        ))}
      </div>
      <span
        className={cn(
          "px-2 py-0.5 rounded-full font-mono-num text-[10.5px] font-medium",
          isFault ? "bg-[#c83737] text-white" : "bg-[#18181b] text-white"
        )}
      >
        {zValue >= 0 ? "+" : ""}
        {zValue.toFixed(1)}σ
      </span>
    </div>
  );
}

function AnomalyStemChart({
  trace,
  tau,
}: {
  trace: Array<{ step: number; score: number; tau: number }>;
  tau: number;
}) {
  const items = trace.slice(-16);
  const maxVal = Math.max(tau * 1.6, ...items.map((d) => d.score), 2.5);
  return (
    <div className="h-[78px] flex items-end justify-between gap-1.5 pt-2">
      {Array.from({ length: 16 }).map((_, idx) => {
        const pt = items[items.length - 16 + idx];
        const score = pt?.score ?? 0;
        const pct = Math.min(100, Math.max(10, (score / maxVal) * 100));
        const over = score > tau;
        return (
          <div key={idx} className="relative flex-1 h-full flex flex-col justify-end items-center">
            <div className="w-[1.5px] h-full bg-white/30 rounded-full" />
            <div
              className="absolute bottom-0 w-[2px] rounded-full bg-[#18181b]/80"
              style={{ height: `${pct}%` }}
            />
            <div
              className={cn(
                "absolute size-1.5 rounded-full",
                over ? "bg-[#18181b] ring-1 ring-white" : "bg-white"
              )}
              style={{ bottom: `calc(${pct}% - 3px)` }}
            />
          </div>
        );
      })}
    </div>
  );
}

export default function App() {
  const [meta, setMeta] = useState<MetaResponse | null>(null);
  const [benchmark, setBenchmark] = useState<BenchmarkPayload | null>(null);
  const [snap, setSnap] = useState<Snapshot | null>(null);
  const [faultId, setFaultId] = useState<number>(6);
  const [model, setModel] = useState<string>("Chronos-3 + Plant Adapter");
  const [step, setStep] = useState<number>(148);
  const [playing, setPlaying] = useState<boolean>(true);
  const [selectedSignal, setSelectedSignal] = useState<string>("XMEAS_7");
  const [view, setView] = useState<"overview" | "benchmark" | "steering">("overview");
  const [wsStatus, setWsStatus] = useState<"connecting" | "live" | "offline">("connecting");
  const [switchingModel, setSwitchingModel] = useState<boolean>(false);

  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    fetch("/api/meta")
      .then((r) => r.json())
      .then((d: MetaResponse) => setMeta(d))
      .catch(() => setWsStatus("offline"));
    fetch("/api/benchmark")
      .then((r) => r.json())
      .then((d: BenchmarkPayload) => setBenchmark(d))
      .catch(() => {});
  }, []);

  useEffect(() => {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/stream`);
    wsRef.current = ws;

    ws.onopen = () => {
      setWsStatus("live");
      ws.send(JSON.stringify({ fault_id: faultId, model, step, playing, interval: 0.7 }));
    };
    ws.onmessage = (ev) => {
      const data: Snapshot = JSON.parse(ev.data);
      setSnap(data);
      setStep(data.step);
      setSwitchingModel(false);
    };
    ws.onclose = () => setWsStatus("offline");
    ws.onerror = () => setWsStatus("offline");

    return () => ws.close();
  }, []);

  const sendControl = (patch: Record<string, unknown>) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(patch));
    }
  };

  const handleFaultChange = (newFault: number) => {
    setFaultId(newFault);
    setStep(144);
    sendControl({ fault_id: newFault, step: 144 });
  };

  const handleModelChange = (newModel: string) => {
    setModel(newModel);
    setSwitchingModel(true);
    sendControl({ model: newModel });
  };

  const handleTogglePlay = () => {
    const next = !playing;
    setPlaying(next);
    sendControl({ playing: next });
  };

  const handleStepScrub = (val: number) => {
    setStep(val);
    setPlaying(false);
    sendControl({ step: val, playing: false });
  };

  const handleReset = () => {
    setStep(140);
    setPlaying(true);
    sendControl({ step: 140, playing: true });
  };

  const chartData = useMemo(() => {
    if (!snap || !snap.trajectories[selectedSignal]) return [];
    const tr = snap.trajectories[selectedSignal];
    const rows: Array<{ rel: number; history?: number; actual?: number; pred?: number; band?: [number, number] }> = [];
    const hLen = tr.history.length;
    tr.history.forEach((v, idx) => rows.push({ rel: idx - hLen, history: v }));
    tr.actual.forEach((v, idx) =>
      rows.push({ rel: idx, actual: v, pred: tr.pred[idx], band: [tr.q10[idx], tr.q90[idx]] })
    );
    return rows;
  }, [snap, selectedSignal]);

  const activeSignalMeta = meta?.signals.find((s) => s.col === selectedSignal);
  const ablationRows = useMemo(() => {
    const m = meta?.ablation_summary?.mean;
    const s = meta?.ablation_summary?.std;
    if (!m) return [];
    return Object.entries(m)
      .map(([name, vals]) => ({ name, vals, sd: s?.[name] ?? {} }))
      .sort((a, b) => (a.vals.RMSE ?? 99) - (b.vals.RMSE ?? 99));
  }, [meta]);

  const topSensors = useMemo(() => {
    if (!meta || !snap) return [];
    return meta.signals.slice(0, 4).map((s) => {
      const r = snap.units[s.unit_op]?.sensors[s.col];
      return { ...s, zVal: r?.z_value ?? 0, zErr: r?.z_residual ?? 0, val: r?.value ?? 0 };
    });
  }, [meta, snap]);

  const faultedUnits = useMemo(() => {
    if (!snap) return [];
    return Object.entries(snap.units)
      .filter(([, u]) => u.status === "fault")
      .map(([k]) => k.charAt(0).toUpperCase() + k.slice(1));
  }, [snap]);

  const elapsedHours = ((step * 3) / 60).toFixed(1);
  const faultName = meta?.faults[String(faultId)]?.name ?? `IDV(${faultId})`;

  return (
    <div className="min-h-screen bg-transparent text-[#161716] flex">
      {/* Slim Left Navigation Rail */}
      <aside className="w-[56px] shrink-0 border-r border-white/70 bg-white/60 backdrop-blur-xl flex flex-col items-center py-4 justify-between sticky top-0 h-screen">
        <div className="flex flex-col items-center gap-6">
          <div className="size-9 flex items-center justify-center">
            <BrandMark />
          </div>
          <div className="flex flex-col items-center gap-1.5 p-1 rounded-2xl glass-subtle">
            <button
              onClick={handleTogglePlay}
              title={playing ? "Pause stream" : "Resume stream"}
              className={cn(
                "size-9 rounded-xl flex items-center justify-center transition-all cursor-pointer shadow-xs",
                playing
                  ? "bg-[#0f5c4d] text-white hover:bg-[#0c4a3e]"
                  : "bg-[#18181b] text-white hover:bg-[#27272a]"
              )}
            >
              {playing ? <Pause className="size-4" /> : <Play className="size-4 ml-0.5" />}
            </button>
            <button
              onClick={handleReset}
              title="Reset to t=140"
              className="size-8 rounded-xl flex items-center justify-center text-[#525552] hover:bg-white/80 hover:text-[#161716] transition-colors cursor-pointer"
            >
              <RotateCcw className="size-3.5" />
            </button>
          </div>
          <div className="w-6 h-px bg-black/10" />
          <nav className="flex flex-col items-center gap-2">
            <button
              onClick={() => setView("overview")}
              title="Flowsheet"
              className={cn(
                "size-9 rounded-xl flex items-center justify-center transition-colors cursor-pointer",
                view === "overview" ? "bg-[#18181b] text-white" : "text-[#737673] hover:bg-white/70 hover:text-[#161716]"
              )}
            >
              <Activity className="size-4" />
            </button>
            <button
              onClick={() => setView("benchmark")}
              title="Benchmark Results"
              className={cn(
                "size-9 rounded-xl flex items-center justify-center transition-colors cursor-pointer",
                view === "benchmark" ? "bg-[#18181b] text-white" : "text-[#737673] hover:bg-white/70 hover:text-[#161716]"
              )}
            >
              <BarChart3 className="size-4" />
            </button>
            <button
              onClick={() => setView("steering")}
              title="Prompt Steering Pipeline"
              className={cn(
                "size-9 rounded-xl flex items-center justify-center transition-colors cursor-pointer",
                view === "steering" ? "bg-[#18181b] text-white" : "text-[#737673] hover:bg-white/70 hover:text-[#161716]"
              )}
            >
              <MessageSquareCode className="size-4" />
            </button>
          </nav>
        </div>

        <div
          title={`Compute: ${meta?.device?.toUpperCase() ?? "CUDA"}`}
          className="size-8 rounded-full bg-[#f4f4f1] border border-[#e6e6e2] flex items-center justify-center text-[#6b706b]"
        >
          <Cpu className="size-3.5" />
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Clean Breadcrumb & Controls Header */}
        <header className="px-6 py-3.5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3 text-[13px]">
            <div className="flex items-center gap-2">
              <span className="font-semibold text-[#161716]">TEP Forecast Bench</span>
              <span className="text-[#c8cac6]">/</span>
              <span className="text-[#737673]">TSFMs on TEP</span>
            </div>
            <div className="inline-flex items-center rounded-full glass-subtle p-0.5 text-[12px]">
              {(
                [
                  ["overview", "Flowsheet"],
                  ["benchmark", "Benchmarks"],
                  ["steering", "Prompt Steering"],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  onClick={() => setView(key)}
                  className={cn(
                    "px-3 py-1 rounded-full font-medium transition-colors cursor-pointer",
                    view === key
                      ? "bg-[#18181b] text-white"
                      : "text-[#737673] hover:text-[#161716]"
                  )}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex items-center rounded-full glass-subtle h-9 px-3.5">
              <Layers className="size-3.5 text-[#828682] shrink-0 mr-2 pointer-events-none" />
              <select
                value={model}
                onChange={(e) => handleModelChange(e.target.value)}
                className="bg-transparent border-0 p-0 m-0 pr-1 text-[12px] font-medium text-[#161716] leading-tight focus:outline-none cursor-pointer"
              >
                {(meta?.models ?? ["Chronos-3 (Zero-Shot)", "Chronos-3 + Plant Adapter", "IBM TTM-R2 (Fine-Tuned)", "PINN-PlantNet", "LSTM (Tuned)", "HMM (Tuned)"]).map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            </div>

            <div className="inline-flex items-center rounded-full glass-subtle h-9 px-3.5">
              <SlidersHorizontal className="size-3.5 text-[#828682] shrink-0 mr-2 pointer-events-none" />
              <select
                value={faultId}
                onChange={(e) => handleFaultChange(Number(e.target.value))}
                className="bg-transparent border-0 p-0 m-0 pr-1 text-[12px] font-medium text-[#161716] leading-tight focus:outline-none cursor-pointer"
              >
                {meta &&
                  Object.entries(meta.faults).map(([id, f]) => (
                    <option key={id} value={id}>
                      {f.name}
                    </option>
                  ))}
              </select>
            </div>

            <span className="h-9 px-3.5 rounded-full bg-white border border-[#e5e6e2] inline-flex items-center justify-center gap-1.5 text-[11px] font-mono-num leading-none text-[#525552]">
              <span className={cn("size-1.5 rounded-full shrink-0", wsStatus === "live" ? "bg-[#0f766e]" : "bg-[#a1a1aa]")} />
              {switchingModel ? "Loading..." : wsStatus === "live" ? `${meta?.device?.toUpperCase() ?? "CUDA"}` : "Connecting"}
            </span>
          </div>
        </header>

        {view === "overview" ? (
          <main className="px-6 pb-6 flex-1 grid grid-cols-1 xl:grid-cols-12 gap-4 max-w-[1500px] w-full mx-auto">
            {/* LEFT 8 COLS: PFD Surface + 3 Clean Summary Tiles */}
            <div className="xl:col-span-8 flex flex-col gap-4">
              <section className="rounded-[18px] bg-white border border-[#e6e6e2] p-5 flex flex-col gap-3">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-baseline gap-3">
                    <h1 className="text-[20px] font-semibold tracking-[-0.02em] text-[#161716]">
                      Process Flowsheet
                    </h1>
                    <span className="font-mono-num text-[12px] text-[#737673]">
                      t = {step} ({elapsedHours} h)
                    </span>
                  </div>

                  <div className="flex items-center gap-2.5">
                    <span className="font-mono-num text-[11px] text-[#828682]">128</span>
                    <input
                      type="range"
                      min={128}
                      max={900}
                      value={step}
                      onChange={(e) => handleStepScrub(Number(e.target.value))}
                      className="w-36 accent-[#18181b] cursor-pointer"
                    />
                    <span className="font-mono-num text-[11px] text-[#828682]">900</span>
                    <button
                      onClick={handleTogglePlay}
                      className="h-8 px-3.5 rounded-full bg-[#18181b] text-white text-[11.5px] font-medium leading-none inline-flex items-center justify-center gap-1.5 cursor-pointer hover:bg-[#2c2d30] transition-colors"
                    >
                      {playing ? <Pause className="size-3" /> : <Play className="size-3" />}
                      {playing ? "Pause" : "Run"}
                    </button>
                  </div>
                </div>

                <div className="rounded-[12px] overflow-hidden">
                  <TepFlowsheet
                    units={snap?.units ?? {}}
                    selectedSignal={selectedSignal}
                    thresholdTau={snap?.threshold_tau ?? 2.2}
                    onSelectSensor={(_, sig) => setSelectedSignal(sig)}
                    playing={playing}
                  />
                </div>
              </section>

              {/* Bottom 3-Tile Row */}
              <div className="grid grid-cols-1 md:grid-cols-12 gap-4">
                {/* Tile 1: Sensor Deviations */}
                <section className="md:col-span-4 rounded-[18px] bg-white border border-[#e6e6e2] p-5 flex flex-col justify-between gap-3">
                  <div className="flex items-center justify-between">
                    <h2 className="text-[14px] font-semibold">Sensor Deviations</h2>
                    <button
                      onClick={() => setView("benchmark")}
                      className="text-[11.5px] text-[#737673] hover:text-[#161716] cursor-pointer"
                    >
                      Benchmarks &rsaquo;
                    </button>
                  </div>
                  <div className="flex flex-col gap-3">
                    {topSensors.map((s) => {
                      const isFault = s.zErr > (snap?.threshold_tau ?? 2.2) * 0.85;
                      return (
                        <div
                          key={s.col}
                          onClick={() => setSelectedSignal(s.col)}
                          className="flex flex-col gap-1 cursor-pointer"
                        >
                          <div className="flex items-center justify-between text-[11.5px]">
                            <span className="font-medium text-[#161716]">{s.col}</span>
                            <span className="font-mono-num text-[#737673]">{s.val.toFixed(1)}</span>
                          </div>
                          <DottedBandTrack zValue={s.zVal} isFault={isFault} />
                        </div>
                      );
                    })}
                  </div>
                </section>

                {/* Tile 2: Sage Pressure Balance */}
                <section className="md:col-span-4 rounded-[18px] bg-[#dfe6e0] p-5 flex flex-col justify-between gap-3">
                  <div className="flex items-center justify-between gap-2">
                    <h2 className="text-[14px] font-semibold text-[#161716]">Pressure Balance</h2>
                    <span className="h-5 px-2.5 rounded-full bg-white/75 text-[#2d382f] text-[10.5px] font-medium inline-flex items-center justify-center leading-none">
                      {(snap?.dp_err_kpa ?? 0) < 1.0 ? "Normal" : "Drift"}
                    </span>
                  </div>

                  <div className="flex items-baseline gap-2 my-1">
                    <span className="font-mono-num text-[28px] font-semibold tracking-[-0.03em] text-[#161716]">
                      {snap?.dp_pred_kpa.toFixed(1) ?? "--"}
                    </span>
                    <span className="text-[12px] text-[#4b564d]">kPa</span>
                  </div>

                  <div className="flex items-center justify-between text-[11.5px] text-[#424d44] pt-2.5 border-t border-[#c7d2c9]">
                    <span>Nominal {snap?.dp_nominal_kpa.toFixed(1) ?? "71.2"} kPa</span>
                    <span className="px-2 py-0.5 rounded-full bg-[#18181b] text-white font-mono-num text-[10.5px]">
                      ±{snap?.dp_err_kpa.toFixed(2) ?? "--"}
                    </span>
                  </div>
                </section>

                {/* Tile 3: Warm Amber -> Muted Crimson Fault Score */}
                <section
                  className={cn(
                    "md:col-span-4 rounded-[18px] p-5 flex flex-col justify-between gap-2 transition-colors",
                    snap?.alarm_active ? "bg-[#c83737] text-white" : "bg-[#f09348] text-[#161716]"
                  )}
                >
                  <div className="flex items-center justify-between">
                    <h2 className="text-[14px] font-semibold">Fault Score</h2>
                    <span
                      className={cn(
                        "px-2 py-0.5 rounded-full text-[10.5px] font-medium",
                        snap?.alarm_active ? "bg-white text-[#991b1b]" : "bg-[#18181b] text-white"
                      )}
                    >
                      {snap?.alarm_active ? "Alarm" : "Normal"}
                    </span>
                  </div>

                  <AnomalyStemChart trace={snap?.anomaly_trace ?? []} tau={snap?.threshold_tau ?? 2.2} />

                  <div className="flex items-baseline justify-between pt-1">
                    <div className="flex items-baseline gap-2">
                      <span className="font-mono-num text-[28px] font-semibold tracking-[-0.03em]">
                        {snap?.anomaly_score.toFixed(2) ?? "--"}
                      </span>
                      <span className="px-2 py-0.5 rounded-full bg-[#18181b] text-white font-mono-num text-[10.5px]">
                        Limit {snap?.threshold_tau.toFixed(2) ?? "--"}
                      </span>
                    </div>
                    <span className="font-mono-num text-[11px] opacity-85">
                      {snap?.latency_ms.toFixed(0) ?? "--"} ms
                    </span>
                  </div>
                </section>
              </div>
            </div>

            {/* RIGHT 4 COLS: 32-Step Forecast + Clean Run Status */}
            <aside className="xl:col-span-4 flex flex-col gap-4">
              <section className="rounded-[18px] bg-white border border-[#e6e6e2] p-5 flex flex-col gap-3">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="text-[14.5px] font-semibold tracking-[-0.015em] text-[#161716] truncate">
                    {activeSignalMeta?.label ?? selectedSignal}
                  </h2>
                  <span className="h-6 px-2.5 rounded-full bg-[#18181b] text-white font-mono-num text-[10px] font-medium inline-flex items-center justify-center leading-none whitespace-nowrap shrink-0">
                    {(snap?.model ?? model)
                      .replace(" (Zero-Shot)", " ZS")
                      .replace(" + Plant Adapter", " + Adapter")
                      .replace(" (Fine-Tuned)", " FT")
                      .replace(" (Tuned)", "")}
                  </span>
                </div>

                <div className="flex flex-wrap gap-1.5">
                  {(meta?.signals ?? []).map((s) => (
                    <button
                      key={s.col}
                      onClick={() => setSelectedSignal(s.col)}
                      className={cn(
                        "h-6 px-2.5 rounded-full text-[10.5px] font-mono-num leading-none inline-flex items-center justify-center transition-colors cursor-pointer",
                        selectedSignal === s.col
                          ? "bg-[#18181b] text-white font-medium"
                          : "bg-[#f3f4f1] text-[#525552] hover:bg-[#e8e9e5]"
                      )}
                    >
                      {s.col}
                    </button>
                  ))}
                </div>

                <div className="h-[235px] w-full pt-1">
                  <ResponsiveContainer width="100%" height="100%">
                    <ComposedChart data={chartData} margin={{ top: 8, right: 8, bottom: 2, left: 0 }}>
                      <CartesianGrid stroke="#efefea" vertical={false} />
                      <XAxis
                        dataKey="rel"
                        tick={{ fontSize: 10, fill: "#828682", fontFamily: "IBM Plex Mono, monospace" }}
                        tickFormatter={(v) => (v === 0 ? "t" : v > 0 ? `+${v}` : `${v}`)}
                      />
                      <YAxis
                        domain={["auto", "auto"]}
                        padding={{ top: 10, bottom: 10 }}
                        width={54}
                        tick={{ fontSize: 10, fill: "#828682", fontFamily: "IBM Plex Mono, monospace" }}
                      />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#18181b",
                          color: "#ffffff",
                          border: "none",
                          borderRadius: "8px",
                          fontSize: "11px",
                          fontFamily: "IBM Plex Mono, monospace",
                        }}
                      />
                      <ReferenceLine x={0} stroke="#a1a1aa" strokeDasharray="3 3" />
                      <Area type="monotone" dataKey="band" fill="#1d4ed8" fillOpacity={0.16} stroke="none" isAnimationActive={false} name="P10-P90" />
                      <Line type="monotone" dataKey="history" stroke="#828682" strokeWidth={1.4} dot={false} isAnimationActive={false} name="History" />
                      <Line type="monotone" dataKey="actual" stroke="#161716" strokeWidth={2.2} dot={false} isAnimationActive={false} name="Actual" />
                      <Line type="monotone" dataKey="pred" stroke="#1d4ed8" strokeWidth={2} strokeDasharray="5 3" dot={false} isAnimationActive={false} name="Forecast" />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
              </section>

              <section className="rounded-[18px] bg-white border border-[#e6e6e2] p-5 flex flex-col gap-3 flex-1">
                <div className="flex items-center justify-between">
                  <h2 className="text-[14px] font-semibold">Run Status</h2>
                  <span className="font-mono-num text-[11px] text-[#737673]">3-min steps</span>
                </div>

                <div className="flex flex-col gap-3">
                  <div className="rounded-[12px] bg-[#f6f6f4] p-3.5 flex flex-col gap-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[13px] font-semibold text-[#161716]">{faultName}</span>
                      <span className="px-2 py-0.5 rounded-full bg-[#e8e9e4] text-[#3f423f] text-[10.5px] font-medium whitespace-nowrap">
                        {faultId === 0 ? "Control" : "Onset t=160"}
                      </span>
                    </div>
                    <p className="text-[11.5px] text-[#636663]">
                      Model: <span className="text-[#161716] font-medium">{model}</span>
                    </p>
                  </div>

                  <div className="flex items-center gap-2">
                    <span className="px-2.5 py-0.5 rounded-full bg-[#18181b] text-white font-mono-num text-[10.5px] font-medium">
                      t = {step} ({elapsedHours}h)
                    </span>
                    <div className="h-px flex-1 bg-[#e0e1dc]" />
                  </div>

                  <div className="rounded-[12px] bg-[#f6f6f4] p-3.5 flex flex-col gap-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[13px] font-semibold text-[#161716]">
                        {snap?.alarm_active ? "Fault Alarm" : "Normal Operation"}
                      </span>
                      <span
                        className={cn(
                          "h-5 px-2.5 rounded-full text-[10.5px] font-medium inline-flex items-center justify-center leading-none whitespace-nowrap",
                          snap?.alarm_active ? "bg-[#fee2e2] text-[#991b1b]" : "bg-[#dfe6e0] text-[#28362a]"
                        )}
                      >
                        {snap?.alarm_active ? "Tripped" : "Nominal"}
                      </span>
                    </div>
                    <p className="text-[11.5px] text-[#636663]">
                      {faultedUnits.length > 0
                        ? `Affected: ${faultedUnits.join(", ")}`
                        : "All units nominal"}
                    </p>
                  </div>
                </div>
              </section>
            </aside>
          </main>
        ) : view === "benchmark" ? (
          <BenchmarkAnalytics
            data={benchmark}
            ablationRows={ablationRows}
            onSelectFaultInFlowsheet={(fid) => {
              handleFaultChange(fid);
              setView("overview");
            }}
            onBackToFlowsheet={() => setView("overview")}
          />
        ) : (
          <PromptSteeringLab
            signals={meta?.signals ?? []}
            faults={meta?.faults ?? {}}
          />
        )}
      </div>
    </div>
  );
}
