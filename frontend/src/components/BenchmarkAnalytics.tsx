import { useMemo, useState } from "react";
import { ArrowUpRight, Filter, Layers, Sparkles } from "lucide-react";
import { cn } from "../lib/utils";

export interface BenchmarkModelRow {
  model: string;
  family: "Zero-Shot TSFM" | "Adapted TSFM" | "Physics / Classical" | string;
  rmse: number | null;
  mae: number | null;
  r2: number | null;
  picp_80: number | null;
  dp_err_kpa: number | null;
  latency_ms: number | null;
  fault_f1: number | null;
  roc_auc: number | null;
  far_pct: number | null;
  delay_steps: number | null;
  multiclass_f1: number | null;
  multiclass_acc: number | null;
  idv6_f1: number | null;
}

export interface BenchmarkPayload {
  models: BenchmarkModelRow[];
  per_fault_heatmap: {
    faults: string[];
    rows: Array<{
      model: string;
      family: string;
      scores: Record<string, number>;
      mean_f1: number;
    }>;
  };
  confusion_matrix: {
    labels: string[];
    counts: number[][];
    normalized: number[][];
    accuracy: number;
    macro_f1: number;
    classifier: string;
  };
  chronos3_ablation: Array<Record<string, number | string>>;
  chronos3_fault_steering: Array<Record<string, number | string>>;
}

interface AblationRow {
  name: string;
  vals: Record<string, number>;
  sd: Record<string, number>;
}

const FAULT_DESCRIPTIONS: Record<string, string> = {
  "IDV(1)": "A/C feed ratio step (B constant)",
  "IDV(4)": "Reactor cooling water inlet temp step",
  "IDV(5)": "Condenser cooling water inlet temp step",
  "IDV(6)": "A-feed loss (step to zero)",
  "IDV(8)": "A, B, C feed composition random variation",
  "IDV(11)": "Reactor cooling water inlet temp random",
  "IDV(13)": "Slow reaction kinetics drift",
  "IDV(14)": "Reactor cooling water valve sticking",
};

const FAMILY_COLORS: Record<string, { fill: string; bg: string; text: string }> = {
  "Zero-Shot TSFM": { fill: "#e07a38", bg: "bg-[#fef2ea]", text: "text-[#9a4614]" },
  "Adapted TSFM": { fill: "#2e6f5e", bg: "bg-[#e7f2ee]", text: "text-[#1f5144]" },
  "Physics / Classical": { fill: "#18181b", bg: "bg-[#ecece8]", text: "text-[#27272a]" },
};

function heatColor(score: number): { bg: string; fg: string } {
  if (score >= 0.9) return { bg: "#1f5a4a", fg: "#ffffff" };
  if (score >= 0.8) return { bg: "#2e6f5e", fg: "#ffffff" };
  if (score >= 0.7) return { bg: "#5a917f", fg: "#ffffff" };
  if (score >= 0.55) return { bg: "#b9d1c7", fg: "#161716" };
  if (score >= 0.35) return { bg: "#f2decb", fg: "#5c2e11" };
  return { bg: "#e8a582", fg: "#4a1d06" };
}

function cmCellColor(val: number, isDiag: boolean): { bg: string; fg: string } {
  if (isDiag) {
    if (val >= 0.85) return { bg: "#1f5a4a", fg: "#ffffff" };
    if (val >= 0.65) return { bg: "#2e6f5e", fg: "#ffffff" };
    if (val >= 0.4) return { bg: "#6ca08f", fg: "#ffffff" };
    return { bg: "#c8dcd4", fg: "#161716" };
  }
  if (val >= 0.25) return { bg: "#d96b38", fg: "#ffffff" };
  if (val >= 0.1) return { bg: "#f0bca0", fg: "#4a1d06" };
  if (val >= 0.02) return { bg: "#f8e9df", fg: "#6b3818" };
  return { bg: "#f7f7f4", fg: "#a1a49f" };
}

export function BenchmarkAnalytics({
  data,
  ablationRows,
  onSelectFaultInFlowsheet,
  onBackToFlowsheet,
}: {
  data: BenchmarkPayload | null;
  ablationRows: AblationRow[];
  onSelectFaultInFlowsheet: (faultId: number) => void;
  onBackToFlowsheet: () => void;
}) {
  const [familyFilter, setFamilyFilter] = useState<string>("All");
  const [hoveredModel, setHoveredModel] = useState<BenchmarkModelRow | null>(null);
  const [hoveredHeat, setHoveredHeat] = useState<{ model: string; fault: string; score: number } | null>(null);
  const [cmMode, setCmMode] = useState<"norm" | "counts">("norm");
  const [hoveredCm, setHoveredCm] = useState<{ r: number; c: number } | null>(null);
  const [c3Tab, setC3Tab] = useState<"conditions" | "sensors">("conditions");

  const scatterModels = useMemo(
    () => (data?.models ?? []).filter((m) => m.rmse !== null && m.fault_f1 !== null),
    [data]
  );

  const filteredHeatRows = useMemo(() => {
    const rows = data?.per_fault_heatmap.rows ?? [];
    const filtered = familyFilter === "All" ? rows : rows.filter((r) => r.family === familyFilter);
    return [...filtered].sort((a, b) => b.mean_f1 - a.mean_f1);
  }, [data, familyFilter]);

  const sensorDeltas = useMemo(() => {
    const rows = data?.chronos3_ablation ?? [];
    const uni = rows.find((r) => String(r.Condition).startsWith("1A."));
    const cov = rows.find((r) => String(r.Condition).startsWith("1C."));
    if (!uni || !cov) return [];
    const sensors = [
      "A_Feed",
      "Total_Feed",
      "Reactor_Press",
      "Reactor_Temp",
      "Sep_Press",
      "Stripper_Press",
      "Stripper_Temp",
      "Cool_Water_Temp",
    ];
    return sensors.map((s) => {
      const u = Number(uni[`RMSE_${s}`] ?? 1);
      const c = Number(cov[`RMSE_${s}`] ?? 1);
      return { sensor: s, uni: u, cov: c, pct: ((c - u) / u) * 100 };
    });
  }, [data]);

  if (!data) {
    return (
      <main className="px-6 pb-6 flex-1 max-w-[1500px] w-full mx-auto">
        <div className="rounded-[18px] bg-white border border-[#e6e6e2] p-10 text-center text-[13px] text-[#737673]">
          Loading interactive benchmark assets...
        </div>
      </main>
    );
  }

  // Scatter coordinate helpers (SVG 480x270)
  const W = 480;
  const H = 270;
  const pad = { l: 48, r: 22, t: 18, b: 36 };
  const xMin = 0.8;
  const xMax = 1.65;
  const yMin = 0.5;
  const yMax = 0.9;
  const xScale = (v: number) => pad.l + ((Math.min(xMax, Math.max(xMin, v)) - xMin) / (xMax - xMin)) * (W - pad.l - pad.r);
  const yScale = (v: number) => H - pad.b - ((Math.min(yMax, Math.max(yMin, v)) - yMin) / (yMax - yMin)) * (H - pad.t - pad.b);

  const activeScatter = hoveredModel ?? scatterModels.find((m) => m.model.includes("Adapter")) ?? scatterModels[0];

  const c3Bars = (data.chronos3_ablation ?? []).filter((r) => !String(r.Condition).startsWith("2A."));
  const c3MaxRmse = Math.max(1.2, ...c3Bars.map((r) => Number(r.RMSE ?? 0)));

  return (
    <main className="px-6 pb-8 flex-1 max-w-[1500px] w-full mx-auto flex flex-col gap-5">
      {/* Header bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-baseline gap-3">
          <h1 className="text-[20px] font-semibold tracking-[-0.02em] text-[#161716]">
            Benchmarks
          </h1>
          <span className="font-mono-num text-[12px] text-[#737673]">
            11 models · L=128 · H=32
          </span>
        </div>
        <button
          onClick={onBackToFlowsheet}
          className="h-8 px-4 rounded-full bg-[#18181b] text-white text-[12px] font-medium leading-none inline-flex items-center justify-center cursor-pointer hover:bg-[#2c2d30] transition-colors"
        >
          Back to Flowsheet
        </button>
      </div>

      {/* Row 1: Tradeoff Scatter + Chronos-3 Lab */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Scatter Tradeoff Card */}
        <section className="lg:col-span-6 rounded-[18px] bg-white border border-[#e6e6e2] p-5 flex flex-col gap-3">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-[14.5px] font-semibold tracking-[-0.01em] text-[#161716]">
              Forecast vs. Fault Detection
            </h2>
            <div className="flex items-center gap-2.5 text-[10.5px]">
              {Object.entries(FAMILY_COLORS).map(([fam, c]) => (
                <span key={fam} className="inline-flex items-center gap-1.5 text-[#525552] whitespace-nowrap">
                  <span className="size-2 rounded-full shrink-0" style={{ backgroundColor: c.fill }} />
                  {fam.replace("Physics / ", "")}
                </span>
              ))}
            </div>
          </div>

          <div className="relative">
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto overflow-visible">
              {/* Ideal zone box */}
              <rect
                x={xScale(0.8)}
                y={yScale(0.9)}
                width={xScale(1.0) - xScale(0.8)}
                height={yScale(0.78) - yScale(0.9)}
                rx={8}
                fill="#e7f2ee"
                fillOpacity={0.65}
                stroke="#9bc2b5"
                strokeDasharray="3 3"
              />
              <text x={xScale(0.815)} y={yScale(0.882)} fontSize="9.5" fill="#1f5144" fontWeight="600">
                Ideal Zone
              </text>

              {/* Gridlines */}
              {[0.55, 0.65, 0.75, 0.85].map((yv) => (
                <g key={yv}>
                  <line x1={pad.l} x2={W - pad.r} y1={yScale(yv)} y2={yScale(yv)} stroke="#efefea" />
                  <text x={pad.l - 8} y={yScale(yv) + 3} textAnchor="end" fontSize="9.5" fill="#737673">
                    {yv.toFixed(2)}
                  </text>
                </g>
              ))}
              {[0.9, 1.1, 1.3, 1.5].map((xv) => (
                <g key={xv}>
                  <line y1={pad.t} y2={H - pad.b} x1={xScale(xv)} x2={xScale(xv)} stroke="#efefea" />
                  <text x={xScale(xv)} y={H - pad.b + 14} textAnchor="middle" fontSize="9.5" fill="#737673">
                    {xv.toFixed(1)}
                  </text>
                </g>
              ))}

              {/* Axis titles */}
              <text x={(pad.l + W - pad.r) / 2} y={H - 4} textAnchor="middle" fontSize="10" fill="#525552" fontWeight="500">
                Normal Forecast RMSE (lower is better → left)
              </text>
              <text
                x={12}
                y={(pad.t + H - pad.b) / 2}
                textAnchor="middle"
                fontSize="10"
                fill="#525552"
                fontWeight="500"
                transform={`rotate(-90 12 ${(pad.t + H - pad.b) / 2})`}
              >
                Binary Fault F1
              </text>

              {/* Model points */}
              {scatterModels.map((m) => {
                const cx = xScale(m.rmse!);
                const cy = yScale(m.fault_f1!);
                const col = FAMILY_COLORS[m.family]?.fill ?? "#18181b";
                const isActive = activeScatter?.model === m.model;
                const shortLabel = m.model
                  .replace(" (Zero-Shot)", " ZS")
                  .replace(" (Custom)", "")
                  .replace(" (Tuned)", "")
                  .replace(" (Fine-Tuned)", " FT");
                return (
                  <g
                    key={m.model}
                    onMouseEnter={() => setHoveredModel(m)}
                    className="cursor-pointer"
                  >
                    {isActive && <circle cx={cx} cy={cy} r={11} fill={col} fillOpacity={0.16} />}
                    <circle
                      cx={cx}
                      cy={cy}
                      r={isActive ? 6.5 : 5}
                      fill={col}
                      stroke="#ffffff"
                      strokeWidth={1.6}
                    />
                    <text
                      x={cx + (cx > W - 120 || m.model.includes("TimesFM") ? -8 : 8)}
                      y={cy + (m.model.includes("TiRex") ? 11 : 3)}
                      textAnchor={cx > W - 120 || m.model.includes("TimesFM") ? "end" : "start"}
                      fontSize="9"
                      fill={isActive ? "#161716" : "#636663"}
                      fontWeight={isActive ? "700" : "500"}
                    >
                      {shortLabel}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          {activeScatter && (
            <div className="rounded-[12px] bg-[#f6f6f4] px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-[11.5px]">
              <div className="flex items-center gap-2">
                <span className="font-semibold text-[#161716]">{activeScatter.model}</span>
                <span
                  className={cn(
                    "px-2 py-0.5 rounded-full text-[10px] font-medium",
                    FAMILY_COLORS[activeScatter.family]?.bg,
                    FAMILY_COLORS[activeScatter.family]?.text
                  )}
                >
                  {activeScatter.family}
                </span>
              </div>
              <div className="flex items-center gap-4 font-mono-num text-[#3f423f]">
                <span>RMSE <b>{activeScatter.rmse?.toFixed(4)}</b></span>
                <span>F1 <b>{activeScatter.fault_f1?.toFixed(3)}</b></span>
                <span>IDV(6) <b>{activeScatter.idv6_f1?.toFixed(3) ?? "n/a"}</b></span>
                <span>{activeScatter.latency_ms?.toFixed(1)} ms</span>
              </div>
            </div>
          )}
        </section>

        {/* Chronos-3 Multivariate & Text Steering Card */}
        <section className="lg:col-span-6 rounded-[18px] bg-white border border-[#e6e6e2] p-5 flex flex-col gap-3">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-[14.5px] font-semibold tracking-[-0.01em] text-[#161716] flex items-center gap-1.5">
              <Sparkles className="size-4 text-[#2e6f5e] shrink-0" />
              Chronos-3 Context &amp; Text Lab
            </h2>
            <div className="flex items-center shrink-0 rounded-full bg-[#f4f4f1] p-0.5 text-[11px]">
              <button
                onClick={() => setC3Tab("conditions")}
                className={cn(
                  "h-7 px-3 rounded-full cursor-pointer font-medium leading-none inline-flex items-center justify-center transition-colors whitespace-nowrap",
                  c3Tab === "conditions" ? "bg-[#18181b] text-white" : "text-[#636663]"
                )}
              >
                Conditions
              </button>
              <button
                onClick={() => setC3Tab("sensors")}
                className={cn(
                  "h-7 px-3 rounded-full cursor-pointer font-medium leading-none inline-flex items-center justify-center transition-colors whitespace-nowrap",
                  c3Tab === "sensors" ? "bg-[#18181b] text-white" : "text-[#636663]"
                )}
              >
                XMV Impact
              </button>
            </div>
          </div>

          {c3Tab === "conditions" ? (
            <div className="flex flex-col gap-3 my-auto">
              {c3Bars.map((row) => {
                const cond = String(row.Condition).replace(/^\d[A-D]\.\s*/, "");
                const rmse = Number(row.RMSE ?? 0);
                const mae = Number(row.MAE ?? 0);
                const picp = Number(row["PICP_80%"] ?? 0);
                const pct = (rmse / c3MaxRmse) * 100;
                const isBest = rmse <= 0.863;
                const isText = cond.toLowerCase().includes("text");
                return (
                  <div key={cond} className="flex flex-col gap-1">
                    <div className="flex items-center justify-between text-[11.5px]">
                      <span className="font-medium text-[#161716] truncate pr-2">{cond}</span>
                      <span className="font-mono-num text-[#525552] whitespace-nowrap">
                        RMSE <b className="text-[#161716]">{rmse.toFixed(4)}</b> · MAE {mae.toFixed(3)} · PICP {picp.toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-2.5 w-full rounded-full bg-[#f0f0ec] overflow-hidden">
                      <div
                        className="h-full rounded-full transition-all"
                        style={{
                          width: `${pct}%`,
                          backgroundColor: isBest ? "#2e6f5e" : isText ? "#e07a38" : "#4a5568",
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="flex flex-col gap-2.5 my-auto">
              {sensorDeltas.map((s) => {
                const neg = s.pct < 0;
                const w = Math.min(100, (Math.abs(s.pct) / 28) * 100);
                return (
                  <div key={s.sensor} className="grid grid-cols-12 items-center gap-2 text-[11.5px]">
                    <span className="col-span-4 font-medium text-[#161716] truncate">{s.sensor}</span>
                    <div className="col-span-6 h-2.5 rounded-full bg-[#f0f0ec] overflow-hidden flex items-center">
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${Math.max(4, w)}%`,
                          backgroundColor: neg ? "#2e6f5e" : "#e07a38",
                        }}
                      />
                    </div>
                    <span
                      className={cn(
                        "col-span-2 text-right font-mono-num font-semibold",
                        neg ? "text-[#1f5a4a]" : "text-[#b55320]"
                      )}
                    >
                      {s.pct > 0 ? "+" : ""}
                      {s.pct.toFixed(1)}%
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      </div>

      {/* Row 2: Interactive Per-Fault F1 Heatmap */}
      <section className="rounded-[18px] bg-white border border-[#e6e6e2] p-5 flex flex-col gap-3.5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-[14.5px] font-semibold tracking-[-0.01em] text-[#161716] flex items-center gap-1.5">
            <Filter className="size-4 text-[#18181b] shrink-0" />
            Per-Fault Detection F1
          </h2>
          <div className="flex items-center gap-1.5 flex-wrap">
            {["All", "Zero-Shot TSFM", "Adapted TSFM", "Physics / Classical"].map((fam) => (
              <button
                key={fam}
                onClick={() => setFamilyFilter(fam)}
                className={cn(
                  "h-7 px-3 rounded-full text-[11px] font-medium leading-none inline-flex items-center justify-center whitespace-nowrap cursor-pointer transition-colors",
                  familyFilter === fam
                    ? "bg-[#18181b] text-white"
                    : "bg-[#f4f4f1] text-[#525552] hover:bg-[#e8e8e3]"
                )}
              >
                {fam}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-separate border-spacing-1 text-[11.5px]">
            <thead>
              <tr>
                <th className="text-left py-1.5 px-2 text-[#737673] font-medium min-w-[195px]">Model</th>
                {data.per_fault_heatmap.faults.map((flt) => {
                  const idNum = Number(flt.replace(/\D/g, ""));
                  return (
                    <th key={flt} className="text-center py-1 px-1">
                      <button
                        onClick={() => onSelectFaultInFlowsheet(idNum)}
                        title={`Simulate ${flt}: ${FAULT_DESCRIPTIONS[flt] ?? ""} in Flowsheet`}
                        className="inline-flex items-center gap-0.5 px-2 py-1 rounded-lg bg-[#f4f4f1] hover:bg-[#18181b] hover:text-white text-[#161716] font-mono-num text-[11px] font-semibold cursor-pointer transition-colors"
                      >
                        {flt}
                        <ArrowUpRight className="size-3 opacity-60" />
                      </button>
                    </th>
                  );
                })}
                <th className="text-right py-1.5 px-2 text-[#737673] font-medium">Mean F1</th>
              </tr>
            </thead>
            <tbody>
              {filteredHeatRows.map((row) => (
                <tr key={row.model}>
                  <td className="py-1.5 px-2 font-medium text-[#161716] whitespace-nowrap">
                    <div className="flex items-center gap-2">
                      <span
                        className="size-2 rounded-full shrink-0"
                        style={{ backgroundColor: FAMILY_COLORS[row.family]?.fill ?? "#18181b" }}
                      />
                      <span>{row.model}</span>
                    </div>
                  </td>
                  {data.per_fault_heatmap.faults.map((flt) => {
                    const val = row.scores[flt] ?? 0;
                    const { bg, fg } = heatColor(val);
                    const isHov = hoveredHeat?.model === row.model && hoveredHeat?.fault === flt;
                    return (
                      <td
                        key={flt}
                        onMouseEnter={() => setHoveredHeat({ model: row.model, fault: flt, score: val })}
                        onMouseLeave={() => setHoveredHeat(null)}
                        className={cn(
                          "text-center font-mono-num font-semibold rounded-lg py-2 px-1.5 transition-transform cursor-default select-none",
                          isHov && "ring-2 ring-[#18181b] scale-[1.03]"
                        )}
                        style={{ backgroundColor: bg, color: fg }}
                      >
                        {val.toFixed(2)}
                      </td>
                    );
                  })}
                  <td className="text-right font-mono-num font-semibold text-[#161716] px-2">
                    {row.mean_f1.toFixed(3)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 rounded-[12px] bg-[#f6f6f4] px-3.5 py-2 text-[11.5px]">
          {hoveredHeat ? (
            <span className="text-[#161716]">
              <b>{hoveredHeat.model}</b> on <b>{hoveredHeat.fault}</b> ({FAULT_DESCRIPTIONS[hoveredHeat.fault] ?? "TEP Fault"}):{" "}
              <span className="font-mono-num font-semibold">F1 = {hoveredHeat.score.toFixed(4)}</span>
            </span>
          ) : (
            <span className="text-[#636663]">
              Notice the <b>IDV(6)</b> column: Zero-shot TSFMs drop to <b>0.23–0.35</b> while <b>Chronos-3 + Adapter</b> reaches <b>0.999</b>.
            </span>
          )}
          <div className="flex items-center gap-1.5 text-[10px] text-[#737673]">
            <span>Low F1</span>
            {[0.2, 0.45, 0.65, 0.78, 0.88, 0.96].map((v) => (
              <span
                key={v}
                className="w-4 h-2.5 rounded-sm"
                style={{ backgroundColor: heatColor(v).bg }}
              />
            ))}
            <span>1.00</span>
          </div>
        </div>
      </section>

      {/* Row 3: Multiclass Confusion Matrix + 3-Seed Ablations */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Interactive Confusion Matrix */}
        <section className="lg:col-span-6 rounded-[18px] bg-white border border-[#e6e6e2] p-5 flex flex-col gap-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2.5 min-w-0">
              <h2 className="text-[14.5px] font-semibold tracking-[-0.01em] text-[#161716] flex items-center gap-1.5 whitespace-nowrap">
                <Layers className="size-4 text-[#2e6f5e] shrink-0" />
                Confusion Matrix
              </h2>
              <span className="h-6 px-2.5 rounded-full bg-[#f4f4f1] font-mono-num text-[10.5px] text-[#525552] inline-flex items-center justify-center leading-none whitespace-nowrap">
                {(data.confusion_matrix.accuracy * 100).toFixed(1)}% Acc · {data.confusion_matrix.macro_f1.toFixed(3)} F1
              </span>
            </div>
            <div className="flex items-center shrink-0 rounded-full bg-[#f4f4f1] p-0.5 text-[11px]">
              <button
                onClick={() => setCmMode("norm")}
                className={cn(
                  "h-7 px-3 rounded-full cursor-pointer font-medium leading-none inline-flex items-center justify-center whitespace-nowrap",
                  cmMode === "norm" ? "bg-[#18181b] text-white" : "text-[#636663]"
                )}
              >
                % Norm
              </button>
              <button
                onClick={() => setCmMode("counts")}
                className={cn(
                  "h-7 px-3 rounded-full cursor-pointer font-medium leading-none inline-flex items-center justify-center whitespace-nowrap",
                  cmMode === "counts" ? "bg-[#18181b] text-white" : "text-[#636663]"
                )}
              >
                Counts
              </button>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full border-separate border-spacing-1 text-[10.5px]">
              <thead>
                <tr>
                  <th className="text-left text-[#737673] font-medium px-1">True \ Pred</th>
                  {data.confusion_matrix.labels.map((lbl) => (
                    <th key={lbl} className="text-center font-mono-num font-semibold text-[#525552] px-1">
                      {lbl.replace("Normal", "Norm").replace("IDV(", "").replace(")", "")}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {data.confusion_matrix.labels.map((rowLbl, r) => (
                  <tr key={rowLbl}>
                    <td className="font-mono-num font-semibold text-[#161716] pr-1.5 whitespace-nowrap">
                      {rowLbl}
                    </td>
                    {data.confusion_matrix.labels.map((colLbl, c) => {
                      const normVal = data.confusion_matrix.normalized[r]?.[c] ?? 0;
                      const cntVal = data.confusion_matrix.counts[r]?.[c] ?? 0;
                      const { bg, fg } = cmCellColor(normVal, r === c);
                      const isHov = hoveredCm?.r === r && hoveredCm?.c === c;
                      return (
                        <td
                          key={colLbl}
                          onMouseEnter={() => setHoveredCm({ r, c })}
                          onMouseLeave={() => setHoveredCm(null)}
                          className={cn(
                            "text-center font-mono-num rounded-md py-1.5 px-1 cursor-default select-none",
                            r === c ? "font-bold" : "font-medium",
                            isHov && "ring-2 ring-[#18181b]"
                          )}
                          style={{ backgroundColor: bg, color: fg }}
                        >
                          {cmMode === "norm"
                            ? normVal >= 0.01
                              ? `${Math.round(normVal * 100)}`
                              : "·"
                            : cntVal > 0
                            ? cntVal
                            : "·"}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="rounded-[12px] bg-[#f6f6f4] px-3.5 py-2 text-[11.5px] text-[#525552]">
            {hoveredCm ? (
              <span className="text-[#161716]">
                True <b>{data.confusion_matrix.labels[hoveredCm.r]}</b> → Predicted{" "}
                <b>{data.confusion_matrix.labels[hoveredCm.c]}</b>:{" "}
                <span className="font-mono-num font-semibold">
                  {data.confusion_matrix.counts[hoveredCm.r][hoveredCm.c]} windows (
                  {(data.confusion_matrix.normalized[hoveredCm.r][hoveredCm.c] * 100).toFixed(1)}%)
                </span>
              </span>
            ) : (
              <span>Hover any cell to inspect exact classification counts and row-normalized recall.</span>
            )}
          </div>
        </section>

        {/* 3-Seed Ablation Summary Table */}
        <section className="lg:col-span-6 rounded-[18px] bg-white border border-[#e6e6e2] p-5 flex flex-col gap-3">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-[14.5px] font-semibold tracking-[-0.01em] text-[#161716]">
              3-Seed Ablations
            </h2>
            <span className="font-mono-num text-[11px] text-[#737673]">Seeds 42, 123, 7</span>
          </div>
          <div className="overflow-x-auto my-auto">
            <table className="w-full text-left border-collapse text-[11.5px]">
              <thead>
                <tr className="border-b border-[#e5e6e2] text-[10.5px] text-[#737673]">
                  <th className="py-2 pr-3 font-medium whitespace-nowrap">Model</th>
                  <th className="py-2 px-2 font-medium text-right whitespace-nowrap">RMSE ↓</th>
                  <th className="py-2 px-2 font-medium text-right whitespace-nowrap">Fault F1 ↑</th>
                  <th className="py-2 px-2 font-medium text-right whitespace-nowrap">IDV(6) ↑</th>
                  <th className="py-2 px-2 font-medium text-right whitespace-nowrap">ΔP (kPa) ↓</th>
                  <th className="py-2 pl-2 font-medium text-right whitespace-nowrap">ms</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#efefea]">
                {ablationRows.map(({ name, vals, sd }) => (
                  <tr key={name} className="hover:bg-[#f6f6f4]">
                    <td className="py-2.5 pr-3 font-medium text-[#161716]">{name}</td>
                    <td className="py-2.5 px-2 font-mono-num text-right whitespace-nowrap">
                      {vals.RMSE?.toFixed(3)}
                      {sd.RMSE ? <span className="text-[#9ca3af]"> ±{sd.RMSE.toFixed(2)}</span> : null}
                    </td>
                    <td className="py-2.5 px-2 font-mono-num text-right">{vals.F1_Score?.toFixed(3)}</td>
                    <td className="py-2.5 px-2 font-mono-num text-right">{vals.IDV6_F1?.toFixed(3)}</td>
                    <td className="py-2.5 px-2 font-mono-num text-right">{vals.Phys_dP_Err_kPa?.toFixed(3)}</td>
                    <td className="py-2.5 pl-2 font-mono-num text-right">{vals.Latency_ms?.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </main>
  );
}
