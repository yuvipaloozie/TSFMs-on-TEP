/**
 * Authentic Tennessee Eastman Process (TEP) Process Flow Diagram (PFD)
 * Modeled directly on the Downs & Vogel (1993) / Braatz canonical PFD:
 * Feeds A/D/E (Streams 1-3) + C (Stream 4) -> Reactor (R-101) -> Condenser (E-101)
 * -> Vap/Liq Separator (V-101) -> Recycle Compressor (K-101, Stream 8) & Purge (Stream 9)
 * -> Product Stripper (T-101, Stream 10/11) + Thermosiphon Reboiler.
 */

export interface SensorReading {
  value: number;
  z_value?: number;
  pred_next: number;
  z_residual: number;
}

export interface UnitState {
  status: "normal" | "warning" | "fault";
  max_z: number;
  sensors: Record<string, SensorReading>;
}

interface TepFlowsheetProps {
  units: Record<string, UnitState>;
  selectedSignal: string;
  thresholdTau: number;
  onSelectSensor: (unit: string, signal: string) => void;
  playing: boolean;
}

const VESSEL_TONE = {
  normal: { fill: "#f4f5f3", stroke: "#374151" },
  warning: { fill: "#fefce8", stroke: "#b45309" },
  fault: { fill: "#fef2f2", stroke: "#b91c1c" },
} as const;

export function TepFlowsheet({
  units,
  selectedSignal,
  thresholdTau,
  onSelectSensor,
  playing,
}: TepFlowsheetProps) {
  const getU = (k: string): UnitState =>
    units[k] ?? { status: "normal", max_z: 0, sensors: {} };

  const getReading = (unit: string, col: string): SensorReading | undefined =>
    getU(unit).sensors[col];

  const sensorTone = (unit: string, col: string) => {
    const z = getReading(unit, col)?.z_residual ?? 0;
    if (z > thresholdTau * 0.85) return { bg: "#fee2e2", stroke: "#b91c1c", ink: "#991b1b" };
    if (z > thresholdTau * 0.55) return { bg: "#fef3c7", stroke: "#b45309", ink: "#92400e" };
    return { bg: "#ffffff", stroke: "#4b5563", ink: "#141413" };
  };

  // Control valve bow-tie symbol at (cx, cy)
  const Valve = ({ cx, cy, horiz = true }: { cx: number; cy: number; horiz?: boolean }) =>
    horiz ? (
      <g>
        <polygon points={`${cx - 7},${cy - 5} ${cx - 7},${cy + 5} ${cx},${cy}`} fill="#ffffff" stroke="#4b5563" strokeWidth={1.1} />
        <polygon points={`${cx + 7},${cy - 5} ${cx + 7},${cy + 5} ${cx},${cy}`} fill="#ffffff" stroke="#4b5563" strokeWidth={1.1} />
        <line x1={cx} y1={cy} x2={cx} y2={cy - 8} stroke="#4b5563" strokeWidth={1.1} />
        <path d={`M ${cx - 5} ${cy - 8} A 5 4 0 0 1 ${cx + 5} ${cy - 8} Z`} fill="#e5e7eb" stroke="#4b5563" strokeWidth={1} />
      </g>
    ) : (
      <g>
        <polygon points={`${cx - 5},${cy - 7} ${cx + 5},${cy - 7} ${cx},${cy}`} fill="#ffffff" stroke="#4b5563" strokeWidth={1.1} />
        <polygon points={`${cx - 5},${cy + 7} ${cx + 5},${cy + 7} ${cx},${cy}`} fill="#ffffff" stroke="#4b5563" strokeWidth={1.1} />
      </g>
    );

  // Interactive ISA-5.1 instrument bubble + live numeric readout tag
  const InstrumentBubble = ({
    cx,
    cy,
    code,
    unit,
    col,
    unitStr,
    dec = 1,
    valDx = 0,
    valDy = 24,
  }: {
    cx: number;
    cy: number;
    code: string;
    unit: string;
    col: string;
    unitStr: string;
    dec?: number;
    valDx?: number;
    valDy?: number;
  }) => {
    const r = getReading(unit, col);
    const tone = sensorTone(unit, col);
    const isSel = selectedSignal === col;
    const valText = r ? `${r.value.toFixed(dec)} ${unitStr}` : "--";

    return (
      <g
        onClick={() => onSelectSensor(unit, col)}
        className="cursor-pointer"
        role="button"
        tabIndex={0}
      >
        {isSel && (
          <circle cx={cx} cy={cy} r={17} fill="none" stroke="#1d4ed8" strokeWidth={1.8} strokeDasharray="3 2" />
        )}
        <circle
          cx={cx}
          cy={cy}
          r={13}
          fill={isSel ? "#eff6ff" : tone.bg}
          stroke={isSel ? "#1d4ed8" : tone.stroke}
          strokeWidth={isSel ? 1.8 : 1.3}
        />
        <text
          x={cx}
          y={cy + 3.5}
          textAnchor="middle"
          fontSize={9.5}
          fontWeight={600}
          fill={isSel ? "#1d4ed8" : tone.ink}
          fontFamily="IBM Plex Mono, monospace"
        >
          {code}
        </text>
        {/* Live numeric readout pill */}
        <rect
          x={cx + valDx - 40}
          y={cy + valDy - 10}
          width={80}
          height={17}
          rx={3}
          fill={isSel ? "#1d4ed8" : tone.bg === "#ffffff" ? "#ffffff" : tone.bg}
          stroke={isSel ? "#1d4ed8" : tone.stroke}
          strokeWidth={0.9}
        />
        <text
          x={cx + valDx}
          y={cy + valDy + 2}
          textAnchor="middle"
          fontSize={9}
          fontWeight={600}
          fill={isSel ? "#ffffff" : tone.ink}
          fontFamily="IBM Plex Mono, monospace"
        >
          {valText}
        </text>
      </g>
    );
  };

  // Passive (unmonitored) ISA-5.1 bubble for PFD completeness
  const StaticBubble = ({ cx, cy, code }: { cx: number; cy: number; code: string }) => (
    <g>
      <circle cx={cx} cy={cy} r={10.5} fill="#fafaf8" stroke="#9ca3af" strokeWidth={1} />
      <text x={cx} y={cy + 3} textAnchor="middle" fontSize={8.5} fill="#6b7280" fontFamily="IBM Plex Mono, monospace">
        {code}
      </text>
    </g>
  );

  const rTone = VESSEL_TONE[getU("reactor").status];
  const sTone = VESSEL_TONE[getU("separator").status];
  const tTone = VESSEL_TONE[getU("stripper").status];
  const kTone = VESSEL_TONE[getU("compressor").status];
  const flowCls = playing ? "pfd-stream-active" : "";

  return (
    <div className="w-full overflow-x-auto bg-[#fafaf8]">
      <svg viewBox="0 0 920 490" className="w-full h-auto min-w-[720px] select-none">
        <defs>
          <marker id="pfdArrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#4b5563" />
          </marker>
          <pattern id="engGrid" width="20" height="20" patternUnits="userSpaceOnUse">
            <path d="M 20 0 L 0 0 0 20" fill="none" stroke="#efefea" strokeWidth="0.6" />
          </pattern>
        </defs>

        <rect x={0} y={0} width={920} height={490} fill="url(#engGrid)" />

        {/* ==================== FEED HEADER (STREAMS 1, 2, 3, 4) ==================== */}
        {/* Feed A (Stream 1) */}
        <polygon points="14,76 44,76 52,85 44,94 14,94" fill="#e8e8e3" stroke="#6b7280" strokeWidth={1} />
        <text x={30} y={89} textAnchor="middle" fontSize={10} fontWeight={600} fill="#374151" fontFamily="IBM Plex Mono, monospace">A</text>
        <line x1={52} y1={85} x2={156} y2={85} stroke="#374151" strokeWidth={1.6} markerEnd="url(#pfdArrow)" className={flowCls} />
        <Valve cx={98} cy={85} />
        <text x={128} y={78} fontSize={9} fill="#6b7280" fontFamily="IBM Plex Mono, monospace">1</text>

        {/* Feed D (Stream 2) */}
        <polygon points="14,132 44,132 52,141 44,150 14,150" fill="#e8e8e3" stroke="#6b7280" strokeWidth={1} />
        <text x={30} y={145} textAnchor="middle" fontSize={10} fontWeight={600} fill="#374151" fontFamily="IBM Plex Mono, monospace">D</text>
        <line x1={52} y1={141} x2={156} y2={141} stroke="#6b7280" strokeWidth={1.4} markerEnd="url(#pfdArrow)" />
        <Valve cx={98} cy={141} />
        <StaticBubble cx={72} cy={121} code="FI" />
        <text x={128} y={134} fontSize={9} fill="#6b7280" fontFamily="IBM Plex Mono, monospace">2</text>

        {/* Feed E (Stream 3) */}
        <polygon points="14,188 44,188 52,197 44,206 14,206" fill="#e8e8e3" stroke="#6b7280" strokeWidth={1} />
        <text x={30} y={201} textAnchor="middle" fontSize={10} fontWeight={600} fill="#374151" fontFamily="IBM Plex Mono, monospace">E</text>
        <line x1={52} y1={197} x2={156} y2={197} stroke="#6b7280" strokeWidth={1.4} markerEnd="url(#pfdArrow)" />
        <Valve cx={98} cy={197} />
        <StaticBubble cx={72} cy={177} code="FI" />
        <text x={128} y={190} fontSize={9} fill="#6b7280" fontFamily="IBM Plex Mono, monospace">3</text>

        {/* Vertical Feed Manifold -> Reactor Inlet (Stream 6) */}
        <path d="M 160 44 L 160 356 L 194 356" stroke="#374151" strokeWidth={1.8} fill="none" markerEnd="url(#pfdArrow)" className={flowCls} />
        <text x={168} y={348} fontSize={9} fill="#6b7280" fontFamily="IBM Plex Mono, monospace">6</text>

        {/* Feed C (Stream 4) -> Bottom into Stripper */}
        <polygon points="14,426 44,426 52,435 44,444 14,444" fill="#e8e8e3" stroke="#6b7280" strokeWidth={1} />
        <text x={30} y={439} textAnchor="middle" fontSize={10} fontWeight={600} fill="#374151" fontFamily="IBM Plex Mono, monospace">C</text>
        <path d="M 52 435 L 478 435 L 478 364 L 516 364" stroke="#6b7280" strokeWidth={1.4} fill="none" markerEnd="url(#pfdArrow)" />
        <Valve cx={98} cy={435} />
        <StaticBubble cx={72} cy={414} code="FI" />
        <text x={132} y={428} fontSize={9} fill="#6b7280" fontFamily="IBM Plex Mono, monospace">4</text>

        {/* ==================== PROCESS PIPING (MAIN LOOPS) ==================== */}
        {/* Reactor Overhead (Stream 7) -> Condenser */}
        <path d="M 278 232 L 278 134 L 316 134" stroke="#374151" strokeWidth={1.8} fill="none" markerEnd="url(#pfdArrow)" className={flowCls} />
        <text x={286} y={128} fontSize={9} fill="#6b7280" fontFamily="IBM Plex Mono, monospace">7</text>

        {/* Condenser Outlet -> Vap/Liq Separator */}
        <path d="M 382 150 L 382 194 L 748 194" stroke="#374151" strokeWidth={1.8} fill="none" markerEnd="url(#pfdArrow)" className={flowCls} />

        {/* Separator Vapor -> Purge (Stream 9) + Compressor (Stream 8) */}
        <path d="M 792 106 L 792 44 L 870 44" stroke="#6b7280" strokeWidth={1.4} fill="none" markerEnd="url(#pfdArrow)" />
        <Valve cx={834} cy={44} />
        <StaticBubble cx={834} cy={22} code="FI" />
        <text x={875} y={48} fontSize={9.5} fontWeight={500} fill="#4b5563" fontFamily="IBM Plex Sans, sans-serif">Purge (9)</text>

        {/* Recycle Vapor (Stream 8): Separator -> Compressor -> Left Feed Header */}
        <path d="M 792 44 L 664 44" stroke="#374151" strokeWidth={1.8} fill="none" markerEnd="url(#pfdArrow)" className={flowCls} />
        <path d="M 616 44 L 164 44" stroke="#374151" strokeWidth={1.8} fill="none" markerEnd="url(#pfdArrow)" className={flowCls} />
        <text x={564} y={32} fontSize={9} fill="#6b7280" fontFamily="IBM Plex Mono, monospace">8 (Recycle)</text>

        {/* Compressor anti-surge bypass valve */}
        <path d="M 678 44 L 678 18 L 602 18 L 602 44" stroke="#9ca3af" strokeWidth={1.1} fill="none" />
        <Valve cx={640} cy={18} />

        {/* Separator Liquid Underflow (Stream 10) -> Pump -> Stripper */}
        <path d="M 792 252 L 792 292 L 584 292" stroke="#374151" strokeWidth={1.8} fill="none" markerEnd="url(#pfdArrow)" className={flowCls} />
        <Valve cx={654} cy={292} />
        <StaticBubble cx={654} cy={270} code="FI" />
        <text x={720} y={285} fontSize={9} fill="#6b7280" fontFamily="IBM Plex Mono, monospace">10</text>
        {/* Separator Underflow Pump */}
        <circle cx={756} cy={292} r={11} fill="#ffffff" stroke="#4b5563" strokeWidth={1.3} />
        <polygon points="752,292 760,287 760,297" fill="#6b7280" />

        {/* Stripper Overhead -> Recycle Header (Stream 5) */}
        <path d="M 550 232 L 550 48" stroke="#374151" strokeWidth={1.6} fill="none" markerEnd="url(#pfdArrow)" className={flowCls} />
        <text x={558} y={142} fontSize={9} fill="#6b7280" fontFamily="IBM Plex Mono, monospace">5</text>

        {/* Stripper Bottoms -> Product Pump -> Product (Stream 11) */}
        <path d="M 550 400 L 550 456 L 866 456" stroke="#0f766e" strokeWidth={1.8} fill="none" markerEnd="url(#pfdArrow)" className={flowCls} />
        <circle cx={550} cy={456} r={11} fill="#ffffff" stroke="#0f766e" strokeWidth={1.4} />
        <polygon points="546,451 555,456 546,461" fill="#0f766e" />
        <Valve cx={816} cy={456} />
        <text x={872} y={460} fontSize={9.5} fontWeight={600} fill="#0f766e" fontFamily="IBM Plex Sans, sans-serif">Prod (11)</text>

        {/* ==================== UNIT OPERATIONS (CAD VESSELS) ==================== */}

        {/* 1. REACTOR (R-101) — Stirred tank + internal twin U-tube cooling coils */}
        <g onClick={() => onSelectSensor("reactor", "XMEAS_7")} className="cursor-pointer">
          {/* Agitator motor & shaft */}
          <rect x={238} y={196} width={16} height={18} rx={3} fill="#e5e7eb" stroke="#4b5563" strokeWidth={1.2} />
          <text x={246} y={208} textAnchor="middle" fontSize={7.5} fontWeight={600} fill="#374151" fontFamily="IBM Plex Mono, monospace">SC</text>
          {/* Vessel body with elliptical heads */}
          <rect x={198} y={232} width={96} height={154} rx={26} fill={rTone.fill} stroke={rTone.stroke} strokeWidth={1.8} />
          {/* Agitator shaft + dual impellers */}
          <line x1={246} y1={214} x2={246} y2={360} stroke="#6b7280" strokeWidth={1.2} />
          <line x1={226} y1={314} x2={266} y2={314} stroke="#6b7280" strokeWidth={1.4} />
          <line x1={226} y1={352} x2={266} y2={352} stroke="#6b7280" strokeWidth={1.4} />
          {/* Internal cooling U-coils (CWS -> CWR) */}
          <path d="M 332 268 L 222 268 C 214 268 214 286 222 286 L 314 286 L 314 334 L 222 334 C 214 334 214 352 222 352 L 314 352 L 314 388 L 352 388" fill="none" stroke="#64748b" strokeWidth={1.2} />
          <text x={338} y={271} fontSize={8.5} fill="#6b7280" fontFamily="IBM Plex Mono, monospace">CWS</text>
          <text x={356} y={391} fontSize={8.5} fill="#6b7280" fontFamily="IBM Plex Mono, monospace">CWR</text>
          <Valve cx={332} cy={388} />
          <text x={246} y={405} textAnchor="middle" fontSize={11.5} fontWeight={600} fill="#141413">Reactor (R-101)</text>
        </g>

        {/* 2. CONDENSER (E-101) — Horizontal shell-and-tube exchanger */}
        <g>
          <rect x={318} y={118} width={128} height={32} rx={16} fill="#f4f5f3" stroke="#4b5563" strokeWidth={1.5} />
          <line x1={336} y1={118} x2={336} y2={150} stroke="#9ca3af" strokeWidth={1} />
          <line x1={428} y1={118} x2={428} y2={150} stroke="#9ca3af" strokeWidth={1} />
          {/* CWS / CWR utility lines */}
          <path d="M 468 96 L 424 96 L 424 118" fill="none" stroke="#9ca3af" strokeWidth={1.1} markerEnd="url(#pfdArrow)" />
          <path d="M 424 150 L 424 172 L 468 172" fill="none" stroke="#9ca3af" strokeWidth={1.1} markerEnd="url(#pfdArrow)" />
          <text x={472} y={99} fontSize={8.5} fill="#6b7280" fontFamily="IBM Plex Mono, monospace">CWS</text>
          <text x={472} y={175} fontSize={8.5} fill="#6b7280" fontFamily="IBM Plex Mono, monospace">CWR</text>
          <text x={382} y={108} textAnchor="middle" fontSize={11} fontWeight={600} fill="#141413">Condenser (E-101)</text>
        </g>

        {/* 3. RECYCLE COMPRESSOR (K-101) — Centrifugal compressor symbol */}
        <g onClick={() => onSelectSensor("compressor", "XMEAS_20")} className="cursor-pointer">
          <circle cx={640} cy={44} r={20} fill={kTone.fill} stroke={kTone.stroke} strokeWidth={1.8} />
          <polygon points="628,36 654,44 628,52" fill="none" stroke={kTone.stroke} strokeWidth={1.3} />
          <text x={640} y={78} textAnchor="middle" fontSize={11} fontWeight={600} fill="#141413">Compressor (K-101)</text>
        </g>

        {/* 4. VAPOR / LIQUID SEPARATOR (V-101) */}
        <g onClick={() => onSelectSensor("separator", "XMEAS_13")} className="cursor-pointer">
          <rect x={752} y={106} width={80} height={146} rx={24} fill={sTone.fill} stroke={sTone.stroke} strokeWidth={1.8} />
          <line x1={752} y1={132} x2={832} y2={132} stroke="#cbd5e1" strokeWidth={1} />
          <line x1={752} y1={224} x2={832} y2={224} stroke="#cbd5e1" strokeWidth={1} />
          <text x={792} y={176} textAnchor="middle" fontSize={10.5} fontWeight={600} fill="#141413">Vap / Liq</text>
          <text x={792} y={190} textAnchor="middle" fontSize={10.5} fontWeight={600} fill="#141413">Separator</text>
          <text x={792} y={204} textAnchor="middle" fontSize={9.5} fill="#6b7280" fontFamily="IBM Plex Mono, monospace">V-101</text>
        </g>

        {/* 5. PRODUCT STRIPPER (T-101) + Crosshatched Packing + Side Reboiler */}
        <g onClick={() => onSelectSensor("stripper", "XMEAS_16")} className="cursor-pointer">
          <rect x={518} y={232} width={64} height={168} rx={22} fill={tTone.fill} stroke={tTone.stroke} strokeWidth={1.8} />
          {/* Packed bed X-section */}
          <rect x={518} y={272} width={64} height={58} fill="none" stroke={tTone.stroke} strokeWidth={1.1} />
          <line x1={518} y1={272} x2={582} y2={330} stroke="#6b7280" strokeWidth={1} />
          <line x1={582} y1={272} x2={518} y2={330} stroke="#6b7280" strokeWidth={1} />
          <text x={506} y={248} textAnchor="end" fontSize={11} fontWeight={600} fill="#141413">Stripper</text>
          <text x={506} y={261} textAnchor="end" fontSize={9.5} fill="#6b7280" fontFamily="IBM Plex Mono, monospace">T-101</text>

          {/* Thermosiphon Reboiler */}
          <rect x={614} y={338} width={22} height={64} rx={10} fill="#f4f5f3" stroke="#6b7280" strokeWidth={1.3} />
          <path d="M 582 354 L 614 354" stroke="#6b7280" strokeWidth={1.2} />
          <path d="M 550 420 L 625 420 L 625 402" fill="none" stroke="#6b7280" strokeWidth={1.2} />
          <path d="M 678 358 L 636 358" stroke="#9ca3af" strokeWidth={1.1} markerEnd="url(#pfdArrow)" />
          <path d="M 636 386 L 678 386" stroke="#9ca3af" strokeWidth={1.1} markerEnd="url(#pfdArrow)" />
          <text x={682} y={361} fontSize={8.5} fill="#6b7280" fontFamily="IBM Plex Mono, monospace">Stm</text>
          <text x={682} y={389} fontSize={8.5} fill="#6b7280" fontFamily="IBM Plex Mono, monospace">Cond</text>
        </g>

        {/* ==================== 8 MONITORED ISA-5.1 INSTRUMENT BUBBLES ==================== */}
        {/* XMEAS_1: A Feed Flow */}
        <InstrumentBubble cx={72} cy={56} code="FI" unit="feed" col="XMEAS_1" unitStr="kscmh" dec={3} valDx={22} valDy={-24} />

        {/* XMEAS_7: Reactor Pressure */}
        <InstrumentBubble cx={280} cy={176} code="PI" unit="reactor" col="XMEAS_7" unitStr="kPa" dec={1} valDx={56} valDy={0} />

        {/* XMEAS_9: Reactor Temperature */}
        <InstrumentBubble cx={164} cy={292} code="TI" unit="reactor" col="XMEAS_9" unitStr="°C" dec={2} valDx={-58} valDy={0} />

        {/* XMEAS_20: Compressor Work */}
        <InstrumentBubble cx={692} cy={96} code="JI" unit="compressor" col="XMEAS_20" unitStr="kW" dec={1} valDx={56} valDy={0} />

        {/* XMEAS_13: Separator Pressure (pushed clear of V-101 right wall) */}
        <InstrumentBubble cx={874} cy={136} code="PI" unit="separator" col="XMEAS_13" unitStr="kPa" dec={1} valDx={0} valDy={24} />

        {/* XMEAS_11: Separator Temperature */}
        <InstrumentBubble cx={874} cy={214} code="TI" unit="separator" col="XMEAS_11" unitStr="°C" dec={2} valDx={0} valDy={24} />

        {/* XMEAS_16: Stripper Pressure (shifted right of Stripper overhead line, clear of Condenser CWR) */}
        <InstrumentBubble cx={586} cy={166} code="PI" unit="stripper" col="XMEAS_16" unitStr="kPa" dec={1} valDx={56} valDy={0} />

        {/* XMEAS_18: Stripper Temperature */}
        <InstrumentBubble cx={478} cy={322} code="TI" unit="stripper" col="XMEAS_18" unitStr="°C" dec={2} valDx={-54} valDy={0} />
      </svg>
    </div>
  );
}
