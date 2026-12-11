import { useEffect, useRef, useState } from "react";
import * as echarts from "echarts";
import {
  Sliders,
  Play,
  CheckCircle2,
  RotateCcw,
  Download,
  Zap,
  Scissors,
  AlertTriangle,
} from "lucide-react";
import { api } from "../api";
import type {
  ExportResponse,
  LateSwapResponse,
  RebalanceResponse,
  SlateViewPayload,
  StressTestResponse,
} from "../types";

interface Props {
  data: SlateViewPayload;
  stanceMin: Record<string, number>;
  stanceMax: Record<string, number>;
  onSlateUpdated: (next: SlateViewPayload) => void;
}

export function RebalancerStress({ data, stanceMin, stanceMax, onSlateUpdated }: Props) {
  const sleeve = data.selected_sleeve;
  const [bMult, setBMult] = useState(sleeve === "se_20max" ? 1.0 : sleeve === "small_mid_gpp" ? 1.5 : 2.0);
  const [maxP, setMaxP] = useState(35);
  const [maxB, setMaxB] = useState(40);
  const [maxStack, setMaxStack] = useState(30);
  const [minUniques, setMinUniques] = useState(2);
  const [oosFloor, setOosFloor] = useState(0.85);

  const [rebalLoading, setRebalLoading] = useState(false);
  const [rebalRes, setRebalRes] = useState<RebalanceResponse | null>(null);
  const [rebalErr, setRebalErr] = useState<string | null>(null);

  const [stressLoading, setStressLoading] = useState(false);
  const [stressRes, setStressRes] = useState<StressTestResponse | null>(null);
  const [shockPid, setShockPid] = useState("");
  const [stressErr, setStressErr] = useState<string | null>(null);

  const [exportLoading, setExportLoading] = useState(false);
  const [exportRes, setExportRes] = useState<ExportResponse | null>(null);
  const [exportErr, setExportErr] = useState<string | null>(null);

  const [swapNow, setSwapNow] = useState("");
  const [swapScratchPid, setSwapScratchPid] = useState("");
  const [swapFetchLive, setSwapFetchLive] = useState(false);
  const [swapLoading, setSwapLoading] = useState(false);
  const [swapRes, setSwapRes] = useState<LateSwapResponse | null>(null);
  const [swapErr, setSwapErr] = useState<string | null>(null);

  const chartRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setBMult(sleeve === "se_20max" ? 1.0 : sleeve === "small_mid_gpp" ? 1.5 : 2.0);
    setRebalRes(null);
    setStressRes(null);
  }, [sleeve, data.slate_date]);

  useEffect(() => {
    if (!stressRes || !chartRef.current) return;
    const chart = echarts.init(chartRef.current);
    const labels = stressRes.scenarios.map((s) => s.scenario);
    const rois = stressRes.scenarios.map((s) => s.roi_pct);
    const profits = stressRes.scenarios.map((s) => s.profit_pct);

    chart.setOption({
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      legend: {
        data: ["ROI %", "P(Profit) %"],
        textStyle: { color: "#98a9be", fontSize: 11 },
        top: 0,
      },
      grid: { left: 48, right: 20, top: 28, bottom: 52 },
      xAxis: {
        type: "category",
        data: labels,
        axisLabel: { color: "#98a9be", fontSize: 10, rotate: 14 },
        axisLine: { lineStyle: { color: "#233044" } },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: "#98a9be", fontSize: 10, formatter: "{value}%" },
        splitLine: { lineStyle: { color: "#1a2536" } },
      },
      series: [
        {
          name: "ROI %",
          type: "bar",
          data: rois.map((v) => ({
            value: v,
            itemStyle: { color: v >= 0 ? "#22c55e" : "#ef4444" },
          })),
          barMaxWidth: 28,
        },
        {
          name: "P(Profit) %",
          type: "bar",
          data: profits,
          itemStyle: { color: "#38bdf8" },
          barMaxWidth: 28,
        },
      ],
    });
    const onResize = () => chart.resize();
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("resize", onResize);
      chart.dispose();
    };
  }, [stressRes]);

  const activeBans = Object.values(stanceMax).filter((v) => v <= 0).length;
  const activeCaps = Object.keys(stanceMax).length;
  const activeFloors = Object.values(stanceMin).filter((v) => v > 0).length;

  async function handlePreviewRebalance() {
    setRebalLoading(true);
    setRebalErr(null);
    try {
      const res = await api.rebalance(data.slate_date, {
        sleeve,
        b_mult: bMult,
        max_pitcher_exposure: maxP / 100,
        max_batter_exposure: maxB / 100,
        max_stack_exposure: maxStack / 100,
        min_uniques: minUniques,
        oos_ev_floor: oosFloor,
        stance_min_pct: stanceMin,
        stance_max_pct: stanceMax,
      });
      setRebalRes(res);
    } catch (e) {
      setRebalErr(e instanceof Error ? e.message : String(e));
    } finally {
      setRebalLoading(false);
    }
  }

  async function handleApplyDraft() {
    setRebalLoading(true);
    setRebalErr(null);
    try {
      const updated = await api.applyDraft(data.slate_date, sleeve);
      onSlateUpdated(updated);
      setRebalRes(null);
    } catch (e) {
      setRebalErr(e instanceof Error ? e.message : String(e));
    } finally {
      setRebalLoading(false);
    }
  }

  async function handleRevertDraft() {
    setRebalLoading(true);
    setRebalErr(null);
    try {
      const updated = await api.revertDraft(data.slate_date, sleeve);
      onSlateUpdated(updated);
      setRebalRes(null);
    } catch (e) {
      setRebalErr(e instanceof Error ? e.message : String(e));
    } finally {
      setRebalLoading(false);
    }
  }

  async function handleExport() {
    setExportLoading(true);
    setExportErr(null);
    setExportRes(null);
    try {
      const res = await api.exportCsv(data.slate_date, `ui_${sleeve}`);
      setExportRes(res);
    } catch (e) {
      setExportErr(e instanceof Error ? e.message : String(e));
    } finally {
      setExportLoading(false);
    }
  }

  async function handleStressTest() {
    setStressLoading(true);
    setStressErr(null);
    try {
      const res = await api.stressTest(data.slate_date, sleeve, shockPid || undefined);
      setStressRes(res);
    } catch (e) {
      setStressErr(e instanceof Error ? e.message : String(e));
    } finally {
      setStressLoading(false);
    }
  }

  async function handleLateSwap(applyExport: boolean) {
    setSwapLoading(true);
    setSwapErr(null);
    try {
      const res = await api.lateSwap(data.slate_date, {
        now_str: swapNow.trim() || null,
        scratch_player_ids: swapScratchPid ? [swapScratchPid] : [],
        apply_export: applyExport,
        fetch_live_lineups: swapFetchLive,
      });
      setSwapRes(res);
    } catch (e) {
      setSwapErr(e instanceof Error ? e.message : String(e));
    } finally {
      setSwapLoading(false);
    }
  }

  const exposedPlayers = [
    ...data.pitchers.filter((p) => p.port_pct > 0),
    ...data.batters.filter((b) => b.port_pct > 0),
  ];

  return (
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
      {/* Interactive <2s Re-Balancer + Validated Export */}
      <section className="bg-[#111722] border border-[#233044] rounded-md p-4">
        <div className="flex items-center justify-between gap-2 mb-3">
          <div className="flex items-center gap-2">
            <Sliders className="w-4 h-4 text-[#22c55e]" />
            <h2 className="text-sm font-semibold tracking-tight text-[#e6edf5]">
              Interactive GPU Re-Balancer ({sleeve})
            </h2>
          </div>
          <div className="flex items-center gap-2 text-[11px] font-mono text-[#98a9be]">
            <span>Bans: {activeBans}</span>
            <span>Caps: {activeCaps}</span>
            <span>Floors: {activeFloors}</span>
          </div>
        </div>

        {!data.has_rebalancer && (
          <div className="mb-3 flex items-center gap-2 text-xs text-[#fbbf24] bg-[#2a210f] border border-[#78350f] rounded p-2.5">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>
              Retained GPU payout matrix unavailable or misaligned for this slate. Re-run{" "}
              <code className="font-mono">scripts/run_mlb_slate.py</code>.
            </span>
          </div>
        )}

        <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs mb-3">
          <label className="block">
            <span className="text-[#98a9be] flex justify-between">
              <span>Bankroll B-Mult</span>
              <span className="font-mono tabular-nums text-[#e6edf5]">{bMult.toFixed(1)}x</span>
            </span>
            <input
              type="range"
              min={0.5}
              max={4.0}
              step={0.5}
              value={bMult}
              onChange={(e) => setBMult(Number(e.target.value))}
              className="w-full accent-[#22c55e] mt-1"
            />
          </label>
          <label className="block">
            <span className="text-[#98a9be] flex justify-between">
              <span>Max SP Exp</span>
              <span className="font-mono tabular-nums text-[#e6edf5]">{maxP}%</span>
            </span>
            <input
              type="range"
              min={15}
              max={80}
              step={5}
              value={maxP}
              onChange={(e) => setMaxP(Number(e.target.value))}
              className="w-full accent-[#38bdf8] mt-1"
            />
          </label>
          <label className="block">
            <span className="text-[#98a9be] flex justify-between">
              <span>Max Batter Exp</span>
              <span className="font-mono tabular-nums text-[#e6edf5]">{maxB}%</span>
            </span>
            <input
              type="range"
              min={15}
              max={80}
              step={5}
              value={maxB}
              onChange={(e) => setMaxB(Number(e.target.value))}
              className="w-full accent-[#38bdf8] mt-1"
            />
          </label>
          <label className="block">
            <span className="text-[#98a9be] flex justify-between">
              <span>Max Stack Exp</span>
              <span className="font-mono tabular-nums text-[#e6edf5]">{maxStack}%</span>
            </span>
            <input
              type="range"
              min={15}
              max={60}
              step={5}
              value={maxStack}
              onChange={(e) => setMaxStack(Number(e.target.value))}
              className="w-full accent-[#38bdf8] mt-1"
            />
          </label>
          <label className="block">
            <span className="text-[#98a9be] flex justify-between">
              <span>Min Uniques</span>
              <span className="font-mono tabular-nums text-[#e6edf5]">{minUniques}</span>
            </span>
            <input
              type="range"
              min={1}
              max={4}
              step={1}
              value={minUniques}
              onChange={(e) => setMinUniques(Number(e.target.value))}
              className="w-full accent-[#38bdf8] mt-1"
            />
          </label>
          <label className="block">
            <span className="text-[#98a9be] flex justify-between">
              <span>OOS EV Floor</span>
              <span className="font-mono tabular-nums text-[#e6edf5]">{oosFloor.toFixed(2)}x</span>
            </span>
            <input
              type="range"
              min={0.5}
              max={1.1}
              step={0.05}
              value={oosFloor}
              onChange={(e) => setOosFloor(Number(e.target.value))}
              className="w-full accent-[#38bdf8] mt-1"
            />
          </label>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={!data.has_rebalancer || rebalLoading}
            onClick={() => void handlePreviewRebalance()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#22c55e] hover:bg-[#34d36c] text-[#0a0e14] font-semibold text-xs disabled:opacity-40 cursor-pointer"
          >
            <Play className="w-3.5 h-3.5" />
            {rebalLoading ? "Re-Balancing..." : "Preview Re-Balance"}
          </button>

          {rebalRes?.has_pending_draft && (
            <button
              type="button"
              disabled={rebalLoading}
              onClick={() => void handleApplyDraft()}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#38bdf8] hover:bg-[#5ecbfa] text-[#0a0e14] font-semibold text-xs cursor-pointer"
            >
              <CheckCircle2 className="w-3.5 h-3.5" />
              Apply Draft
            </button>
          )}

          {(data.has_applied_draft || rebalRes?.has_pending_draft) && (
            <button
              type="button"
              disabled={rebalLoading}
              onClick={() => void handleRevertDraft()}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#17202e] hover:bg-[#233044] text-[#e6edf5] border border-[#233044] text-xs cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Revert to Disk
            </button>
          )}

          <button
            type="button"
            disabled={exportLoading}
            onClick={() => void handleExport()}
            className="ml-auto inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#17202e] hover:bg-[#1e2c40] text-[#22c55e] border border-[#22c55e]/50 font-semibold text-xs cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            {exportLoading ? "Validating..." : "Export Validated FD CSV"}
          </button>
        </div>

        {rebalErr && (
          <div className="mt-3 text-xs text-[#f87171] bg-[#2a1216] border border-[#7f1d1d] rounded p-2">
            {rebalErr}
          </div>
        )}

        {exportErr && (
          <div className="mt-3 text-xs text-[#f87171] bg-[#2a1216] border border-[#7f1d1d] rounded p-2">
            Export QC Rejected: {exportErr}
          </div>
        )}

        {exportRes && exportRes.qc_passed && (
          <div className="mt-3 text-xs text-[#4ade80] bg-[#0f2419] border border-[#166534] rounded p-2.5 font-mono">
            QC PASSED (0 violations) — {exportRes.filled_entries}/{exportRes.total_entries} entries written to{" "}
            <span className="text-white">exports/{exportRes.filename}</span>
            {exportRes.grading_synced && " (grading manifest synced)"}
          </div>
        )}

        {rebalRes && (
          <div className="mt-3 bg-[#0a0e14] border border-[#233044] rounded p-3">
            <div className="flex items-center justify-between text-xs mb-2">
              <span className="font-semibold text-[#e6edf5]">Before vs After Preview</span>
              <span className="font-mono tabular-nums text-[#22c55e]">
                {rebalRes.elapsed_ms.toFixed(0)} ms
              </span>
            </div>
            <div className="grid grid-cols-5 gap-2 text-[11px] font-mono tabular-nums text-center">
              {[
                { label: "Ens EV", b: rebalRes.before.ensemble_ev.toFixed(3), a: rebalRes.after.ensemble_ev.toFixed(3), d: rebalRes.diff.ensemble_ev },
                { label: "OOS EV", b: rebalRes.before.oos_ev.toFixed(3), a: rebalRes.after.oos_ev.toFixed(3), d: rebalRes.diff.oos_ev },
                { label: "P(Profit)", b: `${rebalRes.before.profit_pct.toFixed(1)}%`, a: `${rebalRes.after.profit_pct.toFixed(1)}%`, d: rebalRes.diff.profit_pct },
                { label: "P(Top1%)", b: `${rebalRes.before.top1_pct.toFixed(1)}%`, a: `${rebalRes.after.top1_pct.toFixed(1)}%`, d: rebalRes.diff.top1_pct },
                { label: "CVaR10", b: `$${rebalRes.before.cvar10_dollars.toFixed(1)}`, a: `$${rebalRes.after.cvar10_dollars.toFixed(1)}`, d: rebalRes.diff.cvar10_dollars },
              ].map((m) => (
                <div key={m.label} className="bg-[#111722] rounded p-1.5 border border-[#1d2838]">
                  <div className="text-[#98a9be] text-[10px]">{m.label}</div>
                  <div className="text-[#e6edf5] font-semibold">{m.a}</div>
                  <div className={m.d >= 0 ? "text-[#22c55e]" : "text-[#f87171]"}>
                    {m.d >= 0 ? "+" : ""}
                    {m.d.toFixed(2)}
                  </div>
                </div>
              ))}
            </div>
            {rebalRes.top_movers.length > 0 && (
              <div className="mt-2.5 text-[11px] font-mono">
                <div className="text-[#98a9be] mb-1">Top Exposure Movers:</div>
                <div className="grid grid-cols-2 gap-1 max-h-28 overflow-y-auto">
                  {rebalRes.top_movers.slice(0, 8).map((mv) => (
                    <div key={mv.fd_player_id} className="flex justify-between px-1.5 py-0.5 bg-[#111722] rounded">
                      <span className="truncate text-[#d6e0ec]">{mv.full_name}</span>
                      <span className={mv.delta_pct >= 0 ? "text-[#22c55e] tabular-nums" : "text-[#f87171] tabular-nums"}>
                        {mv.before_pct}% → {mv.after_pct}%
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </section>

      {/* Stress Tester + Surgical Late-Swap */}
      <div className="flex flex-col gap-4">
        <section className="bg-[#111722] border border-[#233044] rounded-md p-4">
          <div className="flex items-center justify-between gap-2 mb-3">
            <div className="flex items-center gap-2">
              <Zap className="w-4 h-4 text-[#f59e0b]" />
              <h2 className="text-sm font-semibold tracking-tight text-[#e6edf5]">
                Correlated Stress Tester
              </h2>
            </div>
            <div className="flex items-center gap-2">
              <select
                value={shockPid}
                onChange={(e) => setShockPid(e.target.value)}
                aria-label="Custom shock player"
                className="bg-[#0a0e14] border border-[#233044] rounded px-2 py-1 text-xs text-[#e6edf5] max-w-[180px]"
              >
                <option value="">No custom player shock</option>
                {exposedPlayers.slice(0, 40).map((p) => (
                  <option key={p.fd_player_id} value={p.fd_player_id}>
                    {p.full_name} ({p.port_pct.toFixed(0)}%)
                  </option>
                ))}
              </select>
              <button
                type="button"
                disabled={!data.has_rebalancer || stressLoading}
                onClick={() => void handleStressTest()}
                className="px-3 py-1 rounded bg-[#f59e0b] hover:bg-[#fbbf24] text-[#0a0e14] font-semibold text-xs disabled:opacity-40 cursor-pointer"
              >
                {stressLoading ? "Running..." : "Run Stress"}
              </button>
            </div>
          </div>

          {stressErr && (
            <div className="text-xs text-[#f87171] bg-[#2a1216] border border-[#7f1d1d] rounded p-2 mb-2">
              {stressErr}
            </div>
          )}

          {stressRes ? (
            <div>
              <div ref={chartRef} className="w-full h-48" />
              <div className="overflow-x-auto mt-2">
                <table className="w-full text-[11px] font-mono tabular-nums">
                  <thead className="text-[#98a9be] border-b border-[#233044]">
                    <tr>
                      <th className="text-left py-1">Scenario</th>
                      <th className="text-right py-1">EV</th>
                      <th className="text-right py-1">ROI</th>
                      <th className="text-right py-1">P(Profit)</th>
                      <th className="text-right py-1">CVaR10</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1a2434]">
                    {stressRes.scenarios.map((s) => (
                      <tr key={s.scenario}>
                        <td className="py-1 text-[#e6edf5]" title={s.description}>
                          {s.scenario}
                        </td>
                        <td className="py-1 text-right">{s.ev_mult.toFixed(3)}x</td>
                        <td className={`py-1 text-right ${s.roi_pct >= 0 ? "text-[#22c55e]" : "text-[#f87171]"}`}>
                          {s.roi_pct >= 0 ? "+" : ""}
                          {s.roi_pct.toFixed(1)}%
                        </td>
                        <td className="py-1 text-right text-[#38bdf8]">{s.profit_pct.toFixed(1)}%</td>
                        <td className="py-1 text-right text-[#fbbf24]">${s.cvar10_dollars.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <p className="text-xs text-[#98a9be]">
              Run Stress to evaluate Top-2 Pitchers Bust, Top Stack Bust, Left-Tail Drawdown, and Right-Tail Upside directly on the retained float32 payout matrix.
            </p>
          )}
        </section>

        {/* Surgical Late-Swap Panel */}
        <section className="bg-[#111722] border border-[#233044] rounded-md p-4">
          <div className="flex items-center justify-between gap-2 mb-3">
            <div className="flex items-center gap-2">
              <Scissors className="w-4 h-4 text-[#38bdf8]" />
              <h2 className="text-sm font-semibold tracking-tight text-[#e6edf5]">
                Surgical Late-Swap (Frozen-Card)
              </h2>
            </div>
            <span className="text-[11px] font-mono text-[#98a9be]">writes strictly to exports/</span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 mb-3 text-xs">
            <input
              type="text"
              value={swapNow}
              onChange={(e) => setSwapNow(e.target.value)}
              placeholder="--now cutoff (e.g. 19:30 ET or blank = pre-lock)"
              className="bg-[#0a0e14] border border-[#233044] rounded px-2.5 py-1.5 text-[#e6edf5] placeholder-[#6b7d94]"
            />
            <select
              value={swapScratchPid}
              onChange={(e) => setSwapScratchPid(e.target.value)}
              aria-label="Simulate scratch player"
              className="bg-[#0a0e14] border border-[#233044] rounded px-2.5 py-1.5 text-[#e6edf5]"
            >
              <option value="">Live broken/scratched only (0 synthetic)</option>
              {exposedPlayers.slice(0, 40).map((p) => (
                <option key={p.fd_player_id} value={p.fd_player_id}>
                  Test scratch: {p.full_name} ({p.team_code})
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-wrap items-center gap-3 mb-3 text-xs">
            <label className="inline-flex items-center gap-1.5 text-[#b9c7d8] cursor-pointer select-none">
              <input
                type="checkbox"
                checked={swapFetchLive}
                onChange={(e) => setSwapFetchLive(e.target.checked)}
                className="accent-[#38bdf8]"
              />
              <span>Refresh Live MLB Lineups</span>
            </label>
          </div>

          <div className="flex gap-2">
            <button
              type="button"
              disabled={swapLoading}
              onClick={() => void handleLateSwap(false)}
              className="px-3 py-1.5 rounded bg-[#17202e] hover:bg-[#233044] text-[#e6edf5] border border-[#233044] text-xs font-medium cursor-pointer"
            >
              {swapLoading ? "Checking..." : "Preview Surgical Swap"}
            </button>
            <button
              type="button"
              disabled={swapLoading}
              onClick={() => void handleLateSwap(true)}
              className="px-3 py-1.5 rounded bg-[#38bdf8] hover:bg-[#5ecbfa] text-[#0a0e14] font-semibold text-xs cursor-pointer"
            >
              Apply &amp; Export to exports/
            </button>
          </div>

          {swapErr && (
            <div className="mt-2 text-xs text-[#f87171] bg-[#2a1216] border border-[#7f1d1d] rounded p-2">
              {swapErr}
            </div>
          )}

          {swapRes && (
            <div className="mt-2.5 text-xs font-mono tabular-nums bg-[#0a0e14] border border-[#233044] rounded p-2.5 space-y-1">
              <div className="flex justify-between">
                <span className="text-[#98a9be]">
                  Swapped: <strong className="text-[#e6edf5]">{swapRes.entries_swapped}/{swapRes.entries_total}</strong> entries ({swapRes.slots_swapped} slots)
                </span>
                <span className={swapRes.qc_passed ? "text-[#22c55e]" : "text-[#f87171]"}>
                  QC: {swapRes.qc_passed ? "PASS (0 violations)" : "FAIL"}
                </span>
              </div>
              <div className="text-[#98a9be]">
                Locked slots preserved: {swapRes.locked_slots_preserved} | Pool repairs: {swapRes.pool_repairs}
              </div>
              {swapRes.applied && swapRes.filename && (
                <div className="text-[#4ade80]">
                  Exported: exports/{swapRes.filename}
                  {swapRes.grading_synced && " (grading manifest synced)"}
                </div>
              )}
              {swapRes.live_lineups_refreshed && (
                <div className="text-[#38bdf8]">Live MLB lineups refreshed from Stats API.</div>
              )}
              {swapRes.live_lineups_error && (
                <div className="text-[#fbbf24]">Live lineup refresh warning: {swapRes.live_lineups_error}</div>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
