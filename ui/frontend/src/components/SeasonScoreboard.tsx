import { useEffect, useRef, useState } from "react";
import * as echarts from "echarts";
import { Award, FileText, TrendingDown } from "lucide-react";
import { api } from "../api";
import type { ScoreboardPayload } from "../types";

export function SeasonScoreboard() {
  const [data, setData] = useState<ScoreboardPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedReviewDate, setSelectedReviewDate] = useState<string>("");
  const chartRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    api
      .getScoreboard()
      .then((res) => {
        setData(res);
        if (res.reviews.length > 0) {
          setSelectedReviewDate(res.reviews[0].date);
        }
      })
      .catch((e) => setError(e instanceof Error ? e.message : String(e)))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    if (!data || data.rmse_trend.length === 0 || !chartRef.current) return;
    const chart = echarts.init(chartRef.current);
    chart.setOption({
      backgroundColor: "transparent",
      tooltip: { trigger: "axis" },
      legend: {
        data: ["Raw BPP RMSE", "Market-Anchored RMSE"],
        textStyle: { color: "#98a9be", fontSize: 11 },
        top: 0,
      },
      grid: { left: 48, right: 20, top: 30, bottom: 30 },
      xAxis: {
        type: "category",
        data: data.rmse_trend.map((r) => r.date),
        axisLabel: { color: "#98a9be", fontSize: 11 },
        axisLine: { lineStyle: { color: "#233044" } },
      },
      yAxis: {
        type: "value",
        scale: true,
        axisLabel: { color: "#98a9be", fontSize: 11 },
        splitLine: { lineStyle: { color: "#1a2536" } },
      },
      series: [
        {
          name: "Raw BPP RMSE",
          type: "line",
          smooth: true,
          data: data.rmse_trend.map((r) => r.raw_bpp_rmse),
          itemStyle: { color: "#f59e0b" },
        },
        {
          name: "Market-Anchored RMSE",
          type: "line",
          smooth: true,
          data: data.rmse_trend.map((r) => r.market_anchored_rmse),
          itemStyle: { color: "#22c55e" },
        },
      ],
    });
    const onResize = () => chart.resize();
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("resize", onResize);
      chart.dispose();
    };
  }, [data]);

  if (loading) {
    return <div className="text-xs text-[#98a9be] p-4">Loading Season Scoreboard (read-only on data/slates.db)...</div>;
  }
  if (error) {
    return <div className="text-xs text-[#f87171] bg-[#2a1216] border border-[#7f1d1d] rounded p-3">{error}</div>;
  }
  if (!data) return null;

  const k = data.kpis;
  const refitPct = Math.min(100, Math.round((k.ownership_refit_slates / Math.max(1, k.ownership_refit_target)) * 100));
  const activeReview = data.reviews.find((r) => r.date === selectedReviewDate) ?? data.reviews[0] ?? null;

  return (
    <div className="space-y-4">
      {/* Cumulative KPIs */}
      <section className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
        {[
          { label: "Graded Slates", val: String(k.graded_slates), tone: "text-[#e6edf5]" },
          { label: "Total Graded Entries", val: String(k.total_entries), tone: "text-[#38bdf8]" },
          { label: "Mean % Ceiling", val: k.mean_pct_ceiling !== null ? `${k.mean_pct_ceiling.toFixed(1)}%` : "N/A", tone: "text-[#22c55e]" },
          { label: "Mean Raw BPP RMSE", val: k.mean_raw_bpp_rmse !== null ? k.mean_raw_bpp_rmse.toFixed(3) : "N/A", tone: "text-[#f59e0b]" },
          { label: "Mean Market RMSE", val: k.mean_market_rmse !== null ? k.mean_market_rmse.toFixed(3) : "N/A", tone: "text-[#22c55e]" },
          {
            label: "Verified Net P&L",
            val: k.verified_net_pnl !== null ? `$${k.verified_net_pnl.toFixed(2)}` : "N/A (no history)",
            tone: k.verified_net_pnl === null ? "text-[#98a9be]" : k.verified_net_pnl >= 0 ? "text-[#22c55e]" : "text-[#f87171]",
          },
        ].map((c) => (
          <div key={c.label} className="bg-[#111722] border border-[#233044] rounded-md px-3 py-2.5">
            <div className="text-[11px] text-[#98a9be]">{c.label}</div>
            <div className={`text-base font-bold font-mono tabular-nums mt-0.5 ${c.tone}`}>{c.val}</div>
          </div>
        ))}
      </section>

      {/* Ownership MAE Refit Progress + RMSE Trend */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <section className="xl:col-span-7 bg-[#111722] border border-[#233044] rounded-md p-4">
          <div className="flex items-center gap-2 mb-2">
            <TrendingDown className="w-4 h-4 text-[#22c55e]" />
            <h2 className="text-sm font-semibold text-[#e6edf5]">
              Raw BPP vs Market-Anchored RMSE Trend
            </h2>
          </div>
          {data.rmse_trend.length > 0 ? (
            <div ref={chartRef} className="w-full h-56" />
          ) : (
            <p className="text-xs text-[#98a9be]">No graded RMSE rows in data/slates.db yet.</p>
          )}
        </section>

        <section className="xl:col-span-5 bg-[#111722] border border-[#233044] rounded-md p-4 flex flex-col justify-between">
          <div>
            <div className="flex items-center gap-2 mb-2">
              <Award className="w-4 h-4 text-[#38bdf8]" />
              <h2 className="text-sm font-semibold text-[#e6edf5]">
                Ownership Refit &amp; Field Learning Progress
              </h2>
            </div>
            <p className="text-xs text-[#98a9be] mb-3">
              Structural ownership ridge-refit unlocks automatically once 10 real 2027 FanDuel contest CSVs are ingested via{" "}
              <code className="font-mono text-[#e6edf5]">scripts/ingest_fd_contest_export.py</code>.
            </p>
            <div className="flex justify-between text-xs font-mono tabular-nums mb-1">
              <span className="text-[#e6edf5]">
                {k.ownership_refit_slates} / {k.ownership_refit_target} slates ingested
              </span>
              <span className="text-[#38bdf8]">{refitPct}%</span>
            </div>
            <div className="w-full h-2.5 bg-[#0a0e14] rounded overflow-hidden border border-[#233044]">
              <div className="h-full bg-[#38bdf8]" style={{ width: `${refitPct}%` }} />
            </div>
            <div className="mt-3 text-xs font-mono text-[#98a9be]">
              Mean Realized Own MAE:{" "}
              <strong className="text-[#e6edf5]">
                {k.ownership_mean_mae_pct !== null ? `${k.ownership_mean_mae_pct.toFixed(2)}%` : "Pending first 2027 contest CSV"}
              </strong>
            </div>
          </div>
          <div className="mt-4 pt-3 border-t border-[#233044] text-[11px] font-mono text-[#98a9be]">
            Read-only SQLite URI: <code className="text-[#e6edf5]">data/slates.db?mode=ro</code>
          </div>
        </section>
      </div>

      {/* Graded Slates Table */}
      <section className="bg-[#111722] border border-[#233044] rounded-md">
        <div className="px-4 py-2.5 border-b border-[#233044]">
          <h2 className="text-sm font-semibold text-[#e6edf5]">Graded Slates History</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs font-mono tabular-nums">
            <thead className="bg-[#17202e] text-[#98a9be] border-b border-[#233044]">
              <tr>
                <th className="text-left px-3 py-2">Date</th>
                <th className="text-right px-2 py-2">Entries</th>
                <th className="text-right px-2 py-2">Best Score</th>
                <th className="text-right px-2 py-2">Perfect Ceil</th>
                <th className="text-right px-2 py-2">% Ceil</th>
                <th className="text-right px-2 py-2">Mean</th>
                <th className="text-right px-2 py-2">Raw RMSE</th>
                <th className="text-right px-2 py-2">Mkt RMSE</th>
                <th className="text-right px-3 py-2">Verified P&amp;L</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1a2434]">
              {data.slates.map((s) => (
                <tr key={s.date} className="hover:bg-[#17202e]/60">
                  <td className="px-3 py-1.5 text-[#e6edf5] font-semibold">{s.date}</td>
                  <td className="px-2 py-1.5 text-right">{s.entries}</td>
                  <td className="px-2 py-1.5 text-right text-[#22c55e]">{s.best_score.toFixed(2)}</td>
                  <td className="px-2 py-1.5 text-right text-[#98a9be]">{s.perfect_ceiling.toFixed(2)}</td>
                  <td className="px-2 py-1.5 text-right text-[#38bdf8]">{s.pct_ceiling.toFixed(1)}%</td>
                  <td className="px-2 py-1.5 text-right">{s.mean_score.toFixed(2)}</td>
                  <td className="px-2 py-1.5 text-right text-[#f59e0b]">
                    {s.raw_bpp_rmse !== null ? s.raw_bpp_rmse.toFixed(3) : "—"}
                  </td>
                  <td className="px-2 py-1.5 text-right text-[#22c55e]">
                    {s.market_anchored_rmse !== null ? s.market_anchored_rmse.toFixed(3) : "—"}
                  </td>
                  <td className="px-3 py-1.5 text-right text-[#98a9be]">
                    {s.verified_net_pnl !== null ? `$${s.verified_net_pnl.toFixed(2)}` : "N/A"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Daily Review Markdown Viewer */}
      <section className="bg-[#111722] border border-[#233044] rounded-md p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div className="flex items-center gap-2">
            <FileText className="w-4 h-4 text-[#38bdf8]" />
            <h2 className="text-sm font-semibold text-[#e6edf5]">Daily Review Viewer (output/mlb_review_*.md)</h2>
          </div>
          {data.reviews.length > 0 && (
            <select
              value={selectedReviewDate}
              onChange={(e) => setSelectedReviewDate(e.target.value)}
              aria-label="Select daily review"
              className="bg-[#0a0e14] border border-[#233044] rounded px-2.5 py-1 text-xs text-[#e6edf5] font-mono"
            >
              {data.reviews.map((r) => (
                <option key={r.date} value={r.date}>
                  {r.filename}
                </option>
              ))}
            </select>
          )}
        </div>
        {activeReview ? (
          <pre className="bg-[#0a0e14] border border-[#233044] rounded p-3 text-xs font-mono text-[#d6e0ec] whitespace-pre-wrap overflow-x-auto max-h-96">
            {activeReview.markdown}
          </pre>
        ) : (
          <p className="text-xs text-[#98a9be]">No output/mlb_review_&lt;date&gt;.md files found yet.</p>
        )}
      </section>
    </div>
  );
}
