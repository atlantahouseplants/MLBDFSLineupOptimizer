import { useEffect, useState } from "react";
import { Activity, Flame, Pause, Play, Radio, ShieldAlert } from "lucide-react";
import { api } from "../api";
import type { SweatRoomPayload } from "../types";

interface Props {
  slateDate: string;
  sleeve: string;
}

export function SweatRoom({ slateDate, sleeve }: Props) {
  const [replayPct, setReplayPct] = useState(65);
  const [liveMode, setLiveMode] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sweat, setSweat] = useState<SweatRoomPayload | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    api
      .getSweat(slateDate, { sleeve, replayPct, live: liveMode })
      .then((res) => {
        if (active) setSweat(res);
      })
      .catch((e) => {
        if (active) setError(e instanceof Error ? e.message : String(e));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [slateDate, sleeve, replayPct, liveMode]);

  useEffect(() => {
    if (!playing || liveMode) return;
    const id = window.setInterval(() => {
      setReplayPct((prev) => (prev >= 100 ? 0 : Math.min(100, prev + 10)));
    }, 1200);
    return () => window.clearInterval(id);
  }, [playing, liveMode]);

  return (
    <div className="space-y-4">
      {/* Controls & Strict gamePk Filter Banner */}
      <section className="bg-[#111722] border border-[#233044] rounded-md p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Activity className="w-4 h-4 text-[#22c55e]" />
            <h2 className="text-sm font-semibold text-[#e6edf5]">
              Live MLB Sweat Room ({slateDate} / {sleeve})
            </h2>
            {sweat && (
              <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-[#17202e] text-[#38bdf8] border border-[#233044]">
                {sweat.n_slate_games} slate gamePks locked-in (off-slate blocked)
              </span>
            )}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setLiveMode(false);
              }}
              className={`px-2.5 py-1 rounded text-xs font-medium cursor-pointer ${
                !liveMode ? "bg-[#38bdf8] text-[#0a0e14] font-semibold" : "bg-[#17202e] text-[#98a9be]"
              }`}
            >
              Replay Scrubber
            </button>
            <button
              type="button"
              onClick={() => {
                setPlaying(false);
                setLiveMode(true);
              }}
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded text-xs font-medium cursor-pointer ${
                liveMode ? "bg-[#22c55e] text-[#0a0e14] font-semibold" : "bg-[#17202e] text-[#98a9be]"
              }`}
            >
              <Radio className="w-3 h-3" />
              Live MLB API
            </button>
          </div>
        </div>

        {!liveMode && (
          <div className="mt-3 flex items-center gap-3">
            <button
              type="button"
              onClick={() => setPlaying((p) => !p)}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-[#17202e] hover:bg-[#233044] text-xs text-[#e6edf5] border border-[#233044] cursor-pointer"
            >
              {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              {playing ? "Pause" : "Play"}
            </button>
            <input
              type="range"
              min={0}
              max={100}
              step={5}
              value={replayPct}
              aria-label="Replay progress percentage"
              onChange={(e) => setReplayPct(Number(e.target.value))}
              className="flex-1 accent-[#22c55e]"
            />
            <span className="font-mono tabular-nums text-xs text-[#e6edf5] w-14 text-right">
              {replayPct}%
            </span>
          </div>
        )}

        {sweat?.live_error && (
          <div className="mt-2 text-xs text-[#fbbf24] bg-[#2a210f] border border-[#78350f] rounded p-2">
            MLB Stats API offline/unavailable ({sweat.live_error}) — displaying slate replay state.
          </div>
        )}
        {error && (
          <div className="mt-2 text-xs text-[#f87171] bg-[#2a1216] border border-[#7f1d1d] rounded p-2">
            {error}
          </div>
        )}
      </section>

      {loading && !sweat ? (
        <div className="text-xs text-[#98a9be] p-4">Loading Sweat Room...</div>
      ) : sweat ? (
        <>
          {/* Summary KPIs */}
          <section className="grid grid-cols-2 sm:grid-cols-5 gap-2.5">
            {[
              { label: "Best Live Score", val: sweat.summary.best_live_score.toFixed(2), tone: "text-[#22c55e]" },
              { label: "P90 Portfolio", val: sweat.summary.p90_live_score.toFixed(2), tone: "text-[#38bdf8]" },
              { label: "Mean Live Score", val: sweat.summary.mean_live_score.toFixed(2), tone: "text-[#e6edf5]" },
              { label: "Active Buy-In", val: `$${sweat.summary.buyin_dollars.toFixed(2)}`, tone: "text-[#e6edf5]" },
              { label: "Unlocked Games", val: String(sweat.n_unlocked_games), tone: sweat.n_unlocked_games > 0 ? "text-[#fbbf24]" : "text-[#98a9be]" },
            ].map((c) => (
              <div key={c.label} className="bg-[#111722] border border-[#233044] rounded-md px-3 py-2.5">
                <div className="text-[11px] text-[#98a9be]">{c.label}</div>
                <div className={`text-base font-bold font-mono tabular-nums mt-0.5 ${c.tone}`}>{c.val}</div>
              </div>
            ))}
          </section>

          {/* Slate-Filtered Scoreboard Strip */}
          <section className="bg-[#111722] border border-[#233044] rounded-md p-3">
            <h3 className="text-xs font-semibold text-[#98a9be] mb-2">
              Active Slate Scoreboard (Strict gamePk Filter)
            </h3>
            <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-2">
              {sweat.games.map((g) => (
                <div key={`${g.game_pk}-${g.away_team}`} className="bg-[#0a0e14] border border-[#233044] rounded p-2 text-xs font-mono">
                  <div className="flex justify-between text-[#e6edf5] font-semibold">
                    <span>{g.away_team}</span>
                    <span className="tabular-nums">{g.away_runs}</span>
                  </div>
                  <div className="flex justify-between text-[#e6edf5] font-semibold">
                    <span>{g.home_team}</span>
                    <span className="tabular-nums">{g.home_runs}</span>
                  </div>
                  <div className="mt-1 pt-1 border-t border-[#1d2838] flex justify-between text-[10px]">
                    <span className={g.is_locked ? "text-[#38bdf8]" : "text-[#22c55e]"}>{g.state}</span>
                    <span className="text-[#98a9be]">{g.pct_complete}%</span>
                  </div>
                </div>
              ))}
            </div>
          </section>

          {/* Leaderboard + HR/K $-Leverage Radar */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
            <section className="xl:col-span-7 bg-[#111722] border border-[#233044] rounded-md flex flex-col">
              <div className="px-4 py-2.5 border-b border-[#233044] flex justify-between items-center">
                <h3 className="text-sm font-semibold text-[#e6edf5]">Live Portfolio Leaderboard</h3>
                <span className="text-[11px] font-mono text-[#98a9be]">Top {sweat.leaderboard.length}</span>
              </div>
              <div className="overflow-auto max-h-96">
                <table className="w-full text-xs font-mono tabular-nums">
                  <thead className="sticky top-0 bg-[#17202e] text-[#98a9be] border-b border-[#233044]">
                    <tr>
                      <th className="text-left px-3 py-2">#</th>
                      <th className="text-left px-2 py-2">Pitcher</th>
                      <th className="text-left px-2 py-2">Stack</th>
                      <th className="text-right px-2 py-2">Live Pts</th>
                      <th className="text-right px-2 py-2">Proj Final</th>
                      <th className="text-right px-2 py-2">Outs Rem</th>
                      <th className="text-right px-3 py-2">PAs Rem</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1a2434]">
                    {sweat.leaderboard.map((lu, idx) => (
                      <tr key={`${lu.entry_id}-${idx}`} className="hover:bg-[#17202e]/60">
                        <td className="px-3 py-1.5 text-[#98a9be]">{idx + 1}</td>
                        <td className="px-2 py-1.5 text-[#e6edf5] font-sans truncate max-w-[140px]">{lu.pitcher_name}</td>
                        <td className="px-2 py-1.5 text-[#22c55e]">{lu.primary_stack}</td>
                        <td className="px-2 py-1.5 text-right font-bold text-[#e6edf5]">{lu.live_points.toFixed(1)}</td>
                        <td className="px-2 py-1.5 text-right text-[#38bdf8]">{lu.proj_final_points.toFixed(1)}</td>
                        <td className="px-2 py-1.5 text-right text-[#98a9be]">{lu.outs_remaining.toFixed(1)}</td>
                        <td className="px-3 py-1.5 text-right text-[#98a9be]">{lu.pas_remaining.toFixed(1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            <div className="xl:col-span-5 flex flex-col gap-4">
              <section className="bg-[#111722] border border-[#233044] rounded-md flex flex-col">
                <div className="px-4 py-2.5 border-b border-[#233044] flex items-center gap-2">
                  <Flame className="w-4 h-4 text-[#f59e0b]" />
                  <h3 className="text-sm font-semibold text-[#e6edf5]">Live HR / K $-Leverage Radar</h3>
                </div>
                <div className="overflow-auto max-h-64">
                  <table className="w-full text-xs font-mono tabular-nums">
                    <thead className="sticky top-0 bg-[#17202e] text-[#98a9be] border-b border-[#233044]">
                      <tr>
                        <th className="text-left px-3 py-2">Player</th>
                        <th className="text-right px-2 py-2">$ Risk</th>
                        <th className="text-right px-2 py-2">Lev</th>
                        <th className="text-right px-2 py-2">Runway</th>
                        <th className="text-right px-3 py-2">Pts</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1a2434]">
                      {sweat.leverage_radar.map((r) => (
                        <tr key={r.fd_player_id}>
                          <td className="px-3 py-1.5 text-[#e6edf5] font-sans">
                            <span className="font-medium">{r.full_name}</span>{" "}
                            <span className="text-[10px] font-mono text-[#98a9be]">{r.team_code}</span>
                          </td>
                          <td className="px-2 py-1.5 text-right text-[#22c55e]">${r.dollars_at_stake.toFixed(2)}</td>
                          <td className={`px-2 py-1.5 text-right ${r.leverage_pct >= 0 ? "text-[#38bdf8]" : "text-[#f87171]"}`}>
                            {r.leverage_pct >= 0 ? "+" : ""}
                            {r.leverage_pct.toFixed(1)}%
                          </td>
                          <td className="px-2 py-1.5 text-right text-[#fbbf24]">{r.remaining_label}</td>
                          <td className="px-3 py-1.5 text-right text-[#e6edf5]">{r.live_points.toFixed(1)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              <section className="bg-[#111722] border border-[#233044] rounded-md p-3">
                <div className="flex items-center gap-2 mb-2">
                  <ShieldAlert className="w-4 h-4 text-[#fbbf24]" />
                  <h3 className="text-xs font-semibold text-[#e6edf5]">Unlocked Late-Swap Triage</h3>
                </div>
                {sweat.triage_alerts.length === 0 ? (
                  <p className="text-xs text-[#22c55e] font-mono">0 unconfirmed / weather / injury triage alerts in portfolio.</p>
                ) : (
                  <div className="space-y-1 max-h-36 overflow-y-auto text-xs font-mono">
                    {sweat.triage_alerts.map((a) => (
                      <div key={a.fd_player_id} className="flex justify-between bg-[#0a0e14] px-2 py-1 rounded">
                        <span className="text-[#e6edf5]">
                          {a.full_name} ({a.team_code})
                        </span>
                        <span className="text-[#fbbf24]">
                          ${a.dollars_at_stake.toFixed(2)} · {a.starter_tag}/{a.weather_flag}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </section>
            </div>
          </div>
        </>
      ) : null}
    </div>
  );
}
