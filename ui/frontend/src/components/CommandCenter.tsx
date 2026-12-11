import { useEffect, useMemo, useState } from "react";
import { Ban, Layers, Search, ShieldAlert, Users } from "lucide-react";
import type { PlayerExposureRow, SlateViewPayload } from "../types";
import { CopilotPanel } from "./CopilotPanel";
import { RebalancerStress } from "./RebalancerStress";

interface Props {
  data: SlateViewPayload;
  onSlateUpdated: (next: SlateViewPayload) => void;
}

function seedStanceDefaults(data: SlateViewPayload): {
  minMap: Record<string, number>;
  maxMap: Record<string, number>;
} {
  const minMap: Record<string, number> = {};
  const maxMap: Record<string, number> = {};
  for (const row of [...data.pitchers, ...data.batters]) {
    if (row.stance_min > 0) {
      minMap[row.fd_player_id] = row.stance_min;
    }
    if (row.stance_max < 100) {
      maxMap[row.fd_player_id] = row.stance_max;
    }
  }
  return { minMap, maxMap };
}

export function CommandCenter({ data, onSlateUpdated }: Props) {
  const initialStances = useMemo(() => seedStanceDefaults(data), [data.slate_date]);
  const [stanceMin, setStanceMin] = useState<Record<string, number>>(initialStances.minMap);
  const [stanceMax, setStanceMax] = useState<Record<string, number>>(initialStances.maxMap);
  const [playerQuery, setPlayerQuery] = useState("");
  const [lineupQuery, setLineupQuery] = useState("");
  const [selectedLineupIdx, setSelectedLineupIdx] = useState<number>(0);

  useEffect(() => {
    const seeded = seedStanceDefaults(data);
    setStanceMin(seeded.minMap);
    setStanceMax(seeded.maxMap);
  }, [data.slate_date]);

  const filteredPitchers = useMemo(() => {
    const q = playerQuery.trim().toLowerCase();
    return data.pitchers.filter(
      (p) => !q || p.full_name.toLowerCase().includes(q) || p.team_code.toLowerCase().includes(q)
    );
  }, [data.pitchers, playerQuery]);

  const filteredBatters = useMemo(() => {
    const q = playerQuery.trim().toLowerCase();
    return data.batters.filter(
      (b) => !q || b.full_name.toLowerCase().includes(q) || b.team_code.toLowerCase().includes(q)
    );
  }, [data.batters, playerQuery]);

  const filteredLineups = useMemo(() => {
    const q = lineupQuery.trim().toLowerCase();
    return data.lineups.filter(
      (lu) =>
        !q ||
        lu.pitcher_name.toLowerCase().includes(q) ||
        lu.primary_stack.toLowerCase().includes(q) ||
        lu.contest_name.toLowerCase().includes(q) ||
        lu.slots.some((s) => s.toLowerCase().includes(q))
    );
  }, [data.lineups, lineupQuery]);

  const inspectedLineup = filteredLineups[selectedLineupIdx] ?? filteredLineups[0] ?? null;

  function setCap(pid: string, val: number) {
    setStanceMax((prev) => ({ ...prev, [pid]: Math.max(0, Math.min(100, val)) }));
  }

  function setFloor(pid: string, val: number) {
    setStanceMin((prev) => ({ ...prev, [pid]: Math.max(0, Math.min(100, val)) }));
  }

  function toggleBan(pid: string) {
    setStanceMax((prev) => {
      if (prev[pid] === 0) {
        return { ...prev, [pid]: 100 };
      }
      return { ...prev, [pid]: 0 };
    });
  }

  const k = data.kpis;

  function renderExposureTable(title: string, rows: PlayerExposureRow[], maxHeight: string) {
    return (
      <section className="bg-[#111722] border border-[#233044] rounded-md flex flex-col">
        <div className="px-4 py-2.5 border-b border-[#233044] flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Users className="w-4 h-4 text-[#38bdf8]" />
            <h2 className="text-sm font-semibold text-[#e6edf5]">{title}</h2>
          </div>
          <span className="text-[11px] font-mono text-[#98a9be] tabular-nums">{rows.length} players</span>
        </div>
        <div className={`overflow-auto ${maxHeight}`}>
          <table className="w-full text-xs font-mono tabular-nums">
            <thead className="sticky top-0 bg-[#17202e] text-[#98a9be] border-b border-[#233044] z-10">
              <tr>
                <th className="text-left px-3 py-2">Player</th>
                <th className="text-left px-2 py-2">Tm</th>
                <th className="text-right px-2 py-2">Sal</th>
                <th className="text-right px-2 py-2">Mkt</th>
                <th className="text-right px-2 py-2">Port%</th>
                <th className="text-right px-2 py-2">Own%</th>
                <th className="text-right px-2 py-2">Lev</th>
                <th className="text-center px-2 py-2">Min%</th>
                <th className="text-center px-2 py-2">Max%</th>
                <th className="text-center px-2 py-2">Ban</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1a2434]">
              {rows.map((p) => {
                const isBanned = stanceMax[p.fd_player_id] === 0;
                const minVal = stanceMin[p.fd_player_id] ?? p.stance_min;
                const maxVal = stanceMax[p.fd_player_id] ?? p.stance_max;
                return (
                  <tr
                    key={p.fd_player_id}
                    className={`hover:bg-[#17202e]/70 ${isBanned ? "opacity-50 bg-[#2a1216]/30" : ""}`}
                  >
                    <td className="px-3 py-1.5 text-[#e6edf5] font-sans">
                      <div className="flex items-center gap-1.5">
                        <span className="truncate max-w-[155px] font-medium">{p.full_name}</span>
                        {p.starter_tag === "UNCONFIRMED_LATE" && (
                          <span className="text-[10px] font-mono px-1 rounded bg-[#422006] text-[#fbbf24]">LATE</span>
                        )}
                        {p.weather_flag === "YELLOW_DELAY" && (
                          <span className="text-[10px] font-mono px-1 rounded bg-[#422006] text-[#f59e0b]">YEL</span>
                        )}
                      </div>
                    </td>
                    <td className="px-2 py-1.5 text-[#98a9be]">{p.team_code}</td>
                    <td className="px-2 py-1.5 text-right text-[#b9c7d8]">${(p.salary / 1000).toFixed(1)}k</td>
                    <td className="px-2 py-1.5 text-right text-[#e6edf5]">{p.proj_market.toFixed(1)}</td>
                    <td className="px-2 py-1.5 text-right font-semibold text-[#38bdf8]">{p.port_pct.toFixed(1)}%</td>
                    <td className="px-2 py-1.5 text-right text-[#98a9be]">{p.own_pct.toFixed(1)}%</td>
                    <td
                      className={`px-2 py-1.5 text-right font-semibold ${
                        p.leverage > 2 ? "text-[#22c55e]" : p.leverage < -2 ? "text-[#f87171]" : "text-[#98a9be]"
                      }`}
                    >
                      {p.leverage >= 0 ? "+" : ""}
                      {p.leverage.toFixed(1)}%
                    </td>
                    <td className="px-1.5 py-1 text-center">
                      <input
                        type="number"
                        min={0}
                        max={100}
                        step={5}
                        value={minVal}
                        aria-label={`Min exposure for ${p.full_name}`}
                        onChange={(e) => setFloor(p.fd_player_id, Number(e.target.value))}
                        className="w-12 bg-[#0a0e14] border border-[#233044] rounded px-1 py-0.5 text-right text-[11px] text-[#e6edf5]"
                      />
                    </td>
                    <td className="px-1.5 py-1 text-center">
                      <input
                        type="number"
                        min={0}
                        max={100}
                        step={5}
                        value={maxVal}
                        aria-label={`Max exposure for ${p.full_name}`}
                        onChange={(e) => setCap(p.fd_player_id, Number(e.target.value))}
                        className="w-12 bg-[#0a0e14] border border-[#233044] rounded px-1 py-0.5 text-right text-[11px] text-[#e6edf5]"
                      />
                    </td>
                    <td className="px-1.5 py-1 text-center">
                      <button
                        type="button"
                        onClick={() => toggleBan(p.fd_player_id)}
                        title={isBanned ? "Unban player" : "Set 0% Ban cap"}
                        className={`p-1 rounded cursor-pointer ${
                          isBanned
                            ? "bg-[#ef4444] text-white"
                            : "bg-[#17202e] text-[#98a9be] hover:text-[#f87171]"
                        }`}
                      >
                        <Ban className="w-3 h-3" />
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    );
  }

  return (
    <div className="space-y-4">
      {/* KPI Strip */}
      <section className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-8 gap-2.5">
        {[
          { label: "Ensemble EV", val: `${k.ensemble_ev.toFixed(3)}x`, tone: k.ensemble_ev >= 1 ? "text-[#22c55e]" : "text-[#fbbf24]" },
          { label: "OOS 10k EV", val: `${k.oos_ev.toFixed(3)}x`, tone: k.oos_ev >= 0.85 ? "text-[#38bdf8]" : "text-[#f87171]" },
          { label: "Win % Sum", val: `${k.win_pct.toFixed(2)}%`, tone: "text-[#e6edf5]" },
          { label: "P(Top 1%)", val: `${k.top1_pct.toFixed(1)}%`, tone: "text-[#22c55e]" },
          { label: "P(Profit)", val: `${k.profit_pct.toFixed(1)}%`, tone: "text-[#38bdf8]" },
          { label: "Buy-In / Entries", val: `$${k.buyin_dollars.toFixed(2)} (${k.entries})`, tone: "text-[#e6edf5]" },
          {
            label: "UNCONFIRMED_LATE $",
            val: `$${k.unconfirmed_late_dollars.toFixed(2)}`,
            tone: k.unconfirmed_late_dollars > 0 ? "text-[#fbbf24]" : "text-[#22c55e]",
          },
          {
            label: "YELLOW_DELAY $",
            val: `$${k.yellow_delay_dollars.toFixed(2)}`,
            tone: k.yellow_delay_dollars > 0 ? "text-[#f59e0b]" : "text-[#22c55e]",
          },
        ].map((card) => (
          <div key={card.label} className="bg-[#111722] border border-[#233044] rounded-md px-3 py-2.5">
            <div className="text-[11px] text-[#98a9be] truncate">{card.label}</div>
            <div className={`text-base font-bold font-mono tabular-nums mt-0.5 ${card.tone}`}>{card.val}</div>
          </div>
        ))}
      </section>

      {k.field_realism_note && k.field_realism_note.includes("FIELD_TOO_WEAK") && (
        <div className="flex items-center gap-2 text-xs text-[#fbbf24] bg-[#2a210f] border border-[#78350f] rounded px-3 py-2">
          <ShieldAlert className="w-4 h-4 shrink-0" />
          <span>{k.field_realism_note}</span>
        </div>
      )}

      {/* Re-Balancer, Stress Tester & Late-Swap */}
      <RebalancerStress
        data={data}
        stanceMin={stanceMin}
        stanceMax={stanceMax}
        onSlateUpdated={onSlateUpdated}
      />

      {/* Player Exposure Filter + Pitcher / Batter Tables */}
      <div className="flex items-center gap-2">
        <div className="relative flex-1 max-w-sm">
          <Search className="w-3.5 h-3.5 text-[#98a9be] absolute left-2.5 top-2.5" />
          <input
            type="text"
            value={playerQuery}
            onChange={(e) => setPlayerQuery(e.target.value)}
            placeholder="Filter pitchers & batters by name or team..."
            className="w-full bg-[#111722] border border-[#233044] rounded pl-8 pr-3 py-1.5 text-xs text-[#e6edf5] placeholder-[#6b7d94]"
          />
        </div>
        <span className="text-xs text-[#98a9be]">
          Edit Min%/Max% or Ban below, then click <strong className="text-[#22c55e]">Preview Re-Balance</strong>.
        </span>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        {renderExposureTable("Pitcher Exposures & Stances", filteredPitchers, "max-h-80")}
        {renderExposureTable("Batter Exposures & Stances", filteredBatters, "max-h-80")}
      </div>

      {/* Stack Matrix + Lineup Inspector */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <section className="xl:col-span-4 bg-[#111722] border border-[#233044] rounded-md flex flex-col">
          <div className="px-4 py-2.5 border-b border-[#233044] flex items-center gap-2">
            <Layers className="w-4 h-4 text-[#22c55e]" />
            <h2 className="text-sm font-semibold text-[#e6edf5]">Team Stack Matrix</h2>
          </div>
          <div className="overflow-auto max-h-80">
            <table className="w-full text-xs font-mono tabular-nums">
              <thead className="sticky top-0 bg-[#17202e] text-[#98a9be] border-b border-[#233044]">
                <tr>
                  <th className="text-left px-3 py-2">Team</th>
                  <th className="text-right px-2 py-2">4-Man</th>
                  <th className="text-right px-2 py-2">3-Man</th>
                  <th className="text-right px-2 py-2">2-Man</th>
                  <th className="text-right px-3 py-2">3+4%</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1a2434]">
                {data.stack_matrix.map((st) => (
                  <tr key={st.team} className="hover:bg-[#17202e]/60">
                    <td className="px-3 py-1.5 font-bold text-[#e6edf5]">{st.team}</td>
                    <td className="px-2 py-1.5 text-right text-[#22c55e]">
                      {st.stack_4} ({st.stack_4_pct}%)
                    </td>
                    <td className="px-2 py-1.5 text-right text-[#38bdf8]">
                      {st.stack_3} ({st.stack_3_pct}%)
                    </td>
                    <td className="px-2 py-1.5 text-right text-[#98a9be]">{st.stack_2}</td>
                    <td className="px-3 py-1.5 text-right font-semibold text-[#e6edf5]">
                      {st.total_stacked_pct.toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="xl:col-span-8 bg-[#111722] border border-[#233044] rounded-md flex flex-col">
          <div className="px-4 py-2.5 border-b border-[#233044] flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-[#e6edf5]">
              Lineup Inspector ({filteredLineups.length} entries)
            </h2>
            <input
              type="text"
              value={lineupQuery}
              onChange={(e) => {
                setLineupQuery(e.target.value);
                setSelectedLineupIdx(0);
              }}
              placeholder="Search pitcher, stack, or player..."
              className="bg-[#0a0e14] border border-[#233044] rounded px-2.5 py-1 text-xs text-[#e6edf5] placeholder-[#6b7d94]"
            />
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-[#233044]">
            <div className="lg:col-span-7 overflow-auto max-h-80">
              <table className="w-full text-xs font-mono tabular-nums">
                <thead className="sticky top-0 bg-[#17202e] text-[#98a9be] border-b border-[#233044]">
                  <tr>
                    <th className="text-left px-3 py-2">#</th>
                    <th className="text-left px-2 py-2">Pitcher</th>
                    <th className="text-left px-2 py-2">Stack</th>
                    <th className="text-right px-2 py-2">Proj</th>
                    <th className="text-right px-2 py-2">Ens EV</th>
                    <th className="text-right px-3 py-2">OOS</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1a2434]">
                  {filteredLineups.slice(0, 150).map((lu, i) => (
                    <tr
                      key={`${lu.entry_id}-${i}`}
                      onClick={() => setSelectedLineupIdx(i)}
                      className={`cursor-pointer ${
                        i === selectedLineupIdx ? "bg-[#1a2a3f]" : "hover:bg-[#17202e]/60"
                      }`}
                    >
                      <td className="px-3 py-1.5 text-[#98a9be]">{i + 1}</td>
                      <td className="px-2 py-1.5 text-[#e6edf5] font-sans truncate max-w-[130px]">{lu.pitcher_name}</td>
                      <td className="px-2 py-1.5 text-[#22c55e]">{lu.primary_stack}</td>
                      <td className="px-2 py-1.5 text-right">{lu.proj_mean.toFixed(1)}</td>
                      <td className="px-2 py-1.5 text-right text-[#38bdf8]">{lu.ensemble_ev.toFixed(3)}x</td>
                      <td className="px-3 py-1.5 text-right text-[#b9c7d8]">{lu.oos_ev.toFixed(3)}x</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="lg:col-span-5 p-3 text-xs">
              {inspectedLineup ? (
                <div className="space-y-2">
                  <div className="flex justify-between items-center border-b border-[#233044] pb-1.5">
                    <span className="font-semibold text-[#e6edf5]">Entry {inspectedLineup.entry_id}</span>
                    <span className="font-mono text-[#22c55e]">${inspectedLineup.salary.toLocaleString()}</span>
                  </div>
                  <div className="space-y-1 font-mono">
                    {["P", "C/1B", "2B", "3B", "SS", "OF1", "OF2", "OF3", "UTIL"].map((slot, idx) => (
                      <div key={slot} className="flex justify-between py-0.5 px-1.5 rounded bg-[#0a0e14]">
                        <span className="text-[#98a9be] w-10">{slot}</span>
                        <span className="text-[#e6edf5] truncate flex-1 text-right">
                          {inspectedLineup.slots[idx] || "—"}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="text-[#98a9be]">No lineups match filter.</div>
              )}
            </div>
          </div>
        </section>
      </div>

      {/* Deterministic $0 Copilot */}
      <CopilotPanel slateDate={data.slate_date} sleeve={data.selected_sleeve} />
    </div>
  );
}
