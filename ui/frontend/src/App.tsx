import { useEffect, useState } from "react";
import {
  Activity,
  AlertOctagon,
  BarChart3,
  CheckCircle2,
  LayoutDashboard,
  RefreshCw,
} from "lucide-react";
import { api } from "./api";
import { CommandCenter } from "./components/CommandCenter";
import { SeasonScoreboard } from "./components/SeasonScoreboard";
import { SweatRoom } from "./components/SweatRoom";
import type { SlateMeta, SlateViewPayload } from "./types";

type ModeTab = "command" | "sweat" | "scoreboard";

export default function App() {
  const [mode, setMode] = useState<ModeTab>("command");
  const [slates, setSlates] = useState<SlateMeta[]>([]);
  const [selectedDate, setSelectedDate] = useState<string>("");
  const [selectedSleeve, setSelectedSleeve] = useState<string>("");
  const [slateData, setSlateData] = useState<SlateViewPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .listSlates()
      .then((res) => {
        setSlates(res.slates);
        if (res.slates.length > 0) {
          // Prefer newest slate with retained sim matrices if available
          const withSim = res.slates.find((s) => s.has_sim_matrices) ?? res.slates[0];
          setSelectedDate(withSim.date);
        } else {
          setLoading(false);
        }
      })
      .catch((e) => {
        setError(e instanceof Error ? e.message : String(e));
        setLoading(false);
      });
  }, []);

  useEffect(() => {
    if (!selectedDate) return;
    let active = true;
    setLoading(true);
    setError(null);
    api
      .getSlate(selectedDate, selectedSleeve || undefined)
      .then((res) => {
        if (!active) return;
        setSlateData(res);
        if (res.selected_sleeve && res.selected_sleeve !== selectedSleeve) {
          setSelectedSleeve(res.selected_sleeve);
        }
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
  }, [selectedDate, selectedSleeve]);

  async function handleReload() {
    if (!selectedDate) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.reloadSlate(selectedDate, selectedSleeve || undefined);
      setSlateData(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-[#0a0e14] text-[#e6edf5]">
      {/* Sticky Single-Origin Command Bar */}
      <header className="sticky top-0 z-30 bg-[#0d131d]/95 backdrop-blur border-b border-[#233044]">
        <div className="max-w-[1600px] mx-auto px-4 py-2.5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <h1 className="text-sm font-bold tracking-tight text-[#e6edf5] flex items-center gap-2">
              <span className="inline-block w-2 h-2 rounded-full bg-[#22c55e]" />
              MLB DFS 2027 Command Center
            </h1>
            <span className="hidden sm:inline-block text-[11px] font-mono text-[#98a9be] px-1.5 py-0.5 rounded bg-[#17202e] border border-[#233044]">
              127.0.0.1:8766
            </span>
          </div>

          {/* 3 Primary Modes */}
          <nav className="flex items-center gap-1 bg-[#111722] p-1 rounded border border-[#233044]">
            {[
              { id: "command" as const, label: "Portfolio Command", icon: LayoutDashboard },
              { id: "sweat" as const, label: "Live Sweat Room", icon: Activity },
              { id: "scoreboard" as const, label: "Season Scoreboard", icon: BarChart3 },
            ].map((tab) => {
              const Icon = tab.icon;
              const active = mode === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setMode(tab.id)}
                  className={`inline-flex items-center gap-1.5 px-3 py-1 rounded text-xs font-medium transition-colors cursor-pointer ${
                    active ? "bg-[#38bdf8] text-[#0a0e14] font-semibold" : "text-[#98a9be] hover:text-[#e6edf5]"
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {tab.label}
                </button>
              );
            })}
          </nav>

          {/* Slate & Sleeve Controls */}
          <div className="flex items-center gap-2">
            <select
              value={selectedDate}
              aria-label="Select MLB slate date"
              onChange={(e) => {
                setSelectedSleeve("");
                setSelectedDate(e.target.value);
              }}
              className="bg-[#111722] border border-[#233044] rounded px-2.5 py-1 text-xs font-mono text-[#e6edf5]"
            >
              {slates.map((s) => (
                <option key={s.date} value={s.date}>
                  {s.date} ({s.n_games}g{s.has_sim_matrices ? " · GPU" : ""})
                </option>
              ))}
            </select>

            {slateData && slateData.sleeves.length > 0 && (
              <div className="flex items-center gap-1">
                {slateData.sleeves.map((sl) => (
                  <button
                    key={sl}
                    type="button"
                    onClick={() => setSelectedSleeve(sl)}
                    className={`px-2 py-1 rounded text-[11px] font-mono cursor-pointer border ${
                      slateData.selected_sleeve === sl
                        ? "bg-[#22c55e]/20 text-[#22c55e] border-[#22c55e]/60 font-semibold"
                        : "bg-[#111722] text-[#98a9be] border-[#233044] hover:text-[#e6edf5]"
                    }`}
                  >
                    {sl}
                  </button>
                ))}
              </div>
            )}

            <button
              type="button"
              onClick={() => void handleReload()}
              title="Reload slate from disk and re-verify pool-to-sim alignment"
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-[#17202e] hover:bg-[#233044] text-xs text-[#e6edf5] border border-[#233044] cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
              Reload
            </button>

            {slateData && (
              <span
                className={`inline-flex items-center gap-1 text-[11px] font-mono px-2 py-1 rounded border ${
                  slateData.alignment_ok
                    ? "bg-[#0f2419] text-[#4ade80] border-[#166534]"
                    : "bg-[#2a1216] text-[#f87171] border-[#991b1b]"
                }`}
              >
                {slateData.alignment_ok ? (
                  <>
                    <CheckCircle2 className="w-3 h-3" />
                    ALIGNED
                  </>
                ) : (
                  <>
                    <AlertOctagon className="w-3 h-3" />
                    MISMATCH
                  </>
                )}
              </span>
            )}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-[1600px] mx-auto px-4 py-4 space-y-4">
        {/* Hard Crimson Pool-to-Sim Alignment Error Banner (zero silent fallback) */}
        {slateData && !slateData.alignment_ok && (
          <div className="flex items-start gap-2.5 bg-[#2a1216] border border-[#dc2626] rounded-md p-3 text-xs text-[#fecaca]">
            <AlertOctagon className="w-4 h-4 text-[#ef4444] shrink-0 mt-0.5" />
            <div>
              <div className="font-bold text-[#f87171]">HARD POOL-TO-SIM ALIGNMENT ERROR</div>
              <div className="font-mono mt-0.5">{slateData.alignment_error}</div>
            </div>
          </div>
        )}

        {error && (
          <div className="bg-[#2a1216] border border-[#dc2626] rounded-md p-3 text-xs text-[#fecaca]">
            {error}
          </div>
        )}

        {mode === "scoreboard" ? (
          <SeasonScoreboard />
        ) : !slateData ? (
          <div className="bg-[#111722] border border-[#233044] rounded-md p-6 text-xs text-[#98a9be]">
            {loading ? "Loading MLB slate bundle..." : "No MLB slates found in output/. Run scripts/run_mlb_slate.py first."}
          </div>
        ) : mode === "command" ? (
          <CommandCenter data={slateData} onSlateUpdated={setSlateData} />
        ) : (
          <SweatRoom slateDate={slateData.slate_date} sleeve={slateData.selected_sleeve} />
        )}
      </main>
    </div>
  );
}
