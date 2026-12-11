import { useState } from "react";
import { Terminal, Send, ShieldCheck } from "lucide-react";
import { api } from "../api";
import type { CopilotResponse } from "../types";

interface Props {
  slateDate: string;
  sleeve: string;
}

const PRESETS = [
  "Executive portfolio audit",
  "Risk & weather exposure check",
  "Pitcher concentration & chalk fades",
  "Stack distribution summary",
  "Stress drawdown & CVaR10 review",
];

export function CopilotPanel({ slateDate, sleeve }: Props) {
  const [query, setQuery] = useState("");
  const [useLlm, setUseLlm] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<CopilotResponse | null>(null);

  async function runQuery(text: string) {
    const trimmed = text.trim();
    if (!trimmed) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.copilot(slateDate, trimmed, sleeve, useLlm);
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="bg-[#111722] border border-[#233044] rounded-md p-4">
      <div className="flex items-center justify-between gap-3 mb-3">
        <div className="flex items-center gap-2">
          <Terminal className="w-4 h-4 text-[#38bdf8]" />
          <h2 className="text-sm font-semibold tracking-tight text-[#e6edf5]">
            Deterministic Portfolio Copilot
          </h2>
        </div>
        <div className="flex items-center gap-3">
          <label className="inline-flex items-center gap-1.5 text-[11px] text-[#b9c7d8] cursor-pointer select-none">
            <input
              type="checkbox"
              checked={useLlm}
              onChange={(e) => setUseLlm(e.target.checked)}
              className="accent-[#38bdf8]"
            />
            <span>Gemini Synthesis</span>
          </label>
          <span className="inline-flex items-center gap-1 text-[11px] font-mono px-2 py-0.5 rounded bg-[#17202e] text-[#22c55e] border border-[#233044]">
            <ShieldCheck className="w-3 h-3" />
            {result ? result.model : useLlm ? "gemini-3.1-flash-lite (opt-in)" : "deterministic-v1 ($0)"}
          </span>
        </div>
      </div>

      <div className="flex flex-wrap gap-1.5 mb-3">
        {PRESETS.map((p) => (
          <button
            key={p}
            type="button"
            onClick={() => {
              setQuery(p);
              void runQuery(p);
            }}
            className="text-xs px-2.5 py-1 rounded bg-[#17202e] hover:bg-[#1e2a3c] text-[#b9c7d8] border border-[#233044] transition-colors cursor-pointer"
          >
            {p}
          </button>
        ))}
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          void runQuery(query);
        }}
        className="flex gap-2"
      >
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Ask about exposures, stacks, UNCONFIRMED_LATE $, or stress drawdowns..."
          className="flex-1 bg-[#0a0e14] border border-[#233044] rounded px-3 py-1.5 text-xs text-[#e6edf5] placeholder-[#6b7d94]"
        />
        <button
          type="submit"
          disabled={loading}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#38bdf8] hover:bg-[#5ecbfa] text-[#0a0e14] font-semibold text-xs disabled:opacity-50 cursor-pointer"
        >
          <Send className="w-3.5 h-3.5" />
          {loading ? "Running" : "Ask"}
        </button>
      </form>

      {error && (
        <div className="mt-3 text-xs text-[#f87171] bg-[#2a1216] border border-[#7f1d1d] rounded p-2">
          {error}
        </div>
      )}

      {result && (
        <ul className="mt-3 space-y-1.5 text-xs text-[#d6e0ec] font-mono leading-relaxed bg-[#0a0e14] border border-[#233044] rounded p-3">
          {result.bullets.map((b, i) => (
            <li key={i} className="flex gap-2">
              <span className="text-[#38bdf8] select-none">&gt;</span>
              <span>{b}</span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
