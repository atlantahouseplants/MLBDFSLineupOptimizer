import type {
  CopilotResponse,
  ExportResponse,
  LateSwapResponse,
  RebalanceResponse,
  ScoreboardPayload,
  SlateMeta,
  SlateViewPayload,
  StressTestResponse,
  SweatRoomPayload,
} from "./types";

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {
      detail = await res.text();
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const api = {
  listSlates: () => reqJson<{ slates: SlateMeta[] }>("/api/slates"),

  getSlate: (date: string, sleeve?: string) => {
    const q = sleeve ? `?sleeve=${encodeURIComponent(sleeve)}` : "";
    return reqJson<SlateViewPayload>(`/api/slate/${encodeURIComponent(date)}${q}`);
  },

  reloadSlate: (date: string, sleeve?: string) => {
    const q = sleeve ? `?sleeve=${encodeURIComponent(sleeve)}` : "";
    return reqJson<SlateViewPayload>(`/api/slate/${encodeURIComponent(date)}/reload${q}`, {
      method: "POST",
    });
  },

  rebalance: (
    date: string,
    body: {
      sleeve: string;
      b_mult?: number;
      max_pitcher_exposure: number;
      max_batter_exposure: number;
      max_stack_exposure: number;
      min_uniques: number;
      oos_ev_floor: number;
      stance_min_pct: Record<string, number>;
      stance_max_pct: Record<string, number>;
    }
  ) =>
    reqJson<RebalanceResponse>(`/api/slate/${encodeURIComponent(date)}/rebalance`, {
      method: "POST",
      body: JSON.stringify(body),
    }),

  applyDraft: (date: string, sleeve?: string) => {
    const q = sleeve ? `?sleeve=${encodeURIComponent(sleeve)}` : "";
    return reqJson<SlateViewPayload>(`/api/slate/${encodeURIComponent(date)}/apply-draft${q}`, {
      method: "POST",
    });
  },

  revertDraft: (date: string, sleeve?: string) => {
    const q = sleeve ? `?sleeve=${encodeURIComponent(sleeve)}` : "";
    return reqJson<SlateViewPayload>(`/api/slate/${encodeURIComponent(date)}/revert-draft${q}`, {
      method: "POST",
    });
  },

  stressTest: (date: string, sleeve: string, shockPlayerId?: string) =>
    reqJson<StressTestResponse>(`/api/slate/${encodeURIComponent(date)}/stress-test`, {
      method: "POST",
      body: JSON.stringify({ sleeve, shock_player_id: shockPlayerId || null }),
    }),

  exportCsv: (date: string, tag = "ui_export") =>
    reqJson<ExportResponse>(`/api/slate/${encodeURIComponent(date)}/export`, {
      method: "POST",
      body: JSON.stringify({ tag }),
    }),

  lateSwap: (
    date: string,
    body: {
      now_str?: string | null;
      scratch_player_ids?: string[];
      reopt_ev_threshold?: number | null;
      apply_export?: boolean;
      fetch_live_lineups?: boolean;
    }
  ) =>
    reqJson<LateSwapResponse>(`/api/slate/${encodeURIComponent(date)}/late-swap-preview`, {
      method: "POST",
      body: JSON.stringify(body),
    }),

  copilot: (date: string, query: string, sleeve?: string, useLlm = false) =>
    reqJson<CopilotResponse>(`/api/slate/${encodeURIComponent(date)}/copilot`, {
      method: "POST",
      body: JSON.stringify({ query, sleeve, use_llm: useLlm }),
    }),

  getSweat: (date: string, params: { sleeve?: string; replayPct?: number; live?: boolean }) => {
    const sp = new URLSearchParams();
    if (params.sleeve) sp.set("sleeve", params.sleeve);
    if (params.replayPct !== undefined && !params.live) sp.set("replay_pct", String(params.replayPct));
    if (params.live) sp.set("live", "true");
    return reqJson<SweatRoomPayload>(`/api/slate/${encodeURIComponent(date)}/sweat?${sp.toString()}`);
  },

  getScoreboard: () => reqJson<ScoreboardPayload>("/api/scoreboard"),
};
