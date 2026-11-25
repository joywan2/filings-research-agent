// Where events come from: a live backend run (SSE) or a recorded replay file.

import type { AgentEvent, Evidence, Replay, ReplayIndexEntry } from "./types";

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "";

/** Live mode: start a run, then stream its events with EventSource. Returns a stop fn. */
export async function runLive(
  question: string,
  accessCode: string,
  onEvent: (e: AgentEvent) => void,
): Promise<() => void> {
  const resp = await fetch(`${API_URL}/api/research`, {
    method: "POST",
    headers: { "content-type": "application/json", "x-access-code": accessCode },
    body: JSON.stringify({ question }),
  });
  if (!resp.ok) {
    const detail = await resp.json().catch(() => ({}));
    throw new Error(detail.detail ?? `request failed (${resp.status})`);
  }
  const { run_id } = await resp.json();
  const source = new EventSource(`${API_URL}/api/research/${run_id}/events`);
  source.onmessage = (msg) => {
    const event = JSON.parse(msg.data) as AgentEvent;
    onEvent(event);
    if (event.type === "report_done" || event.type === "error") source.close();
  };
  source.onerror = () => {
    // The server closes the stream after the last event; EventSource would reconnect.
    source.close();
  };
  return () => source.close();
}

export async function fetchEvidence(runId: string, evidenceId: string): Promise<Evidence> {
  const resp = await fetch(`${API_URL}/api/research/${runId}/evidence/${evidenceId}`);
  if (!resp.ok) throw new Error("evidence not found");
  return resp.json();
}

export async function liveStatus(): Promise<{ access_code_required: boolean } | null> {
  if (!API_URL) return null;
  try {
    const resp = await fetch(`${API_URL}/api/health`);
    return resp.ok ? resp.json() : null;
  } catch {
    return null;
  }
}

export async function listReplays(): Promise<ReplayIndexEntry[]> {
  const resp = await fetch("/replays/index.json");
  return resp.ok ? resp.json() : [];
}

/**
 * Replay mode: feed recorded events with their original spacing, compressed so a
 * 60-second run plays in a few seconds (gaps capped at `maxGapMs`).
 */
export async function playReplay(
  slug: string,
  onEvent: (e: AgentEvent) => void,
  opts: { speed?: number; maxGapMs?: number } = {},
): Promise<() => void> {
  const { speed = 4, maxGapMs = 900 } = opts;
  const resp = await fetch(`/replays/${slug}.json`);
  if (!resp.ok) throw new Error("replay not found");
  const replay = (await resp.json()) as Replay;
  let cancelled = false;
  const timers: ReturnType<typeof setTimeout>[] = [];
  let at = 0;
  let prev = 0;
  for (const event of replay.events) {
    at += Math.min((event.t_ms - prev) / speed, maxGapMs) + 250; // +250ms so even instant steps stay visible
    prev = event.t_ms;
    timers.push(setTimeout(() => !cancelled && onEvent(event), at));
  }
  return () => {
    cancelled = true;
    timers.forEach(clearTimeout);
  };
}
