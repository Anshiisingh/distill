export type Mode = "learning" | "shadow" | "live";

export type Brief = {
  name: string; title: string; mode: Mode; runs: number;
  by_code: number; wrong_by_code: number; handed_over: number;
};
export type Call = { tool: string; args: Record<string, unknown> };
export type Row = {
  n: number; mode: Mode; by: "agent" | "code"; right: boolean; changed: boolean; version: number;
  events: { kind: string; text: string }[]; task: Record<string, unknown>; calls: Call[];
};
export type Question = { about: string; rule: string; rivals: string[]; open: number; count: number };
export type Scale = {
  about: string; fact: string; limit: number; op: string; yes: string; no: string;
  points: { value: number; yes: boolean }[]; low: number; high: number; rivals: number[];
};
export type JobView = Brief & {
  policy: string; can_change: boolean; changed: boolean; rows: Row[]; versions: string[];
  checks: number; wrong_checks: number; limit: number; progress: number; first_runs: number; failed: string;
  code: { text: string; question: Question | null }[]; scales: Scale[];
  odd: { why: string; task: Record<string, unknown>; calls: Call[] }[];
};

async function ask<T>(path: string, body?: unknown): Promise<T> {
  const r = await fetch(`/api${path}`, body === undefined ? { cache: "no-store" } : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`The server answered ${r.status}`);
  return r.json();
}

export const api = {
  jobs: () => ask<Brief[]>("/jobs"),
  job: (n: string) => ask<JobView>(`/jobs/${n}`),
  run: (n: string, count: number) => ask<JobView>(`/jobs/${n}/run`, { count }),
  policy: (n: string, changed: boolean) => ask<JobView>(`/jobs/${n}/policy`, { changed }),
  reset: (n: string) => ask<JobView>(`/jobs/${n}/reset`, {}),
};

/** `days_between(order['delivered_on'], task['today'])` reads better as "days from delivered on to today". */
export function plain(fact: string): string {
  const field = (s: string) => (s.match(/\['(\w+)'\](?!.*\[')/)?.[1] ?? s).replaceAll("_", " ");
  const days = fact.match(/^days_between\((.+), (.+)\)$/);
  if (days) return `days from ${field(days[1])} to ${field(days[2])}`;
  const rel = fact.match(/^abs\((.+) - (.+)\) \/ (.+)$/);
  if (rel) return `gap between ${owner(rel[1])} and ${owner(rel[2])}, as a share`;
  return field(fact);
}
const owner = (s: string) => {
  const all = [...s.matchAll(/^(\w+)|\['(\w+)'\]/g)].map((m) => m[1] ?? m[2]).filter((x) => x !== "task");
  return all.join(" ").replaceAll("_", " ");
};
export const words = (s: string) => s.replaceAll("_", " ");
export const show = (n: number) => n.toLocaleString("en-IN", { maximumFractionDigits: 3 });
