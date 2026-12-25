"use client";

import { useState } from "react";
import { words, type Row } from "@/lib/api";

const kinds = (r: Row) => r.events.map((e) => e.kind);

/** Every task as one tick. Tall orange ticks were done by code; the rest were done by the agent. */
export function History({ rows }: { rows: Row[] }) {
  const [picked, setPicked] = useState<number | null>(null);
  const row = rows.find((r) => r.n === picked) ?? rows.at(-1);
  if (!row) return null;
  return (
    <section className="mt-12">
      <h2 className="text-2xl font-medium">Every task so far</h2>
      <p className="mt-1 max-w-[70ch] text-soft">
        Orange: done by code. Dark: done by the agent. A dot below marks a mistake that reached the customer. Select a tick to see the task.
      </p>
      <div className="mt-4 flex flex-wrap gap-y-3">
        {rows.map((r, i) => {
          const moved = i > 0 && rows[i - 1].changed !== r.changed;
          const k = kinds(r);
          const mark = k.includes("promoted") ? "goes live" : k.includes("alarm") ? "alarm" : moved ? "policy changes" : "";
          return (
            <span key={r.n} className="flex items-end">
              {mark && <span className="mx-1 mb-2 whitespace-nowrap bg-ink px-2 text-[13px] leading-9 text-ground">{mark}</span>}
              <button onClick={() => setPicked(r.n)} aria-label={`Task ${r.n}, done by ${r.by}${r.right ? "" : ", wrong"}`}
                className="flex h-16 w-[9px] flex-col items-center justify-end pb-1">
                <i className={`w-[5px] ${r.by === "code" ? "h-9 bg-hot" : k.includes("handed over") ? "h-9 bg-ink" : "h-5 bg-mark"} ${r.n === row.n ? "outline-2 outline-offset-1 outline-ink" : ""}`} />
                <i className={`mt-1 size-[5px] rounded-full ${r.right ? "" : "bg-ink"}`} />
              </button>
            </span>
          );
        })}
      </div>
      <div className="mt-4 grid gap-x-10 gap-y-4 bg-panel p-5 md:grid-cols-2">
        <div>
          <h3 className="font-medium">Task {row.n}, done by {row.by === "code" ? "code" : "the agent"}{row.right ? "" : ", with a mistake"}</h3>
          <Facts data={row.task} />
        </div>
        <div>
          {row.calls.length === 0 && <p>Nothing needed to be done.</p>}
          {row.calls.map((c, i) => <div key={i}><h3 className="font-medium first-letter:uppercase">{words(c.tool)}</h3><Facts data={c.args} /></div>)}
          {row.events.filter((e) => e.text).map((e, i) => (
            <p key={i} className="mt-2 text-[15px] text-soft [overflow-wrap:anywhere]"><b className="font-medium text-ink first-letter:uppercase">{e.kind === "checked" ? "Code and agent" : words(e.kind)}:</b> {e.text}</p>
          ))}
        </div>
      </div>
    </section>
  );
}

export function Facts({ data }: { data: Record<string, unknown> }) {
  const flat = Object.entries(data).flatMap(([k, v]) =>
    v && typeof v === "object" && !Array.isArray(v) ? Object.entries(v as Record<string, unknown>) : [[k, v] as [string, unknown]]);
  return (
    <dl className="mt-1 grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 text-[15px]">
      {flat.map(([k, v]) => [<dt key={k} className="text-soft">{words(k)}</dt>, <dd key={k + "v"} className="m-0 [overflow-wrap:anywhere]">{String(v)}</dd>])}
    </dl>
  );
}
