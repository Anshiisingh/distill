"use client";

import { useState } from "react";
import type { JobView } from "@/lib/api";

export function CodeView({ job }: { job: JobView }) {
  const [open, setOpen] = useState<number | null>(null);
  const old = job.versions.at(-2)?.trimEnd().split("\n") ?? [];
  const [diff, setDiff] = useState(false);
  const now = job.code.map((l) => l.text);
  const lines = diff
    ? compare(old, now).map((l) => ({ ...l, question: null }))
    : job.code.map((l) => ({ ...l, sign: " " }));
  return (
    <div className="bg-code text-on-code">
      <div className="flex flex-wrap items-center justify-between gap-3 px-5 pt-4">
        <h2 className="text-lg font-medium">The code, version {job.versions.length}</h2>
        {old.length > 0 && (
          <button onClick={() => setDiff(!diff)} aria-pressed={diff}
            className="min-h-11 border border-mark px-4 text-[15px] hover:border-on-code">
            {diff ? "Show the code" : `Compare with version ${job.versions.length - 1}`}
          </button>
        )}
      </div>
      <pre className="m-0 overflow-x-auto px-5 py-4 font-mono text-[13.5px] leading-[1.75]">
        {lines.map((l, i) => (
          <span key={i} className={`block min-w-fit ${l.sign === "-" ? "opacity-50" : ""} ${l.sign === "+" ? "bg-[#4a2411]" : ""}`}>
            {diff && <span className="select-none">{l.sign} </span>}
            {l.question ? (
              <button onClick={() => setOpen(open === i ? null : i)} aria-expanded={open === i}
                className="text-left font-mono underline decoration-hot decoration-2 underline-offset-4">{l.text}</button>
            ) : l.text || " "}
            {l.question && open === i && (
              <span className="my-2 block max-w-[70ch] whitespace-normal border-l-4 border-hot py-1 pl-4 font-sans text-[15px]">
                The past runs do not settle {l.question.about}. These rules fit all of them too:
                {l.question.rivals.slice(0, 4).map((r) => <code key={r} className="block font-mono text-[13px]">{r}</code>)}
                When they give a different answer from the code, and together weigh enough, the agent does the task.
              </span>
            )}
          </span>
        ))}
      </pre>
      {!diff && lines.some((l) => l.question) && (
        <p className="px-5 pb-4 text-[15px] opacity-80">Underlined lines are not settled yet. Select one to see which other rules also fit.</p>
      )}
    </div>
  );
}

/** A plain line-by-line comparison (longest common subsequence). */
function compare(a: string[], b: string[]) {
  const t = Array.from({ length: a.length + 1 }, () => new Array<number>(b.length + 1).fill(0));
  for (let i = a.length - 1; i >= 0; i--)
    for (let j = b.length - 1; j >= 0; j--) t[i][j] = a[i] === b[j] ? t[i + 1][j + 1] + 1 : Math.max(t[i + 1][j], t[i][j + 1]);
  const out: { sign: string; text: string }[] = [];
  let i = 0, j = 0;
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && a[i] === b[j]) { out.push({ sign: " ", text: a[i++] }); j++; }
    else if (i < a.length && (j >= b.length || t[i + 1][j] >= t[i][j + 1])) out.push({ sign: "-", text: a[i++] });
    else out.push({ sign: "+", text: b[j++] });
  }
  return out;
}
