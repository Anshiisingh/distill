"use client";

import { useCallback, useEffect, useState } from "react";
import { CodeView } from "@/components/code";
import { Facts, History } from "@/components/history";
import { ScaleView } from "@/components/scale";
import { api, words, type Brief, type JobView } from "@/lib/api";

const STATE = { learning: "Watching", shadow: "In the shadow", live: "Live" } as const;

export default function Page() {
  const [jobs, setJobs] = useState<Brief[]>([]);
  const [job, setJob] = useState<JobView | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const act = useCallback(async (work: () => Promise<JobView>) => {
    setBusy(true); setError("");
    try {
      const j = await work();
      setJob(j);
      history.replaceState(null, "", `#${j.name}`);
      setJobs(await api.jobs());
    } catch (e) { setError(`${e instanceof Error ? e.message : e}. Is the server running?`); }
    setBusy(false);
  }, []);

  useEffect(() => { act(() => api.job(location.hash.slice(1) || "refunds")); }, [act]);

  return (
    <main className="mx-auto max-w-[1240px] px-4 pb-20 sm:px-8">
      <nav aria-label="Jobs" className="grid grid-cols-2 gap-px border border-line bg-line sm:grid-cols-3 lg:grid-cols-9">
        {jobs.map((j) => (
          <button key={j.name} onClick={() => act(() => api.job(j.name))} aria-current={job?.name === j.name}
            className={`flex min-h-20 flex-col justify-between p-3 text-left last:col-span-2 sm:last:col-span-1 text-[15px] leading-tight ${job?.name === j.name ? "bg-ink text-ground" : "bg-panel hover:bg-ground"}`}>
            <span>{j.title}</span>
            <span className={`text-[13px] ${job?.name === j.name ? "" : j.mode === "live" ? "text-hot-ink" : "text-soft"}`}>{j.runs ? STATE[j.mode] : "Not started"}</span>
          </button>
        ))}
      </nav>
      {error && <p role="alert" className="mt-6 bg-hot-wash p-4">{error}</p>}
      {job && <JobPage key={job.name} job={job} busy={busy} act={act} />}
    </main>
  );
}

function headline(j: JobView): string {
  if (!j.runs) return "Nothing has happened yet. Let the agent do some work.";
  if (j.failed) return "This job stays with the agent.";
  if (j.mode === "learning") return `Watching the agent. The first code comes after ${j.first_runs} runs.`;
  if (j.mode === "shadow") return "The code is written, but it does not act yet.";
  return `Code did ${j.by_code} of ${j.runs} tasks, ${j.wrong_by_code || "none"} of them wrong.`;
}

function JobPage({ job, busy, act }: { job: JobView; busy: boolean; act: (w: () => Promise<JobView>) => Promise<void> }) {
  const go = "min-h-12 px-5 text-base font-medium";
  return (
    <>
      <div className="mt-8 grid items-start gap-x-12 gap-y-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,380px)]">
        <div>
          <h1 className="max-w-[22ch] text-[clamp(32px,4.6vw,52px)] font-medium leading-[1.05] tracking-tight">{headline(job)}</h1>
          <div className="mt-6 flex flex-wrap gap-3">
            <button disabled={busy} onClick={() => act(() => api.run(job.name, 10))} className={`${go} bg-hot text-black`}>Do 10 tasks</button>
            <button disabled={busy} onClick={() => act(() => api.run(job.name, 50))} className={`${go} border border-ink`}>Do 50 tasks</button>
            {job.can_change && (
              <button disabled={busy} onClick={() => act(() => api.policy(job.name, !job.changed))} className={`${go} border border-ink`}>
                {job.changed ? "Change the policy back" : "Change the policy"}
              </button>
            )}
            <button disabled={busy} onClick={() => act(() => api.reset(job.name))} className={`${go} underline underline-offset-4`}>Start again</button>
          </div>
          <p aria-live="polite" className="mt-3 min-h-6 text-[15px] text-soft">{busy ? "Working…" : ""}</p>
        </div>
        <div className="text-[15px]">
          <h2 className="font-medium">What the agent was told{job.changed ? ", after the change" : ""}</h2>
          <p className="mt-1 whitespace-pre-line text-soft">{job.policy}</p>
          <p className="mt-2 text-soft">Distill never sees this text. It only sees what was looked up and what was done. In this demo a simulated clerk plays the agent and slips in about 5% of tasks.</p>
        </div>
      </div>

      {job.failed && (
        <p className="mt-6 max-w-[70ch] bg-panel p-5">No rule explains <b className="font-medium">{words(job.failed.replace(/:.*/, ""))}</b> in the past runs, so there is no code. Some work needs judgement, and Distill does not pretend otherwise.</p>
      )}
      {job.mode === "shadow" && <Shadow job={job} />}
      {job.scales.length > 0 && (
        <section className="mt-10 grid gap-x-12 gap-y-10 border-t border-line pt-8 lg:grid-cols-2">
          {job.scales.slice(0, 4).map((s, i) => <ScaleView key={i} scale={s} />)}
        </section>
      )}
      {job.code.length > 0 && <div className="mt-10"><CodeView job={job} /></div>}
      <History rows={job.rows} />
      {job.odd.length > 0 && (
        <section className="mt-12">
          <h2 className="text-2xl font-medium">Runs that do not fit</h2>
          <p className="mt-1 max-w-[70ch] text-soft">The code ignores {job.odd.length === 1 ? "this one" : `these ${job.odd.length}`}. It could be a mistake of the agent or a rare exception, so a person should look.</p>
          <div className="mt-4 grid gap-3 md:grid-cols-2 lg:grid-cols-3">
            {job.odd.slice(-6).map((o, i) => (
              <div key={i} className="bg-panel p-4">
                <h3 className="font-medium first-letter:uppercase">{words(o.why)}</h3>
                <Facts data={o.task} />
                {o.calls.map((c, k) => <div key={k} className="mt-2"><b className="font-medium">{words(c.tool)}</b><Facts data={c.args} /></div>)}
              </div>
            ))}
          </div>
        </section>
      )}
    </>
  );
}

function Shadow({ job }: { job: JobView }) {
  return (
    <section className="mt-8 border-t border-line pt-6">
      <h2 className="text-2xl font-medium">Shadow test</h2>
      <div className="mt-3 h-5 bg-panel" role="progressbar" aria-valuenow={Math.round(job.progress * 100)} aria-valuemin={0} aria-valuemax={100} aria-label="Shadow test">
        <div className="h-full bg-hot" style={{ width: `${job.progress * 100}%` }} />
      </div>
      <p className="mt-2 max-w-[70ch] text-soft">
        {job.checks} plans compared with what the agent did, {job.wrong_checks} wrong. The code goes live once there is 95% confidence that fewer than {job.limit * 100}% of its answers are wrong. Without mistakes that takes about 65 checks.
      </p>
    </section>
  );
}
