import type { Metadata } from "next";
import data from "@/lib/results.json";

export const metadata: Metadata = { title: "Test results · Distill" };

const pct = (x: number, d = 0) => `${(x * 100).toFixed(d)}%`;
const num = (x: number) => x.toLocaleString("en-IN");

function Split({ parts, label }: { parts: [number, string][]; label: string }) {
  const total = parts.reduce((s, [n]) => s + n, 0);
  return (
    <div role="img" aria-label={label} className="flex h-5 w-full gap-[2px]">
      {parts.map(([n, c], i) => n > 0 && <span key={i} className={c} style={{ width: `${(n / total) * 100}%` }} />)}
    </div>
  );
}

export default function Results() {
  const { agent, prose, life, first_try: first } = data;
  const t = life.total;
  const ruled = agent.filter((a) => a.job !== "complaints");
  return (
    <main className="mx-auto max-w-[1240px] px-4 pb-20 sm:px-8">
      <h1 className="mt-8 max-w-[24ch] text-[clamp(32px,4.6vw,52px)] font-medium leading-[1.05] tracking-tight">
        Live code was wrong in {t.early_wrong} of {num(t.early)} tasks, before the policy changed
      </h1>
      <p className="mt-4 max-w-[70ch] text-lg text-soft">
        After the change it was wrong in {num(t.late_wrong)} of {num(t.late)}. This test used a simulated clerk. The one with a real language model is smaller and comes second.
      </p>

      <section className="mt-12">
        <h2 className="text-2xl font-medium">Sixty working lives, with a change half way</h2>
        <p className="mt-1 max-w-[70ch] text-soft">
          Each of 12 jobs was run five times for 600 tasks. The clerk slips in 5% of tasks, and the policy changes after task 300. There were {t.false_alarms === 0 ? "no" : t.false_alarms} false alarms.
        </p>
        <div className="mt-5 overflow-x-auto">
          <table className="w-full min-w-[720px] border-collapse text-left text-[15px]">
            <thead><tr className="border-b border-ink align-bottom">
              {["Job", "Goes live after", "Then done by code", "Wrong before the change", "Wrong after the change", "Alarm after"].map((h) => <th key={h} className="py-2 pr-4 font-medium">{h}</th>)}
            </tr></thead>
            <tbody>
              {life.jobs.map((j) => (
                <tr key={j.job} className="border-b border-line">
                  <td className="py-2 pr-4">{j.title}{j.unseen && " *"}</td>
                  <td className="pr-4">{j.live_from === null ? "never" : `${j.live_from} tasks`}{j.went_live < j.lives && ` (${j.went_live} of ${j.lives})`}</td>
                  <td className="pr-4">{pct(j.share)}</td>
                  <td className="pr-4">{j.wrong_before}</td>
                  <td className="pr-4">{j.wrong_after.reduce((a, b) => a + b, 0)}</td>
                  <td>{j.alarm_after === null ? "never" : `${Math.round(j.alarm_after)} tasks`}{j.alarms < j.went_live && ` (${j.alarms} of ${j.went_live})`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 max-w-[70ch] text-[15px] text-soft">
          * Written before the compiler was finished and tried only after it was frozen. A change that affects few tasks is found late or not at all within 300 tasks. When a refund window shrinks from 30 to 14 days, most refunds stay the same.
        </p>
      </section>

      <section className="mt-14">
        <h2 className="text-2xl font-medium">Learning from a real agent</h2>
        <p className="mt-1 max-w-[70ch] text-soft">
          gpt-oss-20b did each job {ruled[0]?.runs} times on a four-core processor without a graphics card. Distill wrote code from those runs, and so did the same model, with up to three tries. Both were then tested on 200 new tasks per job. The third bar acts only when the two programs want the same thing, and asks otherwise.
        </p>
        <p className="mt-3 flex flex-wrap gap-x-6 text-[15px]">
          <span><i className="mr-2 inline-block size-3 bg-mark" />right</span><span><i className="mr-2 inline-block size-3 border border-mark bg-panel" />asks the agent, or gives up</span><span><i className="mr-2 inline-block size-3 bg-hot" />wrong</span>
        </p>
        <div className="mt-4 grid gap-x-10 gap-y-5 lg:grid-cols-2">
          {agent.map((a) => (
            <div key={a.job} className="grid grid-cols-[84px_minmax(0,1fr)] items-center gap-x-3 gap-y-1 border-t border-line pt-3 text-[15px]">
              <h3 className="col-span-2 font-medium">{a.title}{a.unseen && " *"} <span className="font-normal text-soft">agent {a.agent_right} of {a.runs} right</span></h3>
              <span className="text-soft">Distill</span>
              {"failed" in a && a.failed ? <span>no code: cannot explain “{String(a.failed).replaceAll("_", " ")}”</span> : (
                <Split label={`${a.right} right, ${a.asked} asked, ${a.wrong} wrong`} parts={[[a.right ?? 0, "bg-mark"], [a.asked ?? 0, "border border-mark bg-panel"], [a.wrong ?? 0, "bg-hot"]]} />
              )}
              <span className="text-soft">Model</span>
              {a.model ? <Split label={`${a.model.right} right, ${a.model.gave_up} gave up, ${a.model.wrong} wrong`} parts={[[a.model.right ?? 0, "bg-mark"], [a.model.gave_up ?? 0, "border border-mark bg-panel"], [a.model.wrong ?? 0, "bg-hot"]]} /> : <span>no working code</span>}
              {a.both && a.both.asked < 200 && <>
                <span className="text-soft">Both agree</span>
                <Split label={`${a.both.right} right, ${a.both.asked} asked, ${a.both.wrong} wrong`} parts={[[a.both.right, "bg-mark"], [a.both.asked, "border border-mark bg-panel"], [a.both.wrong, "bg-hot"]]} />
              </>}
            </div>
          ))}
        </div>
      </section>

      <section className="mt-14">
        <h2 className="text-2xl font-medium">Asking removes a third to a half of the mistakes on public examples</h2>
        <p className="mt-1 max-w-[70ch] text-soft">
          Microsoft&rsquo;s PROSE benchmark has text tasks such as &ldquo;Hone Albert&rdquo; to &ldquo;Al&rdquo;. Every second task was used to choose settings, and these are the others. Distill sees a few examples and answers the rest.
        </p>
        <div className="mt-5 grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
          {prose.map((p) => (
            <div key={p.examples}>
              <h3 className="font-medium">{p.examples} {p.examples === 1 ? "example" : "examples"}</h3>
              {[["Always answers", p.always, "bg-mark"], ["Asks when unsure", p.asking, "bg-hot"]].map(([label, s, colour]) => {
                const v = s as { answered: number; wrong: number };
                return (
                  <div key={label as string} className="mt-3 text-[15px]">
                    <div className="flex justify-between gap-2"><span>{label as string}</span><b className="font-medium">{pct(v.wrong)} wrong</b></div>
                    <div className="mt-1 h-3 bg-panel"><div className={`h-full ${colour}`} style={{ width: pct(v.wrong) }} /></div>
                    <span className="text-soft">answers {pct(v.answered)}</span>
                  </div>
                );
              })}
            </div>
          ))}
        </div>
        <p className="mt-4 max-w-[70ch] text-[15px] text-soft">
          Many of these tasks need rules that Distill does not have, such as rounding to the nearest quarter hour. When the real rule is missing, the others can agree on a wrong answer. New code has to pass a shadow test for that reason.
        </p>
      </section>

      <section className="mt-14">
        <h2 className="text-2xl font-medium">First try on jobs it was not built with</h2>
        <p className="mt-1 max-w-[70ch] text-soft">
          Four jobs marked * were compiled once, straight after the compiler was frozen, from 20 runs each and with two sets of runs. Distill found code in {first.tries - first.no_code} of {first.tries} tries. That code answered {num(first.answered)} of {num(first.asked)} new tasks and {first.wrong === 0 ? "none of the answers was wrong" : `${first.wrong} were wrong`}. Two fixes were made afterwards, so the later tables are not a first try.
        </p>
      </section>
    </main>
  );
}
