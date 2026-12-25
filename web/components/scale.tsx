"use client";

import { plain, show, words, type Scale } from "@/lib/api";

/** One limit on a ruler: past runs on both sides, and the gap in which the limit could be anywhere. */
export function ScaleView({ scale }: { scale: Scale }) {
  const values = scale.points.map((p) => p.value);
  const lo = Math.min(...values), hi = Math.max(...values), pad = (hi - lo) * 0.04 || 1;
  const at = (v: number) => ((v - lo + pad) / (hi - lo + 2 * pad)) * 100;
  const upper = scale.op.startsWith(">") ? scale.yes : scale.no;
  const lower = scale.op.startsWith(">") ? scale.no : scale.yes;
  const left = at(scale.low), right = at(scale.high);
  return (
    <figure className="m-0">
      <figcaption className="text-lg font-medium first-letter:uppercase">{plain(scale.fact)}</figcaption>
      <div className="relative mt-3 h-36" role="img"
        aria-label={`Past runs go from ${show(lo)} to ${show(hi)}. The code uses ${show(scale.limit)}. Between ${show(scale.low)} and ${show(scale.high)} it may ask.`}>
        <div className="absolute inset-y-0 bg-hot-wash" style={{ left: `${left}%`, width: `${Math.max(right - left, 0.6)}%` }} />
        {scale.points.map((p, i) => (
          <i key={i} className={`absolute w-[3px] -translate-x-1/2 ${p.value > scale.limit || (p.value === scale.limit && scale.op.startsWith(">")) ? "bg-ink" : "bg-mark opacity-70"}`}
            style={{ left: `${at(p.value)}%`, top: 34 + ((i * 7) % 5) * 5, height: 34 }} />
        ))}
        <div className="absolute inset-x-0 top-[96px] h-px bg-ink" />
        <div className="absolute top-0 h-[104px] w-[3px] -translate-x-1/2 bg-hot" style={{ left: `${at(scale.limit)}%` }} />
        <span className={`absolute top-0 whitespace-nowrap px-2 text-xl font-semibold text-hot-ink ${at(scale.limit) > 70 ? "-translate-x-full" : ""}`}
          style={{ left: `${at(scale.limit)}%` }}>{show(scale.limit)}</span>
        <span className="absolute left-0 top-[106px] text-sm text-soft">{show(lo)}{lower && <> · {words(lower)}</>}</span>
        <span className="absolute right-0 top-[106px] text-right text-sm text-soft">{upper && <>{words(upper)} · </>}{show(hi)}</span>
      </div>
      <p className="mt-1 max-w-[62ch] text-[15px] text-soft">
        No past run fell between {show(scale.low)} and {show(scale.high)}. The code uses {show(scale.limit)}, the roundest
        limit that fits, and hands over cases where other likely limits would decide differently.
      </p>
    </figure>
  );
}
