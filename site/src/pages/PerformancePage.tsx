import { Metric, MetricStrip, Status } from "strata-react";
import { EvidenceLinks } from "../components/EvidenceLinks";
import type { SiteBundle } from "../types";

export function PerformancePage({ bundle }: { bundle: SiteBundle }) {
  const { performance, manifest } = bundle;
  const maxSec = Math.max(...performance.runs.map((r) => r.seconds), 1);

  return (
    <div className="space-y-8">
      <header className="max-w-3xl space-y-2">
        <h1 className="type-title text-foreground">Performance</h1>
        <p className="type-body-sm text-muted-foreground">
          {performance.workload} on {performance.hardware}.{" "}
          <EvidenceLinks refs={performance.evidence_refs} evidence={manifest.evidence} />
        </p>
      </header>

      <MetricStrip label="48 MP profiling timings">
        <Metric label="Original CPU" value="110 s" note="Before profiling [E10]" />
        <Metric label="Optimised CPU" value="94.5 s" note="Same settings, less repeated work" />
        <Metric label="RTX 3060 GPU (cold)" value="14.4 s" note="6.6× vs optimised CPU · 7.6× vs original" />
        <Metric label="RTX 3060 GPU (cached)" value="10.0 s" note="Reuses detail stage (different workload)" />
      </MetricStrip>

      <section className="rounded-surface border border-border bg-card p-4 space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="type-heading text-foreground">End-to-end 48 MP elapsed time</h2>
          <span className="font-mono type-caption text-muted-foreground">Lower is faster · RTX 3060 (12 GB)</span>
        </div>

        <div className="space-y-3">
          {performance.runs.map((run) => (
            <div key={run.id} className="space-y-1">
              <div className="flex flex-wrap items-baseline justify-between gap-2 type-caption">
                <div className="flex items-center gap-2">
                  <span className="font-medium text-foreground">{run.label}</span>
                  {run.is_cached && <Status tone="info">Cached workload</Status>}
                </div>
                <span className="font-mono tabular-nums text-foreground">
                  {run.seconds.toFixed(1)} s{" "}
                  <span className="text-muted-foreground">({run.speedup_vs_original.toFixed(2)}× vs original)</span>
                </span>
              </div>
              <div className="h-3 w-full overflow-hidden rounded-full bg-surface-sunken">
                <div
                  className={`h-full rounded-full ${run.is_cached ? "bg-primary/65" : "bg-primary"}`}
                  style={{ width: `${(run.seconds / maxSec) * 100}%` }}
                />
              </div>
              <p className="type-caption text-muted-foreground">{run.workload_note}</p>
            </div>
          ))}
        </div>

        <p className="border-t border-border pt-3 type-caption text-muted-foreground">{performance.caveat}</p>
      </section>

      <section className="grid gap-4 md:grid-cols-3">
        {performance.engineering_notes.map((n) => (
          <article key={n.title} className="rounded-surface border border-border bg-card p-4 space-y-1.5">
            <h3 className="type-label text-foreground">{n.title}</h3>
            <p className="type-caption text-muted-foreground">{n.detail}</p>
          </article>
        ))}
      </section>
    </div>
  );
}
