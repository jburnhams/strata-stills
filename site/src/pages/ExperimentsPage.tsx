import * as React from "react";
import { Input, Status, ToggleGroup, type Tone } from "strata-react";
import { EvidenceLinks } from "../components/EvidenceLinks";
import type { SiteBundle } from "../types";

function statusTone(status: string): Tone {
  const s = status.toLowerCase();
  if (s.includes("negative")) return "warning";
  if (s.includes("confirmed")) return "success";
  return "info";
}

export function ExperimentsPage({ bundle }: { bundle: SiteBundle }) {
  const { experiments, manifest } = bundle;
  const [domain, setDomain] = React.useState("all");
  const [query, setQuery] = React.useState("");

  const domains = React.useMemo(
    () => Array.from(new Set(experiments.entries.map((e) => e.domain))),
    [experiments.entries],
  );

  const filtered = React.useMemo(() => {
    const q = query.trim().toLowerCase();
    return experiments.entries.filter((e) => {
      if (domain !== "all" && e.domain !== domain) return false;
      if (!q) return true;
      return (
        e.question.toLowerCase().includes(q) ||
        e.outcome.toLowerCase().includes(q) ||
        e.decision.toLowerCase().includes(q) ||
        e.approaches.some((a) => a.toLowerCase().includes(q))
      );
    });
  }, [experiments.entries, domain, query]);

  return (
    <div className="space-y-6">
      <header className="max-w-3xl space-y-2">
        <h1 className="type-title text-foreground">Experiments and decisions</h1>
        <p className="type-body-sm text-muted-foreground">
          Curated index of the experiments that changed (or deliberately did not change) strata-stills. Each entry links
          to its source record in <code className="font-mono">docs/</code>.
        </p>
      </header>

      <div className="flex flex-wrap items-center justify-between gap-3 rounded-surface border border-border bg-card p-3">
        <ToggleGroup
          label="Filter by domain"
          value={domain}
          onChange={setDomain}
          options={[
            { value: "all", label: `All (${experiments.entries.length})` },
            ...domains.map((d) => ({ value: d, label: d })),
          ]}
        />
        <div className="w-full sm:w-64">
          <Input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search experiments…"
            aria-label="Search experiments"
          />
        </div>
      </div>

      <div className="space-y-3">
        {filtered.length === 0 ? (
          <div className="rounded-surface border border-border bg-card p-8 text-center type-body-sm text-muted-foreground">
            No experiments match this filter.
          </div>
        ) : (
          filtered.map((exp) => (
            <article key={exp.id} className="rounded-surface border border-border bg-card p-4 space-y-2.5">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2 font-mono type-caption text-muted-foreground">
                    <span>{exp.date}</span>
                    <span>·</span>
                    <span>{exp.domain}</span>
                    <Status tone={statusTone(exp.status)}>{exp.status}</Status>
                  </div>
                  <h2 className="type-label text-foreground">{exp.question}</h2>
                </div>
                <EvidenceLinks refs={exp.evidence_refs} evidence={manifest.evidence} />
              </div>

              <div className="grid gap-3 border-t border-border/70 pt-2.5 md:grid-cols-3 type-caption">
                <div>
                  <div className="font-medium text-foreground">Compared</div>
                  <ul className="mt-1 list-disc space-y-0.5 pl-4 text-muted-foreground">
                    {exp.approaches.map((a) => (
                      <li key={a}>{a}</li>
                    ))}
                  </ul>
                </div>
                <div>
                  <div className="font-medium text-foreground">Outcome</div>
                  <p className="mt-1 text-muted-foreground">{exp.outcome}</p>
                </div>
                <div className="space-y-1.5">
                  <div>
                    <div className="font-medium text-foreground">Decision</div>
                    <p className="mt-0.5 text-foreground">{exp.decision}</p>
                  </div>
                  <div>
                    <div className="font-medium text-muted-foreground">Limitation</div>
                    <p className="mt-0.5 text-muted-foreground">{exp.limitation}</p>
                  </div>
                </div>
              </div>
            </article>
          ))
        )}
      </div>
    </div>
  );
}
