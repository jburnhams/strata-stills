import * as React from "react";
import { Button, ForestPlot, Metric, MetricStrip, PairVote, PipelineDiagram, type CompareMode, type PairAnswer } from "strata-react";
import { EvidenceLinks } from "../components/EvidenceLinks";
import { PreferenceMatrix } from "../components/PreferenceMatrixLocal";
import { assetUrl } from "../data";
import type { SiteBundle } from "../types";

export function ArenaPage({ bundle }: { bundle: SiteBundle }) {
  const { arena, manifest } = bundle;

  // Interactive blind demo state (strictly local to the visitor's browser)
  const [demoIndex, setDemoIndex] = React.useState(0);
  const [compareMode, setCompareMode] = React.useState<CompareMode>("side");
  const [demoReveal, setDemoReveal] = React.useState<{
    choice: string;
    aLabel: string;
    bLabel: string;
    caption: string;
  } | null>(null);
  const [showDemo, setShowDemo] = React.useState(true);

  const activeDemo = arena.demo_pairs[demoIndex];

  const handleDemoAnswer = (ans: PairAnswer) => {
    if (!activeDemo) return;
    let choiceText = "Skipped";
    if (ans.answer === "a") choiceText = `You chose Left (${activeDemo.a.label})`;
    else if (ans.answer === "b") choiceText = `You chose Right (${activeDemo.b.label})`;
    else if (ans.answer === "tie") choiceText = "You marked About the same";

    setDemoReveal({
      choice: choiceText,
      aLabel: activeDemo.a.label,
      bLabel: activeDemo.b.label,
      caption: activeDemo.caption,
    });
    setDemoIndex((i) => (i + 1) % arena.demo_pairs.length);
  };

  // Build ForestPlot rows from real Bradley-Terry ratings + bootstrap 95% CIs
  const forestRows = arena.ratings.map((r) => ({
    id: r.id,
    label: r.retired ? `${r.label} (retired)` : r.label,
    subtitle: `${r.votes} pairwise comparisons`,
    estimate: Number((r.rating - 1500).toFixed(1)),
    low: Number((r.ci_low - 1500).toFixed(1)),
    high: Number((r.ci_high - 1500).toFixed(1)),
    n: r.votes,
    verdict: r.retired
      ? { label: "Retired", tone: "neutral" as const }
      : r.ci_low > 1500
        ? { label: "Above 1500", tone: "success" as const }
        : r.ci_high < 1500
          ? { label: "Below 1500", tone: "danger" as const }
          : { label: "Inconclusive", tone: "neutral" as const },
  }));

  const matrixCandidates = arena.ratings.map((r) => ({
    id: r.id,
    label: r.id === "lightroom" ? "Lightroom" : r.id === "neutral" ? "Neutral" : r.id === "camera" ? "Camera" : r.id,
    retired: r.retired,
  }));

  const versionSteps = [
    {
      id: "v-cast",
      label: "Vote cast on Render A v1 vs B v1",
      subtitle: "Stored with output hashes A1, B1",
      detail: "Votes are never deleted; each vote records the exact rendered output hashes shown to the photographer.",
    },
    {
      id: "v-recompute",
      label: "Pipeline changes → Render A v2 (hash A2)",
      subtitle: `${arena.version_policy.resolution_px} px CIELAB comparison`,
      detail: `Compares A2 against A1 at ${arena.version_policy.resolution_px} px, counting pixels with ΔE > ${arena.version_policy.cielab_delta_e_threshold}.`,
    },
    {
      id: "v-branch",
      groupLabel: "Retention decision",
      parallel: [
        {
          id: "v-keep",
          label: `≤ ${arena.version_policy.max_changed_pixel_pct}% pixels changed`,
          subtitle: "Vote retained",
          status: { label: "Current", tone: "success" as const },
          metrics: [{ label: "votes", value: String(arena.current_revision_votes) }],
        },
        {
          id: "v-sup",
          label: `> ${arena.version_policy.max_changed_pixel_pct}% pixels changed`,
          subtitle: "Vote superseded, kept in history",
          status: { label: "Superseded", tone: "warning" as const },
          metrics: [{ label: "votes", value: String(arena.superseded_votes) }],
        },
      ],
    },
  ];

  return (
    <div className="space-y-10">
      <header className="max-w-3xl space-y-2">
        <h1 className="type-title text-foreground">Preference evaluation (Arena)</h1>
        <p className="type-body-sm text-muted-foreground">
          Automatic colour metrics do not always agree with what a photographer prefers. The arena presents blinded pairs
          of renders, tracks votes against output hashes, and fits Bradley–Terry ratings with a side-bias term. Votes are never deleted. Votes cast since 2026-11-11 record the exact
          rendered output hashes shown to the photographer.{" "}
          <EvidenceLinks refs={arena.evidence_refs} evidence={manifest.evidence} />
        </p>
      </header>

      {/* Mode 1: Interactive blind demo */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="type-heading text-foreground">Try a blind pair</h2>
            <p className="type-caption text-muted-foreground">
              Local browser demonstration on {arena.demo_pairs.length} approved public photos. Your choice is never sent
              anywhere and does not alter the recorded study below.
            </p>
          </div>
          <Button variant="ghost" size="sm" onPress={() => setShowDemo((v) => !v)}>
            {showDemo ? "Hide demo and jump to results" : "Show blind demo"}
          </Button>
        </div>

        {showDemo && activeDemo && (
          <div className="rounded-surface border border-border bg-card p-3 sm:p-4">
            <div className="photo-stage rounded-control p-2">
              <PairVote
                blind
                missing="Image unavailable"
                mode={compareMode}
                onModeChange={setCompareMode}
                pending={false}
                progress={`Demo pair ${demoIndex + 1} of ${arena.demo_pairs.length} · labels revealed only after you choose`}
                pair={{
                  status: "ready",
                  data: {
                    label: `Blind demo pair ${demoIndex + 1} of ${arena.demo_pairs.length}`,
                    a: {
                      id: "left",
                      label: "Left",
                      media: { kind: "image", src: assetUrl(activeDemo.a.src), alt: "Left candidate" },
                    },
                    b: {
                      id: "right",
                      label: "Right",
                      media: { kind: "image", src: assetUrl(activeDemo.b.src), alt: "Right candidate" },
                    },
                  },
                }}
                skeleton={<div className="h-64" />}
                empty={<div className="p-6 text-center type-body-sm text-muted-foreground">No demo pairs.</div>}
                onAnswer={handleDemoAnswer}
                last={
                  demoReveal
                    ? {
                        text: demoReveal.choice,
                        onUndo: () => {
                          setDemoReveal(null);
                          setDemoIndex((i) => (i - 1 + arena.demo_pairs.length) % arena.demo_pairs.length);
                        },
                        reveal: (
                          <span className="type-caption text-muted-foreground">
                            {demoReveal.caption} — Left was <strong className="text-foreground">{demoReveal.aLabel}</strong>,
                            Right was <strong className="text-foreground">{demoReveal.bLabel}</strong>.
                          </span>
                        ),
                      }
                    : undefined
                }
              />
            </div>
          </div>
        )}
      </section>

      {/* Mode 2: Recorded study results */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="type-heading text-foreground">Recorded arena snapshot ({arena.snapshot_date})</h2>
          <EvidenceLinks refs={arena.evidence_refs} evidence={manifest.evidence} />
        </div>

        <MetricStrip label="Arena snapshot summary">
          <Metric label="Total recorded votes" value={arena.total_votes.toLocaleString()} note={`${arena.distinct_images_voted} distinct photos`} />
          <Metric
            label="Current-revision votes"
            value={arena.current_revision_votes.toLocaleString()}
            note={`${arena.superseded_votes} superseded after pipeline updates`}
          />
          <Metric
            label="Side-bias odds"
            value={arena.side_advantage_odds ? `${arena.side_advantage_odds.toFixed(2)}×` : "—"}
            note="Left-over-right preference factor [E6]"
          />
          <Metric label="Photographers" value={String(arena.photographer_count)} note="Single-photographer preference study" />
        </MetricStrip>

        <ForestPlot
          label="Bradley–Terry ratings relative to 1500 baseline (all 1,010 recorded votes)"
          note={arena.sampling_note}
          formatValue={(v) => `${v > 0 ? "+" : ""}${Math.round(v)} pts`}
          rows={forestRows}
        />

        <PreferenceMatrix
          label="Head-to-head pairwise matrix (all 1,010 recorded votes)"
          note="Each cell shows row decisive win share and win–loss (· ties) counts. Uncompared pairs show — (never 0% loss). Click any cell to inspect its opposing bar."
          candidates={matrixCandidates}
          pairs={arena.pairs}
        />
      </section>

      {/* Version-aware judgment retention */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="type-heading text-foreground">Version-aware vote retention</h2>
          <EvidenceLinks refs={["E6"]} evidence={manifest.evidence} />
        </div>
        <PipelineDiagram
          label="How votes track output revisions"
          steps={versionSteps}
          note={arena.version_policy.note}
        />
      </section>
    </div>
  );
}
