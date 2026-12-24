import * as React from "react";
import { Link } from "react-router";
import { PipelineDiagram, ScatterFrontier, Status, ToggleGroup, type PipelineStage, type PipelineStep, type Tone } from "strata-react";
import { EvidenceLinks } from "../components/EvidenceLinks";
import { assetUrl } from "../data";
import type { SiteBundle } from "../types";

const OUTCOME_BADGE: Record<"improved" | "neutral" | "negative", { label: string; tone: Tone }> = {
  improved: { label: "Improved", tone: "success" },
  neutral: { label: "No gain", tone: "neutral" },
  negative: { label: "Negative", tone: "warning" },
};

export function LearningPage({ bundle }: { bundle: SiteBundle }) {
  const { learning, gallery, manifest } = bundle;
  const { dataset_profile: dp, held_out_evaluation: evalData, ablations } = learning;

  const [archMode, setArchMode] = React.useState<"hybrid" | "neural">("hybrid");
  const [selectedStage, setSelectedStage] = React.useState<PipelineStage | null>(null);
  const [metricKey, setMetricKey] = React.useState<"abs_lightness_diff" | "colour_distance">("abs_lightness_diff");

  const splitSteps: PipelineStep[] = [
    {
      id: "raw-lr",
      groupLabel: "Archive inputs",
      parallel: [
        { id: "raws", label: "RAW archive", subtitle: "ARW / CR2 / DNG", metrics: [{ label: "indexed", value: dp.archive_total_indexed.toLocaleString() }] },
        { id: "lr", label: "Lightroom exports", subtitle: "Reference finals + metadata" },
      ],
      edgeLabel: "match & dedupe",
    },
    {
      id: "paired",
      label: "Paired dataset",
      subtitle: "Shoot-grouped",
      metrics: [
        { label: "RAWs", value: dp.paired_raw_lightroom_count.toLocaleString() },
        { label: "shoots", value: dp.shoot_count.toLocaleString() },
      ],
      detail: "Grouped by shoot so consecutive frames never cross between train and test.",
    },
    {
      id: "split",
      groupLabel: "Shoot-separated split",
      parallel: [
        { id: "train", label: "Training shoots", subtitle: "Fit look models", detail: "Eligible count depends on per-experiment preprocessing." },
        {
          id: "heldout",
          label: "Held-out shoots",
          subtitle: "2026-11-08–09 eval",
          metrics: [{ label: "n", value: dp.held_out_eval_count.toLocaleString() }],
          detail: "Evaluated at 128 px on neutral renders against Lightroom finals.",
        },
      ],
    },
  ];

  const archSteps: PipelineStep[] =
    archMode === "hybrid"
      ? [
          { id: "a-raw", label: "RAW file", subtitle: "Sensor linear data" },
          { id: "a-neu", label: "Neutral RAW develop", subtitle: "Deterministic baseline" },
          {
            id: "a-feat",
            label: "Image statistics + EXIF",
            subtitle: "Histograms, luminance, ISO, lens",
            detail: "Tabular features extracted from the neutral render (matching inference time).",
          },
          {
            id: "a-model",
            label: "XGBoost look model",
            subtitle: "Tabular gradient boosting",
            metrics: [{ label: "|ΔL*|", value: "6.65" }],
          },
          { id: "a-tx", label: "Constrained transform", subtitle: "Tone curve + colour LUT", detail: "Smooth, bounded per-channel tone and colour adjustments." },
        ]
      : [
          { id: "n-raw", label: "RAW file", subtitle: "Sensor linear data" },
          { id: "n-neu", label: "Neutral RAW develop", subtitle: "Deterministic baseline" },
          {
            id: "n-feat",
            groupLabel: "Visual + tabular inputs",
            parallel: [
              { id: "n-cnn", label: "ResNet-18 backbone", subtitle: "Neutral thumbnail pixels" },
              { id: "n-tab", label: "Image & EXIF features", subtitle: "Luminance, colour stats, metadata" },
            ],
          },
          {
            id: "n-model",
            label: "Joint neural predictor",
            subtitle: "End-to-end parameter head",
            metrics: [{ label: "|ΔL*|", value: "6.02" }],
          },
          { id: "n-tx", label: "Constrained transform", subtitle: "Tone curve + colour LUT", detail: "Same differentiable transform family; Lightroom final used only for supervision." },
        ];

  const failures = gallery.items.filter((i) => i.outcome !== "improvement");
  const maxCam = Math.max(...dp.cameras.map((c) => c.count), 1);
  const maxIso = Math.max(...dp.iso_buckets.map((b) => b.count), 1);
  const maxMetric = Math.max(...evalData.candidates.map((c) => c[metricKey]), 1);

  return (
    <div className="space-y-10">
      <header className="max-w-3xl space-y-2">
        <h1 className="type-title text-foreground">Learning the look</h1>
        <p className="type-body-sm text-muted-foreground">
          Rather than predicting Lightroom's internal slider values, each model is trained to predict a constrained
          image transform, applied to the neutral RAW render, that moves it toward the photographer's finished edit.
          The Lightroom final is never an input at runtime; it is only used for training and held-out scoring.{" "}
          <EvidenceLinks refs={["E2", "E3"]} evidence={manifest.evidence} />
        </p>
      </header>

      {/* A. Dataset & shoot split */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="type-heading text-foreground">Dataset and shoot-separated split</h2>
          <EvidenceLinks refs={dp.evidence_refs} evidence={manifest.evidence} />
        </div>
        <PipelineDiagram
          label="RAW/Lightroom pairing and shoot-separated evaluation flow"
          steps={splitSteps}
          note={dp.split_note}
          selectedId={selectedStage?.id ?? null}
          onSelect={setSelectedStage}
        />

        <div className="grid gap-4 md:grid-cols-2">
          <div className="rounded-surface border border-border bg-card p-4 space-y-3">
            <h3 className="type-label text-foreground">Archive by camera ({dp.archive_total_indexed.toLocaleString()} indexed)</h3>
            <div className="space-y-2">
              {dp.cameras.slice(0, 5).map((cam) => (
                <div key={cam.label} className="space-y-1">
                  <div className="flex justify-between type-caption">
                    <span className="text-foreground">{cam.label}</span>
                    <span className="font-mono tabular-nums text-muted-foreground">{cam.count.toLocaleString()}</span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-surface-sunken">
                    <div className="h-full rounded-full bg-primary" style={{ width: `${(cam.count / maxCam) * 100}%` }} />
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="rounded-surface border border-border bg-card p-4 space-y-3">
            <h3 className="type-label text-foreground">Archive by ISO bucket</h3>
            <div className="space-y-2">
              {dp.iso_buckets.map((b) => (
                <div key={b.label} className="space-y-1">
                  <div className="flex justify-between type-caption">
                    <span className="text-foreground">{b.label}</span>
                    <span className="font-mono tabular-nums text-muted-foreground">{b.count.toLocaleString()}</span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-surface-sunken">
                    <div className="h-full rounded-full bg-primary/80" style={{ width: `${(b.count / maxIso) * 100}%` }} />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* B. Model architecture */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="type-heading text-foreground">Model architecture</h2>
          <ToggleGroup
            label="Architecture variant"
            value={archMode}
            onChange={(v) => setArchMode(v as "hybrid" | "neural")}
            options={[
              { value: "hybrid", label: "XGBoost + features" },
              { value: "neural", label: "ResNet-18 + features" },
            ]}
          />
        </div>
        <PipelineDiagram
          label={`Look prediction architecture (${archMode})`}
          steps={archSteps}
          note="The Lightroom final is never a runtime input; it is used only for training and held-out scoring."
        />
      </section>

      {/* C. Held-out evaluation explorer */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="type-heading text-foreground">Held-out evaluation</h2>
            <p className="type-caption text-muted-foreground">
              {evalData.cohort.n_images.toLocaleString()} held-out photographs · {evalData.cohort.evaluation_resolution_px} px · logged
              historical aggregate <EvidenceLinks refs={evalData.evidence_refs} evidence={manifest.evidence} />
            </p>
          </div>
          <ToggleGroup
            label="Error metric"
            value={metricKey}
            onChange={(v) => setMetricKey(v as "abs_lightness_diff" | "colour_distance")}
            options={[
              { value: "abs_lightness_diff", label: "Lightness |ΔL*| ↓" },
              { value: "colour_distance", label: "Colour distance ↓" },
            ]}
          />
        </div>

        <div className="grid gap-6 lg:grid-cols-2">
          <div className="rounded-surface border border-border bg-card p-4 space-y-3">
            <h3 className="type-label text-foreground">
              {metricKey === "abs_lightness_diff" ? "Mean absolute lightness difference (L*, lower is better)" : "Reported colour distance (lower is better)"}
            </h3>
            <div className="space-y-2.5">
              {evalData.candidates.map((c) => (
                <div key={c.id} className="space-y-1">
                  <div className="flex items-baseline justify-between gap-2 type-caption">
                    <span className={c.is_oracle ? "italic text-muted-foreground" : "text-foreground"}>
                      {c.label}
                      {c.is_oracle && " (upper bound)"}
                    </span>
                    <span className="font-mono tabular-nums text-foreground">{c[metricKey].toFixed(2)}</span>
                  </div>
                  <div className="h-2.5 w-full overflow-hidden rounded-full bg-surface-sunken">
                    <div
                      className={`h-full rounded-full ${c.is_oracle ? "bg-muted-foreground/50" : "bg-primary"}`}
                      style={{ width: `${(c[metricKey] / maxMetric) * 100}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
            <p className="border-t border-border pt-2.5 type-caption text-muted-foreground">{evalData.caveat}</p>
          </div>

          <ScatterFrontier
            label="Lightness vs colour error (2,829 held-out photos, 128 px)"
            xAxis={{ id: "abs_lightness_diff", label: "Mean |ΔL*| (lower is better)", direction: "lower", format: (v) => v.toFixed(2) }}
            yAxis={{ id: "colour_distance", label: "Colour distance (lower is better)", direction: "lower", format: (v) => v.toFixed(2) }}
            points={evalData.candidates.map((c) => ({
              id: c.id,
              label: c.label,
              group: c.category,
              values: { abs_lightness_diff: c.abs_lightness_diff, colour_distance: c.colour_distance },
            }))}
          />
        </div>
      </section>

      {/* D. Ablation and negative results */}
      <section className="space-y-3">
        <h2 className="type-heading text-foreground">Ablations and negative results</h2>
        <p className="type-caption text-muted-foreground">
          Each row is a separate contrast with its own denominator and metric; do not collapse them into one leaderboard.
        </p>
        <div className="overflow-x-auto rounded-surface border border-border bg-card">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-border bg-surface-sunken type-caption text-muted-foreground">
                <th scope="col" className="px-3 py-2 font-medium">Question</th>
                <th scope="col" className="px-3 py-2 font-medium">Observed result &amp; scope</th>
                <th scope="col" className="px-3 py-2 font-medium">Outcome</th>
                <th scope="col" className="px-3 py-2 font-medium">Decision</th>
                <th scope="col" className="px-3 py-2 font-medium">Ref</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border type-body-sm">
              {ablations.map((row) => (
                <tr key={row.id}>
                  <td className="px-3 py-2.5 font-medium text-foreground">{row.question}</td>
                  <td className="px-3 py-2.5 text-muted-foreground">
                    <div className="text-foreground">{row.observed}</div>
                    <div className="type-caption text-muted-foreground">{row.scope}</div>
                  </td>
                  <td className="whitespace-nowrap px-3 py-2.5">
                    <Status tone={OUTCOME_BADGE[row.outcome].tone}>{OUTCOME_BADGE[row.outcome].label}</Status>
                  </td>
                  <td className="px-3 py-2.5 text-muted-foreground">{row.decision}</td>
                  <td className="whitespace-nowrap px-3 py-2.5">
                    <EvidenceLinks refs={row.evidence_refs} evidence={manifest.evidence} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* E. Failure cases */}
      <section className="space-y-3">
        <div className="flex items-baseline justify-between gap-2">
          <h2 className="type-heading text-foreground">Where the learned look falls short</h2>
          <Link to="/gallery?outcome=failures" className="type-caption font-medium text-primary hover:underline">
            Inspect in gallery →
          </Link>
        </div>
        <div className="grid gap-4 md:grid-cols-3">
          {failures.map((item) => (
            <Link
              key={item.id}
              to={`/gallery?photo=${item.id}`}
              className="group overflow-hidden rounded-surface border border-border bg-card transition-state hover:border-primary/60"
            >
              <div className="photo-stage aspect-[4/3] overflow-hidden">
                <img
                  src={assetUrl(item.thumb_asset)}
                  alt={item.title}
                  loading="lazy"
                  className="h-full w-full object-cover"
                />
              </div>
              <div className="space-y-1 p-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="type-label text-foreground">{item.title}</span>
                  <Status tone={item.outcome === "failure" ? "danger" : "warning"}>
                    {item.outcome === "failure" ? "Failure" : "Non-improvement"}
                  </Status>
                </div>
                <p className="type-caption text-muted-foreground">{item.observation}</p>
              </div>
            </Link>
          ))}
        </div>
      </section>
    </div>
  );
}
