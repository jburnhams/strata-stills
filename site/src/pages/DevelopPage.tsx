import * as React from "react";
import {
  Compare,
  NativeSelect,
  PipelineDiagram,
  ScatterFrontier,
  ToggleGroup,
  type CompareMode,
  type PipelineStage,
} from "strata-react";
import { EvidenceLinks } from "../components/EvidenceLinks";
import { assetUrl } from "../data";
import type { SiteBundle } from "../types";

export function DevelopPage({ bundle }: { bundle: SiteBundle }) {
  const { develop, manifest } = bundle;

  const [selectedStage, setSelectedStage] = React.useState<PipelineStage | null>(null);
  const [cropIdx, setCropIdx] = React.useState(0);
  const [leftTileId, setLeftTileId] = React.useState("camera");
  const [rightTileId, setRightTileId] = React.useState("ours_final");
  const [compareMode, setCompareMode] = React.useState<CompareMode>("swipe");
  const [subsetId, setSubsetId] = React.useState(develop.processor_comparison.subsets[0]?.id ?? "all");

  const activeCrop = develop.processor_crops[cropIdx] ?? develop.processor_crops[0];
  const tileOf = (id: string) => activeCrop.tiles.find((t) => t.id === id) ?? activeCrop.tiles[0];
  const leftTile = tileOf(leftTileId);
  const rightTile = tileOf(rightTileId);

  const activeSubset =
    develop.processor_comparison.subsets.find((s) => s.id === subsetId) ?? develop.processor_comparison.subsets[0];

  return (
    <div className="space-y-10">
      <header className="max-w-3xl space-y-2">
        <h1 className="type-title text-foreground">RAW development</h1>
        <p className="type-body-sm text-muted-foreground">
          This page covers the neutral RAW development pipeline. It turns sensor data into a faithful, consistent baseline
          before any learned aesthetic transform is applied. Here you'll find the pipeline stages, registered 2×
          magnified processor crops, a 46-image benchmark and the kit-zoom shading fix. <EvidenceLinks refs={["E1", "E5", "E7", "E9"]} evidence={manifest.evidence} />
        </p>
      </header>

      {/* Pipeline diagram */}
      <section className="space-y-3">
        <h2 className="type-heading text-foreground">Neutral development pipeline</h2>
        <PipelineDiagram
          label="Strata Stills RAW development stages"
          steps={develop.pipeline_stages}
          selectedId={selectedStage?.id ?? null}
          onSelect={setSelectedStage}
          note="Click any stage to highlight it. Camera-specific colour/lens calibration data stays separate from shared algorithm code."
        />
      </section>

      {/* Registered 1:1 processor & stage comparison */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="type-heading text-foreground">Registered 2× magnified processor and stage crops</h2>
            <p className="type-caption text-muted-foreground">{activeCrop.note}</p>
          </div>
          <ToggleGroup
            label="Select crop subject"
            value={String(cropIdx)}
            onChange={(v) => setCropIdx(Number(v))}
            options={develop.processor_crops.map((c, idx) => ({ value: String(idx), label: c.title.split(" — ")[0] }))}
          />
        </div>

        <div className="grid gap-4 lg:grid-cols-[220px_1fr]">
          <figure className="rounded-surface border border-border bg-card p-3 space-y-2">
            <div className="photo-stage overflow-hidden rounded-control">
              <img
                src={assetUrl(activeCrop.overview_asset)}
                alt={activeCrop.title}
                width={activeCrop.overview_width}
                height={activeCrop.overview_height}
                className="w-full object-cover"
              />
            </div>
            <figcaption className="space-y-1 type-caption text-muted-foreground">
              <div className="font-medium text-foreground">{activeCrop.title}</div>
              <div className="font-mono">{activeCrop.camera}</div>
            </figcaption>
          </figure>

          <div className="rounded-surface border border-border bg-card p-3 sm:p-4 space-y-3">
            <div className="flex flex-wrap items-center gap-3">
              <label className="flex items-center gap-1.5 type-caption text-muted-foreground">
                Left
                <NativeSelect value={leftTile.id} onChange={(e) => setLeftTileId(e.target.value)} aria-label="Left processor crop">
                  {activeCrop.tiles.map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.label}
                    </option>
                  ))}
                </NativeSelect>
              </label>
              <label className="flex items-center gap-1.5 type-caption text-muted-foreground">
                Right
                <NativeSelect value={rightTile.id} onChange={(e) => setRightTileId(e.target.value)} aria-label="Right processor crop">
                  {activeCrop.tiles.map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.label}
                    </option>
                  ))}
                </NativeSelect>
              </label>
            </div>

            <div className="photo-stage rounded-control p-2">
              <Compare
                label={`${activeCrop.title}: ${leftTile.label} vs ${rightTile.label}`}
                blind={false}
                missing="Crop unavailable"
                mode={compareMode}
                onModeChange={setCompareMode}
                a={{
                  id: leftTile.id,
                  label: leftTile.label,
                  media: {
                    kind: "image",
                    src: assetUrl(leftTile.asset),
                    alt: `${activeCrop.title} (${leftTile.label})`,
                    size: [leftTile.width, leftTile.height],
                  },
                }}
                b={{
                  id: rightTile.id,
                  label: rightTile.label,
                  media: {
                    kind: "image",
                    src: assetUrl(rightTile.asset),
                    alt: `${activeCrop.title} (${rightTile.label})`,
                    size: [rightTile.width, rightTile.height],
                  },
                }}
              />
            </div>
          </div>
        </div>
      </section>

      {/* Processor benchmark (46 A7C photos, ISO subsets) */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="type-heading text-foreground">Processor comparison benchmark</h2>
            <p className="type-caption text-muted-foreground">
              {develop.processor_comparison.cohort} <EvidenceLinks refs={develop.processor_comparison.evidence_refs} evidence={manifest.evidence} />
            </p>
          </div>
          <ToggleGroup
            label="ISO subset"
            value={subsetId}
            onChange={setSubsetId}
            options={develop.processor_comparison.subsets.map((s) => ({ value: s.id, label: s.label }))}
          />
        </div>

        <div className="grid gap-6 lg:grid-cols-2">
          <div className="overflow-x-auto rounded-surface border border-border bg-card">
            <table className="w-full border-collapse font-mono type-caption tabular-nums">
              <caption className="sr-only">RAW processor metrics for {activeSubset.label}</caption>
              <thead>
                <tr className="border-b border-border bg-surface-sunken text-muted-foreground">
                  <th scope="col" className="px-3 py-2 text-left font-sans font-medium">Processor</th>
                  <th scope="col" className="px-2 py-2 text-right font-medium">Sharp ↑</th>
                  <th scope="col" className="px-2 py-2 text-right font-medium">Halo ↓</th>
                  <th scope="col" className="px-2 py-2 text-right font-medium">Noise ↓</th>
                  <th scope="col" className="px-2 py-2 text-right font-medium">CNoise ↓</th>
                  <th scope="col" className="px-2 py-2 text-right font-medium">Detail ↑</th>
                  <th scope="col" className="px-2 py-2 text-right font-medium">Halo/Sharp ↓</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border">
                {activeSubset.rows.map((r) => (
                  <tr key={r.program} className={r.program === "new-default" ? "bg-accent/30 font-semibold" : ""}>
                    <th scope="row" className="px-3 py-2 text-left font-sans font-medium text-foreground">
                      {r.program === "new-default" ? "Strata Stills (new default)" : r.program}
                    </th>
                    <td className="px-2 py-2 text-right text-foreground">{r.sharp.toFixed(2)}</td>
                    <td className="px-2 py-2 text-right text-foreground">{r.halo.toFixed(2)}</td>
                    <td className="px-2 py-2 text-right text-foreground">{r.noise.toFixed(2)}</td>
                    <td className="px-2 py-2 text-right text-foreground">{r.cnoise.toFixed(2)}</td>
                    <td className="px-2 py-2 text-right text-foreground">{r.detail.toFixed(2)}</td>
                    <td className="px-2 py-2 text-right text-foreground">{r["halo/sharp"].toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="border-t border-border p-3 font-sans type-caption text-muted-foreground">
              {develop.processor_comparison.caveat}
            </p>
          </div>

          <ScatterFrontier
            label={`Sharpness vs flat-area noise — ${activeSubset.label}`}
            xAxis={{ id: "noise", label: "Flat-area noise (lower is better)", direction: "lower", format: (v) => v.toFixed(2) }}
            yAxis={{ id: "sharp", label: "Edge sharpness (higher is better)", direction: "higher", format: (v) => v.toFixed(2) }}
            points={activeSubset.rows.map((r) => ({
              id: r.program,
              label: r.program === "new-default" ? "Strata Stills" : r.program,
              group: r.program.includes("default") ? "Strata Stills" : "External / Camera",
              values: { noise: r.noise, sharp: r.sharp },
            }))}
          />
        </div>
      </section>

      {/* Kit-zoom lens shading engineering case */}
      <section className="rounded-surface border border-border bg-card p-4 space-y-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h2 className="type-heading text-foreground">{develop.lens_shading_case.title}</h2>
            <p className="type-caption text-muted-foreground">{develop.lens_shading_case.cohort}</p>
          </div>
          <EvidenceLinks refs={develop.lens_shading_case.evidence_refs} evidence={manifest.evidence} />
        </div>

        <div className="space-y-2.5">
          {develop.lens_shading_case.steps.map((s) => (
            <div key={s.label} className="space-y-1">
              <div className="flex justify-between type-caption">
                <span className="text-foreground">{s.label}</span>
                <span className="font-mono tabular-nums text-foreground">
                  {s.tone_match_rate_pct}% ({s.matched} / {s.total})
                </span>
              </div>
              <div className="h-2.5 w-full overflow-hidden rounded-full bg-surface-sunken">
                <div className="h-full rounded-full bg-primary" style={{ width: `${s.tone_match_rate_pct}%` }} />
              </div>
            </div>
          ))}
        </div>
        <p className="type-caption text-muted-foreground">{develop.lens_shading_case.caveat}</p>
      </section>

      {/* RAW-only regression metrics */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h2 className="type-heading text-foreground">RAW-relative regression checks</h2>
            <p className="type-caption text-muted-foreground">{develop.quality_raw.cohort}</p>
          </div>
          <EvidenceLinks refs={develop.quality_raw.evidence_refs} evidence={manifest.evidence} />
        </div>
        <div className="overflow-x-auto rounded-surface border border-border bg-card">
          <table className="w-full border-collapse font-mono type-caption tabular-nums">
            <thead>
              <tr className="border-b border-border bg-surface-sunken text-muted-foreground">
                <th scope="col" className="px-3 py-2 text-left font-sans font-medium">Check</th>
                <th scope="col" className="px-3 py-2 text-left font-sans font-medium">Direction</th>
                <th scope="col" className="px-3 py-2 text-right font-medium">n</th>
                <th scope="col" className="px-3 py-2 text-right font-medium">Median</th>
                <th scope="col" className="px-3 py-2 text-right font-medium">p90</th>
                <th scope="col" className="px-3 py-2 text-right font-medium">Max</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border">
              {develop.quality_raw.metrics.map((m) => (
                <tr key={m.id}>
                  <th scope="row" className="px-3 py-2 text-left font-sans font-medium text-foreground">
                    {m.label} <span className="font-mono text-muted-foreground">({m.unit})</span>
                  </th>
                  <td className="px-3 py-2 font-sans text-muted-foreground">{m.direction} is better</td>
                  <td className="px-3 py-2 text-right text-muted-foreground">{m.n}</td>
                  <td className="px-3 py-2 text-right text-foreground">{m.median}</td>
                  <td className="px-3 py-2 text-right text-foreground">{m.p90}</td>
                  <td className="px-3 py-2 text-right text-foreground">{m.max}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
