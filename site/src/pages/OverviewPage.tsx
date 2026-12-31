import * as React from "react";
import { Link } from "react-router";
import { ArrowRight } from "lucide-react";
import { Compare, Metric, MetricStrip, Status, ToggleGroup, type CompareMode } from "strata-react";
import { EvidenceLinks } from "../components/EvidenceLinks";
import { assetUrl } from "../data";
import type { SiteBundle } from "../types";

export function OverviewPage({ bundle }: { bundle: SiteBundle }) {
  const { manifest, gallery, learning, arena, develop } = bundle;
  const hero = gallery.items.find((i) => i.selection.kind === "hero") ?? gallery.items[0];

  const [leftId, setLeftId] = React.useState("neutral");
  const [rightId, setRightId] = React.useState("auto5");
  const [mode, setMode] = React.useState<CompareMode>("swipe");
  const [showCrop, setShowCrop] = React.useState(false);

  const variantOf = (id: string) => hero.variants.find((v) => v.id === id) ?? hero.variants[0];
  const leftV = variantOf(leftId);
  const rightV = variantOf(rightId);

  const heroLeftMetrics = hero.metrics_vs_lightroom[leftV.id];
  const heroRightMetrics = hero.metrics_vs_lightroom[rightV.id];

  const evalRows = learning.held_out_evaluation.candidates.filter((c) => !c.is_oracle);
  const maxL = Math.max(...evalRows.map((r) => r.abs_lightness_diff), 1);

  const devCrop = develop.processor_crops[0];

  return (
    <div className="space-y-10">
      {/* Opening — concise, factual, photograph-first */}
      <section className="space-y-5">
        <div className="max-w-3xl space-y-2">
          <h1 className="type-title text-foreground">RAW photo development and learning my Lightroom edits.</h1>
          <p className="type-body text-muted-foreground">
            I wanted to develop photos automatically without losing the detail in the RAW file. I have years of photos I
            edited by hand. So the question behind strata-stills was whether I could use those to learn how I like a
            picture to look.
          </p>
        </div>

        {/* Hero interactive comparison */}
        <div className="rounded-surface border border-border bg-card p-3 sm:p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="type-caption text-muted-foreground">Left:</span>
              <ToggleGroup
                label="Left variant"
                value={leftId}
                onChange={setLeftId}
                options={[
                  { value: "camera", label: "Camera" },
                  { value: "neutral", label: "Neutral" },
                ]}
              />
              <span className="ml-1 type-caption text-muted-foreground">Right:</span>
              <ToggleGroup
                label="Right variant"
                value={rightId}
                onChange={setRightId}
                options={[
                  { value: "auto5", label: "Learned (auto5)" },
                  { value: "lightroom", label: "Lightroom ref" },
                ]}
              />
            </div>

            <div className="flex items-center gap-2">
              <ToggleGroup
                label="Frame view"
                value={showCrop ? "crop" : "full"}
                onChange={(v) => setShowCrop(v === "crop")}
                options={[
                  { value: "full", label: "Whole image" },
                  { value: "crop", label: "Detail crop" },
                ]}
              />
            </div>
          </div>

          <div className="photo-stage rounded-control p-2">
            <Compare
              label={`${hero.title} — ${leftV.label} vs ${rightV.label}`}
              blind={false}
              missing="Image unavailable"
              mode={mode}
              onModeChange={setMode}
              a={{
                id: leftV.id,
                label: leftV.label,
                note: heroLeftMetrics ? `|ΔL*| ${heroLeftMetrics.abs_lightness_diff} · ΔE ${heroLeftMetrics.colour_distance} vs Lightroom` : undefined,
                media: {
                  kind: "image",
                  src: assetUrl(showCrop ? leftV.crop_asset : leftV.display_asset),
                  alt: `${hero.title} (${leftV.label})`,
                  size: showCrop ? [leftV.crop_width, leftV.crop_height] : [leftV.width, leftV.height],
                },
              }}
              b={{
                id: rightV.id,
                label: rightV.label,
                note: heroRightMetrics
                  ? `|ΔL*| ${heroRightMetrics.abs_lightness_diff} · ΔE ${heroRightMetrics.colour_distance} vs Lightroom`
                  : "Author's manual Lightroom reference",
                media: {
                  kind: "image",
                  src: assetUrl(showCrop ? rightV.crop_asset : rightV.display_asset),
                  alt: `${hero.title} (${rightV.label})`,
                  size: showCrop ? [rightV.crop_width, rightV.crop_height] : [rightV.width, rightV.height],
                },
              }}
            />
          </div>

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-border pt-3 type-caption text-muted-foreground">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
              <span className="font-medium text-foreground">{hero.title}</span>
              <span>{hero.capture.camera}</span>
              {hero.capture.iso && <span>ISO {hero.capture.iso}</span>}
              <span>Selected for illustration · sRGB 1400 px</span>
              <EvidenceLinks refs={hero.evidence_refs} evidence={manifest.evidence} />
            </div>
            <Link to="/gallery" className="inline-flex items-center gap-1 font-medium text-primary hover:underline">
              All {gallery.items.length} public examples (including failures)
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </Link>
          </div>
        </div>
      </section>

      {/* Dated snapshot metrics — never implied to be live counters */}
      <section aria-label="Study snapshot counts" className="space-y-2">
        <MetricStrip label="Study snapshot counts">
          <Metric
            label="Paired RAW / Lightroom"
            value={learning.dataset_profile.paired_raw_lightroom_count.toLocaleString()}
            note="Private archive [E2]"
          />
          <Metric
            label="Shoots"
            value={learning.dataset_profile.shoot_count.toLocaleString()}
            note="Grouped to prevent leakage [E2]"
          />
          <Metric
            label="Held-out test photos*"
            value={learning.dataset_profile.held_out_eval_count.toLocaleString()}
            note="2026-11-08–09 split, 128 px [E3]"
          />
          <Metric
            label="Blind arena votes*"
            value={arena.total_votes.toLocaleString()}
            note={`Snapshot ${arena.snapshot_date}, 1 voter [E5]`}
          />
        </MetricStrip>
        <p className="type-caption text-muted-foreground">
          *Snapshot totals from recorded evaluations, not live counters or independent voters.{" "}
          <EvidenceLinks refs={["E2", "E3", "E5"]} evidence={manifest.evidence} />
        </p>
      </section>

      {/* Two side-by-side visual previews: Learning error chart & RAW development crops */}
      <section className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-surface border border-border bg-card p-4">
          <div className="flex items-baseline justify-between gap-2">
            <div>
              <h2 className="type-heading text-foreground">Learning the look</h2>
              <p className="mt-0.5 type-caption text-muted-foreground">
                Mean |ΔL*| on 2,829 held-out photographs (128 px, lower is better)
              </p>
            </div>
            <Link to="/learning" className="inline-flex items-center gap-1 type-caption font-medium text-primary hover:underline">
              Explore <ArrowRight className="h-3 w-3" aria-hidden="true" />
            </Link>
          </div>

          <div className="mt-4 space-y-2.5">
            {evalRows.map((row) => (
              <div key={row.id} className="space-y-1">
                <div className="flex items-baseline justify-between gap-2 type-caption">
                  <span className="text-foreground">{row.label}</span>
                  <span className="font-mono tabular-nums text-muted-foreground">
                    |ΔL*| {row.abs_lightness_diff.toFixed(2)} · colour {row.colour_distance.toFixed(2)}
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-surface-sunken">
                  <div
                    className="h-full rounded-full bg-primary"
                    style={{ width: `${(row.abs_lightness_diff / maxL) * 100}%` }}
                  />
                </div>
              </div>
            ))}
          </div>

          <div className="mt-3 flex items-center justify-between border-t border-border pt-2.5 type-caption text-muted-foreground">
            <span>Oracle reference fit: 2.88 |ΔL*| (target-informed upper bound)</span>
            <EvidenceLinks refs={["E3"]} evidence={manifest.evidence} />
          </div>
        </div>

        <div className="rounded-surface border border-border bg-card p-4">
          <div className="flex items-baseline justify-between gap-2">
            <div>
              <h2 className="type-heading text-foreground">RAW development</h2>
              <p className="mt-0.5 type-caption text-muted-foreground">
                Registered 2× magnified feather detail across RAW processors ({devCrop.camera})
              </p>
            </div>
            <Link to="/develop" className="inline-flex items-center gap-1 type-caption font-medium text-primary hover:underline">
              Pipeline <ArrowRight className="h-3 w-3" aria-hidden="true" />
            </Link>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-4">
            {devCrop.tiles.slice(0, 4).map((t) => (
              <figure key={t.id} className="space-y-1">
                <div className="photo-stage overflow-hidden rounded-control border border-border">
                  <img
                    src={assetUrl(t.asset)}
                    alt={`${devCrop.title} — ${t.label}`}
                    width={t.width}
                    height={t.height}
                    loading="lazy"
                    className="aspect-[4/3] w-full object-cover"
                  />
                </div>
                <figcaption className="truncate type-caption text-muted-foreground">{t.label}</figcaption>
              </figure>
            ))}
          </div>

          <div className="mt-3 flex items-center justify-between border-t border-border pt-2.5 type-caption text-muted-foreground">
            <span>46 A7C benchmark: lowest halo/sharp (0.904); Camera JPEG retains higher detail</span>
            <EvidenceLinks refs={["E7"]} evidence={manifest.evidence} />
          </div>
        </div>
      </section>

      {/* December 2026 came after the photo snapshot: its results are text only (docs/automatic-look.md, E11),
          so the page says plainly that the pictures still show auto5. */}
      <section className="space-y-3">
        <h2 className="type-heading text-foreground">Since this snapshot: December 2026</h2>
        <p className="max-w-3xl type-body-sm text-muted-foreground">
          The automatic look is now auto8, a learned colour table with a face step. The photographs on this site were
          exported before that and still show auto5.
        </p>
        <div className="grid gap-4 md:grid-cols-3">
          {[
            {
              tone: "success" as const,
              badge: "Improved",
              title: "Predicting a whole colour table per picture beat auto5: 6.31 against 6.83 ΔE2000.",
              text: "Measured on 2,821 unseen photographs. Extra stages after the table, specialists per kind of light and a learned chooser between candidates added nothing.",
            },
            {
              tone: "warning" as const,
              badge: "Negative result",
              title: "A language model given the sliders as tools could not choose useful values.",
              text: "On 36 pictures Claude Sonnet moved the error from 8.93 to between 8.3 and 8.5, where the best possible sliders reach 5.00. It picked the right direction and moved far too little.",
            },
            {
              tone: "info" as const,
              badge: "Method",
              title: "The furthest misses were mostly good pictures: 87 of 100, judged by eye.",
              text: "Distance from the Lightroom edit is a weak sign of a bad picture, so changes are now decided on blind preference pages with new photographs each time. One judge, small pages.",
            },
          ].map((c) => (
            <article key={c.badge} className="flex flex-col justify-between rounded-surface border border-border bg-card p-4">
              <div className="space-y-2">
                <Status tone={c.tone}>{c.badge}</Status>
                <h3 className="type-label text-foreground">{c.title}</h3>
                <p className="type-caption text-muted-foreground">{c.text}</p>
              </div>
              <div className="mt-3 flex items-center justify-between border-t border-border pt-2.5">
                <EvidenceLinks refs={["E11"]} evidence={manifest.evidence} />
                <Link to="/experiments" className="type-caption font-medium text-primary hover:underline">
                  Experiments →
                </Link>
              </div>
            </article>
          ))}
        </div>
      </section>

      {/* Three concrete findings (including a negative result) */}
      <section className="space-y-3">
        <h2 className="type-heading text-foreground">Three substantial findings</h2>
        <div className="grid gap-4 md:grid-cols-3">
          <article className="flex flex-col justify-between rounded-surface border border-border bg-card p-4">
            <div className="space-y-2">
              <Status tone="success">Improved</Status>
              <h3 className="type-label text-foreground">
                Training on the neutral RAW render reduced held-out lightness error from 7.64 to 6.65.
              </h3>
              <p className="type-caption text-muted-foreground">
                Adding a ResNet-18 visual backbone lowered it further, to 6.02. That figure is measured on 2,829 held-out
                photographs at 128 px.
              </p>
            </div>
            <div className="mt-3 flex items-center justify-between border-t border-border pt-2.5">
              <EvidenceLinks refs={["E3"]} evidence={manifest.evidence} />
              <Link to="/learning" className="type-caption font-medium text-primary hover:underline">
                Learning →
              </Link>
            </div>
          </article>

          <article className="flex flex-col justify-between rounded-surface border border-border bg-card p-4">
            <div className="space-y-2">
              <Status tone="warning">Negative result</Status>
              <h3 className="type-label text-foreground">
                Vision tags and a per-image variant selector added no measurable gain.
              </h3>
              <p className="type-caption text-muted-foreground">
                The per-image selectors scored 9.24–9.27 ΔE2000, against 9.26 for always using auto5. Vision tags moved the
                error from 6.32 to 6.36.
              </p>
            </div>
            <div className="mt-3 flex items-center justify-between border-t border-border pt-2.5">
              <EvidenceLinks refs={["E4", "E5"]} evidence={manifest.evidence} />
              <Link to="/experiments" className="type-caption font-medium text-primary hover:underline">
                Experiments →
              </Link>
            </div>
          </article>

          <article className="flex flex-col justify-between rounded-surface border border-border bg-card p-4">
            <div className="space-y-2">
              <Status tone="info">Pipeline fix</Status>
              <h3 className="type-label text-foreground">
                Fixing kit-zoom lens matching and capping shading gain recovered 51 of 53 failed tone matches.
              </h3>
              <p className="type-caption text-muted-foreground">
                Before that, unconstrained shading only reached 55%. With the gain capped, the failure-slice tone-match rate
                rose to 96%.
              </p>
            </div>
            <div className="mt-3 flex items-center justify-between border-t border-border pt-2.5">
              <EvidenceLinks refs={["E5"]} evidence={manifest.evidence} />
              <Link to="/develop" className="type-caption font-medium text-primary hover:underline">
                Develop →
              </Link>
            </div>
          </article>
        </div>
      </section>

      {/* Compact limitations & provenance footer */}
      <section className="rounded-surface border border-border bg-surface-sunken p-4 type-caption text-muted-foreground">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span>
            <strong className="text-foreground">Data &amp; privacy scope:</strong> The full 21,367-photo archive is private.
            This site publishes aggregate measurements and 12 visually reviewed, metadata-stripped non-person photographs.
          </span>
          <div className="flex items-center gap-3 font-mono">
            <span>snapshot {manifest.snapshot_id}</span>
            <a
              href="https://github.com/jburnhams/strata-stills"
              target="_blank"
              rel="noreferrer"
              className="text-primary hover:underline"
            >
              Source on GitHub
            </a>
          </div>
        </div>
      </section>
    </div>
  );
}
