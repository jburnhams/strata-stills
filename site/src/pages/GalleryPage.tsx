import * as React from "react";
import { useSearchParams } from "react-router";
import { Compare, NativeSelect, Status, ToggleGroup, type CompareMode, type Tone } from "strata-react";
import { EvidenceLinks } from "../components/EvidenceLinks";
import { assetUrl } from "../data";
import type { GalleryItem, SiteBundle } from "../types";

const OUTCOME_TONE: Record<GalleryItem["outcome"], { label: string; tone: Tone }> = {
  improvement: { label: "Improvement", tone: "success" },
  non_improvement: { label: "Non-improvement", tone: "warning" },
  failure: { label: "Failure / hard case", tone: "danger" },
};

export function GalleryPage({ bundle }: { bundle: SiteBundle }) {
  const { gallery, manifest } = bundle;
  const [searchParams, setSearchParams] = useSearchParams();

  const [cameraFilter, setCameraFilter] = React.useState("all");
  const [lightingFilter, setLightingFilter] = React.useState("all");
  const outcomeFilter = searchParams.get("outcome") ?? "all";

  const setOutcomeFilter = (val: string) => {
    const next = new URLSearchParams(searchParams);
    if (val === "all") next.delete("outcome");
    else next.set("outcome", val);
    setSearchParams(next, { replace: true });
  };

  const filtered = React.useMemo(
    () =>
      gallery.items.filter((item) => {
        if (cameraFilter !== "all" && item.capture.camera !== cameraFilter) return false;
        if (lightingFilter !== "all" && item.lighting !== lightingFilter) return false;
        if (outcomeFilter === "failures" && item.outcome === "improvement") return false;
        if (outcomeFilter === "improvement" && item.outcome !== "improvement") return false;
        if (outcomeFilter === "hard" && item.selection.kind !== "hard_case" && item.outcome === "improvement") return false;
        return true;
      }),
    [gallery.items, cameraFilter, lightingFilter, outcomeFilter],
  );

  const selectedId = searchParams.get("photo") ?? filtered[0]?.id ?? gallery.items[0].id;
  const selected = filtered.find((i) => i.id === selectedId) ?? filtered[0] ?? gallery.items[0];

  const [leftId, setLeftId] = React.useState(searchParams.get("a") ?? "neutral");
  const [rightId, setRightId] = React.useState(searchParams.get("b") ?? "auto5");
  const [mode, setMode] = React.useState<CompareMode>("swipe");
  const [showCrop, setShowCrop] = React.useState(false);

  const cameras = React.useMemo(
    () => Array.from(new Set(gallery.items.map((i) => i.capture.camera))).sort(),
    [gallery.items],
  );

  const selectPhoto = (id: string) => {
    const next = new URLSearchParams(searchParams);
    next.set("photo", id);
    setSearchParams(next, { replace: true });
  };

  const setVariantParam = (key: "a" | "b", val: string) => {
    if (key === "a") setLeftId(val);
    else setRightId(val);
    const next = new URLSearchParams(searchParams);
    next.set(key, val);
    setSearchParams(next, { replace: true });
  };

  const variantOf = (id: string) => selected.variants.find((v) => v.id === id) ?? selected.variants[0];
  const leftV = variantOf(leftId);
  const rightV = variantOf(rightId);
  const leftM = selected.metrics_vs_lightroom[leftV.id];
  const rightM = selected.metrics_vs_lightroom[rightV.id];

  return (
    <div className="space-y-6">
      <header className="space-y-1.5">
        <h1 className="type-title text-foreground">Gallery</h1>
        <p className="max-w-3xl type-body-sm text-muted-foreground">{gallery.selection_method}</p>
      </header>

      {/* Filter bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-surface border border-border bg-card p-3">
        <ToggleGroup
          label="Outcome subset"
          value={outcomeFilter}
          onChange={setOutcomeFilter}
          options={[
            { value: "all", label: `All (${gallery.items.length})` },
            { value: "improvement", label: "Improvements" },
            { value: "failures", label: "Failures & non-improvements" },
          ]}
        />

        <div className="flex flex-wrap items-center gap-2">
          <label className="flex items-center gap-1.5 type-caption text-muted-foreground">
            Camera
            <NativeSelect value={cameraFilter} onChange={(e) => setCameraFilter(e.target.value)} aria-label="Filter by camera">
              <option value="all">All cameras</option>
              {cameras.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </NativeSelect>
          </label>
          <label className="flex items-center gap-1.5 type-caption text-muted-foreground">
            Lighting
            <NativeSelect value={lightingFilter} onChange={(e) => setLightingFilter(e.target.value)} aria-label="Filter by lighting">
              <option value="all">All lighting</option>
              <option value="daylight">Daylight</option>
              <option value="indoor">Indoor</option>
              <option value="low_light">Low light</option>
              <option value="night">Night / dusk</option>
            </NativeSelect>
          </label>
        </div>
      </div>

      {/* Contact sheet */}
      {filtered.length === 0 ? (
        <div className="rounded-surface border border-border bg-card p-8 text-center type-body-sm text-muted-foreground">
          No public examples match these filters.
        </div>
      ) : (
        <>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6" role="group" aria-label="Public gallery photographs">
            {filtered.map((item) => {
              const isSelected = item.id === selected.id;
              const badge = OUTCOME_TONE[item.outcome];
              const neuM = item.metrics_vs_lightroom.neutral;
              const a5M = item.metrics_vs_lightroom.auto5;
              return (
                <button
                  key={item.id}
                  type="button"
                  aria-pressed={isSelected}
                  onClick={() => selectPhoto(item.id)}
                  className={`group flex flex-col overflow-hidden rounded-surface border text-left transition-state focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring ${
                    isSelected ? "border-primary bg-accent/40 ring-1 ring-ring" : "border-border bg-card hover:border-foreground/30"
                  }`}
                >
                  <div className="photo-stage aspect-[4/3] w-full overflow-hidden">
                    <img
                      src={assetUrl(item.thumb_asset)}
                      alt={item.title}
                      width={item.thumb_width}
                      height={item.thumb_height}
                      loading="lazy"
                      className="h-full w-full object-cover"
                    />
                  </div>
                  <div className="flex flex-1 flex-col justify-between gap-1 p-2">
                    <div className="line-clamp-1 type-caption font-medium text-foreground">{item.title}</div>
                    <div className="flex items-center justify-between gap-1 font-mono text-[11px] tabular-nums text-muted-foreground">
                      <span>{item.capture.camera.replace("ILCE-", "")}</span>
                      {neuM && a5M && (
                        <span>
                          ΔE {neuM.colour_distance.toFixed(1)}→{a5M.colour_distance.toFixed(1)}
                        </span>
                      )}
                    </div>
                    {item.outcome !== "improvement" && (
                      <div className="pt-0.5">
                        <Status tone={badge.tone}>{badge.label}</Status>
                      </div>
                    )}
                  </div>
                </button>
              );
            })}
          </div>

          {/* Selected photo comparison stage */}
          <section className="rounded-surface border border-border bg-card p-4 space-y-4" aria-label={`Comparison for ${selected.title}`}>
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="type-heading text-foreground">{selected.title}</h2>
                  <Status tone={OUTCOME_TONE[selected.outcome].tone}>{OUTCOME_TONE[selected.outcome].label}</Status>
                </div>
                <p className="type-body-sm text-muted-foreground">{selected.observation}</p>
              </div>

              <ToggleGroup
                label="Image region"
                value={showCrop ? "crop" : "full"}
                onChange={(v) => setShowCrop(v === "crop")}
                options={[
                  { value: "full", label: "Whole image" },
                  { value: "crop", label: selected.crop_region.label },
                ]}
              />
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <label className="flex items-center gap-1.5 type-caption text-muted-foreground">
                Left
                <NativeSelect value={leftV.id} onChange={(e) => setVariantParam("a", e.target.value)} aria-label="Left comparison variant">
                  {selected.variants.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.label}
                    </option>
                  ))}
                </NativeSelect>
              </label>

              <label className="flex items-center gap-1.5 type-caption text-muted-foreground">
                Right
                <NativeSelect value={rightV.id} onChange={(e) => setVariantParam("b", e.target.value)} aria-label="Right comparison variant">
                  {selected.variants.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.label}
                    </option>
                  ))}
                </NativeSelect>
              </label>
            </div>

            <div className="photo-stage rounded-control p-2">
              <Compare
                label={`${selected.title}: ${leftV.label} vs ${rightV.label}`}
                blind={false}
                missing="Image unavailable"
                mode={mode}
                onModeChange={setMode}
                a={{
                  id: leftV.id,
                  label: leftV.label,
                  note: leftM ? `|ΔL*| ${leftM.abs_lightness_diff} · ΔE ${leftM.colour_distance} vs Lightroom` : "Reference edit",
                  media: {
                    kind: "image",
                    src: assetUrl(showCrop ? leftV.crop_asset : leftV.display_asset),
                    alt: `${selected.title} — ${leftV.label}`,
                    size: showCrop ? [leftV.crop_width, leftV.crop_height] : [leftV.width, leftV.height],
                  },
                }}
                b={{
                  id: rightV.id,
                  label: rightV.label,
                  note: rightM ? `|ΔL*| ${rightM.abs_lightness_diff} · ΔE ${rightM.colour_distance} vs Lightroom` : "Reference edit",
                  media: {
                    kind: "image",
                    src: assetUrl(showCrop ? rightV.crop_asset : rightV.display_asset),
                    alt: `${selected.title} — ${rightV.label}`,
                    size: showCrop ? [rightV.crop_width, rightV.crop_height] : [rightV.width, rightV.height],
                  },
                }}
              />
            </div>

            {/* Capture metadata & variant error table */}
            <div className="grid gap-4 border-t border-border pt-4 md:grid-cols-2">
              <dl className="grid grid-cols-2 gap-x-4 gap-y-1.5 type-caption">
                <div>
                  <dt className="text-muted-foreground">Camera</dt>
                  <dd className="font-mono text-foreground">{selected.capture.camera}</dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Lens</dt>
                  <dd className="font-mono text-foreground">{selected.capture.lens ?? "—"}</dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Exposure</dt>
                  <dd className="font-mono text-foreground">
                    {[
                      selected.capture.focal_mm ? `${selected.capture.focal_mm} mm` : null,
                      selected.capture.aperture,
                      selected.capture.exposure,
                      selected.capture.iso ? `ISO ${selected.capture.iso}` : null,
                    ]
                      .filter(Boolean)
                      .join(" · ")}
                  </dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Selection &amp; evidence</dt>
                  <dd className="flex flex-wrap items-center gap-1.5">
                    <span className="text-foreground">{selected.selection.kind.replace("_", " ")}</span>
                    <EvidenceLinks refs={selected.evidence_refs} evidence={manifest.evidence} />
                  </dd>
                </div>
              </dl>

              <div className="overflow-x-auto">
                <table className="w-full border-collapse font-mono type-caption tabular-nums">
                  <caption className="sr-only">CIELAB distance to Lightroom reference</caption>
                  <thead>
                    <tr className="border-b border-border text-muted-foreground">
                      <th scope="col" className="py-1 text-left font-medium">
                        Variant vs Lightroom
                      </th>
                      <th scope="col" className="py-1 text-right font-medium">
                        |ΔL*| ↓
                      </th>
                      <th scope="col" className="py-1 text-right font-medium">
                        CIELAB ΔE ↓
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border/60">
                    {Object.entries(selected.metrics_vs_lightroom).map(([vid, m]) => (
                      <tr key={vid}>
                        <td className="py-1 text-foreground">{selected.variants.find((v) => v.id === vid)?.label ?? vid}</td>
                        <td className="py-1 text-right text-foreground">{m.abs_lightness_diff.toFixed(2)}</td>
                        <td className="py-1 text-right text-foreground">{m.colour_distance.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <p className="type-caption text-muted-foreground">
              {gallery.colour_space_note} {showCrop ? selected.crop_region.note : ""}
            </p>
          </section>
        </>
      )}
    </div>
  );
}
