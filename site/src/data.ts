import type {
  ArenaData,
  DevelopData,
  ExperimentsData,
  GalleryData,
  LearningData,
  PerformanceData,
  SiteBundle,
  SiteManifest,
} from "./types";

export function assetUrl(relPath: string): string {
  const base = import.meta.env.BASE_URL || "./";
  const cleanBase = base.endsWith("/") ? base : `${base}/`;
  const cleanRel = relPath.replace(/^\/+/, "");
  return `${cleanBase}${cleanRel}`;
}

async function fetchJson<T>(relPath: string): Promise<T> {
  const res = await fetch(assetUrl(relPath));
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching ${relPath}`);
  }
  return (await res.json()) as T;
}

export async function loadSiteBundle(): Promise<SiteBundle> {
  const manifest = await fetchJson<SiteManifest>("manifest.json");
  const [gallery, learning, arena, develop, performance, experiments] = await Promise.all([
    fetchJson<GalleryData>(manifest.data.gallery),
    fetchJson<LearningData>(manifest.data.learning),
    fetchJson<ArenaData>(manifest.data.arena),
    fetchJson<DevelopData>(manifest.data.develop),
    fetchJson<PerformanceData>(manifest.data.performance),
    fetchJson<ExperimentsData>(manifest.data.experiments),
  ]);
  return { manifest, gallery, learning, arena, develop, performance, experiments };
}
