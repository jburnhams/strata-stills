export type EvidenceRecord = {
  id: string;
  title: string;
  source: string;
  locator: string;
  url: string;
  status: string;
};

export type SiteManifest = {
  schema_version: number;
  snapshot_id: string;
  source_commit: string;
  exported_at: string;
  reviewed_at: string;
  licence_ref: string;
  data: {
    gallery: string;
    develop: string;
    learning: string;
    arena: string;
    performance: string;
    experiments: string;
  };
  evidence: EvidenceRecord[];
};

export type GalleryVariant = {
  id: string;
  label: string;
  display_asset: string;
  crop_asset: string;
  width: number;
  height: number;
  crop_width: number;
  crop_height: number;
  colour_space: string;
  sha256: string;
};

export type GalleryItem = {
  id: string;
  title: string;
  selection: { kind: string; reason: string };
  outcome: "improvement" | "non_improvement" | "failure";
  lighting: "daylight" | "indoor" | "low_light" | "night";
  subject: string;
  capture: {
    camera: string;
    lens: string | null;
    iso: number | null;
    focal_mm: number | null;
    aperture: string | null;
    exposure: string | null;
  };
  thumb_asset: string;
  thumb_width: number;
  thumb_height: number;
  crop_region: {
    label: string;
    box_norm: [number, number, number, number];
    note: string;
  };
  variants: GalleryVariant[];
  metrics_vs_lightroom: Record<string, { abs_lightness_diff: number; colour_distance: number }>;
  observation: string;
  consent: { approved: boolean; reviewed_at: string; licence_ref: string };
  evidence_refs: string[];
};

export type GalleryData = {
  schema_version: number;
  selection_method: string;
  colour_space_note: string;
  items: GalleryItem[];
};

export type LearningData = {
  schema_version: number;
  dataset_profile: {
    archive_total_indexed: number;
    paired_raw_lightroom_count: number;
    shoot_count: number;
    held_out_eval_count: number;
    evidence_refs: string[];
    split_note: string;
    cameras: { label: string; count: number }[];
    iso_buckets: { label: string; count: number }[];
    years: { year: number; count: number }[];
  };
  held_out_evaluation: {
    id: string;
    evidence_status: string;
    evidence_refs: string[];
    cohort: { name: string; n_images: number; evaluation_resolution_px: number };
    caveat: string;
    candidates: {
      id: string;
      label: string;
      category: string;
      abs_lightness_diff: number;
      colour_distance: number;
      is_oracle: boolean;
    }[];
  };
  ablations: {
    id: string;
    question: string;
    scope: string;
    observed: string;
    outcome: "improved" | "neutral" | "negative";
    decision: string;
    evidence_refs: string[];
  }[];
};

export type ArenaData = {
  schema_version: number;
  snapshot_date: string;
  evidence_refs: string[];
  total_votes: number;
  current_revision_votes: number;
  superseded_votes: number;
  distinct_images_voted: number;
  distinct_images_current: number;
  pool_size: number;
  photographer_count: number;
  retired_variants: string[];
  side_advantage_odds: number | null;
  sampling_note: string;
  version_policy: {
    resolution_px: number;
    cielab_delta_e_threshold: number;
    max_changed_pixel_pct: number;
    note: string;
  };
  ratings: {
    id: string;
    label: string;
    rating: number;
    ci_low: number;
    ci_high: number;
    votes: number;
    retired: boolean;
  }[];
  pairs: { a: string; b: string; aWins: number; bWins: number; ties: number }[];
  demo_pairs: {
    id: string;
    photo_id: string;
    caption: string;
    a: { variant: string; label: string; src: string };
    b: { variant: string; label: string; src: string };
  }[];
};

export type DevelopData = {
  schema_version: number;
  pipeline_stages: {
    id: string;
    label: string;
    subtitle: string;
    detail: string;
    metrics?: { label: string; value: string }[];
  }[];
  lens_shading_case: {
    title: string;
    cohort: string;
    caveat: string;
    evidence_refs: string[];
    steps: { label: string; tone_match_rate_pct: number; matched: number; total: number }[];
  };
  processor_comparison: {
    cohort: string;
    caveat: string;
    evidence_refs: string[];
    subsets: {
      id: string;
      label: string;
      rows: {
        program: string;
        sharp: number;
        halo: number;
        ring: number;
        noise: number;
        cnoise: number;
        detail: number;
        "halo/sharp": number;
      }[];
    }[];
  };
  processor_crops: {
    id: string;
    title: string;
    camera: string;
    note: string;
    overview_asset: string;
    overview_width: number;
    overview_height: number;
    tiles: { id: string; label: string; asset: string; width: number; height: number; sha256: string }[];
  }[];
  quality_raw: {
    cohort: string;
    evidence_refs: string[];
    metrics: {
      id: string;
      label: string;
      direction: string;
      unit: string;
      n: number;
      median: number;
      p90: number;
      max: number;
    }[];
  };
};

export type PerformanceData = {
  schema_version: number;
  evidence_refs: string[];
  hardware: string;
  workload: string;
  caveat: string;
  runs: {
    id: string;
    label: string;
    seconds: number;
    workload_note: string;
    speedup_vs_original: number;
    is_cached: boolean;
  }[];
  engineering_notes: { title: string; detail: string }[];
};

export type ExperimentsData = {
  schema_version: number;
  entries: {
    id: string;
    date: string;
    domain: string;
    question: string;
    approaches: string[];
    outcome: string;
    decision: string;
    status: string;
    limitation: string;
    evidence_refs: string[];
  }[];
};

export type SiteBundle = {
  manifest: SiteManifest;
  gallery: GalleryData;
  learning: LearningData;
  arena: ArenaData;
  develop: DevelopData;
  performance: PerformanceData;
  experiments: ExperimentsData;
};
