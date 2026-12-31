#!/usr/bin/env python3
"""Export a privacy-sanitised, checksummed public snapshot for the strata-stills GitHub Pages site.

Reads ONLY the explicitly human-reviewed allowlist in `publication/approved.toml` plus aggregate
statistics from the local database (`STRATA_DB_LIVE=1`) and `docs/`. Re-encodes every exported
photograph as a stripped sRGB JPEG under an opaque public ID so no EXIF, XMP, IPTC, GPS,
original filename, or private database URL ever enters `publication/releases/latest/`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tomllib

import cv2
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sqlalchemy import text
from strata_python.db import connect

from stratastills import arena as AR
from stratastills import arena_store, settings

APPROVED_TOML = REPO_ROOT / "publication" / "approved.toml"
OUT_DIR = REPO_ROOT / "publication" / "releases" / "latest"

GALLERY_VARIANTS = ("camera", "neutral", "auto1", "auto5", "auto7", "lightroom")
VARIANT_LABELS = {
    "camera": "Camera JPEG",
    "neutral": "Neutral RAW",
    "auto1": "Learned (auto1)",
    "auto5": "Learned (auto5)",
    "auto7": "Learned (auto7)",
    "lightroom": "Lightroom reference",
}

EVIDENCE_INDEX = [
    {
        "id": "E1",
        "title": "RAW development, detail measurement, learned vs classical denoising",
        "source": "docs/progress.md",
        "locator": "22 October sections: raw development, learned denoising on the GPU, back to the classical pipeline",
        "url": "https://github.com/jburnhams/strata-stills/blob/main/docs/progress.md",
        "status": "logged_historical",
    },
    {
        "id": "E2",
        "title": "Learning the photographer's own edits — pairing and shoot split",
        "source": "docs/progress.md",
        "locator": "Learning the person's own edits (2026-10-31 - 11-01)",
        "url": "https://github.com/jburnhams/strata-stills/blob/main/docs/progress.md",
        "status": "logged_historical",
    },
    {
        "id": "E3",
        "title": "Held-out evaluation on neutral inputs (2,829 photographs, 128px)",
        "source": "docs/progress.md",
        "locator": "Learning the edit from our neutral picture (2026-11-08 - 09)",
        "url": "https://github.com/jburnhams/strata-stills/blob/main/docs/progress.md",
        "status": "logged_historical",
    },
    {
        "id": "E4",
        "title": "Neutral-trained arena variants and vision-tag ablation",
        "source": "docs/progress.md",
        "locator": "2026-11-09 & 2026-11-14: neutral-trained versions, harder pool, look as pipeline stage",
        "url": "https://github.com/jburnhams/strata-stills/blob/main/docs/progress.md",
        "status": "logged_historical",
    },
    {
        "id": "E5",
        "title": "Kit-zoom lens profile (53 failed-tone-match images), 1,010 votes, retired auto versions",
        "source": "docs/progress.md",
        "locator": "2026-11-25: the kit zoom's lens profile; four auto versions retired",
        "url": "https://github.com/jburnhams/strata-stills/blob/main/docs/progress.md",
        "status": "logged_historical",
    },
    {
        "id": "E6",
        "title": "Arena side-bias term, adaptive picker, and version-aware vote retention",
        "source": "docs/progress.md",
        "locator": "2026-11-09 & 2026-11-11: side term, weighted picker, votes follow the picture",
        "url": "https://github.com/jburnhams/strata-stills/blob/main/docs/progress.md",
        "status": "logged_historical",
    },
    {
        "id": "E7",
        "title": "Processor comparison against RawTherapee, darktable, and Camera JPEG",
        "source": "docs/sharpening_comparison.md",
        "locator": "46 A7C candidates at 3000 px, q95 comparison run (2026-10-24)",
        "url": "https://github.com/jburnhams/strata-stills/blob/main/docs/sharpening_comparison.md",
        "status": "logged_historical",
    },
    {
        "id": "E8",
        "title": "Visual report, image registration, comparison UI and pipeline infrastructure",
        "source": "docs/progress.md",
        "locator": "2026-10-25, 2026-11-12, 2026-11-24: visual report and strata-react web app",
        "url": "https://github.com/jburnhams/strata-stills/blob/main/docs/progress.md",
        "status": "logged_historical",
    },
    {
        "id": "E9",
        "title": "RAW-only regression metrics (scripts/quality_raw.py)",
        "source": "docs/quality_raw.json",
        "locator": "Quality judged against the raw alone (2026-10-31)",
        "url": "https://github.com/jburnhams/strata-stills/blob/main/docs/quality_raw.json",
        "status": "logged_historical",
    },
    {
        "id": "E10",
        "title": "48 MP profiling, GPU acceleration, memory-aware tiling, and CPU/GPU parity",
        "source": "docs/progress.md",
        "locator": "2026-10-22: speed (GPU, and less repeated work): 110 s -> 14 s",
        "url": "https://github.com/jburnhams/strata-stills/blob/main/docs/progress.md",
        "status": "logged_historical",
    },
    {
        "id": "E11",
        "title": "The automatic look: what was tried, kept and dropped (25–27 December 2026)",
        "source": "docs/automatic-look.md",
        "locator": "Choosing the look; Making auto8 the default; What to remember next time",
        "url": "https://github.com/jburnhams/strata-stills/blob/main/docs/automatic-look.md",
        "status": "logged_historical",
    },
]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def write_stripped_jpeg(img_bgr: np.ndarray, dest: pathlib.Path, quality: int = 90) -> tuple[int, int]:
    """Write a pure sRGB JPEG via OpenCV (which emits zero EXIF/XMP/IPTC/GPS metadata)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(dest), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"Failed to write JPEG: {dest}")
    h, w = img_bgr.shape[:2]
    return w, h


def resize_max_side(img_bgr: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img_bgr
    scale = max_side / longest
    return cv2.resize(img_bgr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def cielab_metrics(img_a: np.ndarray, img_b: np.ndarray) -> dict[str, float]:
    a = cv2.resize(img_a, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    b = cv2.resize(img_b, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    la = cv2.cvtColor(a, cv2.COLOR_BGR2LAB)
    lb = cv2.cvtColor(b, cv2.COLOR_BGR2LAB)
    dl = float(np.mean(np.abs(la[..., 0] - lb[..., 0])))
    de = float(np.mean(np.linalg.norm(la - lb, axis=-1)))
    return {"abs_lightness_diff": round(dl, 2), "colour_distance": round(de, 2)}


def format_exposure(exp_s: float | None) -> str | None:
    if not exp_s or exp_s <= 0:
        return None
    if exp_s >= 0.5:
        return f"{exp_s:.1f}s"
    return f"1/{round(1.0 / exp_s)}s"


def export_gallery(approved: dict, conn, out_dir: pathlib.Path) -> tuple[dict, dict[str, set[str]]]:
    """Export the 12 visually-reviewed public photos with stripped metadata and detail crops."""
    items = []
    exported_variants: dict[str, set[str]] = {}
    arena_img_root = REPO_ROOT / "out" / "arena" / "img"

    for entry in approved["gallery"]:
        pid = entry["public_id"]
        stem = entry["source_stem"]
        exported_variants[pid] = set()
        src_dir = arena_img_root / stem
        if not src_dir.exists():
            raise FileNotFoundError(f"Missing arena image directory for {pid}: {src_dir}")

        meta_row = conn.execute(
            text(
                """
                SELECT pm.model, pm.lens, pm.iso, pm.focal_mm, pm.f_number, pm.exposure_s
                FROM photos.arena_pic ap
                JOIN photos.photo_meta pm ON pm.photo_id = ap.photo_id
                WHERE ap.name = :name
                LIMIT 1
                """
            ),
            {"name": stem},
        ).fetchone()

        model, lens, iso, focal_mm, f_number, exposure_s = (
            meta_row if meta_row else (None, None, None, None, None, None)
        )

        ref_img = cv2.imread(str(src_dir / "lightroom.jpg"))
        if ref_img is None:
            raise RuntimeError(f"Could not read lightroom.jpg for {pid}")

        cx, cy, cw, ch = entry["crop_box"]
        rh, rw = ref_img.shape[:2]
        x0 = max(0, min(rw - 64, int(round(cx * rw))))
        y0 = max(0, min(rh - 64, int(round(cy * rh))))
        x1 = max(x0 + 64, min(rw, int(round((cx + cw) * rw))))
        y1 = max(y0 + 64, min(rh, int(round((cy + ch) * rh))))

        variants_out = []
        metrics_vs_ref: dict[str, dict[str, float]] = {}

        for v in GALLERY_VARIANTS:
            src_file = src_dir / f"{v}.jpg"
            if not src_file.exists():
                continue
            img = cv2.imread(str(src_file))
            if img is None:
                continue

            disp_rel = f"gallery/assets/{pid}/{v}.jpg"
            crop_rel = f"gallery/assets/{pid}/crop-{v}.jpg"
            disp_img = resize_max_side(img, 1400)
            dw, dh = write_stripped_jpeg(disp_img, out_dir / disp_rel, quality=90)

            ih, iw = img.shape[:2]
            img_aligned = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA) if (ih, iw) != (rh, rw) else img
            crop_img = img_aligned[y0:y1, x0:x1]
            cw_px, ch_px = write_stripped_jpeg(crop_img, out_dir / crop_rel, quality=92)

            if v != "lightroom":
                metrics_vs_ref[v] = cielab_metrics(img_aligned, ref_img)

            exported_variants[pid].add(v)
            variants_out.append(
                {
                    "id": v,
                    "label": VARIANT_LABELS[v],
                    "display_asset": disp_rel,
                    "crop_asset": crop_rel,
                    "width": dw,
                    "height": dh,
                    "crop_width": cw_px,
                    "crop_height": ch_px,
                    "colour_space": "sRGB",
                    "sha256": sha256_file(out_dir / disp_rel),
                }
            )

        # Thumbnail from auto5 (or lightroom)
        thumb_src = cv2.imread(str(src_dir / ("auto5.jpg" if (src_dir / "auto5.jpg").exists() else "lightroom.jpg")))
        thumb_rel = f"gallery/assets/{pid}/thumb.jpg"
        tw, th = write_stripped_jpeg(resize_max_side(thumb_src, 480), out_dir / thumb_rel, quality=84)

        items.append(
            {
                "id": pid,
                "title": entry["title"],
                "selection": {
                    "kind": entry["selection_kind"],
                    "reason": entry["selection_reason"],
                },
                "outcome": entry["outcome"],
                "lighting": entry["lighting"],
                "subject": entry["subject"],
                "capture": {
                    "camera": model or "Unknown",
                    "lens": lens,
                    "iso": int(iso) if iso is not None and int(iso) > 0 else None,
                    "focal_mm": round(float(focal_mm), 1) if focal_mm is not None and float(focal_mm) > 0 else None,
                    "aperture": f"f/{float(f_number):.1f}" if f_number is not None and float(f_number) > 0 else None,
                    "exposure": format_exposure(exposure_s),
                },
                "thumb_asset": thumb_rel,
                "thumb_width": tw,
                "thumb_height": th,
                "crop_region": {
                    "label": entry["crop_label"],
                    "box_norm": [cx, cy, cw, ch],
                    "note": "Registered crop from the 1400 px arena display render (not a 1:1 sensor RAW loupe).",
                },
                "variants": variants_out,
                "metrics_vs_lightroom": metrics_vs_ref,
                "observation": entry["observation"],
                "consent": {
                    "approved": True,
                    "reviewed_at": approved["reviewed_at"],
                    "licence_ref": approved["licence_ref"],
                },
                "evidence_refs": ["E3", "E4", "E6"],
            }
        )

    gallery_doc = {
        "schema_version": 1,
        "selection_method": "Curated non-person subset visually reviewed on 2026-12-02 across two cameras, lighting conditions, improvements, hard cases, a non-improvement, and two failures. Not a random sample of the private archive.",
        "colour_space_note": "All display variants are stripped sRGB JPEGs (max 1400 px long side, q90) registered on the Lightroom reference frame. Viewers' displays are not calibrated.",
        "items": items,
    }
    return gallery_doc, exported_variants


def parse_sharpening_comparison() -> dict:
    """Parse the verified A7C processor comparison tables from docs/sharpening_comparison.md."""
    md = (REPO_ROOT / "docs" / "sharpening_comparison.md").read_text(encoding="utf-8")
    sections: dict[str, list[dict]] = {}
    in_a7c = False
    current_section: str | None = None
    in_table = False
    headers: list[str] = []

    for line in md.splitlines():
        if line.startswith("## "):
            in_a7c = line.strip() == "## A7C set"
            current_section = None
            in_table = False
            continue
        if not in_a7c:
            continue
        if line.startswith("### "):
            current_section = line[4:].strip()
            in_table = False
            headers = []
            continue
        if current_section and line.startswith("| program |"):
            headers = [h.strip() for h in line.strip("|").split("|")]
            in_table = True
            sections[current_section] = []
            continue
        if in_table:
            if line.startswith("|---"):
                continue
            if not line.startswith("|"):
                in_table = False
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) == len(headers):
                row = {"program": cells[0]}
                for h, val in zip(headers[1:], cells[1:], strict=True):
                    try:
                        row[h] = float(val)
                    except ValueError:
                        row[h] = val
                sections[current_section].append(row)

    return {
        "cohort": "46 A7C candidates at 3000 px long side (q95 comparison run, 2026-10-24)",
        "caveat": "Metrics are implementation-specific (scripts/compare_detail.py). Higher is better for sharp and detail; lower is better for halo, ring, noise, cnoise, and halo/sharp. JPEG quality alone shifts flat-area noise, so all outputs were compared near q92–q96.",
        "evidence_refs": ["E7"],
        "subsets": [
            {"id": "all", "label": "All A7C (46)", "rows": sections.get("All pictures", [])},
            {"id": "iso_0_250", "label": "ISO 0–250 (12)", "rows": sections.get("ISO 0-250 (12 pictures)", [])},
            {"id": "iso_251_800", "label": "ISO 251–800 (7)", "rows": sections.get("ISO 251-800 (7 pictures)", [])},
            {
                "id": "iso_801_2500",
                "label": "ISO 801–2500 (10)",
                "rows": sections.get("ISO 801-2500 (10 pictures)", []),
            },
            {
                "id": "iso_2501_6000",
                "label": "ISO 2501–6000 (7)",
                "rows": sections.get("ISO 2501-6000 (7 pictures)", []),
            },
            {
                "id": "iso_6001_plus",
                "label": "ISO 6001+ (10)",
                "rows": sections.get("ISO 6001-1000000 (10 pictures)", []),
            },
        ],
    }


def export_develop(approved: dict, out_dir: pathlib.Path) -> dict:
    """Slice registered 1:1 processor comparison crops and summarise RAW quality checks."""
    neutral_assets = REPO_ROOT / "out" / "report" / "neutral" / "assets"
    tile_names = [
        ("camera", "Camera JPEG", 0, 0),
        ("darktable", "darktable (default)", 0, 1),
        ("rawtherapee", "RawTherapee (auto-matched)", 0, 2),
        ("ours_final", "Strata Stills (final JPEG)", 0, 3),
        ("ours_developed", "Strata Stills: developed", 1, 0),
        ("ours_levelled", "Strata Stills: levelled", 1, 1),
        ("ours_resized", "Strata Stills: resized", 1, 2),
        ("ours_sharpened", "Strata Stills: sharpened", 1, 3),
    ]

    crops_out = []
    for entry in approved["develop_crops"]:
        pid = entry["public_id"]
        stem = entry["source_stem"]
        grid_img = cv2.imread(str(neutral_assets / f"{stem}-crop1.jpg"))
        ov_img = cv2.imread(str(neutral_assets / f"{stem}-overview.jpg"))
        if grid_img is None or ov_img is None:
            raise FileNotFoundError(f"Missing neutral report assets for {pid}")

        ov_rel = f"develop/assets/{pid}/overview.jpg"
        ow, oh = write_stripped_jpeg(resize_max_side(ov_img, 960), out_dir / ov_rel, quality=88)

        gh, gw = grid_img.shape[:2]
        # build_report.py writes a 4x2 sheet (8 panels, each 400 px wide) unless an optional 9th
        # panel (3x3 sheet) is present. Verify the expected 4x2 geometry before slicing.
        if gw != 1600 or gh % 2 != 0:
            raise ValueError(
                f"Unexpected report crop sheet geometry for {pid}: {gw}x{gh} (expected 4x2 8-panel sheet, 1600 px wide)"
            )
        cell_h = gh // 2
        cell_w = gw // 4
        header_trim = 24  # strip the baked-in black text header bar at top of each tile

        tiles = []
        for tid, label, r, c in tile_names:
            y0 = r * cell_h + header_trim
            y1 = (r + 1) * cell_h
            x0 = c * cell_w
            x1 = (c + 1) * cell_w
            tile_img = grid_img[y0:y1, x0:x1]
            t_rel = f"develop/assets/{pid}/{tid}.jpg"
            tw, th = write_stripped_jpeg(tile_img, out_dir / t_rel, quality=94)
            tiles.append(
                {
                    "id": tid,
                    "label": label,
                    "asset": t_rel,
                    "width": tw,
                    "height": th,
                    "sha256": sha256_file(out_dir / t_rel),
                }
            )

        crops_out.append(
            {
                "id": pid,
                "title": entry["title"],
                "camera": entry["camera"],
                "note": entry["note"],
                "overview_asset": ov_rel,
                "overview_width": ow,
                "overview_height": oh,
                "tiles": tiles,
            }
        )

    # Summarise docs/quality_raw.json without exposing private stems
    qraw = json.loads((REPO_ROOT / "docs" / "quality_raw.json").read_text(encoding="utf-8"))
    metric_keys = [
        ("colour", "Colour fidelity vs RAW", "higher", "ratio"),
        ("pinned", "Pinned / clipped pixels", "lower", "fraction"),
        ("curve_flat", "Tone curve flat spots", "lower", "fraction"),
        ("curve_steep", "Max tone curve slope", "lower", "slope"),
        ("specks", "Dark-speck artifacts", "lower", "per million smooth px"),
        ("noise", "Flat-area luminance noise", "lower", "ratio vs RAW"),
        ("sharp", "Edge sharpness", "higher", "gradient"),
        ("halo", "Sharpening halo", "lower", "overshoot"),
    ]
    qraw_summary = []
    for key, label, direction, unit in metric_keys:
        vals = [float(row[key]) for row in qraw.values() if key in row and row[key] is not None]
        if vals:
            arr = np.array(vals)
            qraw_summary.append(
                {
                    "id": key,
                    "label": label,
                    "direction": direction,
                    "unit": unit,
                    "n": len(vals),
                    "median": round(float(np.median(arr)), 4),
                    "p90": round(float(np.percentile(arr, 90)), 4),
                    "max": round(float(np.max(arr)), 4),
                }
            )

    return {
        "schema_version": 1,
        "pipeline_stages": [
            {
                "id": "decode",
                "label": "Decode & demosaic",
                "subtitle": "LibRaw / rawpy 16-bit linear",
                "detail": "Reads sensor CFA data, black/white levels, and camera colour matrices into linear float32.",
            },
            {
                "id": "lens",
                "label": "Sensor & lens correction",
                "subtitle": "Lensfun + capped-gain shading",
                "detail": "Corrects geometric distortion, TCA, and vignetting with bounded gain to avoid shadow amplification.",
                "metrics": [{"label": "kit-zoom fix", "value": "0% → 96%"}],
            },
            {
                "id": "tone",
                "label": "Colour, exposure & tone",
                "subtitle": "Camera-profiled neutral curve",
                "detail": "Applies white balance, matrix colour transform, and highlight-preserving tone curve.",
            },
            {
                "id": "denoise",
                "label": "Noise & detail",
                "subtitle": "Classical wavelet / chroma denoise",
                "detail": "Suppresses chroma noise and high-ISO grain while retaining roof, brick, and foliage micro-texture.",
            },
            {
                "id": "geometry",
                "label": "Level, resize & sharpen",
                "subtitle": "Activity-masked unsharp mask",
                "detail": "Horizon levelling, Lanczos/area downscale, and edge-activity-masked sharpening (halo/sharp 0.90).",
            },
            {
                "id": "look",
                "label": "Optional learned look",
                "subtitle": "stratastills.look (auto5)",
                "detail": "Applies photographer-specific tone and colour transform predicted from the neutral image.",
            },
        ],
        "lens_shading_case": {
            "title": "Kit-zoom lens-name matching and capped-gain shading correction",
            "cohort": "53 Sony A7C kit-zoom images deliberately selected for previously failed tone matching",
            "caveat": "This 53-image subset was selected specifically because tone matching failed; 96% is the recovery rate on that failure slice, not archive-wide accuracy.",
            "evidence_refs": ["E5"],
            "steps": [
                {"label": "No lens profile (name mismatch)", "tone_match_rate_pct": 0, "matched": 0, "total": 53},
                {"label": "Full unconstrained shading profile", "tone_match_rate_pct": 55, "matched": 29, "total": 53},
                {"label": "Capped-gain shading branch", "tone_match_rate_pct": 96, "matched": 51, "total": 53},
            ],
        },
        "processor_comparison": parse_sharpening_comparison(),
        "processor_crops": crops_out,
        "quality_raw": {
            "cohort": f"{len(qraw)} calibration RAWs across 5 cameras (docs/quality_raw.json, 2026-10-31)",
            "evidence_refs": ["E9"],
            "metrics": qraw_summary,
        },
    }


def export_learning(conn) -> dict:
    """Export real archive profile counts + verified historical held-out learning evaluations."""
    total_photos = int(conn.execute(text("SELECT count(*) FROM photos.photo_meta")).scalar() or 0)
    cam_rows = conn.execute(
        text("SELECT COALESCE(model, 'Unknown'), count(*) FROM photos.photo_meta GROUP BY 1 ORDER BY 2 DESC")
    ).fetchall()
    iso_rows = conn.execute(
        text(
            """
            SELECT CASE
                WHEN iso IS NULL THEN 'Unknown'
                WHEN iso <= 200 THEN 'ISO ≤ 200'
                WHEN iso <= 800 THEN 'ISO 201–800'
                WHEN iso <= 3200 THEN 'ISO 801–3200'
                ELSE 'ISO 3200+'
            END AS bucket, count(*)
            FROM photos.photo_meta
            GROUP BY 1
            """
        )
    ).fetchall()
    iso_order = ["ISO ≤ 200", "ISO 201–800", "ISO 801–3200", "ISO 3200+", "Unknown"]
    iso_map = {r[0]: int(r[1]) for r in iso_rows}

    year_rows = conn.execute(
        text(
            """
            SELECT EXTRACT(YEAR FROM taken_at)::int AS yr, count(*)
            FROM photos.photo_meta
            WHERE taken_at IS NOT NULL
            GROUP BY 1
            ORDER BY 1
            """
        )
    ).fetchall()

    return {
        "schema_version": 1,
        "dataset_profile": {
            "archive_total_indexed": total_photos,
            "paired_raw_lightroom_count": 21367,
            "shoot_count": 445,
            "held_out_eval_count": 2829,
            "evidence_refs": ["E2", "E3"],
            "split_note": "Archive counts (21,367 paired RAWs across 445 shoots) are from the Lightroom pairing pipeline [E2]; the 2,829 held-out count is from the 8–9 November shoot-separated evaluation [E3]. Subsequent filtering changes eligible counts, so train size is not inferred by subtracting 2,829 from 21,367.",
            "cameras": [{"label": str(m), "count": int(c)} for m, c in cam_rows if int(c) > 0],
            "iso_buckets": [{"label": k, "count": iso_map[k]} for k in iso_order if iso_map.get(k, 0) > 0],
            "years": [
                {"year": int(y), "count": int(c)} for y, c in year_rows if y is not None and 2008 <= int(y) <= 2026
            ],
        },
        "held_out_evaluation": {
            "id": "look-neutral-2026-11-09",
            "evidence_status": "logged_historical",
            "evidence_refs": ["E3"],
            "cohort": {
                "name": "held-out shoots (2026-11-08 – 09)",
                "n_images": 2829,
                "evaluation_resolution_px": 128,
            },
            "caveat": "Logged historical aggregate at 128 px resolution from docs/progress.md [E3]. The oracle row fits directly using each image's target Lightroom edit and is an attainable-fit upper bound, not a deployable model.",
            "candidates": [
                {
                    "id": "neutral-unchanged",
                    "label": "Neutral input unchanged",
                    "category": "Baseline",
                    "abs_lightness_diff": 12.28,
                    "colour_distance": 8.19,
                    "is_oracle": False,
                },
                {
                    "id": "camera-trained-on-neutral",
                    "label": "Camera-trained XGBoost on neutral",
                    "category": "Mismatched input",
                    "abs_lightness_diff": 7.64,
                    "colour_distance": 6.99,
                    "is_oracle": False,
                },
                {
                    "id": "neutral-xgboost",
                    "label": "XGBoost trained on neutral",
                    "category": "Tabular",
                    "abs_lightness_diff": 6.65,
                    "colour_distance": 6.64,
                    "is_oracle": False,
                },
                {
                    "id": "neutral-resnet",
                    "label": "ResNet-18 + features on neutral",
                    "category": "Neural",
                    "abs_lightness_diff": 6.02,
                    "colour_distance": 6.35,
                    "is_oracle": False,
                },
                {
                    "id": "neutral-resnet-cam",
                    "label": "ResNet-18 + camera preview",
                    "category": "Neural",
                    "abs_lightness_diff": 6.00,
                    "colour_distance": 6.39,
                    "is_oracle": False,
                },
                {
                    "id": "oracle-fit",
                    "label": "Per-image reference fit (oracle)",
                    "category": "Oracle bound",
                    "abs_lightness_diff": 2.88,
                    "colour_distance": 3.24,
                    "is_oracle": True,
                },
            ],
        },
        "ablations": [
            {
                "id": "train-on-neutral",
                "question": "Train on the actual neutral input instead of camera JPEG?",
                "scope": "2,829 held-out photographs, 128 px (XGBoost)",
                "observed": "Mean |ΔL*| 7.64 → 6.65; colour distance 6.99 → 6.64.",
                "outcome": "improved",
                "decision": "Adopted: match training inputs to inference inputs.",
                "evidence_refs": ["E3"],
            },
            {
                "id": "add-resnet",
                "question": "Add a ResNet-18 visual backbone alongside image features?",
                "scope": "2,829 held-out photographs, 128 px",
                "observed": "Mean |ΔL*| 6.65 → 6.02; colour distance 6.64 → 6.35.",
                "outcome": "improved",
                "decision": "Promoted to neural look candidates in the arena.",
                "evidence_refs": ["E3"],
            },
            {
                "id": "add-camera-preview",
                "question": "Feed the camera JPEG preview into the neutral-trained ResNet-18?",
                "scope": "2,829 held-out photographs, 128 px",
                "observed": "6.00 / 6.39 vs 6.02 / 6.35 (within noise, slightly worse colour).",
                "outcome": "neutral",
                "decision": "Not adopted: extra input dependency without clear gain.",
                "evidence_refs": ["E3"],
            },
            {
                "id": "add-vision-tags",
                "question": "Add VLM-generated scene/subject vision tags as features?",
                "scope": "Tagged training subset, 128 px",
                "observed": "6.32 / 6.54 → 6.36 / 6.56 (no improvement).",
                "outcome": "negative",
                "decision": "Rejected for look prediction; vision tags kept for search/filtering only.",
                "evidence_refs": ["E4"],
            },
            {
                "id": "per-image-selector",
                "question": "Train a per-image selector to pick the best auto variant?",
                "scope": "Held-out ΔE2000 comparison against always using auto5",
                "observed": "9.24–9.27 ΔE2000 vs 9.26 for always using auto5 (oracle 8.36).",
                "outcome": "negative",
                "decision": "Rejected: selector added complexity without beating a single default.",
                "evidence_refs": ["E5"],
            },
        ],
    }


def export_arena(exported_variants: dict[str, set[str]]) -> dict:
    """Export the real live arena snapshot using stratastills.arena calculations."""
    st = arena_store.get()
    pool = st.pool()
    votes = st.votes()
    retired = sorted(st.retired())
    current = AR.current_votes(votes, pool)

    latest_ts = max((float(v["t"]) for v in votes if v.get("t") is not None), default=None)
    snapshot_date = (
        dt.datetime.fromtimestamp(latest_ts, dt.UTC).strftime("%Y-%m-%d")
        if latest_ts is not None
        else dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")
    )

    bt_all = AR.bradley_terry(votes)
    ci_all = AR.bootstrap(votes, n=300)
    h2h_all = AR.head_to_head(votes)
    side_all = AR.side_advantage(votes)

    distinct_pics_all = len({v["pic"] for v in votes})
    distinct_pics_cur = len({v["pic"] for v in current})

    # Count votes per variant
    votes_by_variant: dict[str, int] = {}
    for v in votes:
        votes_by_variant[v["a"]] = votes_by_variant.get(v["a"], 0) + 1
        votes_by_variant[v["b"]] = votes_by_variant.get(v["b"], 0) + 1

    # Build sorted rating rows
    ordered_variants = sorted(bt_all.keys(), key=lambda k: -bt_all[k])
    ratings = []
    for vid in ordered_variants:
        lo, hi = ci_all.get(vid, (bt_all[vid], bt_all[vid]))
        ratings.append(
            {
                "id": vid,
                "label": VARIANT_LABELS.get(vid, vid),
                "rating": round(float(bt_all[vid]), 1),
                "ci_low": round(float(lo), 1),
                "ci_high": round(float(hi), 1),
                "votes": votes_by_variant.get(vid, 0),
                "retired": vid in retired,
            }
        )

    pairs_out = []
    for (va, vb), counts in sorted(h2h_all.items()):
        aw, bw, ties = int(counts[0]), int(counts[1]), int(counts[2])
        if aw + bw + ties > 0:
            pairs_out.append({"a": va, "b": vb, "aWins": aw, "bWins": bw, "ties": ties})

    # Build 4 curated blind demo pairs from our visually-reviewed public photos
    demo_specs = [
        ("fountain-evening", "neutral", "auto5", "Evening park fountain — neutral RAW vs learned auto5"),
        ("mossy-kitten", "neutral", "auto5", "ISO 3200 kitten in stone wall — neutral RAW vs learned auto5"),
        ("heron-profile", "camera", "auto5", "Grey heron over lily pads — Camera JPEG vs learned auto5"),
        ("glazed-dome", "auto5", "lightroom", "Backlit glazed dome (hard case) — learned auto5 vs Lightroom reference"),
    ]
    demo_pairs = []
    for pid, left_v, right_v, caption in demo_specs:
        avail = exported_variants.get(pid, set())
        if left_v not in avail or right_v not in avail:
            continue
        demo_pairs.append(
            {
                "id": f"demo-{pid}-{left_v}-{right_v}",
                "photo_id": pid,
                "caption": caption,
                "a": {"variant": left_v, "label": VARIANT_LABELS[left_v], "src": f"gallery/assets/{pid}/{left_v}.jpg"},
                "b": {
                    "variant": right_v,
                    "label": VARIANT_LABELS[right_v],
                    "src": f"gallery/assets/{pid}/{right_v}.jpg",
                },
            }
        )

    return {
        "schema_version": 1,
        "snapshot_date": snapshot_date,
        "evidence_refs": ["E5", "E6"],
        "total_votes": len(votes),
        "current_revision_votes": len(current),
        "superseded_votes": len(votes) - len(current),
        "distinct_images_voted": distinct_pics_all,
        "distinct_images_current": distinct_pics_cur,
        "pool_size": len(pool),
        "photographer_count": 1,
        "retired_variants": retired,
        "side_advantage_odds": round(float(side_all), 3) if side_all is not None else None,
        "sampling_note": "Pairs are adaptively sampled to prioritise informative differences, cast by one photographer. Bradley–Terry intervals are 300-resample bootstrap estimates over votes; they describe one photographer's consistency rather than a population preference.",
        "version_policy": {
            "resolution_px": 512,
            "cielab_delta_e_threshold": 2.3,
            "max_changed_pixel_pct": 2.0,
            "note": "Historical retention rule [E6]: when a render changes, the old and new 512 px CIELAB renders are compared; if at most 2% of pixels exceed ΔE 2.3, prior votes are retained, otherwise they are marked superseded (never deleted).",
        },
        "ratings": ratings,
        "pairs": pairs_out,
        "demo_pairs": demo_pairs,
    }


def export_performance() -> dict:
    """Export verified historical 48 MP profiling measurements [E10]."""
    return {
        "schema_version": 1,
        "evidence_refs": ["E10"],
        "hardware": "NVIDIA RTX 3060 (12 GB VRAM) + desktop CPU",
        "workload": "48 MP RAW end-to-end development trial (docs/progress.md, 2026-10-22)",
        "caveat": "Representative single-image historical timings, not distributional latency percentiles. Same-settings CPU vs GPU speedup is 94.5 / 14.4 ≈ 6.6×; total before/after programme speedup including CPU work elimination is 110 / 14.4 ≈ 7.6×. Cached run skips detail analysis and is a different workload.",
        "runs": [
            {
                "id": "original",
                "label": "Original CPU pipeline",
                "seconds": 110.0,
                "workload_note": "Before redundant-work elimination and GPU port",
                "speedup_vs_original": 1.0,
                "is_cached": False,
            },
            {
                "id": "opt-cpu",
                "label": "Optimised CPU path",
                "seconds": 94.5,
                "workload_note": "Same pipeline settings on CPU after removing repeated work",
                "speedup_vs_original": round(110.0 / 94.5, 2),
                "is_cached": False,
            },
            {
                "id": "gpu-cold",
                "label": "Optimised GPU path (cold)",
                "seconds": 14.4,
                "workload_note": "PyTorch CUDA on RTX 3060, full end-to-end run",
                "speedup_vs_original": round(110.0 / 14.4, 2),
                "is_cached": False,
            },
            {
                "id": "gpu-cached",
                "label": "GPU path (detail cached)",
                "seconds": 10.0,
                "workload_note": "Reuses cached detail-analysis stage (different workload)",
                "speedup_vs_original": round(110.0 / 10.0, 2),
                "is_cached": True,
            },
        ],
        "engineering_notes": [
            {
                "title": "CPU/GPU numerical equivalence",
                "detail": "The PyTorch GPU path is validated against the CPU reference implementation via automated parity checks (scripts/gpu_parity.py) to ensure visual and numerical consistency.",
            },
            {
                "title": "Memory-aware tiled processing",
                "detail": "Large sensors and panoramas exceeding single-pass VRAM budgets fall back to overlapping tiles (src/stratastills/gpu_tiled.py and cpu_tiled.py) with seam-free blending.",
            },
            {
                "title": "Hardware measurement scope",
                "detail": "Benchmarked timings above are measured on CUDA (RTX 3060) and desktop CPU. Code paths for Apple MPS exist with historical caveats and are not claimed as benchmarked here.",
            },
        ],
    }


def export_experiments() -> dict:
    """Curated, searchable decision & evidence index."""
    return {
        "schema_version": 1,
        "entries": [
            {
                "id": "exp-llm-slider-tools",
                "date": "2026-12-27",
                "domain": "Learning",
                "question": "Can a language model (Claude Sonnet), given the brightness, warmth and tint controls as tools, improve on the learned look?",
                "approaches": [
                    "auto5 untouched (8.93)",
                    "Sonnet, one answer (8.55)",
                    "Sonnet, checking its own previews (8.49)",
                    "Sonnet, told to be bold (8.36)",
                    "Sonnet, made to use local edits (8.34)",
                    "Best three sliders fitted to the Lightroom edit (5.00)",
                    "Best single colour table fitted to the Lightroom edit (1.96)",
                ],
                "outcome": "On 36 pictures Sonnet moved the mean ΔE2000 from 8.93 to 8.3–8.5, where the best possible slider values reach 5.00. It often chose the right direction but moved far too little (about 0.08 stops of brightness where the best fit used 0.50). Examples, histograms, grids and more controls did not beat auto5 on unselected pictures.",
                "decision": "Rejected",
                "status": "Negative result",
                "limitation": "36 pictures chosen mostly from auto5's misses; one model. The fitted rows use the Lightroom edit, so they are upper bounds, not methods.",
                "evidence_refs": ["E11"],
            },
            {
                "id": "exp-learned-colour-table",
                "date": "2026-12-27",
                "domain": "Learning",
                "question": "Does predicting a whole colour table per picture beat auto5 on unseen pictures?",
                "approaches": [
                    "auto5 (6.83)",
                    "ConvNeXt colour table, fed the neutral version and auto5 (6.31)",
                    "Vignette, clarity and local-grid stages after the table",
                    "Specialists for each kind of light",
                    "The rest of the shoot as context",
                    "A learned chooser between three candidates (6.36; a perfect one 5.75)",
                ],
                "outcome": "The learned colour table scored 6.31 ΔE2000 against auto5's 6.83 on 2,821 unseen pictures, the first clear gain over auto5. The later stages, the specialists, shoot context and the learned chooser added nothing on unseen pictures.",
                "decision": "Adopted (in auto8)",
                "status": "Confirmed (held-out)",
                "limitation": "Near-identical frames edited separately in Lightroom differ from each other by about 4, so part of the remaining error cannot be removed. The photographs on this site still show auto5.",
                "evidence_refs": ["E11"],
            },
            {
                "id": "exp-misses-judged-by-eye",
                "date": "2026-12-27",
                "domain": "Learning",
                "question": "Are the pictures furthest from the Lightroom edit actually bad pictures?",
                "approaches": [
                    "auto5's 100 furthest misses, each marked good or bad by eye",
                    "A second page of 60",
                    "Automatic colour-cast checks on 30 suspects",
                ],
                "outcome": "Of the 100 furthest misses 87 were marked good and 13 bad, all 13 for white balance; the second page of 60 had 2 bad. The automatic cast checks were mostly false alarms (2 of 30 really bad), and no automatic fix cured a scene.",
                "decision": "Judge changes on blind preference pages with new photos each time; distance from the Lightroom edit is kept as a guide only",
                "status": "Confirmed (by eye, one judge)",
                "limitation": "One judge. The distance metric is still what the models are trained on.",
                "evidence_refs": ["E11"],
            },
            {
                "id": "exp-auto8-default",
                "date": "2026-12-27",
                "domain": "Arena",
                "question": "Should the colour table with a retrained face step (auto8) replace auto5 as the automatic look?",
                "approaches": [
                    "auto5",
                    "auto8: learned colour table plus a face step",
                ],
                "outcome": "On 861 pictures with a face auto8 scored 6.39 against 6.89 overall, and 7.71 against 7.95 on the face. A first blind page of 40 pairs was level (21 to 18, 1 the same); on the 25 pairs that differ most auto8 was picked 10 to 2, with 13 the same. A new arena round had no winner after 112 answers. On 41 pictures in tricky light, auto5 was bad on 6 and auto8 on 2.",
                "decision": "Adopted as the default, by the photographer's decision",
                "status": "Active",
                "limitation": "The evidence leans towards auto8 without proving it: small pages, one judge. Sun and shade in one picture is still its weakest case.",
                "evidence_refs": ["E11"],
            },
            {
                "id": "exp-neutral-input-training",
                "date": "2026-11-09",
                "domain": "Learning",
                "question": "Does training the look model on neutral RAW renders instead of camera JPEGs improve held-out accuracy?",
                "approaches": [
                    "Camera-trained XGBoost on neutral",
                    "Neutral-trained XGBoost",
                    "ResNet-18 + features on neutral",
                ],
                "outcome": "On 2,829 held-out photographs (128 px), mean |ΔL*| dropped from 7.64 to 6.65 (XGBoost) and 6.02 (ResNet-18 + features); colour distance dropped from 6.99 to 6.64 and 6.35.",
                "decision": "Adopted",
                "status": "Confirmed (held-out)",
                "limitation": "Historical 128 px aggregate; split manifest and shoot-cluster bootstrap CIs are not yet exported as per-image public data.",
                "evidence_refs": ["E3"],
            },
            {
                "id": "exp-vision-tag-ablation",
                "date": "2026-11-14",
                "domain": "Learning",
                "question": "Do VLM-generated semantic scene and subject tags improve look prediction?",
                "approaches": ["ResNet-18 + image features", "ResNet-18 + image features + vision tags"],
                "outcome": "On the tagged training subset, adding vision tags moved error from 6.32 / 6.54 to 6.36 / 6.56 — no gain.",
                "decision": "Rejected",
                "status": "Negative result",
                "limitation": "Tested on one tag schema and feature encoding; tags remain useful for catalogue search and privacy filtering.",
                "evidence_refs": ["E4"],
            },
            {
                "id": "exp-variant-selector",
                "date": "2026-11-25",
                "domain": "Learning",
                "question": "Can a per-image meta-selector pick the best auto variant for each photograph?",
                "approaches": ["Always auto5", "Learned per-image selector", "Per-image oracle"],
                "outcome": "Tested selectors scored 9.24–9.27 ΔE2000 vs 9.26 for always using auto5 (oracle 8.36).",
                "decision": "Rejected",
                "status": "Negative result",
                "limitation": "Per-image oracle headroom (0.90 ΔE2000) shows room exists, but current features do not reliably predict which model wins.",
                "evidence_refs": ["E5"],
            },
            {
                "id": "exp-kit-zoom-shading",
                "date": "2026-11-25",
                "domain": "RAW Development",
                "question": "Why did 53 Sony A7C kit-zoom photos fail tone matching, and how should shading correction be bounded?",
                "approaches": [
                    "No lens profile (name mismatch)",
                    "Unconstrained Lensfun shading",
                    "Capped-gain shading branch",
                ],
                "outcome": "On the 53 failed-tone-match kit-zoom photos, tone-match rate rose from 0% to 55% (unconstrained) and 96% (capped-gain).",
                "decision": "Adopted",
                "status": "Confirmed (failure slice)",
                "limitation": "96% is measured on the 53 deliberately selected failure images, not archive-wide accuracy.",
                "evidence_refs": ["E5"],
            },
            {
                "id": "exp-activity-sharpening",
                "date": "2026-10-24",
                "domain": "RAW Development",
                "question": "Can activity-masked sharpening match or beat external RAW processors without increasing halos or flat-area noise?",
                "approaches": ["Camera JPEG", "darktable", "RawTherapee", "Strata Stills (previous vs new default)"],
                "outcome": "Across 46 A7C photos (3000 px, q95), new-default reached sharpness 18.88 with halo/sharp 0.904 (lowest among all 5) and flat-area noise 0.73. Camera JPEG retained higher detail score (3.33 vs 3.19).",
                "decision": "Adopted",
                "status": "Confirmed (benchmark)",
                "limitation": "Metrics are implementation-specific (compare_detail.py); JPEG quality strongly affects flat-area noise.",
                "evidence_refs": ["E7"],
            },
            {
                "id": "exp-learned-vs-classical-denoise",
                "date": "2026-10-22",
                "domain": "RAW Development",
                "question": "Does GPU neural denoising outperform the classical wavelet/chroma pipeline on real textures?",
                "approaches": ["GPU learned denoiser", "Classical wavelet + chroma denoise"],
                "outcome": "Learned denoising flattened fine roof, brick, and foliage texture and was slower; returned to the classical pipeline with tuned chroma suppression.",
                "decision": "Retired learned denoiser",
                "status": "Negative result",
                "limitation": "Evaluated qualitatively and via detail/noise metrics on candidate crops; newer denoisers were not tested.",
                "evidence_refs": ["E1"],
            },
            {
                "id": "exp-vote-version-retention",
                "date": "2026-11-11",
                "domain": "Arena",
                "question": "How should blind pairwise votes behave when pipeline code changes?",
                "approaches": [
                    "Discard all votes on code change",
                    "Retain votes within 512 px CIELAB ΔE ≤ 2.3 (≤2% pixels)",
                    "Strict hash match",
                ],
                "outcome": "Implemented perceptual-tolerance retention with non-destructive superseding (161 of 1,010 historical votes remain current after major look/alignment updates).",
                "decision": "Adopted (with strict-hash preference for future runs)",
                "status": "Active",
                "limitation": "Downsampling to 512 px can miss fine sharpening/denoising changes; strict output-hash matching is preferred for future studies.",
                "evidence_refs": ["E6"],
            },
            {
                "id": "exp-gpu-acceleration",
                "date": "2026-10-22",
                "domain": "Performance",
                "question": "Where does end-to-end 48 MP RAW development time go, and how much does PyTorch CUDA acceleration save?",
                "approaches": [
                    "Original CPU (110 s)",
                    "Optimised CPU (94.5 s)",
                    "RTX 3060 GPU cold (14.4 s)",
                    "RTX 3060 GPU cached (10.0 s)",
                ],
                "outcome": "6.6× same-settings CPU→GPU speedup (94.5 s → 14.4 s) and 7.6× overall programme reduction from 110 s, verified against CPU parity tests.",
                "decision": "Adopted",
                "status": "Confirmed (representative trial)",
                "limitation": "Single-image representative trial on RTX 3060; Apple MPS is not benchmarked.",
                "evidence_refs": ["E10"],
            },
        ],
    }


def main() -> None:
    approved = tomllib.loads(APPROVED_TOML.read_text(encoding="utf-8"))
    staging_dir = OUT_DIR.parent / f".staging-{OUT_DIR.name}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    try:
        eng = connect(settings.database_url())
        with eng.connect() as conn:
            gallery_doc, exported_variants = export_gallery(approved, conn, staging_dir)
            learning_doc = export_learning(conn)

        develop_doc = export_develop(approved, staging_dir)
        arena_doc = export_arena(exported_variants)
        performance_doc = export_performance()
        experiments_doc = export_experiments()

        outputs = {
            "gallery/index.json": gallery_doc,
            "develop/index.json": develop_doc,
            "learning/index.json": learning_doc,
            "arena/summary.json": arena_doc,
            "performance/index.json": performance_doc,
            "experiments/index.json": experiments_doc,
        }

        for rel, doc in outputs.items():
            p = staging_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        # Build file checksum inventory
        manifest_path = staging_dir / "manifest.json"
        files_manifest = {}
        for f in sorted(staging_dir.rglob("*")):
            if f.is_file() and f != manifest_path:
                rel = f.relative_to(staging_dir).as_posix()
                files_manifest[rel] = {
                    "sha256": sha256_file(f),
                    "bytes": f.stat().st_size,
                }

        manifest = {
            "schema_version": 1,
            "snapshot_id": f"stills-{approved['reviewed_at']}-{git_commit()}",
            "source_commit": git_commit(),
            "exported_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "reviewed_at": approved["reviewed_at"],
            "licence_ref": approved["licence_ref"],
            "data": {
                "gallery": "gallery/index.json",
                "develop": "develop/index.json",
                "learning": "learning/index.json",
                "arena": "arena/summary.json",
                "performance": "performance/index.json",
                "experiments": "experiments/index.json",
            },
            "evidence": EVIDENCE_INDEX,
            "files": files_manifest,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        backup_dir = OUT_DIR.parent / f".backup-{OUT_DIR.name}"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        if OUT_DIR.exists():
            OUT_DIR.rename(backup_dir)
        staging_dir.rename(OUT_DIR)
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        raise

    total_bytes = sum(v["bytes"] for v in files_manifest.values())
    print(f"Exported {len(files_manifest)} files ({total_bytes / (1024 * 1024):.2f} MB) to {OUT_DIR}")


if __name__ == "__main__":
    main()
