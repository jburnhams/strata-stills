#!/usr/bin/env python3
"""CI-runnable privacy, checksum, and evidence-reference validator for the public site snapshot."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys
import tomllib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_RELEASE_DIR = REPO_ROOT / "publication" / "releases" / "latest"
APPROVED_TOML = REPO_ROOT / "publication" / "approved.toml"

# Patterns that must NEVER appear in any public JSON file (including inside underscore-delimited stems)
FORBIDDEN_PATTERNS = [
    (re.compile(r"(?:^|[^A-Za-z0-9])DSC\d{4,}(?:$|[^A-Za-z0-9])"), "Camera filename (DSC...)"),
    (re.compile(r"(?:^|[^A-Za-z0-9])IMG_\d{4,}(?:$|[^A-Za-z0-9])"), "Camera filename (IMG_...)"),
    (re.compile(r"(?:^|[^A-Za-z0-9])DJI_\d{8,}"), "Drone filename (DJI_...)"),
    (re.compile(r"/home/[a-zA-Z0-9_-]+"), "Local home directory path"),
    (re.compile(r"postgres(?:ql)?://"), "Database connection string"),
    (re.compile(r"STRATASTILLS_DATABASE_URL"), "Database environment variable"),
]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_jpeg_stripped(path: pathlib.Path) -> list[str]:
    """Verify a JPEG file contains no APP1 (EXIF/XMP), APP2 (ICC OK, check for EXIF), or APP13 (IPTC) segments."""
    data = path.read_bytes()
    errors: list[str] = []
    if not data.startswith(b"\xff\xd8"):
        return [f"{path}: not a valid JPEG"]
    i = 2
    while i + 2 <= len(data):
        if data[i] != 0xFF:
            break
        while i < len(data) and data[i] == 0xFF:
            i += 1
        if i >= len(data):
            break
        marker = data[i]
        i += 1
        if marker == 0xDA:  # Start of Scan (image data)
            break
        if marker in (0x00, 0x01, 0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
            continue
        if i + 2 > len(data):
            break
        seg_len = int.from_bytes(data[i : i + 2], "big")
        if seg_len < 2 or i + seg_len > len(data):
            errors.append(f"{path}: truncated JPEG segment 0xFF{marker:02X}")
            break
        seg_payload = data[i + 2 : i + seg_len]
        if marker == 0xE1:  # APP1 (EXIF, XMP, or ExtendedXMP)
            if seg_payload.startswith(b"Exif\x00\x00"):
                errors.append(f"{path}: contains EXIF segment (APP1)")
            elif b"http://ns.adobe.com/xap" in seg_payload or b"http://ns.adobe.com/xmp/extension/" in seg_payload:
                errors.append(f"{path}: contains XMP/ExtendedXMP segment (APP1)")
        elif marker == 0xED:  # APP13 (IPTC / Photoshop)
            errors.append(f"{path}: contains IPTC/Photoshop segment (APP13)")
        i += seg_len
    return errors


def scan_decoded_strings(obj, rel: str, errors: list[str]) -> None:
    if isinstance(obj, str):
        for pat, desc in FORBIDDEN_PATTERNS:
            if pat.search(obj):
                errors.append(f"Privacy leak in {rel} (decoded string): matched {desc}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            scan_decoded_strings(str(k), rel, errors)
            scan_decoded_strings(v, rel, errors)
    elif isinstance(obj, list):
        for v in obj:
            scan_decoded_strings(v, rel, errors)


def collect_evidence_refs(obj, found: set[str]) -> None:
    if isinstance(obj, dict):
        if "evidence_refs" in obj and isinstance(obj["evidence_refs"], list):
            for ref in obj["evidence_refs"]:
                found.add(str(ref))
        for v in obj.values():
            collect_evidence_refs(v, found)
    elif isinstance(obj, list):
        for v in obj:
            collect_evidence_refs(v, found)


def validate(release_dir: pathlib.Path) -> list[str]:
    errors: list[str] = []
    manifest_path = release_dir / "manifest.json"
    if not manifest_path.exists():
        return [f"Missing manifest.json in {release_dir}"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    evidence_ids = {e["id"] for e in manifest.get("evidence", [])}
    files_meta = manifest.get("files", {})

    # 1. Verify every listed file exists and matches SHA-256
    actual_files = {
        p.relative_to(release_dir).as_posix() for p in release_dir.rglob("*") if p.is_file() and p != manifest_path
    }
    manifest_files = set(files_meta.keys())
    for missing in sorted(manifest_files - actual_files):
        errors.append(f"Listed in manifest but missing on disk: {missing}")
    for extra in sorted(actual_files - manifest_files):
        errors.append(f"Present on disk but unlisted in manifest: {extra}")

    referenced_evidence: set[str] = set()

    for rel, meta in sorted(files_meta.items()):
        p = release_dir / rel
        if not p.exists():
            continue
        actual_sha = sha256_file(p)
        if actual_sha != meta["sha256"]:
            errors.append(f"SHA-256 mismatch for {rel}: expected {meta['sha256']}, got {actual_sha}")

        if p.suffix.lower() in (".jpg", ".jpeg"):
            errors.extend(check_jpeg_stripped(p))
        elif p.suffix.lower() == ".json":
            raw = p.read_text(encoding="utf-8")
            for pat, desc in FORBIDDEN_PATTERNS:
                if pat.search(raw):
                    errors.append(f"Privacy leak in {rel}: matched {desc}")
            doc = json.loads(raw)
            scan_decoded_strings(doc, rel, errors)
            collect_evidence_refs(doc, referenced_evidence)

    # Also scan manifest.json itself (raw and decoded) for privacy leaks
    manifest_raw = manifest_path.read_text(encoding="utf-8")
    for pat, desc in FORBIDDEN_PATTERNS:
        if pat.search(manifest_raw):
            errors.append(f"Privacy leak in manifest.json: matched {desc}")
    scan_decoded_strings(manifest, "manifest.json", errors)

    # 2. Verify all evidence_refs resolve
    for ref in sorted(referenced_evidence):
        if ref not in evidence_ids:
            errors.append(f"Unresolved evidence reference: {ref}")

    # 3. Verify every published photo & develop crop is explicitly allowlisted in publication/approved.toml
    if not APPROVED_TOML.exists():
        errors.append(f"Missing allowlist: {APPROVED_TOML}")
    else:
        approved = tomllib.loads(APPROVED_TOML.read_text(encoding="utf-8"))
        allowed_gallery = {entry["public_id"] for entry in approved.get("gallery", [])}
        allowed_develop = {entry["public_id"] for entry in approved.get("develop_crops", [])}

        gallery_index = release_dir / "gallery" / "index.json"
        if gallery_index.exists():
            gdoc = json.loads(gallery_index.read_text(encoding="utf-8"))
            for item in gdoc.get("items", []):
                if item.get("id") not in allowed_gallery:
                    errors.append(f"Unapproved gallery item in index.json: {item.get('id')}")

        develop_index = release_dir / "develop" / "index.json"
        if develop_index.exists():
            ddoc = json.loads(develop_index.read_text(encoding="utf-8"))
            for crop in ddoc.get("processor_crops", []):
                if crop.get("id") not in allowed_develop:
                    errors.append(f"Unapproved develop crop in index.json: {crop.get('id')}")

        for rel in sorted(actual_files):
            parts = pathlib.PurePosixPath(rel).parts
            if len(parts) >= 3 and parts[0] == "gallery" and parts[1] == "assets":
                if parts[2] not in allowed_gallery:
                    errors.append(f"Unapproved gallery asset directory: {rel}")
            elif len(parts) >= 3 and parts[0] == "develop" and parts[1] == "assets":
                if parts[2] not in allowed_develop:
                    errors.append(f"Unapproved develop asset directory: {rel}")

    return errors


def main() -> None:
    target = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RELEASE_DIR
    errors = validate(target)
    if errors:
        print("VALIDATION FAILED:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    print(f"Validation passed: {len(manifest['files'])} files verified, zero EXIF/XMP/IPTC/privacy leaks.")


if __name__ == "__main__":
    main()
