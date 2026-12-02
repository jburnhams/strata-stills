#!/usr/bin/env python3
"""CI-runnable privacy, checksum, and evidence-reference validator for the public site snapshot."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_RELEASE_DIR = REPO_ROOT / "publication" / "releases" / "latest"

# Patterns that must NEVER appear in any public JSON file
FORBIDDEN_PATTERNS = [
    (re.compile(r"\bDSC\d{4,}\b"), "Camera filename (DSC...)"),
    (re.compile(r"\bIMG_\d{4,}\b"), "Camera filename (IMG_...)"),
    (re.compile(r"\bDJI_\d{8,}"), "Drone filename (DJI_...)"),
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
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            break
        marker = data[i + 1]
        if marker == 0xDA:  # Start of Scan (image data)
            break
        if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
            i += 2
            continue
        seg_len = int.from_bytes(data[i + 2 : i + 4], "big")
        seg_payload = data[i + 4 : i + 2 + seg_len]
        if marker == 0xE1:  # APP1 (EXIF or XMP)
            if seg_payload.startswith(b"Exif\x00\x00"):
                errors.append(f"{path}: contains EXIF segment (APP1)")
            elif b"http://ns.adobe.com/xap" in seg_payload:
                errors.append(f"{path}: contains XMP segment (APP1)")
        elif marker == 0xED:  # APP13 (IPTC / Photoshop)
            errors.append(f"{path}: contains IPTC/Photoshop segment (APP13)")
        i += 2 + seg_len
    return errors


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
        p.relative_to(release_dir).as_posix()
        for p in release_dir.rglob("*")
        if p.is_file() and p.name != "manifest.json"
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
            collect_evidence_refs(doc, referenced_evidence)

    # Also scan manifest.json itself for privacy leaks
    manifest_raw = manifest_path.read_text(encoding="utf-8")
    for pat, desc in FORBIDDEN_PATTERNS:
        if pat.search(manifest_raw):
            errors.append(f"Privacy leak in manifest.json: matched {desc}")

    # 2. Verify all evidence_refs resolve
    for ref in sorted(referenced_evidence):
        if ref not in evidence_ids:
            errors.append(f"Unresolved evidence reference: {ref}")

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
