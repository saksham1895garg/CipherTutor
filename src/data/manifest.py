"""Explicit OOAD corpus source manifest (repository-relative, Blaha & Rumbaugh 2nd Ed.)."""

import json
from pathlib import Path


ALLOWLIST_SOURCES = [
    {
        "source_id": "blaha_rumbaugh_ooad_2e",
        "source_title": "Object-Oriented Modeling and Design with UML (2nd Edition) - Michael Blaha and James Rumbaugh",
        "source_type": "primary_textbook",
        "path": "Object-Oriented Modeling and Design with UML.pdf",
        "symlink_name": "ooad_blaha_rumbaugh_2e.pdf",
        "format": "pdf",
        "toc_pdf_pages": [6, 12],
        "body_pdf_pages": [20, 487],
        "printed_page_offset": 19,
        "retrieval_priority": 1.0,
        "include_in_pretrain": True,
        "include_in_retrieval": True,
    }
]

EXCLUDED_NOTES = [
    {
        "item": "Legacy Cryptography & Network Security corpus (Stallings, Paar, Trappe, CSEG3040)",
        "reason": "Incorrectly configured in initial project setup; archived to backups/legacy_crypto_2026-12-01/ and excluded from OOAD Tutor AI.",
    }
]


def build_source_manifest(
    raw_dir: Path = Path("data/raw"),
    output_path: Path = Path("data/processed/source_manifest.json"),
) -> dict:
    """Verify allowlisted OOAD source paths, refresh symlinks in data/raw/, and write source_manifest.json."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Remove stale symlinks (such as legacy crypto links) so data/raw reflects only the active manifest.
    expected_links = {entry["symlink_name"] for entry in ALLOWLIST_SOURCES}
    for existing in raw_dir.iterdir():
        if existing.is_symlink() and existing.name not in expected_links:
            existing.unlink()

    verified_sources = []
    missing_sources = []

    for entry in ALLOWLIST_SOURCES:
        src = Path(entry["path"])
        item = dict(entry)
        if not src.exists():
            item["exists"] = False
            missing_sources.append(item)
            continue

        item["exists"] = True
        item["size_bytes"] = src.stat().st_size
        link_path = raw_dir / entry["symlink_name"]
        rel_target = Path("../..") / src
        if link_path.is_symlink() or link_path.exists():
            link_path.unlink()
        link_path.symlink_to(rel_target)
        item["raw_symlink"] = str(link_path)
        verified_sources.append(item)

    manifest = {
        "project_name": "OOAD Tutor AI",
        "allowlist_count": len(verified_sources),
        "missing_count": len(missing_sources),
        "sources": verified_sources,
        "missing_sources": missing_sources,
        "excluded_notes": EXCLUDED_NOTES,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    m = build_source_manifest()
    print(f"Manifest built: {m['allowlist_count']} verified, {m['missing_count']} missing.")
