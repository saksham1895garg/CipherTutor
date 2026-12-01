"""OOAD Q&A dataset initialization (SFT disabled until human-verified OOAD pairs exist)."""

import json
from pathlib import Path


def initialize_ooad_qa_placeholders(output_dir: Path = Path("data/training")) -> dict:
    """Initialize empty verified Q&A storage and schema for OOAD Tutor AI."""
    output_dir.mkdir(parents=True, exist_ok=True)

    schema = {
        "project_name": "OOAD Tutor AI",
        "description": "Verified OOAD Q&A schema for SFT. Only status=='verified' records are loaded.",
        "required_fields": [
            "question",
            "answer",
            "source_id",
            "source_title",
            "chapter",
            "section",
            "pdf_page",
            "book_page",
            "evidence_text",
            "status",
        ],
        "allowed_status": ["needs_review", "blocked", "verified"],
    }
    (output_dir / "qa_verified_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    verified_path = output_dir / "qa_verified.jsonl"
    if not verified_path.exists():
        verified_path.write_text("", encoding="utf-8")

    status = {
        "project_name": "OOAD Tutor AI",
        "sft_enabled": False,
        "verified_examples": 0,
        "needs_review": 0,
        "blocked": 0,
        "note": (
            "Legacy cryptography practice questions were removed during OOAD migration. "
            "Supervised fine-tuning remains disabled until human-verified OOAD Q&A pairs are added."
        ),
    }
    (output_dir / "qa_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


if __name__ == "__main__":
    print(json.dumps(initialize_ooad_qa_placeholders(), indent=2))
