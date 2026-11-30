"""Explicit corpus source allowlist manifest and symlink setup."""

import json
from pathlib import Path

CRYPTO_ROOT = Path("/mnt/d/College/Semester 5/Crypto")

ALLOWLIST_SOURCES = [
    {
        "source_id": "stallings_7e",
        "source_title": "Cryptography and Network Security: Principles and Practice (7th Edition) - William Stallings",
        "source_type": "primary_textbook",
        "path": str(CRYPTO_ROOT / "Books/Cryptography and Network Security- Principles and Practice-7th edition.pdf"),
        "symlink_name": "stallings_cns_7e.pdf",
        "format": "pdf",
        "body_pdf_pages": [20, 744],
        "retrieval_priority": 1.25,
        "include_in_pretrain": True,
        "include_in_retrieval": True,
    },
    {
        "source_id": "cseg3040_syllabus",
        "source_title": "UPES CSEG3040 Cryptography and Network Security Syllabus",
        "source_type": "course_syllabus",
        "path": str(CRYPTO_ROOT / "Syllabus_CSEG3040_CNS.pdf"),
        "symlink_name": "cseg3040_syllabus.pdf",
        "format": "pdf",
        "body_pdf_pages": [1, 4],
        "retrieval_priority": 1.15,
        "include_in_pretrain": True,
        "include_in_retrieval": True,
    },
    {
        "source_id": "cseg3040_course_plan",
        "source_title": "UPES CSEG3040 Course Plan (B25-26-27)",
        "source_type": "course_plan",
        "path": str(CRYPTO_ROOT / "Course Plan_B25-26-27_Cryptography and Network Security_CSEG3040.docx"),
        "symlink_name": "cseg3040_course_plan.docx",
        "format": "docx",
        "retrieval_priority": 1.15,
        "include_in_pretrain": True,
        "include_in_retrieval": True,
    },
    {
        "source_id": "notes_secure_comm",
        "source_title": "Teacher Notes: Secure Communication Principles",
        "source_type": "course_notes",
        "path": str(CRYPTO_ROOT / "Teacher notes/Additional/1. Secure_Communication_Principles.pdf"),
        "symlink_name": "notes_1_secure_comm.pdf",
        "format": "pdf",
        "retrieval_priority": 1.15,
        "include_in_pretrain": True,
        "include_in_retrieval": True,
    },
    {
        "source_id": "notes_auth_access",
        "source_title": "Teacher Notes: Authentication and Access Control",
        "source_type": "course_notes",
        "path": str(CRYPTO_ROOT / "Teacher notes/Additional/2. Authentication_and_Access_Control.pdf"),
        "symlink_name": "notes_2_auth_access.pdf",
        "format": "pdf",
        "retrieval_priority": 1.15,
        "include_in_pretrain": True,
        "include_in_retrieval": True,
    },
    {
        "source_id": "notes_attacks_vpn",
        "source_title": "Teacher Notes: Network Attacks and Virtual Private Network",
        "source_type": "course_notes",
        "path": str(CRYPTO_ROOT / "Teacher notes/Additional/3. Network Attacks and Virtual Private Network.pdf"),
        "symlink_name": "notes_3_attacks_vpn.pdf",
        "format": "pdf",
        "retrieval_priority": 1.15,
        "include_in_pretrain": True,
        "include_in_retrieval": True,
    },
    {
        "source_id": "notes_ldap",
        "source_title": "Teacher Notes: Directory Authentication Service - LDAP",
        "source_type": "course_notes",
        "path": str(CRYPTO_ROOT / "Teacher notes/Additional/Directory authentication service – LDAP.pdf"),
        "symlink_name": "notes_ldap.pdf",
        "format": "pdf",
        "retrieval_priority": 1.15,
        "include_in_pretrain": True,
        "include_in_retrieval": True,
    },
    {
        "source_id": "notes_basic_concepts",
        "source_title": "Teacher Notes: Basic Concepts and Terminology",
        "source_type": "course_notes",
        "path": str(CRYPTO_ROOT / "Teacher notes/Additional/Files/Basic concepts and terminology.pdf"),
        "symlink_name": "notes_basic_concepts.pdf",
        "format": "pdf",
        "retrieval_priority": 1.15,
        "include_in_pretrain": True,
        "include_in_retrieval": True,
    },
    {
        "source_id": "notes_classical_crypto",
        "source_title": "Teacher Notes: Classical Cryptography and its Limitations",
        "source_type": "course_notes",
        "path": str(CRYPTO_ROOT / "Teacher notes/Additional/Files/Classical Cryptography and its limitations.pdf"),
        "symlink_name": "notes_classical_crypto.pdf",
        "format": "pdf",
        "retrieval_priority": 1.15,
        "include_in_pretrain": True,
        "include_in_retrieval": True,
    },
    {
        "source_id": "notes_historical_crypto",
        "source_title": "Teacher Notes: Historical Development of Cryptography",
        "source_type": "course_notes",
        "path": str(CRYPTO_ROOT / "Teacher notes/Additional/Files/Historical development of Cryptography.pdf"),
        "symlink_name": "notes_historical_crypto.pdf",
        "format": "pdf",
        "retrieval_priority": 1.15,
        "include_in_pretrain": True,
        "include_in_retrieval": True,
    },
    {
        "source_id": "notes_traffic_conf",
        "source_title": "Teacher Notes: Traffic Confidentiality",
        "source_type": "course_notes",
        "path": str(CRYPTO_ROOT / "Teacher notes/Additional/Files/Traffic Confidentiality.pdf"),
        "symlink_name": "notes_traffic_confidentiality.pdf",
        "format": "pdf",
        "retrieval_priority": 1.15,
        "include_in_pretrain": True,
        "include_in_retrieval": True,
    },
    {
        "source_id": "practice_unit4",
        "source_title": "CSEG3040 Practice Questions for Test-2 (Unit-4)",
        "source_type": "practice_questions",
        "path": str(CRYPTO_ROOT / "Practice questions for Test-2 (Unit-4).pdf"),
        "symlink_name": "practice_questions_unit4.pdf",
        "format": "pdf",
        "retrieval_priority": 1.0,
        "include_in_pretrain": False,
        "include_in_retrieval": False,
    },
    {
        "source_id": "practice_unit5",
        "source_title": "CSEG3040 Practice Questions Unit 5",
        "source_type": "practice_questions",
        "path": str(CRYPTO_ROOT / "Teacher notes/Unit 5/Practice Questions Unit 5.pdf"),
        "symlink_name": "practice_questions_unit5.pdf",
        "format": "pdf",
        "retrieval_priority": 1.0,
        "include_in_pretrain": False,
        "include_in_retrieval": False,
    },
    {
        "source_id": "paar_understanding_crypto",
        "source_title": "Understanding Cryptography - Christof Paar and Jan Pelzl",
        "source_type": "supplementary_book",
        "path": str(CRYPTO_ROOT / "Books/2.understanding-cryptography-by-christof-paar-.pdf"),
        "symlink_name": "supp_paar_understanding_crypto.pdf",
        "format": "pdf",
        "body_pdf_pages": [17, 368],
        "retrieval_priority": 0.90,
        "include_in_pretrain": True,
        "include_in_retrieval": True,
    },
    {
        "source_id": "trappe_washington_2e",
        "source_title": "Introduction to Cryptography with Coding Theory (2nd Edition) - Trappe and Washington",
        "source_type": "supplementary_book",
        "path": str(CRYPTO_ROOT / "Books/Introduction to Cryptography with Coding Theory, 2nd edition. Wade Trappe, Lawrence C. Washington.pdf"),
        "symlink_name": "supp_trappe_washington_2e.pdf",
        "format": "pdf",
        "body_pdf_pages": [7, 290],
        "retrieval_priority": 0.85,
        "include_in_pretrain": True,
        "include_in_retrieval": True,
    },
    {
        "source_id": "stallings_nse_6e",
        "source_title": "Network Security Essentials: Applications and Standards (6th Edition) - William Stallings",
        "source_type": "supplementary_book",
        "path": str(CRYPTO_ROOT / "Books/Network_Security_Essentials_Applications_and_Standards_6th_Edition.pdf"),
        "symlink_name": "supp_stallings_nse_6e.pdf",
        "format": "pdf",
        "body_pdf_pages": [18, 442],
        "retrieval_priority": 0.90,
        "include_in_pretrain": True,
        "include_in_retrieval": True,
    },
]

EXCLUDED_SOURCES = [
    {
        "path": "/home/saksham/CipherTutor/Object-Oriented Modeling and Design with UML.pdf",
        "reason": "Unrelated OOAD/UML textbook accidentally present in workspace root.",
    },
    {
        "path": str(CRYPTO_ROOT / "cryptonotes.pdf"),
        "reason": "48-page image-only scanned PDF with 0 selectable characters.",
    },
    {
        "path": str(CRYPTO_ROOT / "Teacher notes/Additional/Primality testing.pdf"),
        "reason": "PowerPoint export where pages 2-5 contain 0 selectable characters (image-only).",
    },
    {
        "path": str(CRYPTO_ROOT / "Teacher notes/Unit-1-20261118/Unit-1.zip"),
        "reason": "Image-based PPTX slide decks (1-22 XML words per deck).",
    },
    {
        "path": str(CRYPTO_ROOT / "Teacher notes/Unit-2 Part-1-20261118/Unit-2 Part-1.zip"),
        "reason": "Mostly image-based PPTX slide decks.",
    },
    {
        "path": str(CRYPTO_ROOT / "Teacher notes/Unit-2 Part-2-20261118/Unit-2 Part-2.zip"),
        "reason": "Image-based PPTX slide decks (4-8 XML words per deck).",
    },
    {
        "path": str(CRYPTO_ROOT / "Teacher notes/Unit 3/*.pptx"),
        "reason": "Image-based PPTX slide decks (2-24 XML words per deck).",
    },
    {
        "path": str(CRYPTO_ROOT / "Teacher notes/unit 4/*.pptx"),
        "reason": "Image-based PPTX slide decks (6-26 XML words per deck).",
    },
    {
        "path": str(CRYPTO_ROOT / "Assignment/Firewall_Rule_Simulation_Batch_27_Report.pdf"),
        "reason": "Student PBL activity report, not authoritative textbook/course notes.",
    },
]


def build_source_manifest(
    raw_dir: Path = Path("data/raw"),
    output_path: Path = Path("data/processed/source_manifest.json"),
) -> dict:
    """Verify allowlisted source paths, create symlinks in data/raw/, and write source_manifest.json."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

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
        if link_path.is_symlink() or link_path.exists():
            if link_path.is_symlink() and link_path.resolve() != src.resolve():
                link_path.unlink()
                link_path.symlink_to(src)
        else:
            link_path.symlink_to(src)
        item["raw_symlink"] = str(link_path)
        verified_sources.append(item)

    manifest = {
        "allowlist_count": len(verified_sources),
        "missing_count": len(missing_sources),
        "sources": verified_sources,
        "missing_sources": missing_sources,
        "excluded_sources": EXCLUDED_SOURCES,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    m = build_source_manifest()
    print(f"Manifest built: {m['allowlist_count']} verified, {m['missing_count']} missing.")
