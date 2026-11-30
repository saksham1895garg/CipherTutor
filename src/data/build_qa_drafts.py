"""Build draft Q&A dataset from Unit 4 & Unit 5 practice questions grounded in local sources."""

import csv
import json
import re
from pathlib import Path
import pymupdf

from src.retrieval.tfidf_retriever import TfidfCourseRetriever


UNIT4_PDF = Path("/mnt/d/College/Semester 5/Crypto/Practice questions for Test-2 (Unit-4).pdf")
UNIT5_PDF = Path("/mnt/d/College/Semester 5/Crypto/Teacher notes/Unit 5/Practice Questions Unit 5.pdf")


def extract_practice_questions() -> list[dict]:
    """Parse question prompts from Unit 4 and Unit 5 practice PDFs."""
    questions: list[dict] = []

    # Unit 4: Q1. ... [2 marks]
    doc4 = pymupdf.open(str(UNIT4_PDF))
    text4 = "\n".join((p.get_text("text") or "") for p in doc4)
    text4 = re.sub(r"\s+", " ", text4)
    for m in re.finditer(r"\b(Q\d+)\.\s*(.+?)\s*\[2 marks\]", text4):
        qnum, qbody = m.group(1), m.group(2).strip()
        questions.append({"unit": "Unit 4", "qid": f"U4_{qnum}", "question": qbody})

    # Unit 5: 1. ... 2. ...
    doc5 = pymupdf.open(str(UNIT5_PDF))
    text5 = "\n".join((p.get_text("text") or "") for p in doc5)
    # Remove title line
    text5 = re.sub(r"^Practice Questions Unit-5\s*", "", text5.strip())
    parts = re.split(r"(?:^|\n)\s*(\d+)\.\s+", text5)
    for i in range(1, len(parts), 2):
        qnum = parts[i]
        qbody = re.sub(r"\s+", " ", parts[i + 1]).strip()
        if qbody:
            questions.append({"unit": "Unit 5", "qid": f"U5_Q{qnum}", "question": qbody})

    return questions


def extractive_draft_answer(question: str, passage_text: str, max_sentences: int = 2) -> str:
    """Select the top 1-2 most overlapping sentences from evidence_text without inventing facts."""
    q_words = set(re.findall(r"[a-z0-9]{3,}", question.lower()))
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage_text) if len(s.strip()) > 20]
    if not sentences:
        return passage_text[:280].strip()

    scored = []
    for idx, sent in enumerate(sentences):
        s_words = set(re.findall(r"[a-z0-9]{3,}", sent.lower()))
        overlap = len(q_words & s_words)
        scored.append((overlap, -idx, idx, sent))
    scored.sort(reverse=True)
    chosen = sorted(scored[:max_sentences], key=lambda x: x[2])
    return " ".join(c[3] for c in chosen).strip()


def build_qa_drafts(
    output_dir: Path = Path("data/training"),
    min_similarity: float = 0.12,
) -> dict:
    """Create qa_draft.jsonl, qa_review.csv, and empty qa_verified.jsonl."""
    output_dir.mkdir(parents=True, exist_ok=True)
    retriever = TfidfCourseRetriever()
    retriever.load_or_build()

    questions = extract_practice_questions()
    drafts: list[dict] = []
    needs_review_count = 0
    blocked_count = 0

    for item in questions:
        hits = retriever.search(item["question"], top_k=1)
        if not hits or hits[0]["cosine_similarity"] < min_similarity:
            blocked_count += 1
            drafts.append(
                {
                    "qid": item["qid"],
                    "unit": item["unit"],
                    "question": item["question"],
                    "answer": "",
                    "source_id": "",
                    "source_title": "",
                    "chapter": "",
                    "section": "",
                    "pdf_page": 0,
                    "book_page": None,
                    "evidence_text": "",
                    "cosine_similarity": round(hits[0]["cosine_similarity"], 4) if hits else 0.0,
                    "status": "blocked",
                }
            )
            continue

        top = hits[0]
        needs_review_count += 1
        draft_ans = extractive_draft_answer(item["question"], top["text"])
        drafts.append(
            {
                "qid": item["qid"],
                "unit": item["unit"],
                "question": item["question"],
                "answer": draft_ans,
                "source_id": top["source_id"],
                "source_title": top["source_title"],
                "chapter": top.get("chapter", ""),
                "section": top.get("section", ""),
                "pdf_page": top["pdf_page"],
                "book_page": top.get("printed_book_page"),
                "evidence_text": top["text"][:600],
                "cosine_similarity": round(top["cosine_similarity"], 4),
                "status": "needs_review",
            }
        )

    with open(output_dir / "qa_draft.jsonl", "w", encoding="utf-8") as f:
        for d in drafts:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    with open(output_dir / "qa_review.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "qid",
                "unit",
                "status",
                "question",
                "answer",
                "source_id",
                "chapter",
                "book_page",
                "pdf_page",
                "cosine_similarity",
                "evidence_text",
            ],
        )
        writer.writeheader()
        for d in drafts:
            writer.writerow({k: d.get(k) for k in writer.fieldnames})

    schema = {
        "description": "Verified Q&A schema for CipherTutor SFT. Only status=='verified' records are loaded.",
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

    # Initialize empty verified file if it doesn't exist so unreviewed drafts never leak into SFT
    verified_path = output_dir / "qa_verified.jsonl"
    if not verified_path.exists():
        verified_path.write_text("", encoding="utf-8")

    summary = {
        "total_questions": len(drafts),
        "needs_review": needs_review_count,
        "blocked": blocked_count,
        "verified": 0,
    }
    (output_dir / "qa_draft_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = build_qa_drafts()
    print("Q&A draft summary:", json.dumps(s, indent=2))
