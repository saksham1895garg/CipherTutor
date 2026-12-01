"""Extract, parse printed TOC, clean, audit, chunk, and split the OOAD textbook corpus."""

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
import pymupdf


PROCESSED_DIR = Path("data/processed")
LIGATURE_MAP = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
}


def parse_ooad_printed_toc(
    doc: pymupdf.Document,
    toc_pdf_pages: tuple[int, int] = (6, 12),
    page_offset: int = 19,
) -> list[dict]:
    """Parse chapters, parts, appendices, and sections from printed TOC pages (PDF pp. 6-12)."""
    lines: list[str] = []
    for pno in range(toc_pdf_pages[0], toc_pdf_pages[1] + 1):
        for ln in (doc[pno - 1].get_text("text") or "").splitlines():
            s = ln.strip()
            if s and s not in {"Contents", "v", "vi", "vii", "viii", "ix", "x", "xi"}:
                lines.append(s)

    entries: list[dict] = []
    cur_chapter = ""
    i = 0
    while i < len(lines):
        line = lines[i]

        # Part N: Title \n Page
        if re.match(r"^Part\s+\d+:\s+.+$", line) and i + 1 < len(lines) and lines[i + 1].isdigit():
            p_book = int(lines[i + 1])
            cur_chapter = line
            entries.append(
                {
                    "level": 1,
                    "pdf_page": p_book + page_offset,
                    "printed_page": p_book,
                    "chapter": line,
                    "section": line,
                }
            )
            i += 2
            continue

        # Chapter N \n Title \n Page
        m_chap = re.match(r"^Chapter\s+(\d+)$", line)
        if m_chap and i + 2 < len(lines) and lines[i + 2].isdigit():
            chap_str = f"Chapter {m_chap.group(1)}: {lines[i + 1]}"
            p_book = int(lines[i + 2])
            cur_chapter = chap_str
            entries.append(
                {
                    "level": 1,
                    "pdf_page": p_book + page_offset,
                    "printed_page": p_book,
                    "chapter": chap_str,
                    "section": chap_str,
                }
            )
            i += 3
            continue

        # Appendix A / B \n Title \n Page
        m_app = re.match(r"^Appendix\s+([A-Z])$", line)
        if m_app and i + 2 < len(lines) and lines[i + 2].isdigit():
            chap_str = f"Appendix {m_app.group(1)}: {lines[i + 1]}"
            p_book = int(lines[i + 2])
            cur_chapter = chap_str
            entries.append(
                {
                    "level": 1,
                    "pdf_page": p_book + page_offset,
                    "printed_page": p_book,
                    "chapter": chap_str,
                    "section": chap_str,
                }
            )
            i += 3
            continue

        # Answers to Selected Exercises \n 441 or Index \n 469
        if line in ("Answers to Selected Exercises", "Index") and i + 1 < len(lines) and lines[i + 1].isdigit():
            p_book = int(lines[i + 1])
            cur_chapter = line
            entries.append(
                {
                    "level": 1,
                    "pdf_page": p_book + page_offset,
                    "printed_page": p_book,
                    "chapter": line,
                    "section": line,
                }
            )
            i += 2
            continue

        # Two-line section: '3.1' followed by 'Object and Class Concepts, 21'
        if re.match(r"^\d+\.\d+$", line) and i + 1 < len(lines):
            m_next = re.match(r"^(.+?),\s*(\d+)$", lines[i + 1])
            if m_next:
                sec_str = f"{line} {m_next.group(1).strip()}"
                p_book = int(m_next.group(2))
                entries.append(
                    {
                        "level": 2,
                        "pdf_page": p_book + page_offset,
                        "printed_page": p_book,
                        "chapter": cur_chapter,
                        "section": sec_str,
                    }
                )
                i += 2
                continue

        # Single-line section: '22.10 Chapter Summary, 414'
        m_inline = re.match(r"^(\d+\.\d+)\s+(.+?),\s*(\d+)$", line)
        if m_inline:
            sec_str = f"{m_inline.group(1)} {m_inline.group(2).strip()}"
            p_book = int(m_inline.group(3))
            entries.append(
                {
                    "level": 2,
                    "pdf_page": p_book + page_offset,
                    "printed_page": p_book,
                    "chapter": cur_chapter,
                    "section": sec_str,
                }
            )
            i += 1
            continue

        # End-of-chapter blocks: Bibliographic Notes, References, Exercises
        m_sub = re.match(r"^(Bibliographic Notes|References|Exercises),\s*(\d+)$", line)
        if m_sub and cur_chapter:
            chap_prefix = cur_chapter.split(":")[0]
            sec_str = f"{chap_prefix} {m_sub.group(1)}"
            p_book = int(m_sub.group(2))
            entries.append(
                {
                    "level": 2,
                    "pdf_page": p_book + page_offset,
                    "printed_page": p_book,
                    "chapter": cur_chapter,
                    "section": sec_str,
                }
            )
            i += 1
            continue

        i += 1

    return entries


def build_page_toc_map(
    doc: pymupdf.Document,
    toc_pdf_pages: tuple[int, int] = (6, 12),
    page_offset: int = 19,
) -> dict[int, tuple[str, str]]:
    """Map each 1-indexed PDF page to its active (chapter, section) from printed TOC."""
    entries = parse_ooad_printed_toc(doc, toc_pdf_pages=toc_pdf_pages, page_offset=page_offset)
    events = sorted(entries, key=lambda x: (x["pdf_page"], x["level"]))

    page_map: dict[int, tuple[str, str]] = {}
    cur_chapter = ""
    cur_section = ""
    ev_idx = 0
    for pno in range(1, len(doc) + 1):
        while ev_idx < len(events) and events[ev_idx]["pdf_page"] <= pno:
            ev = events[ev_idx]
            if ev["level"] == 1:
                cur_chapter = ev["chapter"]
                cur_section = ev["section"]
            else:
                if ev["chapter"]:
                    cur_chapter = ev["chapter"]
                cur_section = ev["section"]
            ev_idx += 1
        page_map[pno] = (cur_chapter, cur_section)
    return page_map


def detect_printed_page_and_strip_headers(
    pdf_page: int,
    lines: list[str],
    page_offset: int = 19,
) -> tuple[list[str], int | None, list[str]]:
    """Strip running headers/page numbers on Blaha & Rumbaugh pages and verify printed_book_page."""
    warnings: list[str] = []
    expected_book_page = pdf_page - page_offset
    printed_page: int | None = expected_book_page if expected_book_page >= 1 else None
    kept: list[str] = []

    for idx, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue
        if "this page intentionally left blank" in line.lower():
            warnings.append("blank_page_boilerplate")
            return [], None, warnings

        is_header = False
        if idx <= 3:
            # Top running headers: standalone page number matching expected_book_page,
            # "Chapter N / Title", "Selected Answers", or section number + title before page number
            if re.match(r"^\d{1,3}$", line) and int(line) == expected_book_page:
                is_header = True
            elif re.match(r"^(?:Chapter\s+\d+|Appendix\s+[A-Z])\s*/\s*.+$", line):
                is_header = True
            elif line == "Selected Answers":
                is_header = True
            elif idx <= 1 and re.match(r"^\d+\.\d+$", line):
                # Running odd-page section header number at top (e.g., "3.4")
                if idx + 2 < len(lines) and lines[idx + 2].strip() == str(expected_book_page):
                    is_header = True
            elif idx == 1 and idx + 1 < len(lines) and lines[idx + 1].strip() == str(expected_book_page) and re.match(r"^\d+\.\d+$", lines[0].strip()):
                # Running odd-page section title right before page number
                is_header = True

        if not is_header:
            kept.append(raw_line)

    return kept, printed_page, warnings


def filter_diagram_fragments(lines: list[str]) -> tuple[list[str], bool, list[str]]:
    """Strip isolated 1-2 char diagram label runs and exclude near-empty pages."""
    warnings: list[str] = []
    if not lines:
        return [], True, ["empty_page"]

    cleaned_lines: list[str] = []
    short_run: list[str] = []
    for line in lines:
        s = line.strip()
        if len(s) <= 2 and not s.endswith("."):
            short_run.append(line)
        else:
            if len(short_run) >= 6:
                warnings.append(f"stripped_fragmented_diagram_lines:{len(short_run)}")
            else:
                cleaned_lines.extend(short_run)
            short_run = []
            cleaned_lines.append(line)
    if len(short_run) >= 6:
        warnings.append(f"stripped_fragmented_diagram_lines:{len(short_run)}")
    else:
        cleaned_lines.extend(short_run)

    joined = "\n".join(cleaned_lines)
    words = joined.split()
    if len(words) < 20:
        warnings.append(f"low_word_count:{len(words)}")
        return cleaned_lines, True, warnings

    return cleaned_lines, False, warnings


def clean_ooad_text(text: str, source_id: str, pdf_page: int, audit_log: list[dict]) -> str:
    """Normalize ligatures, whitespace, and soft hyphenation while preserving OOAD prose."""
    text = text.replace("\x00", "").replace("\xa0", " ").replace("\u2003", " ").replace("\u2002", " ")

    lig_count = 0
    for lig, repl in LIGATURE_MAP.items():
        c = text.count(lig)
        if c:
            lig_count += c
            text = text.replace(lig, repl)
    if lig_count:
        audit_log.append(
            {
                "source_id": source_id,
                "pdf_page": pdf_page,
                "rule": "normalize_typographic_ligatures",
                "count": lig_count,
            }
        )

    # Rejoin lowercase line-wrapped hyphenations (e.g. "or-\nganized" -> "organized")
    hyphen_matches = re.findall(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})", text)
    if hyphen_matches:
        text = re.sub(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})", r"\1\2", text)
        audit_log.append(
            {
                "source_id": source_id,
                "pdf_page": pdf_page,
                "rule": "rejoin_line_wrapped_hyphens",
                "count": len(hyphen_matches),
            }
        )

    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    paragraphs: list[str] = []
    buf: list[str] = []
    for ln in lines:
        if not ln:
            if buf:
                paragraphs.append(" ".join(buf))
                buf = []
        else:
            buf.append(ln)
    if buf:
        paragraphs.append(" ".join(buf))

    return "\n\n".join(paragraphs).strip()


def build_chunks(clean_records: list[dict], target_words: int = 180, overlap_words: int = 40) -> list[dict]:
    """Create section-aware overlapping passage chunks preserving exact OOAD metadata."""
    chunks: list[dict] = []
    step = max(target_words - overlap_words, 50)

    # Group contiguous pages sharing (chapter, section) so chunks respect section boundaries
    grouped: list[list[dict]] = []
    for rec in clean_records:
        if not rec.get("include_in_retrieval", False):
            continue
        key = (rec["chapter"], rec["section"])
        if grouped and (grouped[-1][0]["chapter"], grouped[-1][0]["section"]) == key:
            grouped[-1].append(rec)
        else:
            grouped.append([rec])

    for group in grouped:
        # Build word list annotated with page metadata so each chunk tracks exact page span
        annotated_words: list[tuple[str, int, int | None]] = []
        for rec in group:
            for w in rec["cleaned_text"].split():
                annotated_words.append((w, rec["pdf_page"], rec["printed_book_page"]))

        if len(annotated_words) < 20:
            continue

        first_rec = group[0]
        for start in range(0, len(annotated_words), step):
            window = annotated_words[start : start + target_words]
            if len(window) < 25 and start > 0:
                break
            pdf_pages = [w[1] for w in window]
            book_pages = [w[2] for w in window if w[2] is not None]
            chunks.append(
                {
                    "chunk_id": f"{first_rec['source_id']}_p{pdf_pages[0]}_c{len(chunks)}",
                    "source_id": first_rec["source_id"],
                    "source_title": first_rec["source_title"],
                    "source_type": first_rec["source_type"],
                    "retrieval_priority": first_rec["retrieval_priority"],
                    "chapter": first_rec["chapter"],
                    "section": first_rec["section"],
                    "pdf_page": pdf_pages[0],
                    "pdf_page_end": pdf_pages[-1],
                    "printed_book_page": book_pages[0] if book_pages else None,
                    "printed_book_page_end": book_pages[-1] if book_pages else None,
                    "word_count": len(window),
                    "text": " ".join(w[0] for w in window),
                }
            )
            if start + target_words >= len(annotated_words):
                break

    return chunks


def split_train_val_by_chapter(clean_records: list[dict], seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Deterministically split clean records by complete chapter group (zero page-level fallback)."""
    rng = random.Random(seed)
    pretrain_recs = [r for r in clean_records if r.get("include_in_pretrain", False)]

    groups: dict[str, list[dict]] = defaultdict(list)
    for r in pretrain_recs:
        if not r["chapter"]:
            raise ValueError(f"Record at PDF p.{r['pdf_page']} is missing chapter metadata.")
        groups[r["chapter"]].append(r)

    # Keep Part opener pages with training and split numbered chapters + appendices/answers deterministically
    chapter_keys = sorted(groups.keys())
    eligible_for_val = [k for k in chapter_keys if not k.startswith("Part ")]
    shuffled = list(eligible_for_val)
    rng.shuffle(shuffled)
    n_val = max(2, round(len(shuffled) * 0.12))
    val_set = set(shuffled[:n_val])

    train_recs: list[dict] = []
    val_recs: list[dict] = []
    for k in chapter_keys:
        if k in val_set:
            val_recs.extend(groups[k])
        else:
            train_recs.extend(groups[k])

    return train_recs, val_recs


def run_cleaning_pipeline(
    manifest_path: Path = PROCESSED_DIR / "source_manifest.json",
    seed: int = 42,
) -> dict:
    """Run full extraction, printed TOC assignment, cleaning, chunking, and chapter split."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    raw_records: list[dict] = []
    clean_records: list[dict] = []
    excluded_records: list[dict] = []
    audit_log: list[dict] = []
    seen_hashes: set[str] = set()
    duplicate_count = 0
    source_stats: dict[str, dict] = {}

    for src in manifest["sources"]:
        sid = src["source_id"]
        stitle = src["source_title"]
        stype = src["source_type"]
        spath = Path(src["path"])
        body_range = src.get("body_pdf_pages", [20, 487])
        toc_range = tuple(src.get("toc_pdf_pages", [6, 12]))
        offset = int(src.get("printed_page_offset", 19))

        doc = pymupdf.open(str(spath))
        toc_map = build_page_toc_map(doc, toc_pdf_pages=toc_range, page_offset=offset)

        stat = {
            "source_id": sid,
            "source_title": stitle,
            "source_type": stype,
            "total_pages": len(doc),
            "usable_pages": 0,
            "excluded_pages": 0,
            "words": 0,
            "chapters": set(),
            "warnings": 0,
        }

        for p_idx in range(len(doc)):
            pno = p_idx + 1
            raw_text = doc[p_idx].get_text("text") or ""
            chap, sec = toc_map.get(pno, ("", ""))

            if not (body_range[0] <= pno <= body_range[1]):
                stat["excluded_pages"] += 1
                reason = "front_matter" if pno < body_range[0] else "index_or_inside_cover"
                excluded_records.append({"source_id": sid, "pdf_page": pno, "reason": reason})
                continue

            lines = raw_text.splitlines()
            stripped_lines, printed_page, hdr_warn = detect_printed_page_and_strip_headers(
                pno, lines, page_offset=offset
            )
            filtered_lines, should_exclude, flt_warn = filter_diagram_fragments(stripped_lines)
            all_warnings = hdr_warn + flt_warn

            cleaned = (
                clean_ooad_text("\n".join(filtered_lines), sid, pno, audit_log)
                if not should_exclude
                else ""
            )

            norm_hash = (
                hashlib.sha256(re.sub(r"\s+", " ", cleaned).encode("utf-8")).hexdigest()
                if cleaned
                else ""
            )
            if cleaned and norm_hash in seen_hashes:
                duplicate_count += 1
                all_warnings.append("duplicate_page_text")
                should_exclude = True
            elif cleaned:
                seen_hashes.add(norm_hash)

            rec = {
                "source_id": sid,
                "source_title": stitle,
                "source_type": stype,
                "retrieval_priority": src["retrieval_priority"],
                "include_in_pretrain": src["include_in_pretrain"],
                "include_in_retrieval": src["include_in_retrieval"],
                "pdf_page": pno,
                "printed_book_page": printed_page,
                "chapter": chap,
                "section": sec,
                "raw_text": raw_text,
                "cleaned_text": cleaned,
                "extraction_method": "pymupdf_printed_toc",
                "cleaning_warnings": all_warnings,
            }
            raw_records.append(rec)

            if all_warnings:
                stat["warnings"] += len(all_warnings)
                audit_log.append(
                    {
                        "source_id": sid,
                        "pdf_page": pno,
                        "rule": "page_warnings",
                        "excluded": should_exclude,
                        "warnings": all_warnings,
                    }
                )

            if should_exclude or len(cleaned.split()) < 20:
                stat["excluded_pages"] += 1
                excluded_records.append(
                    {
                        "source_id": sid,
                        "pdf_page": pno,
                        "reason": ";".join(all_warnings) or "too_short",
                    }
                )
            else:
                clean_records.append(rec)
                stat["usable_pages"] += 1
                stat["words"] += len(cleaned.split())
                if chap:
                    stat["chapters"].add(chap)

        source_stats[sid] = stat

    with open(PROCESSED_DIR / "raw_pages.jsonl", "w", encoding="utf-8") as f:
        for r in raw_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(PROCESSED_DIR / "clean_pages.jsonl", "w", encoding="utf-8") as f:
        for r in clean_records:
            compact = {k: v for k, v in r.items() if k != "raw_text"}
            f.write(json.dumps(compact, ensure_ascii=False) + "\n")

    with open(PROCESSED_DIR / "cleaning_audit.jsonl", "w", encoding="utf-8") as f:
        for a in audit_log:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")

    chunks = build_chunks(clean_records)
    with open(PROCESSED_DIR / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    train_recs, val_recs = split_train_val_by_chapter(clean_records, seed=seed)
    with open(PROCESSED_DIR / "train.txt", "w", encoding="utf-8") as f:
        for r in train_recs:
            f.write(r["cleaned_text"] + "\n\n")
    with open(PROCESSED_DIR / "val.txt", "w", encoding="utf-8") as f:
        for r in val_recs:
            f.write(r["cleaned_text"] + "\n\n")

    val_chapters = sorted({r["chapter"] for r in val_recs})
    train_chapters = sorted({r["chapter"] for r in train_recs})

    summary_sources = {}
    for sid, st in source_stats.items():
        summary_sources[sid] = {
            "source_title": st["source_title"],
            "source_type": st["source_type"],
            "total_pages": st["total_pages"],
            "usable_pages": st["usable_pages"],
            "excluded_pages": st["excluded_pages"],
            "words": st["words"],
            "estimated_tokens": round(st["words"] * 1.35),
            "extracted_chapters": len(st["chapters"]),
            "warnings_count": st["warnings"],
        }

    train_words = sum(len(r["cleaned_text"].split()) for r in train_recs)
    val_words = sum(len(r["cleaned_text"].split()) for r in val_recs)

    summary = {
        "project_name": "OOAD Tutor AI",
        "seed": seed,
        "total_usable_pages": len(clean_records),
        "total_excluded_pages": len(excluded_records),
        "total_chunks": len(chunks),
        "duplicate_pages_removed": duplicate_count,
        "audit_events": len(audit_log),
        "train_pages": len(train_recs),
        "val_pages": len(val_recs),
        "train_chapters": train_chapters,
        "val_chapters": val_chapters,
        "train_words": train_words,
        "val_words": val_words,
        "sources": summary_sources,
    }
    with open(PROCESSED_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    s = run_cleaning_pipeline()
    print(json.dumps({k: v for k, v in s.items() if k != "sources"}, indent=2))
    for sid, st in s["sources"].items():
        print(
            f"  {sid:26s} | usable={st['usable_pages']:3d}/{st['total_pages']:3d} "
            f"| excl={st['excluded_pages']:3d} | words={st['words']:7,d} | chaps={st['extracted_chapters']:2d}"
        )
