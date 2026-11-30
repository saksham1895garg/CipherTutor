"""Extract, clean, audit, chunk, and split the Cryptography & Network Security corpus."""

import hashlib
import json
import random
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
import pymupdf


PROCESSED_DIR = Path("data/processed")


def build_page_toc_map(doc: pymupdf.Document) -> dict[int, tuple[str, str]]:
    """Map each 1-indexed PDF page to its active (chapter, section) from PDF outline."""
    toc = doc.get_toc()
    if not toc:
        return {}
    events = []
    for level, title, pno in toc:
        clean_title = title.replace("\x00", "").replace("\r", " ").strip()
        clean_title = re.sub(r"\s+", " ", clean_title)
        if pno >= 1 and clean_title:
            events.append((pno, level, clean_title))
    events.sort(key=lambda x: x[0])

    page_map: dict[int, tuple[str, str]] = {}
    cur_chapter = ""
    cur_section = ""
    ev_idx = 0
    for pno in range(1, len(doc) + 1):
        while ev_idx < len(events) and events[ev_idx][0] <= pno:
            _, level, title = events[ev_idx]
            if level == 1:
                cur_chapter = title
                cur_section = title
            elif level == 2:
                # For books whose level-1 is Part and level-2 is Chapter
                if title.lower().startswith(("chapter ", "appendix")) or re.match(r"^\d+\s+[A-Z]", title):
                    cur_chapter = title
                    cur_section = title
                else:
                    cur_section = title
            else:
                cur_section = title
            ev_idx += 1
        page_map[pno] = (cur_chapter, cur_section)
    return page_map


def detect_printed_page_and_strip_headers(
    source_id: str, pdf_page: int, lines: list[str]
) -> tuple[list[str], int | None, list[str]]:
    """Strip running headers/footers and extract printed_book_page only when reliable."""
    warnings: list[str] = []
    printed_page: int | None = None
    kept: list[str] = []

    for idx, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue

        # Blank-page boilerplate
        if "this page intentionally left blank" in line.lower():
            warnings.append("blank_page_boilerplate")
            return [], None, warnings

        is_header_footer = False
        if idx <= 1 or idx >= len(lines) - 2:
            if source_id in ("stallings_7e", "stallings_nse_6e"):
                # e.g. "20  CHAPTER 1 / COMPUTER AND NETWORK SECURITY CONCEPTS"
                m1 = re.match(r"^(\d{1,3})\s+(?:CHAPTER|chapter)\s+\d+\s*/", line)
                # e.g. "3.2 / SUBSTITUTION TECHNIQUES 99" or "12.7 / AUTHENTICATED ... 407"
                m2 = re.match(r"^(?:\d+\.\d+|[A-Z]\.\d+)\s*/\s*.+\s+(\d{1,3})$", line)
                # e.g. "745 References" or standalone page number at edge
                m3 = re.match(r"^(\d{1,3})$", line)
                if m1:
                    printed_page = int(m1.group(1))
                    is_header_footer = True
                elif m2:
                    printed_page = int(m2.group(1))
                    is_header_footer = True
                elif m3 and abs(int(m3.group(1)) - (pdf_page - 1)) <= 2:
                    printed_page = int(m3.group(1))
                    is_header_footer = True
            elif source_id == "paar_understanding_crypto":
                if line.startswith("DOI 10.1007/") or "Springer-Verlag Berlin Heidelberg" in line:
                    is_header_footer = True
                elif re.match(r"^(\d{1,3})$", line) and 1 <= int(line) <= 390:
                    printed_page = int(line)
                    is_header_footer = True
                elif idx == 0 and re.match(r"^(?:\d+\s+[A-Z]|Problems$)", line) and len(line) < 65:
                    is_header_footer = True
            elif source_id == "trappe_washington_2e":
                if re.match(r"^(\d{1,3})$", line) and 1 <= int(line) <= 600:
                    is_header_footer = True
                elif idx <= 1 and re.match(r"^(?:CHAPTER|APPENDIX)\s+[A-Z0-9]+\.", line):
                    is_header_footer = True

        if not is_header_footer:
            kept.append(raw_line)

    # Cross-check Stallings PDF offset only when header matched or body range is standard
    if printed_page is not None and source_id in ("stallings_7e", "stallings_nse_6e"):
        if abs(printed_page - (pdf_page - 1)) > 3:
            warnings.append(f"book_page_mismatch_pdf_{pdf_page}_parsed_{printed_page}")
            printed_page = None

    return kept, printed_page, warnings


def filter_diagram_and_ocr_noise(lines: list[str], source_id: str) -> tuple[list[str], bool, list[str]]:
    """Filter fragmented diagram bit-columns and detect badly corrupted OCR/matrix pages."""
    warnings: list[str] = []
    if not lines:
        return [], True, ["empty_page"]

    # Remove blocks of consecutive single/double-char tokens (e.g. matrix bit vectors in Fig 6.6)
    cleaned_lines: list[str] = []
    short_run: list[str] = []
    for line in lines:
        s = line.strip()
        if len(s) <= 2 and not s.endswith("."):
            short_run.append(line)
        else:
            if len(short_run) >= 6:
                warnings.append(f"stripped_fragmented_column_lines:{len(short_run)}")
            else:
                cleaned_lines.extend(short_run)
            short_run = []
            cleaned_lines.append(line)
    if len(short_run) >= 6:
        warnings.append(f"stripped_fragmented_column_lines:{len(short_run)}")
    else:
        cleaned_lines.extend(short_run)

    joined = "\n".join(cleaned_lines)
    words = joined.split()
    if len(words) < 25:
        warnings.append(f"low_word_count:{len(words)}")
        return cleaned_lines, True, warnings

    # Check OCR / symbol corruption density (especially for Trappe & Washington OCR scan)
    weird_chars = sum(1 for ch in joined if ch in "~\\•`^_|¦§¤¶" or ord(ch) > 127 and ch not in "–—’‘“”≤≥≠±×÷⊕∈∀∃→←↔…")
    weird_ratio = weird_chars / max(len(joined), 1)
    alpha_chars = sum(1 for ch in joined if ch.isalpha())
    alpha_ratio = alpha_chars / max(len(joined), 1)

    if source_id == "trappe_washington_2e" and (weird_ratio > 0.015 or alpha_ratio < 0.58):
        warnings.append(f"excluded_high_ocr_noise:weird={weird_ratio:.3f},alpha={alpha_ratio:.3f}")
        return cleaned_lines, True, warnings

    if alpha_ratio < 0.42:
        warnings.append(f"excluded_low_alpha_ratio:{alpha_ratio:.3f}")
        return cleaned_lines, True, warnings

    return cleaned_lines, False, warnings


def apply_context_aware_fixes(text: str, source_id: str, pdf_page: int, audit_log: list[dict]) -> str:
    """Apply ONLY evidence-backed, context-aware fixes and record each fix in audit_log."""
    # 1. Normalize non-breaking / em spaces and null bytes
    text = text.replace("\x00", "").replace("\xa0", " ").replace("\u2003", " ").replace("\u2002", " ")

    # 2. Context-aware math-font fix: `<prefix>@bit` -> `<prefix>-bit` (e.g. n@bit, 64@bit)
    nbit_matches = re.findall(r"\b[A-Za-z0-9]+@bit\b", text)
    if nbit_matches:
        text = re.sub(r"\b([A-Za-z0-9]+)@bit\b", r"\1-bit", text)
        audit_log.append({
            "source_id": source_id,
            "pdf_page": pdf_page,
            "rule": "math_hyphen_at_bit",
            "count": len(nbit_matches),
            "samples": nbit_matches[:3],
        })

    # 3. Context-aware bounded range `1 … i … L` -> `1 <= i <= L`
    range_matches = re.findall(r"\b\d+\s*…\s*[ijkmn]\s*…\s*[A-Za-z0-9]+\b", text)
    if range_matches:
        text = re.sub(r"\b(\d+)\s*…\s*([ijkmn])\s*…\s*([A-Za-z0-9]+)\b", r"\1 <= \2 <= \3", text)
        audit_log.append({
            "source_id": source_id,
            "pdf_page": pdf_page,
            "rule": "bounded_range_ellipsis_to_le",
            "count": len(range_matches),
            "samples": range_matches[:3],
        })

    # 4. Flag remaining Stallings symbol-font warnings without blind replacement
    if re.search(r"\b[a-z]\s+7\s+[a-z]\b", text) or "}0" in text or "} 0" in text:
        audit_log.append({
            "source_id": source_id,
            "pdf_page": pdf_page,
            "rule": "unrepaired_math_symbol_retained",
            "count": 1,
            "samples": ["possible > as 7 or || as } detected; kept unguessed"],
        })

    # 5. Rejoin lowercase line-wrapped hyphenations (e.g., encryp-\ntion -> encryption)
    text = re.sub(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})", r"\1\2", text)

    # 6. Normalize excessive blank lines and trailing spaces per line
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    # Join soft-wrapped prose lines inside paragraphs while keeping blank lines & headings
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


def extract_docx_text(path: Path) -> str:
    """Extract readable paragraphs and table text from a .docx file via stdlib zipfile/XML."""
    with zipfile.ZipFile(path) as z:
        tree = ET.fromstring(z.read("word/document.xml"))
    paras = []
    for p in tree.iter():
        if p.tag.endswith("}p"):
            t = "".join(el.text for el in p.iter() if el.tag.endswith("}t") and el.text).strip()
            t = re.sub(r"\s+", " ", t)
            if t:
                paras.append(t)
    return "\n\n".join(paras)


def build_chunks(clean_records: list[dict], target_words: int = 180, overlap_words: int = 40) -> list[dict]:
    """Create overlapping passage chunks per page/section preserving exact metadata."""
    chunks: list[dict] = []
    step = max(target_words - overlap_words, 50)

    for rec in clean_records:
        if not rec.get("include_in_retrieval", False):
            continue
        words = rec["cleaned_text"].split()
        if len(words) < 20:
            continue
        for start in range(0, len(words), step):
            window = words[start : start + target_words]
            if len(window) < 25 and start > 0:
                break
            chunks.append(
                {
                    "chunk_id": f"{rec['source_id']}_p{rec['pdf_page']}_c{len(chunks)}",
                    "source_id": rec["source_id"],
                    "source_title": rec["source_title"],
                    "source_type": rec["source_type"],
                    "retrieval_priority": rec["retrieval_priority"],
                    "chapter": rec["chapter"],
                    "section": rec["section"],
                    "pdf_page": rec["pdf_page"],
                    "printed_book_page": rec["printed_book_page"],
                    "word_count": len(window),
                    "text": " ".join(window),
                }
            )
            if start + target_words >= len(words):
                break
    return chunks


def split_train_val_by_section(clean_records: list[dict], seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Deterministically split clean pretraining records by section/chapter group (zero overlap)."""
    rng = random.Random(seed)
    pretrain_recs = [r for r in clean_records if r.get("include_in_pretrain", False)]

    # Group by (source_id, chapter or section) so whole sections stay together
    groups_by_source: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in pretrain_recs:
        unit_key = r["chapter"] or r["section"] or f"page_{r['pdf_page']}"
        groups_by_source[r["source_id"]][unit_key].append(r)

    train_recs: list[dict] = []
    val_recs: list[dict] = []

    for source_id in sorted(groups_by_source.keys()):
        unit_keys = sorted(groups_by_source[source_id].keys())
        if len(unit_keys) == 1:
            # Single-document notes: assign whole document to train (or val if small note selected)
            if source_id in ("notes_traffic_conf",):
                val_recs.extend(groups_by_source[source_id][unit_keys[0]])
            else:
                train_recs.extend(groups_by_source[source_id][unit_keys[0]])
            continue

        shuffled = list(unit_keys)
        rng.shuffle(shuffled)
        n_val = max(1, round(len(shuffled) * 0.12))
        val_set = set(shuffled[:n_val])
        for k in unit_keys:
            if k in val_set:
                val_recs.extend(groups_by_source[source_id][k])
            else:
                train_recs.extend(groups_by_source[source_id][k])

    return train_recs, val_recs


def run_cleaning_pipeline(manifest_path: Path = PROCESSED_DIR / "source_manifest.json", seed: int = 42) -> dict:
    """Run full extraction, cleaning, chunking, and train/val split pipeline."""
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
        body_range = src.get("body_pdf_pages")
        stat = {
            "source_id": sid,
            "source_title": stitle,
            "source_type": stype,
            "total_pages": 0,
            "usable_pages": 0,
            "excluded_pages": 0,
            "words": 0,
            "chapters": set(),
            "warnings": 0,
        }

        if src["format"] == "docx":
            raw_text = extract_docx_text(spath)
            stat["total_pages"] = 1
            cleaned = apply_context_aware_fixes(raw_text, sid, 1, audit_log)
            rec = {
                "source_id": sid,
                "source_title": stitle,
                "source_type": stype,
                "retrieval_priority": src["retrieval_priority"],
                "include_in_pretrain": src["include_in_pretrain"],
                "include_in_retrieval": src["include_in_retrieval"],
                "pdf_page": 1,
                "printed_book_page": None,
                "chapter": "Course Plan",
                "section": "CSEG3040 Delivery Schedule",
                "raw_text": raw_text,
                "cleaned_text": cleaned,
                "extraction_method": "zipfile_xml",
                "cleaning_warnings": [],
            }
            raw_records.append(rec)
            clean_records.append(rec)
            stat["usable_pages"] = 1
            stat["words"] += len(cleaned.split())
            stat["chapters"].add("Course Plan")
            source_stats[sid] = stat
            continue

        doc = pymupdf.open(str(spath))
        stat["total_pages"] = len(doc)
        toc_map = build_page_toc_map(doc)

        for p_idx in range(len(doc)):
            pno = p_idx + 1
            raw_text = doc[p_idx].get_text("text") or ""
            chap, sec = toc_map.get(pno, ("", ""))

            # Exclude front/back matter outside declared body_pdf_pages
            if body_range and not (body_range[0] <= pno <= body_range[1]):
                stat["excluded_pages"] += 1
                excluded_records.append({"source_id": sid, "pdf_page": pno, "reason": "front_or_back_matter"})
                continue

            lines = raw_text.splitlines()
            stripped_lines, printed_page, hdr_warn = detect_printed_page_and_strip_headers(sid, pno, lines)
            filtered_lines, should_exclude, flt_warn = filter_diagram_and_ocr_noise(stripped_lines, sid)
            all_warnings = hdr_warn + flt_warn

            cleaned = apply_context_aware_fixes("\n".join(filtered_lines), sid, pno, audit_log) if not should_exclude else ""

            # Exact duplicate detection
            norm_hash = hashlib.sha256(re.sub(r"\s+", " ", cleaned).encode("utf-8")).hexdigest() if cleaned else ""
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
                "extraction_method": "pymupdf",
                "cleaning_warnings": all_warnings,
            }
            raw_records.append(rec)

            if all_warnings:
                stat["warnings"] += len(all_warnings)
                audit_log.append({
                    "source_id": sid,
                    "pdf_page": pno,
                    "rule": "page_warnings",
                    "excluded": should_exclude,
                    "warnings": all_warnings,
                })

            if should_exclude or len(cleaned.split()) < 20:
                stat["excluded_pages"] += 1
                excluded_records.append({"source_id": sid, "pdf_page": pno, "reason": ";".join(all_warnings) or "too_short"})
            else:
                clean_records.append(rec)
                stat["usable_pages"] += 1
                stat["words"] += len(cleaned.split())
                if chap:
                    stat["chapters"].add(chap)

        source_stats[sid] = stat

    # Write raw_pages.jsonl and clean_pages.jsonl
    with open(PROCESSED_DIR / "raw_pages.jsonl", "w", encoding="utf-8") as f:
        for r in raw_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(PROCESSED_DIR / "clean_pages.jsonl", "w", encoding="utf-8") as f:
        for r in clean_records:
            # Omit raw_text from clean_pages to keep file compact while preserving metadata
            compact = {k: v for k, v in r.items() if k != "raw_text"}
            f.write(json.dumps(compact, ensure_ascii=False) + "\n")

    with open(PROCESSED_DIR / "cleaning_audit.jsonl", "w", encoding="utf-8") as f:
        for a in audit_log:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")

    # Build chunks & train/val split
    chunks = build_chunks(clean_records)
    with open(PROCESSED_DIR / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    train_recs, val_recs = split_train_val_by_section(clean_records, seed=seed)
    with open(PROCESSED_DIR / "train.txt", "w", encoding="utf-8") as f:
        for r in train_recs:
            f.write(r["cleaned_text"] + "\n\n")
    with open(PROCESSED_DIR / "val.txt", "w", encoding="utf-8") as f:
        for r in val_recs:
            f.write(r["cleaned_text"] + "\n\n")

    # Final summary JSON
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
        "seed": seed,
        "total_usable_pages": len(clean_records),
        "total_excluded_pages": len(excluded_records),
        "total_chunks": len(chunks),
        "duplicate_pages_removed": duplicate_count,
        "audit_events": len(audit_log),
        "train_pages": len(train_recs),
        "val_pages": len(val_recs),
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
