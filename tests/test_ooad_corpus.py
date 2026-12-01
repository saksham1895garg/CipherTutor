"""Tests for OOAD printed TOC parsing, chapter assignment, and domain isolation."""

import json
from pathlib import Path
import pymupdf

from src.data.clean_corpus import parse_ooad_printed_toc


def test_ooad_printed_toc_parser_and_offset():
    doc = pymupdf.open("Object-Oriented Modeling and Design with UML.pdf")
    assert doc.get_toc() == []
    entries = parse_ooad_printed_toc(doc, toc_pdf_pages=(6, 12), page_offset=19)
    chaps = [e for e in entries if e["level"] == 1]
    secs = [e for e in entries if e["level"] == 2]
    assert len(chaps) == 31  # 4 Parts + 23 Chapters + 2 Appendices + Selected Answers + Index
    assert len(secs) == 213

    by_chap = {c["chapter"]: c for c in chaps}
    assert by_chap["Chapter 1: Introduction"]["pdf_page"] == 20
    assert by_chap["Chapter 3: Class Modeling"]["pdf_page"] == 40
    assert by_chap["Chapter 5: State Modeling"]["pdf_page"] == 109
    assert by_chap["Chapter 7: Interaction Modeling"]["pdf_page"] == 150
    assert by_chap["Chapter 12: Domain Analysis"]["pdf_page"] == 200
    assert by_chap["Chapter 14: System Design"]["pdf_page"] == 259
    assert by_chap["Chapter 15: Class Design"]["pdf_page"] == 289


def test_ooad_corpus_strictly_isolated_from_legacy_crypto():
    manifest = json.loads(Path("data/processed/source_manifest.json").read_text())
    assert [s["source_id"] for s in manifest["sources"]] == ["blaha_rumbaugh_ooad_2e"]

    summary = json.loads(Path("data/processed/dataset_summary.json").read_text())
    assert set(summary["train_chapters"]).isdisjoint(set(summary["val_chapters"]))

    clean_sids = {
        json.loads(ln)["source_id"]
        for ln in Path("data/processed/clean_pages.jsonl").read_text().splitlines()
        if ln.strip()
    }
    chunk_sids = {
        json.loads(ln)["source_id"]
        for ln in Path("data/processed/chunks.jsonl").read_text().splitlines()
        if ln.strip()
    }
    assert clean_sids == {"blaha_rumbaugh_ooad_2e"}
    assert chunk_sids == {"blaha_rumbaugh_ooad_2e"}

    for forbidden in ("stallings", "cseg3040", "paar_understanding_crypto", "trappe_washington"):
        assert forbidden not in Path("data/processed/train.txt").read_text().lower()
