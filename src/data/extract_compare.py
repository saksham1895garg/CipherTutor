"""Compare pypdf vs PyMuPDF extraction on representative Stallings 7e pages."""

import json
from pathlib import Path
import pymupdf
import pypdf


STALLINGS_PATH = Path(
    "/mnt/d/College/Semester 5/Crypto/Books/Cryptography and Network Security- Principles and Practice-7th edition.pdf"
)
TARGET_PAGES = [21, 355, 408, 179, 183]


def compare_extractors(output_path: Path = Path("logs/extraction_comparison.json")) -> list[dict]:
    """Run pypdf and PyMuPDF on representative Stallings PDF pages and record metrics."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    reader = pypdf.PdfReader(str(STALLINGS_PATH))
    doc = pymupdf.open(str(STALLINGS_PATH))

    results = []
    for pno in TARGET_PAGES:
        t_pypdf = reader.pages[pno - 1].extract_text() or ""
        t_pymupdf = doc[pno - 1].get_text("text") or ""
        results.append(
            {
                "pdf_page": pno,
                "pypdf_chars": len(t_pypdf),
                "pymupdf_chars": len(t_pymupdf),
                "pypdf_lines": len(t_pypdf.splitlines()),
                "pymupdf_lines": len(t_pymupdf.splitlines()),
                "pypdf_sample": t_pypdf[:700],
                "pymupdf_sample": t_pymupdf[:700],
            }
        )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return results


if __name__ == "__main__":
    res = compare_extractors()
    for r in res:
        print(
            f"PDF p.{r['pdf_page']}: pypdf({r['pypdf_chars']} chars, {r['pypdf_lines']} lines) "
            f"vs pymupdf({r['pymupdf_chars']} chars, {r['pymupdf_lines']} lines)"
        )
