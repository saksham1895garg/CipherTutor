# CipherTutor AI — Dataset Card

## 1. Corpus Scope & Source Allowlist

All training and retrieval data originates strictly from the allowlisted Cryptography and Network Security files in `data/processed/source_manifest.json` (symlinked under `data/raw/`).

### Included Sources (16 Verified Files)
- **Primary Textbook (`primary_textbook`)**:
  - *Cryptography and Network Security: Principles and Practice* (7th Edition), William Stallings — `712 / 815` usable body pages (`255,844` words, `22` outline chapters/appendices, `103` front/back/blank pages excluded).
- **Course Curriculum & Notes (`course_syllabus`, `course_plan`, `course_notes`)**:
  - UPES `CSEG3040` Syllabus (`4` pages, `625` words)
  - UPES `CSEG3040` Course Plan (`2,790` words)
  - `8` text-extractable additional teacher PDFs (`39` pages, `9,980` words total)
- **Practice Questions (`practice_questions`, used ONLY for Q&A draft prompts, excluded from pretraining/retrieval)**:
  - Unit 4 Test-2 Practice Questions (`4` pages, `1,323` words, `100` questions)
  - Unit 5 Practice Questions (`1` page, `351` words, `10` questions)
- **Supplementary Syllabus Reference Books (`supplementary_book`)**:
  - *Understanding Cryptography* — Christof Paar & Jan Pelzl: `347 / 382` usable pages (`119,850` words)
  - *Introduction to Cryptography with Coding Theory* (2nd Ed.) — Trappe & Washington: `231 / 296` usable pages (`169,872` words; `65` high-OCR-noise/front/back pages excluded)
  - *Network Security Essentials* (6th Ed.) — William Stallings: `422 / 464` usable pages (`158,855` words)

### Explicitly Excluded Files
- `Object-Oriented Modeling and Design with UML.pdf` (unrelated OOAD textbook in workspace)
- `cryptonotes.pdf` (48-page image-only scanned PDF, 0 selectable characters)
- `Primality testing.pdf` (PowerPoint export with image-only slides on pages 2–5)
- `24` image-based `.pptx` slide decks (`Unit-1.zip`, `Unit-2 Part-1.zip`, `Unit-2 Part-2.zip`, `Unit 3/*.pptx`, `unit 4/*.pptx`)
- `Firewall_Rule_Simulation_Batch_27_Report.pdf` (student PBL assignment report)

## 2. Cleaning & Splitting Statistics (`data/processed/dataset_summary.json`)

- **Total usable pages**: `1,761`
- **Total excluded pages**: `245`
- **Duplicate pages removed**: `0`
- **Audit log events (`cleaning_audit.jsonl`)**: `297`
- **Retrieval chunks (`chunks.jsonl`)**: `5,511` (~180-word chunks, 40-word overlap)
- **Train / Validation Split (seed `42`, grouped by section/chapter — zero chunk overlap)**:
  - **Train**: `1,552` pages, `638,296` words, **`912,790` BPE tokens** (`train.txt`)
  - **Validation**: `204` pages, `79,541` words, **`118,120` BPE tokens** (`val.txt`)

## 3. Known Data Limitations

- **Font Encoding Artifacts in Stallings 7e**: The PDF `ToUnicode` CMap maps certain math symbols abnormally (`>` → `7`, `-` → `@` in `n@bit`, `||` → `}`, `≤` → `…`, hats/superscripts flattened). Only unambiguous context-aware fixes (`@bit` → `-bit`, bounded `1 … i … L` → `1 <= i <= L`, lowercase line-wrap hyphenation) were applied; ambiguous symbols were left unguessed and logged.
- **OCR Artifacts in Trappe & Washington 2e**: This PDF is a 2-up OCR scan; `65` heavily corrupted pages were excluded automatically, while minor OCR quirks remain in some surviving pages.
- **Corpus Size**: `~913K` training tokens is suitable for an educational domain-specific LM experiment and retrieval-grounded study assistant, **not** a general-purpose or high-reliability standalone chatbot.
