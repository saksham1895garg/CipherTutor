# OOAD Tutor AI — Dataset Card

## 1. Corpus Scope & Primary Textbook

All training, tokenization, and retrieval data for **OOAD Tutor AI** originates exclusively from the verified primary textbook in `data/processed/source_manifest.json`:

- **Primary Reference (`blaha_rumbaugh_ooad_2e`)**:
  - *Object-Oriented Modeling and Design with UML (Second Edition)* — **Michael Blaha and James Rumbaugh** (`Object-Oriented Modeling and Design with UML.pdf`, symlinked at `data/raw/ooad_blaha_rumbaugh_2e.pdf`).
  - Covers object orientation, class modeling, advanced class modeling, state modeling, interaction modeling (use cases, sequence & activity models), system conception, domain & application analysis, system & class design, implementation modeling, OO languages, relational & OO databases, programming style, iterative development, model management, and legacy systems.

## 2. Printed Table-of-Contents Parsing & Cleaning (`src/data/clean_corpus.py`)

- Because the PDF contains **no embedded outline/bookmarks** (`doc.get_toc() == []`), `parse_ooad_printed_toc()` extracts the complete hierarchy from printed TOC pages (`PDF pp. 6–12`):
  - **27 chapters/appendices/back sections** + **4 Part openers** (`Part 1`–`Part 4`) + **213 subsections** (`1.1` through `23.8`, `Exercises`, `Bibliographic Notes`, `References`).
  - **Page Offset**: `pdf_page = printed_book_page + 19` (Book p. 1 = PDF p. 20), verified across all 23 chapters, Appendix A–B, Answers to Selected Exercises, and Index.
- **Excluded Pages (`37 / 501`)**:
  - Front matter (`PDF pp. 1–19`: cover, endorsements, copyright, TOC, preface, blank pages)
  - Blank body separator pages (`PDF pp. 33, 185, 321, 413`)
  - Index, blank back page, and inside-cover diagram sheets (`PDF pp. 488–501`)
- **Normalization**: Ligatures (`ﬁ`→`fi`, `ﬂ`→`fl`, `1,332` occurrences) and lowercase line-wrap hyphenations were normalized and logged in `data/processed/cleaning_audit.jsonl`.

## 3. Verified Corpus Statistics (`data/processed/dataset_summary.json`)

- **Total PDF pages**: `501`
- **Usable body pages**: **`464`** (`168,835` cleaned words)
- **Excluded pages**: **`37`**
- **Duplicate pages removed**: `0`
- **Section-bounded retrieval chunks (`chunks.jsonl`)**: **`1,241`** (~180-word windows, 40-word overlap)
- **Chapter-Level Train / Validation Split (seed `42`, zero chapter leakage)**:
  - **Train (`train.txt`)**: `416` pages, `153,806` words, **`203,232` BPE tokens** (`27` chapter/part/appendix groups)
  - **Validation (`val.txt`)**: `48` pages, `15,029` words, **`26,085` BPE tokens** (`Chapter 16: Process Summary`, `Chapter 19: Databases`, `Chapter 22: Managing Models`)

## 4. Known Data & Q&A Limitations

- **Corpus Size**: `203,232` training tokens from one textbook is suitable for an educational domain-specific Transformer experiment and TF-IDF source-grounded study assistant, **not** a standalone general-purpose chatbot.
- **SFT Status**: `data/training/qa_verified.jsonl` currently contains **`0` verified OOAD Q&A pairs**; supervised fine-tuning remains disabled until human-verified OOAD question-answer pairs are curated.

---

## 5. Legacy Migration Note

The workspace previously hosted a misconfigured Cryptography & Network Security corpus (`Stallings 7e`, `Paar`, `Trappe & Washington`, `CSEG3040` notes). Those files were archived to `backups/legacy_crypto_2026-12-01/` and are completely excluded from `OOAD Tutor AI`.
