# OOAD Tutor AI — Progress Log

## Legacy Phase (Archived `2026-12-01`)
- The workspace was initially built as `CipherTutor AI` using Cryptography & Network Security textbooks (`Stallings 7e`, `Paar`, `Trappe & Washington`, `CSEG3040`) instead of the OOAD textbook.
- During the post-GO 2 domain audit, this mismatch was caught and reported honestly; all legacy cryptography artifacts (checkpoints, tokenizer, corpus, logs, and reports) were backed up to `backups/legacy_crypto_2026-12-01/`.

## Domain Correction & Rebuild — OOAD Tutor AI (`2026-12-01`)
- **Source Manifest (`src/data/manifest.py`)**: Reconfigured exclusively to `Object-Oriented Modeling and Design with UML.pdf` (Blaha & Rumbaugh, 2nd Edition) using a relative path; removed all crypto sources.
- **Printed TOC & Corpus Rebuild (`src/data/clean_corpus.py`)**: Implemented `parse_ooad_printed_toc()` for `PDF pp. 6–12` with `printed_page_offset = 19` (`27` chapters/appendices/back, `4` Parts, `213` sections), normalized `1,332` ligatures, produced `464` usable pages (`37` excluded), `1,241` section-bounded chunks, `train.txt` (`153,806` words / `203,232` tokens), and `val.txt` (`15,029` words / `26,085` tokens) split strictly by chapter.
- **Terminology & Tokenizer (`src/data/train_tokenizer.py`)**: Renamed `CipherTutorGPT` → `OOADTutorGPT`, `CipherTokenizer` → `OOADTokenizer`, `CIPHERTUTOR_API_KEY` → `OOAD_TUTOR_API_KEY`; trained a brand-new `6,000`-vocab SentencePiece BPE tokenizer on OOAD `train.txt` (`0` UNKs, `0` round-trip failures).
- **Retrieval & Q&A Status (`src/retrieval/tfidf_retriever.py`, `src/evaluation/eval_suite.py`)**: Rebuilt TF-IDF index over `1,241` OOAD chunks (`12/12` Hit@1 & Hit@3); cleared legacy crypto Q&A drafts (`qa_status.json`: `sft_enabled=false`, `0` verified OOAD pairs).
- **Fresh Pretraining (`src/training/pretrain.py`)**: Initialized `OOADTutorGPT` (`5,616,384` params) from scratch and trained `400` optimizer updates (`1,638,400` tokens, `125.90s`, `401.55 MiB` peak VRAM), lowering `val_loss` from `8.7590` to `6.2331`; saved `checkpoints/pretrain/{best,latest,resumable}`.
- **API & Documentation (`src/api/app.py`, `docs/`)**: Updated FastAPI descriptions, warnings, and `OOAD_TUTOR_API_KEY` while preserving `/health`, `/chat`, `X-API-Key`, and `host.docker.internal:8000` n8n compatibility.
