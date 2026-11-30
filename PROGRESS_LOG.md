# CipherTutor AI — Progress Log

## GO 1 — Project Audit & Technical Preflight
- Audited workspace `/home/saksham/CipherTutor`, `/home/saksham/tf-gpu` environment, and RTX 5060 Laptop GPU (`sm_120`).
- Located Stallings 7th Edition, UPES `CSEG3040` syllabus/course plan/teacher notes, practice questions, and 3 supplementary syllabus books in `/mnt/d/College/Semester 5/Crypto/`.
- Documented findings in `docs/agenthandoff.md`.

## GO 2 — Complete Build, Training & Validation
- Installed `sentencepiece==0.2.3` and `pymupdf==2.2` into `/home/saksham/tf-gpu` without modifying TF/Keras/CUDA/NumPy; saved `logs/pip_freeze_before.txt` and `logs/pip_freeze_after.txt`.
- Built explicit corpus manifest (`data/processed/source_manifest.json`) with symlinks in `data/raw/`, excluding unrelated UML PDF, image-only `cryptonotes.pdf`, image-only PPTX decks, and student reports.
- Compared `pypdf` vs `PyMuPDF` (`logs/extraction_comparison.json`), extracted & cleaned `1,761` usable pages (`245` excluded), built `5,511` chunks, and created section-grouped `train.txt` (`912,790` tokens) and `val.txt` (`118,120` tokens).
- Trained custom SentencePiece BPE (`vocab_size=6000`) strictly on `train.txt`; verified 0 UNKs and exact round-trip decoding across all test phrases.
- Implemented `CipherTutorGPT` (`5,616,384` params exact match), verified causal masking, weight tying, loss masking, gradient flow, and checkpoint reload via `pytest`.
- Ran 200-step GPU baseline pretraining (`63.71s`, `677.21 MiB` peak VRAM, `val_loss 8.7408 -> 6.7455`), saving `checkpoints/pretrain/best/model.weights.h5` and `logs/pretrain_loss.png`.
- Built TF-IDF retriever (`7/7` hit@3), `qa_draft.jsonl` / `qa_review.csv` (`110` questions: `78` `needs_review`, `32` `blocked`, `0` `verified`), validated SFT pipeline on synthetic data, and built `scripts/chat.py` CLI.

## Post-GO 2 Review & Quality Patch
- Audited train/val separation (`logs/data_leakage_audit.json`) and SentencePiece skipped paragraphs (`logs/tokenizer_skipped_text_audit.json`).
- Upgraded `src/retrieval/tfidf_retriever.py` with negation-preserving stop-word filtering (`not`, `no`, `nor`, `without`, `except`), 2× heading weighting, and `0.45×` review/problem downweighting (`7-Q`: Hit@1 `6/7`, Hit@3 `7/7`; `15-Q 5-Unit`: Hit@1 `15/15`, Hit@3 `15/15`).
- Added resumable `tf.train.Checkpoint` support (`save_resumable_checkpoint` / `restore_resumable_checkpoint`) in `src/training/pretrain.py` without modifying existing `best`/`latest` checkpoints.
- Verified `21 passed` in `28.08s` across all unit/integration tests and documented findings in `docs/post_go2_review.md`.

## Local n8n HTTP API Integration
- Created `src/api/__init__.py` and `src/api/app.py` (`GET /health`, `POST /chat` with `X-API-Key` verified against `CIPHERTUTOR_API_KEY`, single startup load via FastAPI `lifespan`, fail-closed auth and missing-checkpoint guards).
- Added `.env.api` to `.gitignore` and documented setup/security in `docs/N8N_INTEGRATION.md`.
- Verified `29 passed` in `50.82s` (`pytest -v`) and tested live `uvicorn` on `0.0.0.0:8000` directly from `n8n-ciphertut-n8n-1` via `http://host.docker.internal:8000` (`200` on `/health` and authorized `/chat`, `401` on unauthorized `/chat`).
