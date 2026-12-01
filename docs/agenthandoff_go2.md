> [!IMPORTANT]
> **Legacy Migration Notice (2026-12-01):** This GO 2 handoff is preserved as a historical record of the legacy `CipherTutor AI` (Cryptography & Network Security) build. On `2026-12-01`, the workspace was audited and rebuilt cleanly into **OOAD Tutor AI** grounded solely in *Object-Oriented Modeling and Design with UML, 2nd Edition* by Michael Blaha & James Rumbaugh. See [README.md](../README.md), [PROJECT_STATE.md](../PROJECT_STATE.md), [DATASET_CARD.md](DATASET_CARD.md), and [TRAINING_REPORT.md](TRAINING_REPORT.md) for active OOAD artifacts. Legacy crypto checkpoints/data are archived in `backups/legacy_crypto_2026-12-01/`.

# CipherTutor AI — GO 2 Handoff Report (Legacy Cryptography Phase)

> **Status labels used throughout this document:**
> - **VERIFIED**: Directly executed, measured, or tested in this session.
> - **ESTIMATED**: Calculated or approximated from verified measurements.
> - **BLOCKED**: Cannot proceed without external/human input (e.g., human Q&A verification).
> - **NOT IMPLEMENTED**: Intentionally deferred beyond GO 2 scope.

---

## 1. Implemented Components

- **VERIFIED**: Explicit corpus source manifest & symlink manager (`src/data/manifest.py`, `data/processed/source_manifest.json`).
- **VERIFIED**: PDF extractor benchmark comparing `pypdf` vs `PyMuPDF` (`src/data/extract_compare.py`, `logs/extraction_comparison.json`).
- **VERIFIED**: PDF/DOCX extraction, context-aware cleaning, audit logging, chunking, and section-grouped deterministic train/val splitting (`src/data/clean_corpus.py`).
- **VERIFIED**: Custom SentencePiece BPE tokenizer trained from scratch (`src/data/train_tokenizer.py`, `tokenizer/tokenizer.model`).
- **VERIFIED**: Pre-LayerNorm GPT-style decoder-only Transformer (`src/model/embeddings.py`, `src/model/attention.py`, `src/model/transformer_block.py`, `src/model/language_model.py`).
- **VERIFIED**: Masked cross-entropy loss, warmup+cosine LR schedule, dataset windowing, and GPU gradient-accumulation pretraining (`src/training/losses.py`, `src/training/dataset.py`, `src/training/pretrain.py`).
- **VERIFIED**: Draft Q&A extraction & grounding (`src/data/build_qa_drafts.py`) + SFT pipeline gated strictly on `status == "verified"` (`src/training/sft.py`).
- **VERIFIED**: Lightweight `scikit-learn` TF-IDF + cosine similarity retriever with source priority & citations (`src/retrieval/tfidf_retriever.py`, `src/evaluation/eval_suite.py`).
- **VERIFIED**: CLI inference & interactive chat (`src/inference/generate.py`, `scripts/chat.py`).
- **VERIFIED**: Automated `pytest` suite (`tests/test_model_and_tokenizer.py`, `tests/test_retrieval_and_sft.py`).
- **NOT IMPLEMENTED**: Web UI (Streamlit/React) and BM25 ranker (excluded by GO 2 scope; TF-IDF used instead).

---

## 2. Final Directory Structure (VERIFIED)

```text
CipherTutor/
├── .gitignore
├── Object-Oriented Modeling and Design with UML.pdf   # Unrelated file left untouched, excluded from corpus
├── PROGRESS_LOG.md
├── PROJECT_STATE.md
├── README.md
├── requirements.txt
├── checkpoints/
│   └── pretrain/
│       ├── best/    (model.weights.h5, checkpoint_meta.json)
│       └── latest/  (model.weights.h5, checkpoint_meta.json)
├── configs/
│   └── project_config.json
├── data/
│   ├── raw/         (16 symlinks to allowlisted sources)
│   ├── processed/   (source_manifest.json, raw_pages.jsonl, clean_pages.jsonl,
│   │                 cleaning_audit.jsonl, chunks.jsonl, dataset_summary.json,
│   │                 train.txt, val.txt, retrieval_index/)
│   └── training/    (qa_draft.jsonl, qa_review.csv, qa_verified_schema.json,
│                     qa_verified.jsonl, qa_draft_summary.json)
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DATASET_CARD.md
│   ├── DECISIONS.md
│   ├── TRAINING_REPORT.md
│   ├── agenthandoff.md          # Preserved from GO 1
│   └── agenthandoff_go2.md
├── logs/
│   ├── extraction_comparison.json
│   ├── pip_freeze_before.txt
│   ├── pip_freeze_after.txt
│   ├── pretrain_loss.png
│   ├── pretrain_metrics.json
│   ├── pretrain_summary.json
│   ├── retrieval_eval.json
│   └── synthetic_step_benchmark.json
├── scripts/
│   └── chat.py
├── src/
│   ├── utils.py
│   ├── data/         (manifest.py, extract_compare.py, clean_corpus.py, train_tokenizer.py, build_qa_drafts.py)
│   ├── evaluation/   (eval_suite.py)
│   ├── inference/    (generate.py)
│   ├── model/        (embeddings.py, attention.py, transformer_block.py, language_model.py)
│   ├── retrieval/    (tfidf_retriever.py)
│   └── training/     (dataset.py, losses.py, pretrain.py, sft.py)
├── tests/
│   ├── test_model_and_tokenizer.py
│   └── test_retrieval_and_sft.py
└── tokenizer/
    ├── tokenizer.model
    ├── tokenizer.vocab
    ├── tokenizer_config.json
    └── tokenizer_test_report.json
```

---

## 3. Dependency Versions (VERIFIED in `/home/saksham/tf-gpu`)

Installed **only** `sentencepiece` and `pymupdf` (and `pymupdf`'s dependencies `pymupdf-layout`, `pymupdf4llm`, `onnxruntime`, `tabulate`) after dry-run verification; zero upgrades/downgrades to TensorFlow, Keras, NumPy, or CUDA wheels:

- Python: `3.14.4`
- `tensorflow`: `2.22.0rc0`
- `keras-nightly`: `3.16.0.dev2026110903`
- `numpy`: `2.5.4`
- `sentencepiece`: `0.2.3`
- `pymupdf`: `2.2`
- `pypdf`: `7.1.0`
- `scikit-learn`: `1.9.1`
- `pytest`: `9.2.0`
- Snapshots saved in `logs/pip_freeze_before.txt` and `logs/pip_freeze_after.txt`.

---

## 4. Source Manifest (`data/processed/source_manifest.json`) (VERIFIED)

- **16 allowlisted sources verified (0 missing)** via symlinks in `data/raw/`:
  - Primary textbook: `stallings_7e` (*Cryptography and Network Security*, 7th Ed.)
  - Course curriculum: `cseg3040_syllabus`, `cseg3040_course_plan`
  - Teacher notes (8 readable PDFs): `notes_secure_comm`, `notes_auth_access`, `notes_attacks_vpn`, `notes_ldap`, `notes_basic_concepts`, `notes_classical_crypto`, `notes_historical_crypto`, `notes_traffic_conf`
  - Practice questions (for draft Q&A prompts only): `practice_unit4`, `practice_unit5`
  - Supplementary syllabus books: `paar_understanding_crypto`, `trappe_washington_2e`, `stallings_nse_6e`
- **Explicitly excluded**: `Object-Oriented Modeling and Design with UML.pdf`, `cryptonotes.pdf`, `Primality testing.pdf`, 24 image-based `.pptx` decks, and `Firewall_Rule_Simulation_Batch_27_Report.pdf`.

---

## 5. Corpus Statistics (`data/processed/dataset_summary.json`) (VERIFIED)

- **Usable pages**: `1,761` | **Excluded pages**: `245` | **Duplicate pages removed**: `0`
- **Audit events (`cleaning_audit.jsonl`)**: `297`
- **Chunks (`chunks.jsonl`)**: `5,511`
- **Section-grouped train/val split (seed `42`, zero leakage)**:
  - **Train**: `1,552` pages | `638,296` words | **`912,790` BPE tokens**
  - **Val**: `204` pages | `79,541` words | **`118,120` BPE tokens**
- Per-source highlights:
  - `stallings_7e`: `712/815` usable pp., `255,844` words, `22` outline chapters/appendices
  - `paar_understanding_crypto`: `347/382` usable pp., `119,850` words, `13` chapters
  - `trappe_washington_2e`: `231/296` usable pp., `169,872` words (`65` high-OCR-noise/front/back pp. excluded)
  - `stallings_nse_6e`: `422/464` usable pp., `158,855` words, `14` chapters/appendices
  - `cseg3040` syllabus + course plan + 8 teacher note PDFs: `43/43` usable pp., `13,395` words

---

## 6. Extraction Quality Findings (VERIFIED)

- `pypdf` vs `PyMuPDF` (`logs/extraction_comparison.json` on Stallings PDF pp. `21, 355, 408, 179, 183`): both return the exact underlying PDF `ToUnicode` CMap artifacts (`b 7 n`, `n@bit`, `IV }031 }1`), while `PyMuPDF` runs ~10× faster and yields cleaner spacing and TOC metadata.
- Applied only context-aware fixes (`@bit -> -bit`, `1 … i … L -> 1 <= i <= L`, lowercase line-wrap hyphenation) and logged `297` audit events rather than blind global replacements.
- Excluded `65` OCR-noisy/front/back pages from `trappe_washington_2e` and diagram bit-column runs (e.g., AES S-box matrix labels).

---

## 7. Tokenizer Configuration and Tests (VERIFIED)

- **Config**: SentencePiece BPE (`vocab_size=6000`, `character_coverage=0.9995`, `byte_fallback=True`, `pad_id=0`, `unk_id=1`, `bos_id=2`, `eos_id=3`, user symbols `<|context|>`, `<|user|>`, `<|assistant|>`), trained strictly on `data/processed/train.txt`.
- **Note**: SentencePiece skipped `78` long paragraphs exceeding `max_sentence_length=4192` out of `2,168` lines during training.
- **Validation (`tokenizer/tokenizer_test_report.json`)**: `0` unknown tokens across all test phrases, `0` round-trip decode failures:
  - `AES` (`1` tok), `HMAC` (`1`), `RSA` (`1`), `SHA-256` (`2`), `X.509` (`2`), `Diffie-Hellman` (`3`), `elliptic curve cryptography` (`3`), `SubBytes` (`4`), `GF(2^8)` (`5`), math symbols `⊕`, `≠`, `≤` preserved via byte fallback/coverage.

---

## 8. Exact Parameter Count (VERIFIED)

- `Token embeddings`: `6000 × 256 = 1,536,000`
- `Position embeddings`: `512 × 256 = 131,072`
- `5 Transformer blocks` (`5 × 789,760` where each block = `LN1(512) + Q/K/V/O(263,168) + LN2(512) + FFN(525,568)`): `3,948,800`
- `Final LayerNorm`: `512`
- `Tied output projection`: `0`
- **Verified total**: **`5,616,384` parameters** (`assert model.count_params() == 5_616_384` passes).

---

## 9. Model Architecture (VERIFIED)

- Pre-LayerNorm decoder-only GPT (`CipherTutorGPT` in `src/model/`), `5` blocks, `4` heads, `d_model=256`, `d_ff=1024`, `GELU`, `dropout=0.1`, `context_length=512`, `float32`, learned positional embeddings, lower-triangular causal attention mask, and weight-tied `tf.matmul(x, token_emb.embeddings, transpose_b=True)` output projection.

---

## 10. GPU Test Results & Actual Peak Memory (VERIFIED)

- **GPU**: `NVIDIA GeForce RTX 5060 Laptop GPU` (`5233 MB` TF-allocatable in WSL2, compute capability `12.0a`). Memory growth enabled in all scripts.
- **Synthetic 1-step benchmark (`micro_batch=2, seq_len=512, float32`)**:
  - `loss=8.7472`, `grad_norm=1.4193`, `step_time=5.459s` (incl. JIT warmup)
  - **`peak_mib = 677.21 MiB`** (`current_mib = 146.28 MiB`)
- **Pytest suite**: **`15 passed` in `30.27s`** (`tests/test_model_and_tokenizer.py` + `tests/test_retrieval_and_sft.py`). Note: `save_weights` logs benign Keras/NumPy 2.x `copy=False` deprecation warnings; TF logs the known `sm_120` PTX JIT warning.

---

## 11. Pretraining Results (`logs/pretrain_summary.json`) (VERIFIED)

- **Schedule**: `200` optimizer updates (`micro_batch=2`, `grad_accum=4`, `effective_batch=8`), `AdamW` (`lr=3e-4 -> 3e-5`), `seed=42`, `float32`.
- **Tokens processed**: `819,200` tokens (`~0.90` epoch of `train.txt`) in `63.71s`.
- **Peak GPU memory**: **`677.21 MiB`**.
- **Loss progression**:
  - Initial `val_loss`: **`8.74075`**
  - Step `50`: `train=7.0222 | val=7.1709`
  - Step `100`: `train=6.7752 | val=7.0325`
  - Step `150`: `train=6.6763 | val=6.8231`
  - Step `200`: `train=6.70375 | val=6.74551` (`best_val_loss = 6.74551`)

---

## 12. Checkpoint Locations (VERIFIED)

- Best pretraining checkpoint: `checkpoints/pretrain/best/model.weights.h5` (+ `checkpoint_meta.json`)
- Latest pretraining checkpoint: `checkpoints/pretrain/latest/model.weights.h5` (+ `checkpoint_meta.json`)
- Note on optimizer state: Keras 3 `AdamW.get_weights()` is not exposed like legacy Keras 2 `get_weights()`, so `optimizer_state.npz` was skipped gracefully while weights and metadata saved cleanly (`22 MiB` each).
- SFT checkpoint: **NOT IMPLEMENTED / BLOCKED** on human verification of Q&A pairs (SFT code tested only on synthetic data in `pytest`).

---

## 13. Q&A Draft Count & Review Status (VERIFIED)

- Extracted `110` questions (`100` Unit-4 + `10` Unit-5) into `data/training/qa_draft.jsonl` and `data/training/qa_review.csv`:
  - `needs_review`: **`78`**
  - `blocked` (`cosine_similarity < 0.12`): **`32`**
  - `verified`: **`0`** (`data/training/qa_verified.jsonl` is empty; SFT refuses to run on unreviewed drafts).

---

## 14. Retrieval Test Results (`logs/retrieval_eval.json`) (VERIFIED)

- **Benchmark (`7` CSEG3040 questions)**: **`7/7` hit@3 (`100.0%`)**
  - Top hits cite Stallings 7e (with verified `Book p. X (PDF p. Y)`), UPES Teacher Notes (`PDF p. X`), and Christof Paar (`Book p. X (PDF p. Y)`).
- **CLI Inference Test (`scripts/chat.py --query "How does HMAC work?" --max-new-tokens 48`)**:
  - Executed cleanly on GPU and displayed retrieved passages, model output, and separate source citations; missing-checkpoint test (`--checkpoint checkpoints/missing_ckpt.weights.h5`) exited with `ERROR: Trained checkpoint not found...`.
  - **Honest observation**: Short query `"How does HMAC work?"` matched Stallings Ch. 15/13 *Review Questions* chunks (`score=0.200`, `0.127`) due to unstopped query words (`how`, `does`) and review-question sections in `chunks.jsonl`; adding `stop_words="english"` and filtering review-question sections is recommended for GO 3. Also, after only 200 pretraining steps (`val_loss=6.7455`, zero SFT), the generated text is still incoherent token babble, confirming longer pretraining + verified SFT are needed.

---

## 15. Failed Tests and Remaining Blockers

- **Automated tests**: **0 failures** (`15/15` passed after fixing `test_5` label range and `IndexedSlices` handling in `test_7_8_9`, and fixing `sys.path` in `scripts/chat.py`).
- **Remaining Blockers**:
  1. **BLOCKED (SFT model training)**: `0` human-verified Q&A pairs exist in `data/training/qa_verified.jsonl`; human review of `data/training/qa_review.csv` is required before real SFT training.
  2. **Pretraining duration**: Baseline run was capped at `200` updates (`63.71s`, `val_loss=6.7455`). Model responses are not yet fluent/coherent without longer pretraining + verified SFT.
  3. **Unrelated file**: `Object-Oriented Modeling and Design with UML.pdf` remains in `/home/saksham/CipherTutor` untouched (excluded from manifest).

---

## 16. Commands for Running the Project (VERIFIED)

```bash
/home/saksham/tf-gpu/bin/python -m pytest -v
/home/saksham/tf-gpu/bin/python -m src.evaluation.eval_suite
/home/saksham/tf-gpu/bin/python scripts/chat.py
/home/saksham/tf-gpu/bin/python scripts/chat.py --query "How does HMAC work?" --max-new-tokens 64
```

---

## 17. Limitations and Recommended Next Improvements

1. **Human-Verify Q&A Dataset (GO 3)**: Review and verify `data/training/qa_review.csv` into `data/training/qa_verified.jsonl` (fixing the `32` blocked items manually from Stallings/notes) and run `python -m src.training.sft`.
2. **Extend Pretraining Steps**: Run `1,500–2,500` updates (increasing `micro_batch_size` to `4` since `micro_batch=2` used only `677 MiB` of `5,233 MB` VRAM) to drive `val_loss` well below `4.5`.
3. **Clean Workspace Root**: Remove or relocate `Object-Oriented Modeling and Design with UML.pdf` from `/home/saksham/CipherTutor`.
4. **Optional Retrieval Upgrade**: Implement genuine BM25 scoring alongside TF-IDF in `src/retrieval/` if finer keyword ranking on short definitions is desired.
