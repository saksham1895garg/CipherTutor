> [!IMPORTANT]
> **Legacy Migration Notice (2026-12-01):** This Post-GO 2 review is preserved as historical audit documentation for the legacy `CipherTutor AI` (Cryptography & Network Security) phase. On `2026-12-01`, the project was migrated to **OOAD Tutor AI** (*Object-Oriented Modeling and Design with UML, 2nd Edition* — Blaha & Rumbaugh), archiving all legacy crypto artifacts in `backups/legacy_crypto_2026-12-01/`.

# CipherTutor AI — Post-GO 2 Review and Quality Patch Report (Legacy Cryptography Phase)

This audit reviews the completed GO 2 implementation (`CipherTutorGPT`, `5,616,384` parameters, custom SentencePiece BPE `6,000`-token vocabulary, and `checkpoints/pretrain/best` / `latest`), fixes genuine retrieval and checkpoint-resumability issues without altering model weights/tokenizer or retraining, and documents verified findings.

---

## 1. Issues Actually Found

1. **TF-IDF Retrieval Failure on Short Questions (`How does HMAC work?`)**:
   - The GO 2 retriever had no stop-word handling, weighted headings identically to body text, and gave `434` end-of-chapter review/problem chunks equal weight (`1.0`). Conversational tokens (`how`, `does`, `work`) matched review-question prose in Stallings Ch. 15/13 instead of Ch. 12.5 (`HMAC`).
2. **Pretraining Checkpoints Were Not Resumable (`src/training/pretrain.py`)**:
   - GO 2 saved only `model.save_weights(...)` (`.weights.h5`) and metadata; Keras 3 `AdamW.get_weights()` threw/returned no legacy state, so `optimizer_state.npz` was never created and training could not resume optimizer moments, `optimizer.iterations`, or `global_step`.
3. **Train/Validation Split Granularity for `trappe_washington_2e` (`src/data/clean_corpus.py`)**:
   - Because `trappe_washington_2e` had `0` PDF outline TOC entries (`chapter=""`), `split_train_val_by_section` fell back to `page_{pdf_page}`, splitting its `231` usable pages individually (`203` train / `28` val) rather than by chapter. Similarly, `cseg3040_syllabus` (`3`/`1`) and 2-page notes (`notes_classical_crypto`, `notes_historical_crypto`, `notes_traffic_conf`, `1`/`1` each) split at page granularity.
4. **78 Skipped Paragraphs in SentencePiece Training (`trappe_washington_2e`)**:
   - SentencePiece's default `max_sentence_length=4192` bytes skipped `78` of `2,246` non-empty lines in `data/processed/train.txt` (`101,959` BPE tokens, all from `trappe_washington_2e` 2-up dense pages).
5. **Q&A Draft Quality & Unit Coverage Gaps (`data/training/qa_review.csv`)**:
   - `qa_draft.jsonl` (`110` questions) covers only **Unit 4** (`100`) and **Unit 5** (`10`); Units 1–3 have `0` questions because no Unit 1–3 practice sheets existed.
   - `32` questions were `blocked` under the pre-fix TF-IDF threshold (`< 0.12`), and some `needs_review` drafts (e.g., `U4_Q1` matching a SHA-3 coordinate grid on Stallings p. 372, `U4_Q2` matching sponge bitrate instead of "message digest") need human correction.

---

## 2. Issues Fixed (Code & Artifacts Updated)

1. **Improved TF-IDF Retrieval (`src/retrieval/tfidf_retriever.py` + rebuilt `data/processed/retrieval_index/`)**:
   - Added `tokenize_for_tfidf()` with a curated conversational/question-framing stop list (`QUERY_STOP_WORDS`) while **explicitly preserving negation terms** (`not`, `no`, `nor`, `without`, `except`, `never`, `neither`, `cannot`) and hyphenated technical terms (`sha-256`, `x.509`, `diffie-hellman` plus their sub-parts).
   - Emphasized section metadata by repeating `chapter` and `section` (2×) in the indexed TF-IDF text.
   - Added `is_review_or_problem_chunk()` and applied a `0.45×` downweight to review-question/problem sections without deleting them.
2. **Implemented Resumable TensorFlow Checkpoints (`src/training/pretrain.py`)**:
   - Added `save_resumable_checkpoint()` and `restore_resumable_checkpoint()` using `tf.train.Checkpoint` + `tf.train.CheckpointManager`, saving model variables, built `AdamW` slot variables/iterations, `global_step`, `tokens_processed`, plus `resumable_state.json` (seed, `lr_schedule` config, `best_val_loss`, Python RNG state).
   - Preserved existing `checkpoints/pretrain/best/` and `checkpoints/pretrain/latest/` untouched; added `--resume` CLI flag to `src/training/pretrain.py`.
3. **Expanded Benchmarks & Automated Tests**:
   - Updated `src/evaluation/eval_suite.py` with Hit@1 & Hit@3 metrics across both the 7-question suite and a new 15-question suite spanning all 5 `CSEG3040` units.
   - Added tests in `tests/test_retrieval_and_sft.py` (negation preservation + 4 required queries) and `tests/test_checkpoint_resume.py` (full save-and-restore verification).

---

## 3. Tests Executed and Results

Ran `/home/saksham/tf-gpu/bin/python -m pytest -v` after all code edits:

- **Result**: **`21 passed` in `28.08s`** (`0` failed, `0` skipped; `168` benign NumPy 2.x `copy=False` deprecation warnings from Keras tensor conversion).
- Breakdown:
  - `tests/test_model_and_tokenizer.py`: `10 passed` (covering model instantiation, exact `5,616,384` parameters, output shapes, causal masking, padding/loss masking, weight tying, gradients/optimizer step/no NaN, weights save/reload, SentencePiece encode/decode, `512` max context enforcement).
  - `tests/test_retrieval_and_sft.py`: `10 passed` (covering negation preservation, `"How does HMAC work?"`, `"Why is DES not considered secure?"`, `"What is the difference between RSA and AES?"`, `"Why is a digital signature not encryption?"`, citations, `512`-token prompt budgeting, SFT assistant-only masking, unreviewed SFT rejection, synthetic SFT pipeline).
  - `tests/test_checkpoint_resume.py`: `1 passed` (verifies `global_step == 2`, `optimizer.iterations == 2`, `tokens_processed == 64`, bit-exact model & AdamW slot variables restored, vs. `iterations == 0` for a fresh optimizer).

---

## 4. Data Leakage Findings (`logs/data_leakage_audit.json`)

- **Reproducibility**: `split_reproducible = true` under `seed = 42` (`1,552` train pages / `204` val pages).
- **Exact Duplicate Pages Crossing Splits**: `0`.
- **Cross-Split TOC Chapters**: `0` (`cross_split_chapters = []`).
- **Cross-Split Section Names**: `4` generic section titles in `paar_understanding_crypto` (`"Discussion and Further Reading"`, `"Implementation in Software and Hardware"`, `"Lessons Learned"`, `"Problems"`) appear in both splits because each distinct chapter ends with identically named sections; pages did not leak across chapters.
- **Page-Level Fallback Warning**: `trappe_washington_2e` (`203` train / `28` val), `cseg3040_syllabus` (`3`/`1`), and 2-page notes (`notes_classical_crypto`, `notes_historical_crypto`, `notes_traffic_conf`, `1`/`1` each) have empty PDF TOC chapters and therefore split by individual page. For future corpus rebuilds, `split_train_val_by_section` should detect `CHAPTER \d+` headings via regex for `trappe_washington_2e` and assign 2–4 page notes intact as single units.
- **Cross-Book Near-Duplicates**: `26` train/val page pairs had TF-IDF cosine similarity `>= 0.65` (max `0.8967`), predominantly between William Stallings' *Cryptography and Network Security 7e* and *Network Security Essentials 6e* (legitimate shared symmetric-encryption / CTR / Appendix prose by the same author, not intra-book duplication).

---

## 5. Tokenizer Skipped-Paragraph Findings (`logs/tokenizer_skipped_text_audit.json`)

- **Skipped Count**: `78` of `2,246` non-empty lines in `data/processed/train.txt` exceeded SentencePiece's `4,192`-byte limit (`100%` from `trappe_washington_2e`).
- **Volume**: `373,531` characters, `69,507` words, **`101,959` BPE tokens** (~`11.2%` of the `912,790` training tokens).
- **Content**: Meaningful domain prose (e.g., `trappe_washington_2e` PDF p. 10 chosen-ciphertext attacks `5,912` bytes / `1,368` tokens; PDF p. 101 RSA factoring `4,329` bytes / `1,371` tokens; PDF p. 102 birthday paradox `4,468` bytes / `1,273` tokens).
- **Impact**: Model pretraining **did** use all `912,790` tokens (nothing was dropped from `train.txt`); only SentencePiece BPE merge counting skipped those `78` long paragraphs.
- **Recommendation**: In a future dataset revision, split paragraphs longer than `2,000` UTF-8 bytes at sentence boundaries or pass `max_sentence_length=16384` to `SentencePieceTrainer.train()`.

---

## 6. Retrieval Improvements and Benchmark (`logs/retrieval_eval.json`)

### 4 Required Query Diagnostics (Verified)
1. **`"How does HMAC work?"`**: Top-1..3 all point to `Stallings 7e | Chapter 12 Message Authentication Codes | 12.5 MACs Based on Hash Functions: HMAC | Book p. 394, 395, 398 (PDF p. 395, 396, 399)` (`weighted_score=0.242`).
2. **`"Why is DES not considered secure?"`**: Top-1..2 point to `Paar & Pelzl | The Data Encryption Standard (DES) and Alternatives` (`Book p. 55` & `Security of DES | Book p. 72`).
3. **`"What is the difference between RSA and AES?"`**: Top-1 points to `Stallings 7e | Chapter 9 Public-Key Cryptography and RSA | Book p. 283`, Top-2 `Stallings 7e | Chapter 19 | S/MIME | Book p. 633`, Top-3 `Teacher Notes: Secure Communication Principles | PDF p. 2`.
4. **`"Why is a digital signature not encryption?"`**: Top-1..2 point to `Stallings 7e | Chapter 13 Digital Signatures | Book p. 419–420`, Top-3 `Paar & Pelzl | Schoolbook RSA Digital Signature | Book p. 265`.

### Benchmark Summary & Honest Manual Inspection
- **7-Question Core Benchmark**: **Hit@1 = `6/7` (`85.7%`)** | **Hit@3 = `7/7` (`100.0%`)**
  - *Manual note*: The single Hit@1 miss (`"How does the RSA encryption and decryption algorithm work?"`) ranked `Stallings 7e Ch. 6.6 AES Implementation` #1 due to dense `"encryption"`, `"decryption"`, `"algorithm"` matches, placing Paar RSA #2.
- **15-Question 5-Unit Benchmark**: **Hit@1 = `15/15` (`100.0%`)** | **Hit@3 = `15/15` (`100.0%`)**
  - *Manual inspection caveat*: Although keywords hit in all 15 cases, 3 Top-1 hits landed on **chapter-opening outline pages** (`Stallings 7e p. 283` for `"RSA and AES"`, `p. 419` for `"digital signature"`, `NSE 6e p. 410` for `"firewalls"`) and Unit 5 VPN (`Notes p. 3`) caught an attack paragraph above the VPN section start. Retrieval quality is **not** perfect; downweighting chapter-opening TOC pages and boosting acronym specificity are recommended next refinements.

---

## 7. Checkpoint Resumability Verification

- **Full Training Resume (`tf.train.Checkpoint`)**: Restores model weights, `AdamW` first/second moments (`m`, `v`), `optimizer.iterations`, `global_step`, `tokens_processed`, and `resumable_state.json` (LR schedule config, `best_val_loss`, seed). Verified in `tests/test_checkpoint_resume.py`.
- **Weights-Only Load (`load_weights`)**: Restores only model parameters into a newly initialized optimizer (`optimizer.iterations == 0`, zeroed moments), suitable for inference (`scripts/chat.py`) or starting a new SFT stage, **not** seamless mid-run pretraining resumption.

---

## 8. Recommended Next Training Experiment

### Baseline Curve Review (`logs/pretrain_metrics.json`)
- Baseline `200` steps (`4,096` tok/step = `819,200` tokens = **`0.90` epochs** of `912,790` train tokens) lowered `val_loss` monotonically from **`8.7408`** to **`6.7455`** (`train_loss = 6.7038`) with stable gradient norms (`0.487–1.878`).

### Token Exposure & Epoch Equivalents (`train_tokens = 912,790`)
| Steps | Effective Batch `8` (`4,096` tok/step) | Effective Batch `16` (`8,192` tok/step) |
|---|---|---|
| `200` | `819,200` (`0.90` epochs) | `1,638,400` (`1.79` epochs) |
| `500` | `2,048,000` (`2.24` epochs) | `4,096,000` (`4.49` epochs) |
| `1,000` | `4,096,000` (`4.49` epochs) | `8,192,000` (`8.97` epochs) |
| `1,500` | `6,144,000` (`6.73` epochs) | `12,288,000` (`13.46` epochs) |
| `2,000` | `8,192,000` (`8.97` epochs) | `16,384,000` (`17.95` epochs) |
| `2,500` | `10,240,000` (`11.22` epochs) | `20,480,000` (`22.44` epochs) |

### Conservative Next Experiment (Do Not Start Automatically)
- Running `2,500` steps at batch `16` (`22.44` epochs) risks severe memorization on a `912K`-token corpus with `5.62M` parameters.
- **Recommended next run**: Keep `effective_batch = 8` (`micro_batch_size = 4`, `gradient_accumulation_steps = 2` to halve step time within ~`1.3 GiB` VRAM), set **`max_steps = 1000`** (`4,096,000` tokens ≈ `4.49` epochs), `warmup_steps = 50`, `learning_rate = 3e-4 -> 3e-5`, evaluate validation every `50` steps, and stop early if `val_loss` fails to improve for `4` consecutive evaluations (`patience = 4`). No specific target loss is assumed in advance.

---

## 9. Q&A Dataset Review (`data/training/qa_draft.jsonl`, `qa_review.csv`)

- **Verification**: `0` missing metadata fields and `0` evidence-to-page mismatches across all `78` `needs_review` items; `0` items marked `verified`; SFT refuses to train on unverified data.
- **Unit Coverage**: Unit 4 (`70` `needs_review`, `30` `blocked`) and Unit 5 (`8` `needs_review`, `2` `blocked`); **Units 1–3 have 0 items** (no Unit 1–3 practice sheets in source folder).
- **Why 32 Items Were Blocked**: Generated under GO 2's pre-fix TF-IDF (`min_similarity = 0.12`), where short 2-mark prompts (`"State the purpose of padding..."`, `"State the first bit appended during MD5..."`) fell below `0.12` due to unstopped framing words.
- **CSV Practicality**: `qa_review.csv` exposes `qid, unit, status, question, answer, source_id, chapter, book_page, pdf_page, cosine_similarity, evidence_text` cleanly for spreadsheet review. Inspection of rows 1–2 shows human editing is essential (e.g., `U4_Q1` captured a SHA-3 diagram grid instead of a prose definition).

---

## 10. Remaining Limitations

1. `qa_verified.jsonl` remains empty (`0` verified examples), so SFT cannot run yet.
2. Baseline model has only `0.90` epoch of pretraining (`val_loss = 6.7455`), so generated text is not yet fluent.
3. TF-IDF retrieval occasionally ranks chapter-opening outline pages above body explanations (`3/15` Top-1 hits in the 5-unit benchmark).
4. `trappe_washington_2e` (`65` excluded pages, `78` skipped long paragraphs, page-level split) remains noisier than Stallings 7e and Paar & Pelzl.
