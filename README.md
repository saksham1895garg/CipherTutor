# CipherTutor AI

An educational, domain-specific **Cryptography and Network Security** language model built **entirely from scratch** using TensorFlow and Keras.

- **Architecture**: Pre-LayerNorm decoder-only GPT-style Transformer (`5,616,384` parameters, weight-tied embeddings, randomly initialized).
- **Tokenizer**: Custom SentencePiece BPE (`6,000` tokens) trained exclusively on the local cryptography corpus.
- **Ground-Truth Sources**: William Stallings (*Cryptography and Network Security*, 7th Edition), UPES `CSEG3040` syllabus/course plan/teacher notes, and syllabus-listed reference books.
- **Retrieval**: Lightweight `scikit-learn` TF-IDF + cosine similarity over passage chunks with explicit book/PDF page citations (no pretrained embedding models or external LLM APIs).

## Quickstart

Activate or invoke the existing TensorFlow GPU environment (`/home/saksham/tf-gpu/bin/python`):

```bash
# 1. Run all unit & integration tests
/home/saksham/tf-gpu/bin/python -m pytest -v

# 2. Rebuild corpus manifest & clean dataset (if needed)
/home/saksham/tf-gpu/bin/python -m src.data.manifest
/home/saksham/tf-gpu/bin/python -m src.data.clean_corpus

# 3. Train custom SentencePiece tokenizer
/home/saksham/tf-gpu/bin/python -m src.data.train_tokenizer

# 4. Run baseline pretraining (200 optimizer updates)
/home/saksham/tf-gpu/bin/python -m src.training.pretrain

# 5. Evaluate TF-IDF retrieval
/home/saksham/tf-gpu/bin/python -m src.evaluation.eval_suite

# 6. Interactive CLI (or single query with --query)
/home/saksham/tf-gpu/bin/python scripts/chat.py
/home/saksham/tf-gpu/bin/python scripts/chat.py --query "How does HMAC work?"
```

## Project Layout

- `configs/` — model, tokenizer, training, and inference hyperparameters (`project_config.json`)
- `data/raw/` — symlinks to allowlisted source PDFs/DOCX (no duplicate large files)
- `data/processed/` — `source_manifest.json`, `raw_pages.jsonl`, `clean_pages.jsonl`, `train.txt`, `val.txt`, `chunks.jsonl`, `cleaning_audit.jsonl`, and TF-IDF index
- `data/training/` — Q&A draft dataset (`qa_draft.jsonl`, `qa_review.csv`), schema, and `qa_verified.jsonl`
- `tokenizer/` — trained SentencePiece `tokenizer.model`, `tokenizer.vocab`, and token test report
- `src/` — `data/`, `model/`, `training/`, `retrieval/`, `inference/`, `evaluation/`
- `scripts/chat.py` — interactive CLI with retrieval citations
- `checkpoints/` — `pretrain/best/` and `pretrain/latest/` weights and metadata
- `logs/` — training metrics, loss plot, benchmark, and `pip freeze` snapshots
- `tests/` — automated `pytest` verification suite
- `docs/` — architecture, dataset card, training report, design decisions, GO 1 & GO 2 handoffs
