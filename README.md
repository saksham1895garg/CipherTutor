# OOAD Tutor AI

**An AI Learning Assistant for Object-Oriented Analysis and Design**

OOAD Tutor AI is an experimental domain-specific language model and textbook-based learning assistant developed from scratch using TensorFlow and Keras. It combines a GPT-style decoder-only Transformer (`OOADTutorGPT`), a custom SentencePiece BPE tokenizer (`OOADTokenizer`), textbook-grounded TF-IDF retrieval, a FastAPI backend, and an n8n automation workflow.

- **Primary Textbook**: *Object-Oriented Modeling and Design with UML, Second Edition* — Michael Blaha and James Rumbaugh (`Object-Oriented Modeling and Design with UML.pdf`).
- **Model Architecture**: Pre-LayerNorm decoder-only Transformer (`5` blocks, `4` heads, `d_model=256`, `d_ff=1024`, `context_length=512`, `vocab_size=6000`, weight-tied embeddings, **`5,616,384`** parameters).
- **Model Status**: `pretrained_only_no_sft` (experimental; supervised fine-tuning awaits human-verified OOAD Q&A pairs).
- **Retrieval**: `scikit-learn` TF-IDF + cosine similarity over `1,241` section-bounded OOAD textbook chunks with exact chapter, section, printed page, and PDF page citations (no pretrained embeddings, no BGE, no ChromaDB, and no Streamlit UI in this repository).

## Quickstart

Use the project's TensorFlow GPU environment (`/home/saksham/tf-gpu/bin/python`):

```bash
# 1. Run all unit & integration tests
/home/saksham/tf-gpu/bin/python -m pytest -v

# 2. Rebuild OOAD manifest, printed-TOC parsing & clean corpus
/home/saksham/tf-gpu/bin/python -m src.data.manifest
/home/saksham/tf-gpu/bin/python -m src.data.clean_corpus

# 3. Train custom SentencePiece BPE tokenizer on OOAD train.txt
/home/saksham/tf-gpu/bin/python -m src.data.train_tokenizer

# 4. Run baseline pretraining on OOAD corpus
/home/saksham/tf-gpu/bin/python -m src.training.pretrain

# 5. Evaluate OOAD TF-IDF retrieval
/home/saksham/tf-gpu/bin/python -m src.evaluation.eval_suite

# 6. Interactive CLI (or single query with --query)
/home/saksham/tf-gpu/bin/python scripts/chat.py
/home/saksham/tf-gpu/bin/python scripts/chat.py --query "What is the difference between aggregation and composition?"

# 7. Start FastAPI backend for n8n (requires OOAD_TUTOR_API_KEY in .env.api)
set -a && source .env.api && set +a
/home/saksham/tf-gpu/bin/python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

## Project Layout

- `Object-Oriented Modeling and Design with UML.pdf` — primary 501-page textbook by Blaha & Rumbaugh
- `configs/project_config.json` — model, tokenizer, training, retrieval, and inference settings
- `data/raw/` — relative symlink to the OOAD textbook
- `data/processed/` — `source_manifest.json`, `raw_pages.jsonl`, `clean_pages.jsonl`, `cleaning_audit.jsonl`, `chunks.jsonl`, `dataset_summary.json`, `train.txt`, `val.txt`, and `retrieval_index/`
- `data/training/` — `qa_status.json`, `qa_verified_schema.json`, and `qa_verified.jsonl` (empty; SFT disabled)
- `tokenizer/` — custom OOAD SentencePiece `tokenizer.model`, `tokenizer.vocab`, config, and test report
- `src/` — `data/`, `model/`, `training/`, `retrieval/`, `inference/`, `evaluation/`, `api/`
- `scripts/chat.py` — interactive CLI with textbook citations
- `checkpoints/` — `pretrain/best/`, `pretrain/latest/`, and `pretrain/resumable/`
- `logs/` — training metrics, loss plot, retrieval evaluation, and environment snapshots
- `tests/` — automated `pytest` validation suite
- `docs/` — architecture, dataset card, training report, decisions, n8n guide, and historical/migration notes
- `backups/legacy_crypto_2026-12-01/` — archived legacy Cryptography & Network Security artifacts (never loaded)
