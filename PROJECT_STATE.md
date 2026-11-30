# CipherTutor AI — Project State

- **Current Phase**: GO 2 Complete (Awaiting Developer Review)
- **Root Path**: `/home/saksham/CipherTutor`
- **Python Environment**: `/home/saksham/tf-gpu/bin/python` (`Python 3.14.4`, `TensorFlow 2.22.0-rc0`, `Keras 3.16.0.dev2026110903`, `sentencepiece 0.2.3`, `pymupdf 2.2`)
- **Model Architecture**: `CipherTutorGPT` — 5 blocks, 4 heads, `d_model=256`, `d_ff=1024`, `context_length=512`, `vocab_size=6000`, weight-tied embeddings, **`5,616,384` parameters**
- **Tokenizer**: `tokenizer/tokenizer.model` (SentencePiece BPE, `6,000` vocab, trained solely on `data/processed/train.txt`)
- **Corpus**: `1,761` usable pages (`912,790` train tokens / `118,120` val tokens), `5,511` retrieval chunks
- **Pretraining Checkpoint**: `checkpoints/pretrain/best/model.weights.h5` (`val_loss = 6.7455` at step `200`, `819,200` tokens processed, `677.21 MiB` peak VRAM)
- **SFT Dataset Status**: `110` draft prompts extracted (`78` `needs_review`, `32` `blocked`, `0` `verified`); SFT pipeline validated on synthetic data only; `qa_verified.jsonl` awaits human review
- **Retrieval & CLI**: `TfidfCourseRetriever` (`7/7` hit@3 on benchmark questions) + `scripts/chat.py` CLI operational
- **Local n8n HTTP API**: `src/api/app.py` (`GET /health`, `POST /chat` with `X-API-Key` auth) verified on `0.0.0.0:8000` from `n8n-ciphertut-n8n-1` via `http://host.docker.internal:8000` (`29/29` pytest tests passing)
