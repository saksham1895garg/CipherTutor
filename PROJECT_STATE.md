# OOAD Tutor AI — Project State

- **Project Name**: **OOAD Tutor AI** — *An AI Learning Assistant for Object-Oriented Analysis and Design*
- **Current Status**: Domain Migration Complete (`pretrained_only_no_sft`, experimental)
- **Root Path**: `/home/saksham/CipherTutor` (preserved workspace; legacy crypto artifacts archived in `backups/legacy_crypto_2026-12-01/`)
- **Primary Reference**: *Object-Oriented Modeling and Design with UML, Second Edition* — Michael Blaha and James Rumbaugh (`Object-Oriented Modeling and Design with UML.pdf`)
- **Python Environment**: `/home/saksham/tf-gpu/bin/python` (`Python 3.14.4`, `TensorFlow 2.22.0-rc0`, `Keras 3.16.0.dev2026110903`, `sentencepiece 0.2.3`, `pymupdf 2.2`, `fastapi 0.162.7`, `uvicorn 0.54.0`)
- **Model Architecture**: `OOADTutorGPT` — `5` blocks, `4` heads, `d_model=256`, `d_ff=1024`, `context_length=512`, `vocab_size=6000`, weight-tied embeddings, **`5,616,384` parameters**
- **Tokenizer**: `tokenizer/tokenizer.model` (`OOADTokenizer` SentencePiece BPE, `6,000` vocab, trained solely on OOAD `data/processed/train.txt`)
- **Corpus (`blaha_rumbaugh_ooad_2e`)**: `464 / 501` usable pages (`37` excluded), `1,241` section-bounded chunks, `203,232` train tokens (`416` pp.) / `26,085` val tokens (`48` pp., `3` held-out chapters)
- **Pretraining Checkpoint**: `checkpoints/pretrain/best/model.weights.h5` (`val_loss = 6.2331` at step `400`, `1,638,400` tokens processed, `401.55 MiB` peak VRAM) + resumable TF checkpoint in `checkpoints/pretrain/resumable/`
- **SFT Dataset Status**: Disabled (`0` verified OOAD Q&A examples in `data/training/qa_verified.jsonl`; legacy crypto drafts removed)
- **Retrieval & CLI**: `TfidfCourseRetriever` (`12/12` Hit@1 & Hit@3 on OOAD benchmark) + `scripts/chat.py` CLI operational
- **Local n8n HTTP API**: `src/api/app.py` (`GET /health`, `POST /chat` with `X-API-Key` verified against `OOAD_TUTOR_API_KEY`) on `0.0.0.0:8000` (`http://host.docker.internal:8000`)
