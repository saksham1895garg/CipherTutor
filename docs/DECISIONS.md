# OOAD Tutor AI — Technical Decisions Log

1. **Complete Domain Migration to OOAD (`2026-12-01`)**:
   - The workspace `/home/saksham/CipherTutor` originally used Cryptography & Network Security textbooks by mistake. All legacy crypto checkpoints, tokenizer, corpus, and retrieval index were archived to `backups/legacy_crypto_2026-12-01/` and rebuilt cleanly from *Object-Oriented Modeling and Design with UML (2nd Edition)* by Michael Blaha and James Rumbaugh.

2. **Printed Table-of-Contents Parser (`src/data/clean_corpus.py`)**:
   - Because `Object-Oriented Modeling and Design with UML.pdf` has no embedded PDF outline (`get_toc() == []`), `parse_ooad_printed_toc()` parses `PDF pp. 6–12` using `printed_page_offset = 19` (Book p. 1 = PDF p. 20), assigning every body page its verified `chapter` and `section` so chapter-level train/val splitting never falls back to page-level splitting.

3. **Typographic Ligature & Hyphenation Normalization**:
   - PyMuPDF extracted `1,179` `ﬁ` and `153` `ﬂ` ligatures in the OOAD textbook. Normalizing ligatures to ASCII (`fi`, `fl`) improves both BPE tokenization and TF-IDF retrieval matching without altering mathematical/UML meaning.

4. **Pre-LayerNorm 5-Layer Architecture (`OOADTutorGPT`, `5,616,384` params)**:
   - Retained the verified `5`-block, `4`-head, `d_model=256`, `d_ff=1024`, `context_length=512`, `vocab_size=6000` weight-tied GPT architecture implemented with explicit `q_proj`/`k_proj`/`v_proj`/`out_proj` layers in `tf.keras`.

5. **TF-IDF + Cosine Similarity Retrieval (No BGE / ChromaDB)**:
   - Uses `scikit-learn` `TfidfVectorizer` (negation-preserving stop-word filter retaining `not`, `no`, `nor`, `without`, `except`, 2× chapter/section heading weighting, and `0.45×` exercise/selected-answer downweighting) over `1,241` OOAD chunks. No pretrained embeddings or ChromaDB are used in this repository.

6. **Strict SFT Verification Gate**:
   - Legacy crypto practice questions were removed. `src/training/sft.py` refuses to train unless `qa_verified.jsonl` contains human-verified OOAD examples (`status == "verified"`).
