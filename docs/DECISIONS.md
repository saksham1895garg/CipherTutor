# CipherTutor AI — Technical Decisions Log

1. **Pre-LayerNorm 5-Layer Architecture (`5,616,384` params)**:
   - Chosen over 4 layers at `V=8000` (`5.34M`) because shrinking the vocabulary from `8,000` to `6,000` frees ~512K parameters from embeddings and allocates them to a 5th Transformer decoder block (`3.95M` in Transformer blocks vs. `1.54M` in token embeddings).
   - Weight tying is mandatory; untied output weights would add `1,536,000`+ parameters and exceed the 5–6M target.

2. **Explicit `q_proj/k_proj/v_proj/out_proj` Layers in `CausalSelfAttention`**:
   - Implemented directly with `tf.keras.layers.Dense` rather than wrapping `tf.keras.layers.MultiHeadAttention`, making scaled dot-product attention, head splitting, and causal masking transparent for a student learner while yielding exact `263,168` parameters per attention block.

3. **PyMuPDF (`pymupdf`) as Primary PDF Extractor**:
   - Compared against `pypdf 7.1.0` on Stallings pages `21`, `355`, `408`, `179`, `183`. Both produce the same font `ToUnicode` CMap artifacts (`b 7 n`, `n@bit`, `IV }031 }1`), while `PyMuPDF` runs ~10× faster and provides cleaner equation line spacing and TOC outline mapping.

4. **Context-Aware Cleaning Only (No Blind Global Character Replacements)**:
   - Global replacements like `7 -> >` or `@ -> -` would corrupt numbers and emails/identifiers. Only unambiguous rules (`@bit -> -bit`, bounded `1 … i … L -> 1 <= i <= L`, lowercase line-wrap hyphenation) are applied and logged to `cleaning_audit.jsonl`.
   - High-OCR-noise pages in Trappe & Washington (65/296 pages), image-only `cryptonotes.pdf`, image-only `.pptx` slide decks, and the unrelated `Object-Oriented Modeling and Design with UML.pdf` are strictly excluded.

5. **TF-IDF + Cosine Similarity (Zero Pretrained Embeddings)**:
   - Implemented with `scikit-learn` `TfidfVectorizer` (1–2 ngrams) weighted by source priority (`primary_textbook=1.25`, `course_*=1.15`, `supplementary_book=0.85–0.90`). Explicitly labeled TF-IDF rather than BM25.

6. **Strict SFT Verification Gate**:
   - Auto-generated draft answers from Unit 4 and Unit 5 practice questions are saved with `status="needs_review"` (or `"blocked"`). The SFT training loader strictly refuses to train unless `status == "verified"`.
