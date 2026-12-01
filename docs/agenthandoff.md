> [!IMPORTANT]
> **Legacy Migration Notice (2026-12-01):** This GO 1 report is preserved as an accurate historical record of the initial (misconfigured) `CipherTutor AI` Cryptography & Network Security audit. The project has since been corrected and rebuilt from scratch for **OOAD Tutor AI** (*Object-Oriented Modeling and Design with UML, 2nd Edition* — Michael Blaha & James Rumbaugh), with legacy cryptography artifacts archived in `backups/legacy_crypto_2026-12-01/`.

# CipherTutor AI — GO 1: Project Audit and Technical Preflight Handoff (Legacy Cryptography Phase)

> **Status tags used in this report:**
> - **VERIFIED**: Directly observed, executed, or measured in this session.
> - **ESTIMATED**: Calculated or approximated from verified measurements.
> - **RECOMMENDED**: Proposed technical decision for GO 2+.
> - **BLOCKED**: Could not be completed or verified due to missing source/tooling/access.

---

## 1. Project Overview and Confirmed Requirements

**VERIFIED (from project specification):**
- **Project**: CipherTutor AI — a small, educational, domain-specific decoder-only GPT-style Transformer built and trained **entirely from scratch** using TensorFlow and Keras.
- **Domain**: Cryptography and Network Security ONLY.
- **Primary Reference**: William Stallings, *Cryptography and Network Security: Principles and Practice*, 7th Edition.
- **Course Alignment**: UPES `CSEG3040` (Cryptography and Network Security) syllabus, course plan, and course materials.
- **Target Parameter Budget**: ~5–6 million parameters.
- **Strict Constraints**:
  - Random weight initialization only; custom tokenizer trained from scratch on domain corpus.
  - **No** pretrained language models, Hugging Face checkpoints, Ollama, external LLM APIs, or pretrained embedding models (including in any retrieval component).
  - Keep architecture, math, and implementation small, modular, and educational.
  - **GO 1 Scope**: Audit, inspect, test, calculate, and document only. No full model implementation, corpus preprocessing, or training performed in GO 1.

---

## 2. Workspace Structure and Existing Work

- **Project Root Path (VERIFIED)**: `/home/saksham/CipherTutor`
- **Existing Files in `/home/saksham/CipherTutor` (VERIFIED)**:
  - Initially empty (`total 8`, only `.` and `..` at `14:46`).
  - During inspection (`15:13`), `Object-Oriented Modeling and Design with UML.pdf` (`10,417,457` bytes / ~9.9 MiB) appeared in `/home/saksham/CipherTutor`. This matches `/mnt/d/College/Semester 5/OOAD/LLM/Object-Oriented Modeling and Design with UML.pdf` and is **unrelated** to Cryptography and Network Security (appears misplaced from another project, `/home/saksham/UML BOOK ASSISTANT`). It was left untouched per GO 1 rules.
  - **No** source code (`src/`), notebooks, `requirements.txt`, datasets, `PROJECT_STATE.md`, or `PROGRESS_LOG.md` currently exist in `/home/saksham/CipherTutor`.
  - Because `PROJECT_STATE.md` and `PROGRESS_LOG.md` do not already exist, they were not created/modified in GO 1.
- **Location of Domain Materials (VERIFIED)**:
  - Not currently inside `/home/saksham/CipherTutor`; located on the Windows D: mount at `/mnt/d/College/Semester 5/Crypto/`.
- **Existing Reusable Virtual Environment Outside Workspace (VERIFIED)**:
  - `/home/saksham/tf-gpu` (contains `pyvenv.cfg`, `gpu_test.py`, TensorFlow/Keras/CUDA/pypdf packages).

---

## 3. Environment and Hardware Report

| Component | Verified Value | Status |
|---|---|---|
| **OS / Kernel** | Ubuntu 26.04.1 LTS (Resolute Raccoon) on WSL2 (`Linux MoonKnight-PC 6.18.58.1-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC x86_64`) | VERIFIED |
| **CPU** | Intel(R) Core(TM) Ultra 9 275HX (24 cores / 24 vCPUs visible in WSL2) | VERIFIED |
| **System RAM** | 7.4 GiB total (~6.5 GiB available, 1.0 GiB used) + 2.0 GiB swap | VERIFIED |
| **Disk Space (`/`)** | `/dev/sdd`: 1007 GiB total, 60 GiB used, 896 GiB available (7% used) | VERIFIED |
| **System Python** | `/usr/bin/python3` — Python `3.14.4` (no TensorFlow/Keras installed globally) | VERIFIED |
| **Active ML Virtualenv** | `/home/saksham/tf-gpu/bin/python` — Python `3.14.4` (`[GCC 15.2.0]`, `include-system-site-packages = false`) | VERIFIED |
| **TensorFlow** | `2.22.0-rc0` (`is_cuda_build: True`, `is_rocm_build: False`, `is_tensorrt_build: False`) | VERIFIED |
| **Keras** | `3.16.0.dev2026110903` (`keras-nightly`, also exposed via `tf.keras`) | VERIFIED |
| **NumPy** | `2.5.4` | VERIFIED |
| **GPU Hardware** | `NVIDIA GeForce RTX 5060 Laptop GPU` (Blackwell architecture, compute capability `12.0a` / `sm_120`), 8,151 MiB total VRAM (`773 MiB` used by Windows host; TF reports `5233 MB` allocatable in WSL2) | VERIFIED |
| **NVIDIA Driver / WSL** | `nvidia-smi` 595.58.04, Windows Driver `596.21`, Driver CUDA `13.2`; `/usr/lib/wsl/lib/libcuda.so.1` present | VERIFIED |
| **Host `nvcc` / `/usr/local/cuda`** | Not installed in WSL2 (`nvcc: command not found`, no `/usr/local/cuda*`). Note: Windows `PATH` leaks `CUDA/v13.5/bin` into WSL `PATH`, unused by Linux binaries. | VERIFIED |
| **Runtime CUDA/cuDNN Libs (pip)** | Loaded at runtime from `/home/saksham/tf-gpu/lib/python3.14/site-packages/nvidia/`: `libcudart.so.12` (`nvidia-cuda-runtime-cu12 12.9.79`), `libcublas.so.12` / `libcublasLt.so.12` (`nvidia-cublas-cu12 12.9.3.13`), `libcudnn.so.9` / `libcudnn_graph.so.9` (`nvidia-cudnn-cu12 9.28.1.4`). Note: both `cu12` and `cu13` pip packages coexist in `tf-gpu`, while TF 2.22.0rc0 dynamically loads the `cu12` + `cudnn 9` shared objects. | VERIFIED |
| **PDF / Text / Tokenizer Packages in `tf-gpu`** | `pypdf 7.1.0`, `scikit-learn 1.9.1`, `scipy 1.18.1`, `pandas 3.1.1` installed. **Missing**: `sentencepiece`, `pymupdf` (`fitz`), `pdfplumber`, `python-docx`, `python-pptx`. | VERIFIED |

---

## 4. TensorFlow / Keras / GPU Test Results

All 5 required checks (plus Transformer layer and mixed-precision checks) were executed in `/home/saksham/tf-gpu/bin/python`:

| Check | Result | Observed Details | Status |
|---|---|---|---|
| **1. TensorFlow import & GPU detection** | **PASS** | `tf.config.list_physical_devices('GPU')` -> `[PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]` (`RTX 5060 Laptop GPU`, `5233 MB`, compute capability `12.0a`). | VERIFIED |
| **2. Keras small model creation & execution** | **PASS** | `Sequential([Input(32), Dense(64, relu), Dense(10)])` forward pass on `/job:localhost/replica:0/task:0/device:GPU:0` completed in `1.59s`, `logits.shape=(16, 10)`. | VERIFIED |
| **3. Simple tensor computation on GPU** | **PASS** | `tf.matmul` on `(512, 512)` normal tensors executed on `/job:localhost/replica:0/task:0/device:GPU:0` in `1.06s` (`mean=0.0285`). | VERIFIED |
| **4. Gradients via `tf.GradientTape`** | **PASS** | Non-None gradients computed for all 4 trainable variables (`grad_norms=[1.2, 0.2728, 1.1906, 0.3118]`). | VERIFIED |
| **5. Small training step** | **PASS** | `Adam(1e-3)` + `SparseCategoricalCrossentropy(from_logits=True)` step completed in `1.33s`; `loss_before=2.6042 -> loss_after=2.5379`. | VERIFIED |
| **Bonus: Tiny Transformer & `mixed_float16` step** | **PASS** | `Embedding + MultiHeadAttention(causal) + LayerNorm + GELU FFN + AdamW` (`178,984` params) ran on GPU in `7.46s` (FP32, `loss=6.9800`) and `7.06s` (`mixed_float16`, `loss=6.9574`). | VERIFIED |

### Critical GPU Runtime Warnings & Findings (VERIFIED)
1. **Blackwell (`12.0a` / `sm_120`) PTX JIT Warning**:
   ```
   W0000 ... gpu_device.cc:2453] TensorFlow was not built with CUDA kernel binaries compatible with compute capability 12.0a. CUDA kernels will be jit-compiled from PTX, which could take 30 minutes or longer.
   ```
   - Actual JIT time observed in our tests was ~1–7 seconds for basic ops and Transformer layers, NOT 30 minutes, but **first-time kernel compilation per new op/shape incurs startup latency**, and CUDA cache (`~/.nv`) should be preserved.
2. **Default BFC Pre-Allocation OOM Without Memory Growth**:
   - Running TensorFlow **without** `tf.config.experimental.set_memory_growth(gpu, True)` triggered three `RESOURCE_EXHAUSTED: CUDA_ERROR_OUT_OF_MEMORY` errors when TF tried to pre-allocate `5.11 GiB`, `4.60 GiB`, and `4.14 GiB` upfront on WSL2 WDDM:
     ```
     E0000 ... cuda_executor.cc:1365] [0] Failed to allocate device memory of 5.11GiB (5487198208 bytes): RESOURCE_EXHAUSTED: : CUDA_ERROR_OUT_OF_MEMORY: out of memory
     ```
   - **With `set_memory_growth(gpu, True)`**, all GPU allocations and training steps succeeded with zero errors. **Every CipherTutor script must enable memory growth at startup.**

---

## 5. Textbook and Syllabus Inspection Results

### A. Primary Textbook (VERIFIED)
- **File**: `/mnt/d/College/Semester 5/Crypto/Books/Cryptography and Network Security- Principles and Practice-7th edition.pdf` (`12 MiB`)
- **PDF Metadata**: *Cryptography and Network Security: Principles and Practice 7th Global Edition*, Pearson Education Limited, Creator: Adobe InDesign CS6.
- **Pages / Encryption**: `815` pages, `Encrypted: False`.
- **PDF Bookmarks / Outline**: `56` top-level entries covering `Cover` (p.1), `Contents` (p.4), `Notation` (p.11), `Preface` (p.13), `About the Author` (p.19), **Chapters 1–20** across Parts 1–6 (PDF pp. 20–696), `APPENDICES` (PDF p. 697, 25 sub-entries), `References` (p. 745), `Credits` (p. 754), `Index` (p. 755).
- **Text Selectability**: `814 / 815` pages contain selectable text. Only `1` page (`PDF p. 1`, cover image) has 0 characters, and `1` page (`PDF p. 519`, `"This page intentionally left blank..."`) has <100 chars.
- **Page Number Mapping**: In sampled body pages, printed book page number = `PDF_page - 1` (e.g., PDF p. 21 = Book p. 20 `CHAPTER 1`; PDF p. 148 = Book p. 147 `5.4`; PDF p. 179 = Book p. 178 `CHAPTER 6`; PDF p. 290 = Book p. 289 `9.1`; PDF p. 355 = Book p. 354 `CHAPTER 11`; PDF p. 408 = Book p. 407 `12.7`; PDF p. 550 = Book p. 549 `17.2`).
- **Word / Character Counts (VERIFIED via `pypdf` full pass)**:
  - Entire PDF (815 pp.): `1,844,243` characters, `309,552` words.
  - Main Body (PDF pp. 20–744, Chapters 1–20 + Appendices): `1,575,316` characters, `270,860` words.

### B. UPES CSEG3040 Syllabus & Course Plan (VERIFIED)
1. **Syllabus**: `/mnt/d/College/Semester 5/Crypto/Syllabus_CSEG3040_CNS.pdf` (`4` pages, `Encrypted: False`, fully selectable text).
   - Course: `CSEG3040 Cryptography and Network Security` (L-T-P-C: 3-0-0-3, 5 Units, 45 Lecture Hours).
   - Units:
     - Unit I: Introduction to Cryptography (5 hrs)
     - Unit II: Symmetric-Key Cryptography (10 hrs)
     - Unit III: Introduction to Number Theory and Public-Key Cryptography (10 hrs)
     - Unit IV: Cryptographic Hash Functions (10 hrs)
     - Unit V: Network Security (10 hrs)
   - Lists Stallings 7th ed. (2017) & Paar/Pelzl (2014) as textbooks; Trappe/Washington (2005) & Stallings *Network Security Essentials* 6th ed. (2018) as reference books.
   - Note: Syllabus text includes minor course-template typos (`fiestal structure`, `stereography` instead of steganography) and AI-integrated bullet points at unit ends (e.g., adversarial attacks, federated learning aggregation, secure ML, AI IDS).
2. **Course Plan**: `/mnt/d/College/Semester 5/Crypto/Course Plan_B25-26-27_Cryptography and Network Security_CSEG3040.docx` (`123 KiB`, `2,858` words, readable XML). Contains unit-by-unit lecture delivery schedule mapped to CO1–CO5.

### C. Other Course Materials Found in `/mnt/d/College/Semester 5/Crypto/` (VERIFIED)
| Material | Path / Location | Pages / Slides | Extractable Text? | Notes |
|---|---|---|---|---|
| **Practice Questions (Unit 4)** | `Practice questions for Test-2 (Unit-4).pdf` | 4 pp. | **Yes** (`1,323` words) | 100 short 2-mark questions (no answer key). |
| **Practice Questions (Unit 5)** | `Teacher notes/Unit 5/Practice Questions Unit 5.pdf` | 1 p. | **Yes** (`351` words) | Long-form exam questions (no answer key). |
| **Additional Teacher PDFs (8 files)** | `Teacher notes/Additional/*.pdf` & `Additional/Files/*.pdf` | 38 pp. total | **Yes** (`9,996` words combined) | Clean Word-generated PDFs covering Secure Comm, Auth/Access Control, Network Attacks/VPN, LDAP, Classical Crypto, Traffic Confidentiality. |
| **Primality testing PDF** | `Teacher notes/Additional/Primality testing.pdf` | 5 pp. | **Mostly NO** (`2` words) | PowerPoint export where pages 2–5 are image-only (0 chars). |
| **Handwritten/Scanned Notes** | `cryptonotes.pdf` | 48 pp. | **NO** (`0` words on all 48 pp.) | Pure image/scanned PDF (`Skia/PDF m128`); requires OCR (unreliable for math). |
| **Downloads Crypto Assignment** | `/mnt/c/Users/SAKSHAM/Downloads/cryptography assignment.pdf` | 39 pp. | **NO** (0 chars on p.1 sampled) | Appears scanned/image-based student assignment. |
| **Unit 1–4 Teacher PPTX Slides** | `Unit-1.zip` (7 pptx), `Unit-2 Part-1.zip` (4 pptx), `Unit-2 Part-2.zip` (4 pptx), `Unit 3/` (4 pptx), `unit 4/` (5 pptx) | 257 slides across 24 decks | **Mostly NO** (`572` XML words total across all 24 decks) | Nearly all slides are embedded slide images/screenshots (`1–26` words per deck, except `Substitution and transposition ciphers.pptx` with `331` words and `DES.pptx` with `84` words). |
| **Student PBL Report** | `Assignment/Firewall_Rule_Simulation_Batch_27_Report.pdf` + `.ipynb` | 32 pp. | Yes | Student assignment report; not authoritative reference material. |
| **3 Secondary Reference Books** | `Books/2.understanding-cryptography-by-christof-paar-.pdf` (382 pp.), `Introduction to Cryptography with Coding Theory...` (296 pp.), `Network_Security_Essentials...` (464 pp.) | 1,142 pp. total | **Yes** (sampled 9/10, 10/10, 10/10 pages non-empty) | Listed as secondary textbooks/references in `CSEG3040` syllabus. |

---

## 6. Data Extraction Sample and Problems

### Representative Extraction Samples from Stallings 7th Edition (`pypdf 7.1.0`) (VERIFIED)

1. **Prose & Bullet Structure (PDF p. 21 / Book p. 20, Chapter 1 — Clean)**:
   ```text
   20  CHAPTER 1 / COMPUTER AND NETWORK SECURITY CONCEPTS
   Cryptographic algorithms and protocols can be grouped into four main areas:
    ■ Symmetric encryption: Used to conceal the contents of blocks or streams of
   data of any size, including messages, files, encryption keys, and passwords.
   ```
   - Headings (`20 CHAPTER 1 / ...` or `5.4 / FINITE FIELDS OF THE FORM GF(p) 147`) and printed page numbers are directly extractable, though hyphenated line wraps (`encryp-\ntion`) occur regularly.

2. **Math Symbol & Font-Encoding Corruption (PDF p. 355 / Book p. 354, Chapter 11 — Problematic)**:
   ```text
   Often, b 7 n; hence the term  compression.
   CV0 = IV = initial n@bit value
   CVi = f(CVi- 1, Yi - 1) 1 … i … L
   where the input to the hash function is a message M consisting of the blocks
   Y0, Y1, c , YL - 1.
   ```
   - **Observed corruptions**: `>` extracted as `7` (`b > n` → `b 7 n`); math hyphen `-` extracted as `@` (`n-bit` → `n@bit`); `≤` extracted as `…` (`1 ≤ i ≤ L` → `1 … i … L`); centered ellipsis `\cdots` extracted as `c`; superscripts/subscripts flattened (`CVi- 1`, `0128` for $0^{128}$ on PDF p. 408).
   - On PDF p. 408 (Book p. 407, GCM), concatenation `||` extracted as `}` (`J0 = IV } 031 } 1`) and `-` / `mod` symbol corrupted (`s = 128 <len(IV)`).
   - On PDF p. 290 (Book p. 289, RSA), circumflex hat $\hat{X}$ extracted as `Xn` (`PR̂_b` → `PRnb`).

3. **Diagram & Matrix Extraction Fragmentation (PDF p. 179 & p. 183 / Book pp. 178 & 182, Chapter 6 AES — Problematic)**:
   - Figure 6.3 extracts box labels interleaved out of reading order (`Round 1Round 9Round 10`, `Add round key\n,\n,\n,`).
   - Figure 6.6 extracts matrix rows as long runs of blank lines and vertical columns of individual bit labels (`b0\nb1\n...`), and merges diagram annotation `S` inline into a 4×4 hex state matrix (`5C 33 98 B0 S 4A C3 46 E7`).

### Summary of Extraction Issues to Address in GO 2
- Running headers/footers and page numbers must be parsed/stripped from model pretraining text (while preserving chapter/section/page metadata for retrieval chunks!).
- Hyphenated line breaks (`algori-\nthm`) must be rejoined carefully.
- Custom symbol-font mappings (`7`→`>`, `@`→`-`, `}`→`||`, `…`→`≤`, `c`→`...` in math contexts) should be inspected with `pymupdf` (`fitz`) in GO 2 to see if `ToUnicode` / font tables handle them cleaner than `pypdf`, or repaired/normalized via targeted regexes.
- Diagram-heavy / equation-matrix pages with sparse fragmented tokens should be filtered or cleaned.
- `cryptonotes.pdf` (48 pp.) and image-only `.pptx` decks (24 files) should be **excluded** from the primary text corpus (OCR would introduce high math-symbol noise).

---

## 7. Proposed Model Architecture and Exact Parameter Count

Evaluating the proposed starting architecture:
- Decoder blocks $L = 4$, attention heads $h = 4$ ($d_k = d_{\text{model}} / h = 64$), $d_{\text{model}} = 256$, $d_{\text{ff}} = 1024$ (2-layer GELU MLP: $d_{\text{model}} \to d_{\text{ff}} \to d_{\text{model}}$), context length $T = 512$, vocabulary size $V = 8{,}000$, Pre-LayerNorm GPT-2 style.

### Exact Component-by-Component Parameter Breakdown (VERIFIED via Python calculation)

| Component | Formula (with biases) | Exact Parameters | % of Tied Model |
|---|---|---|---|
| **Token Embeddings** ($W_e$) | $V \times d_{\text{model}} = 8{,}000 \times 256$ | **2,048,000** | 38.36% |
| **Learned Positional Embeddings** ($W_p$) | $T \times d_{\text{model}} = 512 \times 256$ | **131,072** | 2.46% |
| **Per Block — LayerNorm 1** | $2 \times d_{\text{model}} = 512$ | 512 | — |
| **Per Block — Q, K, V + Output Projections** | $4 \times (d_{\text{model}}^2 + d_{\text{model}}) = 4 \times (65{,}536 + 256)$ | 263,168 | — |
| **Per Block — LayerNorm 2** | $2 \times d_{\text{model}} = 512$ | 512 | — |
| **Per Block — FFN** ($256 \to 1024 \to 256$) | $(256 \times 1024 + 1024) + (1024 \times 256 + 256)$ | 525,568 | — |
| **All 4 Decoder Blocks** ($4 \times 789{,}760$) | $4 \times (512 + 263{,}168 + 512 + 525{,}568)$ | **3,159,040** | 59.17% |
| **Final LayerNorm** | $2 \times d_{\text{model}}$ | **512** | 0.01% |
| **Residual Connections & Causal Mask** | Non-parametric additions / upper-triangular mask | **0** | 0.00% |
| **Output Projection (LM Head)** — *Tied* | Reuses $W_e^\top$ (no extra bias) | **0** | 0.00% |
| **Output Projection (LM Head)** — *Untied* | $d_{\text{model}} \times V + V = 2{,}048{,}000 + 8{,}000$ | *2,056,000* | — |
| **TOTAL (Tied, with biases)** | $2{,}048{,}000 + 131{,}072 + 3{,}159{,}040 + 512$ | **5,338,624 (~5.34M)** | **100.00%** |
| **TOTAL (Tied, no biases)** | `use_bias=False` in Linear & LN | **5,327,104 (~5.33M)** | — |
| **TOTAL (Untied, with biases)** | Adds $2{,}056{,}000$ LM head params | **7,394,624 (~7.39M)** | *Over budget* |

### Feasibility Verdict (ESTIMATED / VERIFIED)
- **Weight tying is mandatory** to hit the 5–6M target at $V=8{,}000, d_{\text{model}}=256, L=4$: untied is `7.39M` (exceeds 6M), whereas **weight-tied is `5,338,624` (`5.34M`)**, squarely inside the 5–6M range.
- Alternative variants tested:
  - $L=4, d=256, d_{\text{ff}}=1024, V=6{,}000, \text{tied}$: `4,826,624` (~4.83M) — slightly below 5M, or $L=5, V=6{,}000, \text{tied}$: `5,616,384` (~5.62M) — deeper Transformer capacity (`3.95M` in blocks vs `1.54M` in embeddings!).

---

## 8. Training Memory and Configuration Estimates

On the RTX 5060 Laptop GPU (`5,233 MB` TensorFlow-allocatable VRAM under WSL2 with `set_memory_growth(True)`):

- **Static Training State (Weights + Gradients + AdamW $m, v$) (ESTIMATED)**:
  - Model weights alone (FP32): `5,338,624 × 4 B = 20.37 MiB`
  - **FP32 static state** (16 B/param: weights + grads + AdamW $m, v$): **`81.46 MiB`** (`85.42 MB`)
  - **Mixed-FP16 static state** (~18 B/param: FP32 master + FP16 copy + grads + AdamW $m, v$): **`91.64 MiB`** (`96.10 MB`)
- **Total Estimated GPU Memory (Static + Activations + Output Logits/Cross-Entropy Buffers) (ESTIMATED)**:
  - Formula per block activation elements $\approx B \cdot (9 T d + 3 h T^2 + 2 T d_{\text{ff}})$, plus $2 B T V$ in FP32 for logits & softmax/loss:

| Batch Size ($B$) | Seq Len ($T$) | Tokens / Step | Est. FP32 Total VRAM | Est. Mixed-FP16 Total VRAM | Fits 5,233 MB Limit? |
|---|---|---|---|---|---|
| `4` | `512` | `2,048` | **534.5 MiB** | **380.6 MiB** | Yes (huge headroom) |
| `8` | `512` | `4,096` | **987.5 MiB** | **669.6 MiB** | Yes (comfortable) |
| `16` | `512` | `8,192` | **1,893.5 MiB** | **1,247.6 MiB** | Yes (~3 GiB headroom) |
| `32` | `512` | `16,384` | **3,705.5 MiB** | **2,403.6 MiB** | Tight in FP32 once TF/cuDNN workspace (~0.4–0.8 GiB) is added |

- **Recommended Training Configuration (RECOMMENDED)**:
  - **Micro-batch size**: `8` (or `16` if workspace stays under ~2.5 GiB).
  - **Gradient accumulation**: `2` to `4` steps (effective batch size `16`–`32`, i.e., `8,192`–`16,384` tokens/update).
  - **Sequence length**: `512` during pretraining (`256`–`512` during SFT, with padding/loss-masking on prompt tokens).
  - **Precision**: **`float32`** initially (total VRAM ~`988 MiB` at $B=8$ is well under `5,233 MB`, avoids FP16 underflow/loss-scaling complexity in custom Keras loops). Can switch to `mixed_float16` if speed or `B=32` is desired.

---

## 9. Dataset Size and Training Feasibility

### Corpus Size Measurements & Estimates
| Source Group | Extractable Words | Estimated BPE Tokens (~1.35 tok/word) | Status |
|---|---|---|---|
| **Stallings 7e — Main Body (Ch 1–20 + Appendices)** | `270,860` | `~365,000` | VERIFIED words / ESTIMATED tokens |
| **Stallings 7e — Entire PDF (incl. TOC, Refs, Index)** | `309,552` | `~418,000` | VERIFIED words / ESTIMATED tokens |
| **UPES `CSEG3040` Text Notes & Question Prompts** (`Additional/*.pdf` + Practice Qs + Course Plan) | `~14,500` | `~20,000` | VERIFIED words / ESTIMATED tokens |
| **Primary Corpus Total (Stallings 7e Body + UPES Text Notes)** | **`~285,360`** | **`~385,000`** | ESTIMATED |
| **Optional Secondary Reference Books (`Books/` — Paar, Trappe & Washington, Stallings NSE 6e)** | `~450,000–650,000` *(extrapolated from 10-page samples)* | `~600,000–880,000` | ESTIMATED |

### Honest Feasibility Assessment (ESTIMATED)
1. **Token-to-Parameter Ratio & Overfitting Risk**:
   - On the primary corpus alone (`~385K` tokens) with a `5.34M` parameter model, the data-to-parameter ratio is **~0.07 tokens per parameter** (compared to Chinchilla compute-optimal ~20 tokens/param, which would require >100M tokens).
   - **High risk of memorization and overfitting**: Training for many epochs on ~385K tokens will cause the model to memorize textbook phrasing and fail to generalize on unseen phrasing unless strongly regularized (dropout `0.15–0.2`, AdamW weight decay `0.05–0.1`, chapter/section-held-out validation early stopping).
   - Including the 3 supplementary books already listed in the `CSEG3040` syllabus (Paar & Pelzl, Trappe & Washington, Stallings *Network Security Essentials* 6e) roughly triples the clean in-domain pretraining text to **~1.0–1.2M tokens** while remaining 100% compliant with the domain and course syllabus!
2. **Suitability as an Educational Experiment vs. Chatbot**:
   - **Sufficient and ideal for an educational project**: Demonstrates end-to-end BPE tokenization, causal self-attention, pretraining loss/perplexity reduction, domain-specific text completion, and supervised Q&A fine-tuning from scratch on a single laptop GPU.
   - **Insufficient for a reliable standalone conversational chatbot**: A 5.34M-parameter LM trained on 0.4M–1.2M tokens will hallucinate definitions, formulas, and page numbers when asked open-ended questions without grounding.
3. **Need for Verified Q&A Supervised Data**:
   - The existing `Practice questions for Test-2 (Unit-4).pdf` (100 questions) and `Practice Questions Unit 5.pdf` contain **questions only, without answers**.
   - **Verified Q&A pairs (e.g., 300–1,000 concise, textbook-grounded Q&A examples)** will definitely be needed in GO 4/5 for supervised fine-tuning (SFT) so the model learns a Question → Answer response format instead of only textbook prose continuation.

---

## 10. Identified Risks, Errors, and Blockers

1. **Unrelated PDF in Workspace (Action Needed)**: `Object-Oriented Modeling and Design with UML.pdf` is in `/home/saksham/CipherTutor`. Must be removed or ignored so it never enters the CipherTutor corpus.
2. **Domain Materials Outside Workspace**: All textbook and `CSEG3040` files live in `/mnt/d/College/Semester 5/Crypto/`. Either symlink/copy clean copies into `CipherTutor/data/raw/` or reference via a single config path in GO 2.
3. **TF Memory Growth Requirement (Observed Error)**: Without `set_memory_growth(gpu, True)`, TF logs `CUDA_ERROR_OUT_OF_MEMORY` trying to allocate `5.11 GiB` upfront in WSL2.
4. **Blackwell (`sm_120`) PTX JIT Warning**: TF `2.22.0-rc0` + `keras-nightly` are pre-release builds on Python `3.14.4` without native `sm_120` cubins. First-run kernel JIT latency occurs, and pre-release API drift is possible.
5. **Missing Dependencies in `tf-gpu`**: `sentencepiece` (needed for BPE tokenizer) and `python-docx` (optional, for course plan) are not installed in `/home/saksham/tf-gpu`.
6. **PDF Extraction Symbol Corruption**: Stallings 7e maps several math operators (`>`, `-`, `≤`, `||`, `\cdots`, hats, superscripts) to wrong ASCII characters under `pypdf`.
7. **Unusable Image-Based Course Notes**: `cryptonotes.pdf` (48 pp.), `Primality testing.pdf` (pp. 2–5), and 24 `.pptx` slide decks are mostly images with negligible extractable text.
8. **Severe Data Scarcity & Hallucination Risk**: ~385K primary tokens cannot support reliable factual recall in a 5.34M standalone generative model without grounding.

---

## 11. Recommended Architecture and Technical Decisions

### Core Architecture (RECOMMENDED)
- **Model**: Pre-LayerNorm GPT-style Decoder-only Transformer (`keras.Model` subclass with explicit custom `CausalSelfAttention`, `TransformerBlock`, `TokenAndPositionEmbedding` layers so the math is transparent).
- **Recommended Hyperparameters**:
  - Keep **Option A (baseline)**: `L = 4`, `h = 4`, `d_model = 256`, `d_ff = 1024` (GELU), `T = 512`, `V = 6,000` or `8,000` with **weight tying** (`5.34M` params at $V=8{,}000$; `4.83M` at $V=6{,}000$), **OR**
  - **Option B (recommended if deeper reasoning capacity is preferred within 5–6M)**: `L = 5`, `h = 4`, `d_model = 256`, `d_ff = 1024`, `T = 512`, `V = 6,000` with **weight tying** = **`5,616,384` params (~5.62M)** — shrinks embedding dominance from 38% to 27% and gives 5 decoder layers instead of 4.
  - Use `dropout = 0.15`, `AdamW(weight_decay=0.05)` with cosine decay + linear warmup.
- **Tokenizer**: **SentencePiece BPE** (`vocab_size = 6,000` or `8,000`, `character_coverage = 0.9995`, byte-fallback enabled) trained strictly from scratch on the cleaned cryptography corpus.
- **Training Pipeline**:
  1. **Stage 1 — Causal LM Pretraining**: Next-token prediction (cross-entropy with label smoothing `0.05` optional) on cleaned Stallings 7e + `CSEG3040` text notes (plus optionally the 3 `CSEG3040` syllabus reference books for ~1.1M tokens).
  2. **Stage 2 — Supervised Q&A Fine-Tuning (SFT)**: Format `<|user|> ... <|assistant|> ...` with loss computed **only** on assistant tokens using a curated, textbook-verified Q&A dataset (e.g., answering the 100 Unit-4 + Unit-5 practice questions + chapter review definitions).
- **Lightweight Source-Grounded Retrieval (RECOMMENDED — Essential for Accuracy)**:
  - **Zero pretrained models / zero neural embeddings**: Use **TF-IDF + BM25** (pure Python/NumPy or `scikit-learn` `TfidfVectorizer` over textbook section chunks tagged with `[Stallings 7e, Ch. X, p. Y]`).
  - **How it pairs with CipherTutor**: Retrieve top-$k$ (e.g., $k=2$–$3$) relevant textbook passages by BM25/TF-IDF, feed the top passage(s) into the 512-token context window as grounding context during SFT/inference, and always display exact source citations (`Chapter, Section, Book Page`) alongside the generated answer.
- **What Can Be Omitted (to keep scope manageable)**:
  - Omit OCR of handwritten `cryptonotes.pdf` and image-only `.pptx` slides.
  - Omit Rotary Position Embeddings (RoPE) / Grouped-Query Attention / SwiGLU unless desired later — standard learned positional embeddings + MHA + GELU FFN are far clearer educationally and match the exact parameter budget.
  - Omit web UI until core model + CLI evaluation work cleanly.

---

## 12. Required Dependency Changes (For GO 2 Approval)

Do **not** touch Python, TensorFlow, CUDA, or Keras versions (they are working on GPU). Only install missing lightweight libraries inside `/home/saksham/tf-gpu`:

| Package | Action | Reason |
|---|---|---|
| `sentencepiece` | **Install in `tf-gpu`** | Required to train the custom BPE tokenizer from scratch on the domain corpus. |
| `pymupdf` (`fitz`) | **Recommended install in `tf-gpu`** | Faster, cleaner layout/font handling (`ToUnicode` math symbol inspection) to compare against `pypdf` for cleaning Stallings 7e. |
| `python-docx` | **Optional install in `tf-gpu`** | Only if parsing `.docx` course plan programmatically (can also be parsed via stdlib `zipfile` + `xml.etree`). |

---

## 13. Exact Next Steps for GO 2

1. **Confirm Workspace & Corpus Scope with User**:
   - Move/remove the misplaced `Object-Oriented Modeling and Design with UML.pdf` from `/home/saksham/CipherTutor`.
   - Decide whether to copy/symlink `Stallings 7e`, `CSEG3040` syllabus/notes, and (optionally) the 3 syllabus reference books (`Paar`, `Trappe & Washington`, `Stallings NSE 6e`) into `CipherTutor/data/raw/`.
   - Confirm vocabulary size (`6,000` vs `8,000`) and `L=4` (`5.34M`) vs `L=5` (`5.62M`).
2. **Install `sentencepiece` (and `pymupdf`)** in `/home/saksham/tf-gpu`.
3. **Create Project Skeleton** inside `/home/saksham/CipherTutor` (`configs/`, `src/`, `data/`, `docs/`, `tests/`), including `PROJECT_STATE.md` and `PROGRESS_LOG.md`.
4. **Build & Test PDF Extraction + Cleaning Pipeline (GO 2)**:
   - Compare `pypdf` vs `pymupdf` on Stallings 7e math/table pages.
   - Strip front/back matter (`Cover`, `Index`, `Blank pages`, running headers), rejoin hyphenations, normalize corrupted math operators, and emit:
     - Clean pretraining corpus (`train.txt` / `val.txt` split by chapter/section).
     - Chunked passage index (`chunks.jsonl` with `chapter`, `section`, `book_page`, `pdf_page`) for TF-IDF/BM25 retrieval.
5. **Train & Validate Custom SentencePiece BPE Tokenizer** on the cleaned training split and verify domain term tokenization (`AES`, `SubBytes`, `GF(2^8)`, `Diffie-Hellman`, `SHA-256`, `HMAC`, `X.509`).

---

## 14. Commands and Test Outputs to Reproduce Checks

### A. Workspace & Hardware Checks
```bash
ls -la /home/saksham/CipherTutor
uname -a && free -h && df -h /home/saksham/CipherTutor
/usr/lib/wsl/lib/nvidia-smi
```
Observed highlights:
- `Linux MoonKnight-PC 6.18.58.1-microsoft-standard-WSL2 ... Ubuntu 26.04.1 LTS`
- `Mem: 7.4Gi total, 6.5Gi available` | Disk `/` `896G` avail
- `NVIDIA GeForce RTX 5060 Laptop GPU`, `8151MiB` total (`773MiB` used), Driver `596.21`, CUDA `13.2`

### B. TensorFlow / Keras / GPU Verification
```bash
/home/saksham/tf-gpu/bin/python -c "
import time, tensorflow as tf, keras, numpy as np
print('Python:', __import__('sys').version.split()[0], 'NumPy:', np.__version__, 'TF:', tf.__version__, 'Keras:', keras.__version__)
gpus = tf.config.list_physical_devices('GPU')
print('GPUs:', gpus)
for g in gpus: tf.config.experimental.set_memory_growth(g, True)
with tf.device('/GPU:0'):
    c = tf.matmul(tf.random.normal((512,512)), tf.random.normal((512,512)))
print('Matmul device:', c.device)
m = keras.Sequential([keras.layers.Input(shape=(32,)), keras.layers.Dense(64, activation='relu'), keras.layers.Dense(10)])
x, y = tf.random.normal((16,32)), tf.random.uniform((16,), maxval=10, dtype=tf.int32)
opt, loss_fn = keras.optimizers.Adam(1e-3), keras.losses.SparseCategoricalCrossentropy(from_logits=True)
with tf.GradientTape() as tape:
    loss = loss_fn(y, m(x, training=True))
grads = tape.gradient(loss, m.trainable_variables)
opt.apply_gradients(zip(grads, m.trainable_variables))
print('Step OK, loss:', float(loss))
"
```
Observed outputs:
- `Python: 3.14.4`, `NumPy: 2.5.4`, `TF: 2.22.0-rc0`, `Keras: 3.16.0.dev2026110903`
- `PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')` (`5233 MB`, compute capability `12.0a`)
- `Matmul done in 1.06s on /job:localhost/replica:0/task:0/device:GPU:0`
- `Keras forward pass done in 1.59s ... device=/job:localhost/replica:0/task:0/device:GPU:0`
- `Train step done in 1.33s | loss_before=2.6042 -> loss_after=2.5379`
- `Tiny Transformer step OK in 7.46s | params=178984` / `Mixed fp16 step OK in 7.06s`

### C. Textbook & Corpus Inspection
```bash
/home/saksham/tf-gpu/bin/python -c "
import pypdf
r = pypdf.PdfReader('/mnt/d/College/Semester 5/Crypto/Books/Cryptography and Network Security- Principles and Practice-7th edition.pdf')
print('Pages:', len(r.pages), 'Encrypted:', r.is_encrypted)
words = sum(len((p.extract_text() or '').split()) for p in r.pages)
body_words = sum(len((r.pages[i].extract_text() or '').split()) for i in range(19, 744))
print('Total words:', words, 'Body words (p.20-744):', body_words)
"
```
Observed output:
- `Pages: 815`, `Encrypted: False`, `Total words: 309,552`, `Body words (p.20-744): 270,860`.
