# CipherTutor AI — Baseline Training Report

## 1. Training Setup

- **Model**: `CipherTutorGPT` (`5,616,384` parameters, random initialization, `float32`, weight-tied embeddings)
- **Dataset**:
  - `train.txt`: `1,779` windows of `512` tokens (`912,790` total BPE tokens)
  - `val.txt`: `230` windows of `512` tokens (`118,120` total BPE tokens)
- **Optimizer & Schedule**:
  - `AdamW` (`weight_decay = 0.05`, `grad_clip_norm = 1.0`)
  - Linear warmup (`20` steps) + Cosine decay (`3e-4 -> 3e-5` over `200` optimizer updates)
  - Micro-batch size `2`, gradient accumulation `4` (effective batch size `8`, `4,096` tokens per optimizer update)

## 2. Synthetic 1-Step GPU Benchmark (`logs/synthetic_step_benchmark.json`)

- **Micro-batch**: `2 × 512` tokens (`float32`)
- **Step time**: `5.459s` (includes first-step graph/PTX JIT overhead)
- **Peak GPU memory (`tf.config.experimental.get_memory_info`)**: **`677.21 MiB`** (current `146.28 MiB`)

## 3. Baseline 200-Step Pretraining Results (`logs/pretrain_summary.json`)

| Optimizer Step | Learning Rate | Train Loss | Validation Loss | Grad Norm | Tokens Processed |
|---|---|---|---|---|---|
| `0 (init)` | — | — | `8.7408` | — | `0` |
| `1` | `1.50e-05` | `8.7485` | `8.7191` | `1.878` | `4,096` |
| `25` | `3.00e-04` | `7.6879` | `7.6833` | `1.096` | `102,400` |
| `50` | `2.83e-04` | `7.0222` | `7.1709` | `0.589` | `204,800` |
| `75` | `2.44e-04` | `6.9694` | `7.1145` | `0.487` | `307,200` |
| `100` | `1.91e-04` | `6.7752` | `7.0325` | `0.642` | `409,600` |
| `125` | `1.32e-04` | `6.8257` | `6.9081` | `0.711` | `512,000` |
| `150` | `8.00e-05` | `6.6763` | `6.8231` | `0.691` | `614,400` |
| `175` | `4.37e-05` | `6.7345` | `6.7774` | `0.722` | `716,800` |
| `200` | `3.00e-05` | `6.7038` | **`6.7455`** | `0.613` | **`819,200`** |

- **Total training time**: `63.71 seconds`
- **Actual peak GPU memory**: **`677.21 MiB`** (within `5,233 MB` TF-allocatable WSL2 GPU memory)
- **Saved artifacts**:
  - Best weights: `checkpoints/pretrain/best/model.weights.h5`
  - Latest weights: `checkpoints/pretrain/latest/model.weights.h5`
  - Loss plot: `logs/pretrain_loss.png`
  - Full step metrics: `logs/pretrain_metrics.json`

## 4. Observations & Limitations

- Validation loss decreased monotonically from `8.7408` (random uniform entropy $\approx \ln 6000 = 8.6995$) to `6.7455` (~`0.90` epoch across `912,790` training tokens) with stable gradient norms and zero NaNs.
- Because `200` updates cover less than one full pass over the training corpus, the model has learned initial token frequencies and local cryptography syntax, **not** fluent question answering. Longer pretraining (e.g., `1,500–2,500` updates) and SFT on human-verified Q&A pairs are required in GO 3 before coherent Q&A generation can be expected.
