# OOAD Tutor AI — Baseline Training Report

## 1. Training Setup & Schedule Rationale

- **Model**: `OOADTutorGPT` (`5,616,384` parameters, completely fresh random initialization, `float32`, weight-tied embeddings)
- **Corpus**: *Object-Oriented Modeling and Design with UML (2nd Edition)* — Michael Blaha & James Rumbaugh (`blaha_rumbaugh_ooad_2e`)
  - `train.txt`: `396` windows of `512` tokens (`203,232` total BPE tokens across `27` chapter/part/appendix groups)
  - `val.txt`: `50` windows of `512` tokens (`26,085` total BPE tokens across `3` held-out chapters)
- **Schedule Calculation**:
  - At `effective_batch_size = 8` (`micro_batch_size = 2`, `gradient_accumulation_steps = 4`, `4,096` tokens/step), `1` full pass over `203,232` training tokens requires `~49.6` optimizer updates.
  - Because this corpus is `4.49×` smaller than the archived legacy crypto corpus (`912,790` tokens), we scheduled `400` optimizer updates (`1,638,400` tokens ≈ `8.06` epochs) with `warmup_steps = 40` and cosine decay (`3e-4 -> 3e-5`), `AdamW` (`weight_decay = 0.05`, `grad_clip_norm = 1.0`), evaluating validation every `25` steps and saving `best` strictly when `val_loss` improves.

## 2. Pretraining Results (`logs/pretrain_summary.json`)

| Optimizer Step | Learning Rate | Train Loss | Validation Loss | Grad Norm | Tokens Processed |
|---|---|---|---|---|---|
| `0 (init)` | — | — | `8.7590` | — | `0` |
| `1` | `7.50e-06` | `8.7696` | `8.7522` | `2.480` | `4,096` |
| `25` | `1.88e-04` | `7.9649` | `8.1649` | `1.343` | `102,400` |
| `50` | `3.00e-04` | `7.0493` | `7.4851` | `0.936` | `204,800` |
| `100` | `2.82e-04` | `6.4652` | `7.1854` | `0.785` | `409,600` |
| `150` | `2.43e-04` | `6.1823` | `6.7257` | `0.898` | `614,400` |
| `200` | `1.90e-04` | `5.7659` | `6.5194` | `0.800` | `819,200` |
| `250` | `1.31e-04` | `5.6168` | `6.3862` | `0.875` | `1,024,000` |
| `300` | `7.91e-05` | `5.8662` | `6.2771` | `0.785` | `1,228,800` |
| `350` | `4.32e-05` | `5.8037` | `6.2570` | `0.860` | `1,433,600` |
| `400` | `3.00e-05` | `5.4920` | **`6.2331`** | `0.775` | **`1,638,400`** |

- **Total training time**: `125.90 seconds` on `NVIDIA GeForce RTX 5060 Laptop GPU`
- **Actual peak GPU memory**: **`401.55 MiB`** (`current = 78.63 MiB`)
- **Saved artifacts**:
  - Best weights: `checkpoints/pretrain/best/model.weights.h5`
  - Latest weights: `checkpoints/pretrain/latest/model.weights.h5`
  - Resumable TF checkpoint: `checkpoints/pretrain/resumable/` (`ckpt-1`, `resumable_state.json`)
  - Loss plot: `logs/pretrain_loss.png`
  - Step metrics: `logs/pretrain_metrics.json`

## 3. Observations & Limitations

- Validation loss improved steadily across all `400` updates (`8.7590 -> 6.2331`), confirming stable learning on the OOAD textbook corpus with zero NaNs or divergence.
- Current model status remains **`pretrained_only_no_sft`** (experimental). Because `0` human-verified OOAD Q&A pairs exist (`data/training/qa_verified.jsonl` is empty), supervised fine-tuning has not been executed and generated text may still be incoherent.
