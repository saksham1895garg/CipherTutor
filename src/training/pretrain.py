"""Pretraining pipeline with synthetic GPU benchmark, gradient accumulation, and resumable checkpoints."""

import json
import random
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.data.train_tokenizer import OOADTokenizer
from src.model.language_model import build_ooad_tutor_model
from src.training.dataset import encode_text_to_windows, make_tf_dataset
from src.training.losses import WarmupCosineSchedule, masked_sparse_cross_entropy
from src.utils import configure_gpu, get_gpu_memory_info, load_config, set_global_seed


def run_synthetic_step_benchmark(cfg: dict) -> dict:
    """Measure one real forward+backward+AdamW step on synthetic (micro_batch, 512) batch."""
    set_global_seed(cfg["seed"])
    model = build_ooad_tutor_model(cfg)
    pcfg = cfg["pretraining"]
    micro_b = pcfg["micro_batch_size"]
    seq_len = pcfg["sequence_length"]
    vocab_size = cfg["model"]["vocab_size"]

    opt = tf.keras.optimizers.AdamW(learning_rate=pcfg["learning_rate"], weight_decay=pcfg["weight_decay"])
    x = tf.random.uniform((micro_b, seq_len), maxval=vocab_size, dtype=tf.int32)
    y = tf.random.uniform((micro_b, seq_len), maxval=vocab_size, dtype=tf.int32)
    m = tf.ones((micro_b, seq_len), dtype=tf.float32)

    t0 = time.time()
    with tf.GradientTape() as tape:
        logits = model(x, training=True)
        loss = masked_sparse_cross_entropy(y, logits, m)
    grads = tape.gradient(loss, model.trainable_variables)
    dense_grads = [tf.convert_to_tensor(g) for g in grads]
    clipped, gnorm = tf.clip_by_global_norm(dense_grads, pcfg["grad_clip_norm"])
    opt.apply_gradients(zip(clipped, model.trainable_variables))
    loss_val = float(loss.numpy())
    elapsed = time.time() - t0
    mem = get_gpu_memory_info()

    bench = {
        "micro_batch_size": micro_b,
        "sequence_length": seq_len,
        "loss": loss_val,
        "grad_norm": float(gnorm.numpy()),
        "step_time_seconds": round(elapsed, 3),
        "gpu_memory": mem,
    }
    Path("logs").mkdir(exist_ok=True)
    Path("logs/synthetic_step_benchmark.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    return bench


def evaluate_model(model, val_ds, max_batches: int = 10) -> float:
    """Compute average masked cross-entropy loss on validation batches."""
    losses = []
    for step_idx, (xb, yb, mb) in enumerate(val_ds):
        if step_idx >= max_batches:
            break
        logits = model(xb, training=False)
        loss = masked_sparse_cross_entropy(yb, logits, mb)
        losses.append(float(loss.numpy()))
    return float(np.mean(losses)) if losses else float("nan")


def save_checkpoint(model, optimizer, ckpt_dir: Path, metadata: dict) -> None:
    """Save weights-only snapshot (.weights.h5) and metadata JSON for inference/best tracking."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(ckpt_dir / "model.weights.h5"))
    (ckpt_dir / "checkpoint_meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def save_resumable_checkpoint(
    model,
    optimizer,
    global_step: tf.Variable,
    tokens_processed: tf.Variable,
    lr_schedule: WarmupCosineSchedule,
    seed: int,
    best_val_loss: float,
    ckpt_dir: Path,
) -> str:
    """Save full resumable TensorFlow checkpoint (model + optimizer + step + schedule/RNG state)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Ensure optimizer variables are built before saving
    if not optimizer.built:
        optimizer.build(model.trainable_variables)

    ckpt = tf.train.Checkpoint(
        model=model,
        optimizer=optimizer,
        global_step=global_step,
        tokens_processed=tokens_processed,
    )
    manager = tf.train.CheckpointManager(ckpt, str(ckpt_dir), max_to_keep=2)
    saved_prefix = manager.save()

    state = {
        "global_step": int(global_step.numpy()),
        "optimizer_iterations": int(optimizer.iterations.numpy()),
        "tokens_processed": int(tokens_processed.numpy()),
        "best_val_loss": float(best_val_loss),
        "seed": int(seed),
        "lr_schedule_config": lr_schedule.get_config(),
        "python_rng_state": repr(random.getstate()),
        "latest_tf_checkpoint": saved_prefix,
    }
    (ckpt_dir / "resumable_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    return saved_prefix


def restore_resumable_checkpoint(
    model,
    optimizer,
    global_step: tf.Variable,
    tokens_processed: tf.Variable,
    ckpt_dir: Path,
) -> dict:
    """Restore full training state (model weights, optimizer moments/iterations, global_step)."""
    if not optimizer.built:
        optimizer.build(model.trainable_variables)

    ckpt = tf.train.Checkpoint(
        model=model,
        optimizer=optimizer,
        global_step=global_step,
        tokens_processed=tokens_processed,
    )
    latest = tf.train.latest_checkpoint(str(ckpt_dir))
    if not latest:
        raise FileNotFoundError(f"No TensorFlow resumable checkpoint found in {ckpt_dir}")

    status = ckpt.restore(latest)
    status.assert_existing_objects_matched()

    state_file = ckpt_dir / "resumable_state.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
    return state


def run_pretraining(
    config_path: str | Path = "configs/project_config.json",
    max_steps_override: int | None = None,
    resume_dir: str | Path | None = None,
    resumable_out_dir: str | Path = "checkpoints/pretrain/resumable",
    save_best_latest: bool = True,
) -> dict:
    """Run causal next-token pretraining up to max_steps optimizer updates, with optional resume."""
    configure_gpu()
    cfg = load_config(config_path)
    set_global_seed(cfg["seed"])

    pcfg = cfg["pretraining"]
    max_steps = max_steps_override or pcfg["max_steps"]
    micro_b = pcfg["micro_batch_size"]
    accum_steps = pcfg["gradient_accumulation_steps"]
    seq_len = pcfg["sequence_length"]

    tokenizer = OOADTokenizer("tokenizer/tokenizer.model")
    tr_x, tr_y, tr_m = encode_text_to_windows("data/processed/train.txt", tokenizer, seq_len=seq_len)
    va_x, va_y, va_m = encode_text_to_windows("data/processed/val.txt", tokenizer, seq_len=seq_len)

    train_ds = make_tf_dataset(tr_x, tr_y, tr_m, batch_size=micro_b, shuffle=True, seed=cfg["seed"]).repeat()
    val_ds = make_tf_dataset(va_x, va_y, va_m, batch_size=micro_b, shuffle=False)

    model = build_ooad_tutor_model(cfg)
    assert model.count_params() == cfg["model"]["expected_params"]

    lr_schedule = WarmupCosineSchedule(
        peak_lr=pcfg["learning_rate"],
        min_lr=pcfg["min_learning_rate"],
        warmup_steps=pcfg["warmup_steps"],
        total_steps=max_steps,
    )
    optimizer = tf.keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=pcfg["weight_decay"])
    optimizer.build(model.trainable_variables)

    global_step = tf.Variable(0, dtype=tf.int64, trainable=False, name="global_step")
    tokens_var = tf.Variable(0, dtype=tf.int64, trainable=False, name="tokens_processed")

    best_val_loss = float("inf")
    start_step = 1
    if resume_dir is not None:
        restored_state = restore_resumable_checkpoint(
            model, optimizer, global_step, tokens_var, Path(resume_dir)
        )
        start_step = int(global_step.numpy()) + 1
        best_val_loss = float(restored_state.get("best_val_loss", float("inf")))
        print(
            f"[Pretrain] Resumed from step={start_step - 1}, "
            f"optimizer.iterations={int(optimizer.iterations.numpy())}, "
            f"tokens={int(tokens_var.numpy()):,}"
        )

    accum_grads = [tf.Variable(tf.zeros_like(v), trainable=False) for v in model.trainable_variables]

    @tf.function
    def forward_backward_microbatch(xb, yb, mb):
        with tf.GradientTape() as tape:
            logits = model(xb, training=True)
            loss = masked_sparse_cross_entropy(yb, logits, mb)
        grads = tape.gradient(loss, model.trainable_variables)
        for acc, g in zip(accum_grads, grads):
            if g is not None:
                acc.assign_add(tf.convert_to_tensor(g, dtype=acc.dtype))
        return loss, tf.reduce_sum(mb)

    @tf.function
    def apply_accumulated_gradients():
        scaled = [acc / tf.cast(accum_steps, acc.dtype) for acc in accum_grads]
        clipped, gnorm = tf.clip_by_global_norm(scaled, pcfg["grad_clip_norm"])
        optimizer.apply_gradients(zip(clipped, model.trainable_variables))
        for acc in accum_grads:
            acc.assign(tf.zeros_like(acc))
        return gnorm

    init_val_loss = evaluate_model(model, val_ds, max_batches=pcfg["eval_steps"])
    if best_val_loss == float("inf"):
        best_val_loss = init_val_loss

    train_iter = iter(train_ds)
    # Advance iterator deterministically if resuming
    for _ in range((start_step - 1) * accum_steps):
        next(train_iter)

    history = []
    tokens_processed = int(tokens_var.numpy())
    t_start = time.time()

    for step in range(start_step, max_steps + 1):
        t_step = time.time()
        micro_losses = []
        for _ in range(accum_steps):
            xb, yb, mb = next(train_iter)
            mloss, mtoks = forward_backward_microbatch(xb, yb, mb)
            micro_losses.append(float(mloss.numpy()))
            tokens_processed += int(mtoks.numpy())

        gnorm = float(apply_accumulated_gradients().numpy())
        global_step.assign(step)
        tokens_var.assign(tokens_processed)

        train_loss = float(np.mean(micro_losses))
        cur_lr = float(lr_schedule(step - 1).numpy())

        if not np.isfinite(train_loss) or not np.isfinite(gnorm):
            raise RuntimeError(f"Non-finite training state at step {step}: loss={train_loss}, gnorm={gnorm}")

        val_loss = None
        if step % pcfg["eval_interval"] == 0 or step == start_step or step == max_steps:
            val_loss = evaluate_model(model, val_ds, max_batches=pcfg["eval_steps"])
            if save_best_latest and val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    model,
                    optimizer,
                    Path("checkpoints/pretrain/best"),
                    {
                        "project_name": "OOAD Tutor AI",
                        "corpus": "blaha_rumbaugh_ooad_2e",
                        "step": step,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "tokens_processed": tokens_processed,
                    },
                )
            save_resumable_checkpoint(
                model,
                optimizer,
                global_step,
                tokens_var,
                lr_schedule,
                cfg["seed"],
                best_val_loss,
                Path(resumable_out_dir),
            )

        history.append(
            {
                "step": step,
                "lr": cur_lr,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5) if val_loss is not None else None,
                "grad_norm": round(gnorm, 4),
                "tokens_processed": tokens_processed,
                "step_time_s": round(time.time() - t_step, 3),
            }
        )

    total_time = time.time() - t_start
    mem_info = get_gpu_memory_info()
    if save_best_latest:
        save_checkpoint(
            model,
            optimizer,
            Path("checkpoints/pretrain/latest"),
            {
                "project_name": "OOAD Tutor AI",
                "corpus": "blaha_rumbaugh_ooad_2e",
                "step": max_steps,
                "train_loss": history[-1]["train_loss"],
                "val_loss": history[-1]["val_loss"],
                "best_val_loss": best_val_loss,
                "tokens_processed": tokens_processed,
            },
        )

    Path("logs").mkdir(exist_ok=True)
    Path("logs/pretrain_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    steps_arr = [h["step"] for h in history]
    tr_arr = [h["train_loss"] for h in history]
    val_pts = [(h["step"], h["val_loss"]) for h in history if h["val_loss"] is not None]

    plt.figure(figsize=(8, 4.5))
    plt.plot(steps_arr, tr_arr, label="Train Loss", alpha=0.85)
    if val_pts:
        plt.plot([p[0] for p in val_pts], [p[1] for p in val_pts], "o-", label="Val Loss")
    plt.xlabel("Optimizer Step")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("OOADTutorGPT Pretraining (5.62M Params — OOAD Corpus)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("logs/pretrain_loss.png", dpi=150)
    plt.close()

    summary = {
        "project_name": "OOAD Tutor AI",
        "corpus": "blaha_rumbaugh_ooad_2e",
        "model_params": int(model.count_params()),
        "train_windows": int(len(tr_x)),
        "val_windows": int(len(va_x)),
        "start_step": start_step,
        "end_step": max_steps,
        "micro_batch_size": micro_b,
        "gradient_accumulation_steps": accum_steps,
        "effective_batch_size": micro_b * accum_steps,
        "tokens_processed": tokens_processed,
        "initial_val_loss": round(init_val_loss, 5),
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "final_val_loss": history[-1]["val_loss"] if history else None,
        "best_val_loss": round(best_val_loss, 5),
        "total_time_seconds": round(total_time, 2),
        "gpu_memory": mem_info,
        "best_checkpoint": "checkpoints/pretrain/best/model.weights.h5",
        "latest_checkpoint": "checkpoints/pretrain/latest/model.weights.h5",
        "resumable_checkpoint_dir": str(resumable_out_dir),
    }
    Path("logs/pretrain_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="OOADTutorGPT Pretraining")
    parser.add_argument("--config", default="configs/project_config.json")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--resume", default=None, help="Path to resumable TF checkpoint directory")
    args = parser.parse_args()

    res = run_pretraining(
        config_path=args.config,
        max_steps_override=args.max_steps,
        resume_dir=args.resume,
    )
    print(json.dumps(res, indent=2))
