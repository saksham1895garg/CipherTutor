"""Supervised Q&A Fine-Tuning (SFT) pipeline with strict verified-only data loading."""

import json
from pathlib import Path
import numpy as np
import tensorflow as tf

from src.data.train_tokenizer import CipherTokenizer
from src.model.language_model import build_ciphertutor_model
from src.training.dataset import load_verified_sft_dataset, make_tf_dataset
from src.training.losses import masked_sparse_cross_entropy
from src.training.pretrain import evaluate_model, save_checkpoint
from src.utils import configure_gpu, load_config, set_global_seed


def run_sft(
    verified_jsonl_path: str | Path = "data/training/qa_verified.jsonl",
    init_checkpoint_path: str | Path = "checkpoints/pretrain/best/model.weights.h5",
    output_ckpt_dir: str | Path = "checkpoints/sft/latest",
    config_path: str | Path = "configs/project_config.json",
    epochs_override: int | None = None,
) -> dict:
    """Fine-tune CipherTutorGPT strictly on human-verified Q&A examples with assistant-only loss."""
    configure_gpu()
    cfg = load_config(config_path)
    set_global_seed(cfg["seed"])
    scfg = cfg["sft"]

    tokenizer = CipherTokenizer("tokenizer/tokenizer.model")
    xs, ys, ms, skipped = load_verified_sft_dataset(
        verified_jsonl_path, tokenizer, seq_len=scfg["sequence_length"]
    )

    # Split 80/20 for SFT train/eval if >= 5 verified examples, else use all for small check
    n = len(xs)
    if n >= 5:
        split = max(1, int(0.8 * n))
        tr_x, tr_y, tr_m = xs[:split], ys[:split], ms[:split]
        va_x, va_y, va_m = xs[split:], ys[split:], ms[split:]
    else:
        tr_x, tr_y, tr_m = xs, ys, ms
        va_x, va_y, va_m = xs, ys, ms

    micro_b = min(scfg["micro_batch_size"], len(tr_x))
    train_ds = make_tf_dataset(tr_x, tr_y, tr_m, batch_size=micro_b, shuffle=True, seed=cfg["seed"])
    val_ds = make_tf_dataset(va_x, va_y, va_m, batch_size=min(micro_b, len(va_x)), shuffle=False)

    model = build_ciphertutor_model(cfg)
    if init_checkpoint_path and Path(init_checkpoint_path).exists():
        model.load_weights(str(init_checkpoint_path))

    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=scfg["learning_rate"], weight_decay=cfg["pretraining"]["weight_decay"]
    )
    epochs = epochs_override or scfg["epochs"]

    history = []
    for ep in range(1, epochs + 1):
        losses = []
        for xb, yb, mb in train_ds:
            with tf.GradientTape() as tape:
                logits = model(xb, training=True)
                loss = masked_sparse_cross_entropy(yb, logits, mb)
            grads = tape.gradient(loss, model.trainable_variables)
            dense_grads = [tf.convert_to_tensor(g) for g in grads]
            clipped, _ = tf.clip_by_global_norm(dense_grads, scfg["grad_clip_norm"])
            optimizer.apply_gradients(zip(clipped, model.trainable_variables))
            losses.append(float(loss.numpy()))
        val_loss = evaluate_model(model, val_ds, max_batches=10)
        history.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_loss": val_loss})

    meta = {
        "verified_examples": int(n),
        "skipped_unverified": int(skipped),
        "epochs": epochs,
        "history": history,
    }
    save_checkpoint(model, optimizer, Path(output_ckpt_dir), meta)
    return meta


if __name__ == "__main__":
    print(json.dumps(run_sft(), indent=2))
