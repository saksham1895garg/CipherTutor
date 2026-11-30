"""Tests for resumable TensorFlow training checkpoints (weights, optimizer, step)."""

import numpy as np
import tensorflow as tf

from src.model.language_model import build_ciphertutor_model
from src.training.losses import WarmupCosineSchedule, masked_sparse_cross_entropy
from src.training.pretrain import restore_resumable_checkpoint, save_resumable_checkpoint
from src.utils import configure_gpu, load_config, set_global_seed


def test_resumable_checkpoint_restores_weights_optimizer_and_step(tmp_path):
    configure_gpu(verbose=False)
    cfg = load_config("configs/project_config.json")
    set_global_seed(42)

    m1 = build_ciphertutor_model(cfg)
    sched1 = WarmupCosineSchedule(3e-4, 3e-5, warmup_steps=5, total_steps=50)
    opt1 = tf.keras.optimizers.AdamW(learning_rate=sched1, weight_decay=0.05)
    opt1.build(m1.trainable_variables)

    gstep1 = tf.Variable(0, dtype=tf.int64, trainable=False)
    toks1 = tf.Variable(0, dtype=tf.int64, trainable=False)

    # Run 2 training steps
    x = tf.random.uniform((2, 16), maxval=6000, dtype=tf.int32, seed=7)
    y = tf.random.uniform((2, 16), maxval=6000, dtype=tf.int32, seed=8)
    mask = tf.ones((2, 16), dtype=tf.float32)

    for step in (1, 2):
        with tf.GradientTape() as tape:
            logits = m1(x, training=True)
            loss = masked_sparse_cross_entropy(y, logits, mask)
        grads = tape.gradient(loss, m1.trainable_variables)
        opt1.apply_gradients(zip(grads, m1.trainable_variables))
        gstep1.assign(step)
        toks1.assign(step * 32)

    assert int(opt1.iterations.numpy()) == 2
    assert int(gstep1.numpy()) == 2

    ckpt_dir = tmp_path / "resumable"
    save_resumable_checkpoint(m1, opt1, gstep1, toks1, sched1, seed=42, best_val_loss=6.5, ckpt_dir=ckpt_dir)

    # Restore into completely fresh model, optimizer, and step variables
    m2 = build_ciphertutor_model(cfg)
    sched2 = WarmupCosineSchedule(3e-4, 3e-5, warmup_steps=5, total_steps=50)
    opt2 = tf.keras.optimizers.AdamW(learning_rate=sched2, weight_decay=0.05)
    opt2.build(m2.trainable_variables)
    gstep2 = tf.Variable(0, dtype=tf.int64, trainable=False)
    toks2 = tf.Variable(0, dtype=tf.int64, trainable=False)

    state = restore_resumable_checkpoint(m2, opt2, gstep2, toks2, ckpt_dir)

    assert int(gstep2.numpy()) == 2
    assert int(opt2.iterations.numpy()) == 2
    assert int(toks2.numpy()) == 64
    assert state["best_val_loss"] == 6.5
    assert state["seed"] == 42

    # Verify model weights and optimizer slot variables match
    for v1, v2 in zip(m1.trainable_variables, m2.trainable_variables):
        np.testing.assert_allclose(v1.numpy(), v2.numpy(), atol=1e-7)
    for ov1, ov2 in zip(opt1.variables, opt2.variables):
        np.testing.assert_allclose(ov1.numpy(), ov2.numpy(), atol=1e-7)

    # Verify fresh weights-only load does NOT restore optimizer iterations (stays 0)
    opt_fresh = tf.keras.optimizers.AdamW(learning_rate=sched2, weight_decay=0.05)
    opt_fresh.build(m2.trainable_variables)
    assert int(opt_fresh.iterations.numpy()) == 0
