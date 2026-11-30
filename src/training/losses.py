"""Loss functions and learning rate schedule for CipherTutorGPT pretraining and SFT."""

import math
import tensorflow as tf


def masked_sparse_cross_entropy(
    targets: tf.Tensor,
    logits: tf.Tensor,
    loss_mask: tf.Tensor,
) -> tf.Tensor:
    """Compute token-level sparse cross-entropy averaged strictly over active mask=1 tokens.

    Args:
        targets: (batch_size, seq_len) int32 ground-truth token IDs
        logits:  (batch_size, seq_len, vocab_size) float32 unnormalized logits
        loss_mask: (batch_size, seq_len) float32/int32/bool mask (1 for included tokens, 0 for ignored)
    """
    per_token_loss = tf.keras.losses.sparse_categorical_crossentropy(
        targets, logits, from_logits=True
    )
    mask = tf.cast(loss_mask, per_token_loss.dtype)
    total_loss = tf.reduce_sum(per_token_loss * mask)
    denom = tf.maximum(tf.reduce_sum(mask), tf.cast(1.0, per_token_loss.dtype))
    return total_loss / denom


class WarmupCosineSchedule(tf.keras.optimizers.schedules.LearningRateSchedule):
    """Linear warmup followed by cosine decay down to min_lr."""

    def __init__(self, peak_lr: float, min_lr: float, warmup_steps: int, total_steps: int):
        super().__init__()
        self.peak_lr = float(peak_lr)
        self.min_lr = float(min_lr)
        self.warmup_steps = max(1, int(warmup_steps))
        self.total_steps = max(self.warmup_steps + 1, int(total_steps))

    def __call__(self, step: tf.Tensor) -> tf.Tensor:
        step_f = tf.cast(step, tf.float32)
        warmup_f = tf.cast(self.warmup_steps, tf.float32)
        total_f = tf.cast(self.total_steps, tf.float32)

        warmup_lr = self.peak_lr * ((step_f + 1.0) / warmup_f)
        progress = tf.clip_by_value((step_f - warmup_f) / tf.maximum(total_f - warmup_f, 1.0), 0.0, 1.0)
        cosine_lr = self.min_lr + 0.5 * (self.peak_lr - self.min_lr) * (
            1.0 + tf.math.cos(tf.constant(math.pi, dtype=tf.float32) * progress)
        )
        return tf.where(step_f < warmup_f, warmup_lr, cosine_lr)

    def get_config(self) -> dict:
        return {
            "peak_lr": self.peak_lr,
            "min_lr": self.min_lr,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
        }
