"""Causal multi-head self-attention layer implemented from scratch."""

import tensorflow as tf


class CausalSelfAttention(tf.keras.layers.Layer):
    """Multi-head causal self-attention: Attention(Q, K, V) = softmax((Q K^T)/sqrt(d_k) + M) V.

    Shapes:
        inputs: (batch_size, sequence_length, d_model)
        output: (batch_size, sequence_length, d_model)
    """

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 4,
        dropout_rate: float = 0.1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout_rate = dropout_rate

        init = tf.keras.initializers.RandomNormal(stddev=0.02)
        self.q_proj = tf.keras.layers.Dense(d_model, kernel_initializer=init, name="q_proj")
        self.k_proj = tf.keras.layers.Dense(d_model, kernel_initializer=init, name="k_proj")
        self.v_proj = tf.keras.layers.Dense(d_model, kernel_initializer=init, name="v_proj")
        self.out_proj = tf.keras.layers.Dense(d_model, kernel_initializer=init, name="out_proj")

        self.attn_dropout = tf.keras.layers.Dropout(dropout_rate, name="attn_dropout")
        self.resid_dropout = tf.keras.layers.Dropout(dropout_rate, name="resid_dropout")

    def _split_heads(self, x: tf.Tensor, batch_size: tf.Tensor) -> tf.Tensor:
        # (B, T, d_model) -> (B, T, num_heads, head_dim) -> (B, num_heads, T, head_dim)
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.head_dim))
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def call(
        self,
        x: tf.Tensor,
        attention_mask: tf.Tensor | None = None,
        training: bool = False,
    ) -> tf.Tensor:
        batch_size = tf.shape(x)[0]
        seq_len = tf.shape(x)[1]

        # Linear projections: (B, T, d_model) -> (B, num_heads, T, head_dim)
        q = self._split_heads(self.q_proj(x), batch_size)
        k = self._split_heads(self.k_proj(x), batch_size)
        v = self._split_heads(self.v_proj(x), batch_size)

        # Scaled dot-product attention scores: (B, num_heads, T, T)
        scale = tf.math.sqrt(tf.cast(self.head_dim, x.dtype))
        scores = tf.matmul(q, k, transpose_b=True) / scale

        # Lower-triangular causal mask: position i can attend only to positions <= i.
        causal_mask = tf.linalg.band_part(tf.ones((seq_len, seq_len), dtype=scores.dtype), -1, 0)
        causal_bias = (1.0 - causal_mask) * tf.cast(-1e9, scores.dtype)
        scores = scores + causal_bias[tf.newaxis, tf.newaxis, :, :]

        # Optional padding key mask of shape (B, T) with 1 for real tokens, 0 for pad.
        if attention_mask is not None:
            key_mask = tf.cast(attention_mask, scores.dtype)[:, tf.newaxis, tf.newaxis, :]
            scores = scores + (1.0 - key_mask) * tf.cast(-1e9, scores.dtype)

        attn_weights = tf.nn.softmax(scores, axis=-1)
        attn_weights = self.attn_dropout(attn_weights, training=training)

        # Weighted sum of values: (B, num_heads, T, head_dim)
        context = tf.matmul(attn_weights, v)
        # Merge heads back to (B, T, d_model)
        context = tf.transpose(context, perm=[0, 2, 1, 3])
        context = tf.reshape(context, (batch_size, seq_len, self.d_model))

        out = self.out_proj(context)
        return self.resid_dropout(out, training=training)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update(
            {
                "d_model": self.d_model,
                "num_heads": self.num_heads,
                "dropout_rate": self.dropout_rate,
            }
        )
        return config
