"""Pre-LayerNorm Transformer decoder block and position-wise feed-forward network."""

import tensorflow as tf
from src.model.attention import CausalSelfAttention


class FeedForwardNetwork(tf.keras.layers.Layer):
    """Two-layer position-wise MLP with GELU activation: W2(GELU(W1(x))).

    Shapes:
        inputs: (batch_size, sequence_length, d_model)
        hidden: (batch_size, sequence_length, d_ff)
        output: (batch_size, sequence_length, d_model)
    """

    def __init__(
        self,
        d_model: int = 256,
        d_ff: int = 1024,
        dropout_rate: float = 0.1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.d_ff = d_ff
        self.dropout_rate = dropout_rate

        init = tf.keras.initializers.RandomNormal(stddev=0.02)
        self.fc1 = tf.keras.layers.Dense(
            d_ff, activation="gelu", kernel_initializer=init, name="ffn_fc1"
        )
        self.fc2 = tf.keras.layers.Dense(d_model, kernel_initializer=init, name="ffn_fc2")
        self.dropout = tf.keras.layers.Dropout(dropout_rate, name="ffn_dropout")

    def call(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        h = self.fc1(x)
        h = self.fc2(h)
        return self.dropout(h, training=training)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update(
            {
                "d_model": self.d_model,
                "d_ff": self.d_ff,
                "dropout_rate": self.dropout_rate,
            }
        )
        return config


class TransformerBlock(tf.keras.layers.Layer):
    """Pre-LayerNorm decoder block:
        x = x + CausalSelfAttention(LN1(x))
        x = x + FFN(LN2(x))
    """

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 4,
        d_ff: int = 1024,
        dropout_rate: float = 0.1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.dropout_rate = dropout_rate

        self.ln1 = tf.keras.layers.LayerNormalization(epsilon=1e-5, name="ln1")
        self.attn = CausalSelfAttention(
            d_model=d_model, num_heads=num_heads, dropout_rate=dropout_rate, name="causal_attn"
        )
        self.ln2 = tf.keras.layers.LayerNormalization(epsilon=1e-5, name="ln2")
        self.ffn = FeedForwardNetwork(
            d_model=d_model, d_ff=d_ff, dropout_rate=dropout_rate, name="ffn"
        )

    def call(
        self,
        x: tf.Tensor,
        attention_mask: tf.Tensor | None = None,
        training: bool = False,
    ) -> tf.Tensor:
        x = x + self.attn(self.ln1(x), attention_mask=attention_mask, training=training)
        x = x + self.ffn(self.ln2(x), training=training)
        return x

    def get_config(self) -> dict:
        config = super().get_config()
        config.update(
            {
                "d_model": self.d_model,
                "num_heads": self.num_heads,
                "d_ff": self.d_ff,
                "dropout_rate": self.dropout_rate,
            }
        )
        return config
