"""Token and learned positional embedding layer for CipherTutorGPT."""

import tensorflow as tf


class TokenAndPositionEmbedding(tf.keras.layers.Layer):
    """Maps token IDs into d_model vectors and adds learned positional embeddings.

    Shapes:
        input_ids: (batch_size, sequence_length) of integer token IDs
        output:    (batch_size, sequence_length, d_model)
    """

    def __init__(
        self,
        vocab_size: int = 6000,
        context_length: int = 512,
        d_model: int = 256,
        dropout_rate: float = 0.1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.dropout_rate = dropout_rate

        # Token embedding matrix E of shape (vocab_size, d_model).
        # Also reused (transposed) by the language model head for weight tying.
        self.token_emb = tf.keras.layers.Embedding(
            input_dim=vocab_size,
            output_dim=d_model,
            embeddings_initializer=tf.keras.initializers.RandomNormal(stddev=0.02),
            name="token_embedding",
        )
        # Learned positional embedding matrix P of shape (context_length, d_model).
        self.pos_emb = tf.keras.layers.Embedding(
            input_dim=context_length,
            output_dim=d_model,
            embeddings_initializer=tf.keras.initializers.RandomNormal(stddev=0.02),
            name="position_embedding",
        )
        self.dropout = tf.keras.layers.Dropout(dropout_rate, name="emb_dropout")

    def call(self, input_ids: tf.Tensor, training: bool = False) -> tf.Tensor:
        seq_len = tf.shape(input_ids)[1]
        tf.debugging.assert_less_equal(
            seq_len,
            self.context_length,
            message="Input sequence length exceeds model context_length.",
        )

        # Token embeddings: (B, T, d_model)
        tok = self.token_emb(input_ids)
        # Position indices [0, 1, ..., T-1]: (1, T) -> (1, T, d_model)
        positions = tf.range(start=0, limit=seq_len, delta=1)
        pos = self.pos_emb(positions)[tf.newaxis, :, :]
        return self.dropout(tok + pos, training=training)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update(
            {
                "vocab_size": self.vocab_size,
                "context_length": self.context_length,
                "d_model": self.d_model,
                "dropout_rate": self.dropout_rate,
            }
        )
        return config
