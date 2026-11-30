"""CipherTutorGPT: Pre-LayerNorm decoder-only Transformer with weight-tied output head."""

import tensorflow as tf
from src.model.embeddings import TokenAndPositionEmbedding
from src.model.transformer_block import TransformerBlock


class CipherTutorGPT(tf.keras.Model):
    """GPT-style decoder-only Transformer language model built from scratch in TensorFlow/Keras.

    Default verified architecture (5,616,384 trainable parameters):
        - num_layers = 5
        - num_heads = 4
        - d_model = 256
        - d_ff = 1024
        - context_length = 512
        - vocab_size = 6000
        - weight-tied output projection (reuses token_emb.embeddings)
    """

    def __init__(
        self,
        vocab_size: int = 6000,
        context_length: int = 512,
        num_layers: int = 5,
        num_heads: int = 4,
        d_model: int = 256,
        d_ff: int = 1024,
        dropout_rate: float = 0.1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_model = d_model
        self.d_ff = d_ff
        self.dropout_rate = dropout_rate

        self.embedding = TokenAndPositionEmbedding(
            vocab_size=vocab_size,
            context_length=context_length,
            d_model=d_model,
            dropout_rate=dropout_rate,
            name="embeddings",
        )
        self.blocks = [
            TransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout_rate=dropout_rate,
                name=f"block_{i}",
            )
            for i in range(num_layers)
        ]
        self.final_ln = tf.keras.layers.LayerNormalization(epsilon=1e-5, name="final_ln")

    def call(
        self,
        input_ids: tf.Tensor,
        attention_mask: tf.Tensor | None = None,
        training: bool = False,
    ) -> tf.Tensor:
        if input_ids.shape.rank != 2:
            raise ValueError(f"Expected 2D input_ids (batch, seq_len), got shape {input_ids.shape}")
        static_seq_len = input_ids.shape[1]
        if static_seq_len is not None and static_seq_len > self.context_length:
            raise ValueError(
                f"Sequence length ({static_seq_len}) exceeds context_length ({self.context_length})."
            )

        # (B, T, d_model)
        x = self.embedding(input_ids, training=training)

        for block in self.blocks:
            x = block(x, attention_mask=attention_mask, training=training)

        x = self.final_ln(x)

        # Tied output projection: reuse token embedding matrix (vocab_size, d_model)
        # logits[b, t, v] = sum_d x[b, t, d] * E[v, d] -> shape (B, T, vocab_size)
        emb_matrix = self.embedding.token_emb.embeddings
        logits = tf.matmul(x, emb_matrix, transpose_b=True)
        return logits

    def parameter_breakdown(self) -> dict:
        """Return exact component-level parameter counts once the model is built."""
        if not self.built:
            self(tf.zeros((1, 1), dtype=tf.int32), training=False)

        tok_params = int(sum(tf.size(v).numpy() for v in self.embedding.token_emb.trainable_variables))
        pos_params = int(sum(tf.size(v).numpy() for v in self.embedding.pos_emb.trainable_variables))
        block_details = []
        for idx, blk in enumerate(self.blocks):
            ln1_p = int(sum(tf.size(v).numpy() for v in blk.ln1.trainable_variables))
            attn_p = int(sum(tf.size(v).numpy() for v in blk.attn.trainable_variables))
            ln2_p = int(sum(tf.size(v).numpy() for v in blk.ln2.trainable_variables))
            ffn_p = int(sum(tf.size(v).numpy() for v in blk.ffn.trainable_variables))
            block_details.append(
                {
                    "block": idx,
                    "ln1": ln1_p,
                    "attention": attn_p,
                    "ln2": ln2_p,
                    "ffn": ffn_p,
                    "total": ln1_p + attn_p + ln2_p + ffn_p,
                }
            )
        final_ln_p = int(sum(tf.size(v).numpy() for v in self.final_ln.trainable_variables))
        return {
            "token_embeddings": tok_params,
            "position_embeddings": pos_params,
            "blocks": block_details,
            "blocks_total": sum(b["total"] for b in block_details),
            "final_ln": final_ln_p,
            "tied_output_head": 0,
            "total_params": int(self.count_params()),
        }

    def get_config(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "context_length": self.context_length,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "d_model": self.d_model,
            "d_ff": self.d_ff,
            "dropout_rate": self.dropout_rate,
        }


def build_ciphertutor_model(config: dict | None = None) -> CipherTutorGPT:
    """Instantiate and build CipherTutorGPT from config (default 5,616,384 params)."""
    mcfg = (config or {}).get("model", {})
    model = CipherTutorGPT(
        vocab_size=mcfg.get("vocab_size", 6000),
        context_length=mcfg.get("context_length", 512),
        num_layers=mcfg.get("num_layers", 5),
        num_heads=mcfg.get("num_heads", 4),
        d_model=mcfg.get("d_model", 256),
        d_ff=mcfg.get("d_ff", 1024),
        dropout_rate=mcfg.get("dropout", 0.1),
    )
    # Force variable creation
    model(tf.zeros((1, 4), dtype=tf.int32), training=False)
    return model
