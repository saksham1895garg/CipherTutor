"""Autoregressive text generation for CipherTutorGPT with temperature and top-k sampling."""

from pathlib import Path
import numpy as np
import tensorflow as tf

from src.data.train_tokenizer import CipherTokenizer
from src.model.language_model import CipherTutorGPT, build_ciphertutor_model
from src.utils import configure_gpu, load_config


def load_trained_model(
    checkpoint_path: str | Path = "checkpoints/pretrain/best/model.weights.h5",
    config_path: str | Path = "configs/project_config.json",
) -> tuple[CipherTutorGPT, dict]:
    """Load CipherTutorGPT from a trained checkpoint, failing clearly if missing."""
    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Trained checkpoint not found at '{ckpt}'. "
            "Run pretraining first (python -m src.training.pretrain) or pass --checkpoint <path>."
        )
    configure_gpu(verbose=False)
    cfg = load_config(config_path)
    model = build_ciphertutor_model(cfg)
    model.load_weights(str(ckpt))
    return model, cfg


def sample_next_token(
    logits: np.ndarray,
    temperature: float = 0.7,
    top_k: int = 40,
    rng: np.random.Generator | None = None,
) -> int:
    """Sample a single next token ID using temperature scaling and top-k filtering."""
    if temperature <= 0.0:
        return int(np.argmax(logits))

    scaled = logits.astype(np.float64) / float(temperature)
    if top_k > 0 and top_k < len(scaled):
        top_idx = np.argpartition(scaled, -top_k)[-top_k:]
        filtered = np.full_like(scaled, -np.inf)
        filtered[top_idx] = scaled[top_idx]
        scaled = filtered

    scaled -= np.max(scaled)
    probs = np.exp(scaled)
    probs /= np.sum(probs)
    gen = rng or np.random.default_rng()
    return int(gen.choice(len(probs), p=probs))


def generate_answer(
    model: CipherTutorGPT,
    tokenizer: CipherTokenizer,
    prompt: str,
    max_new_tokens: int = 160,
    temperature: float = 0.7,
    top_k: int = 40,
    seed: int = 42,
) -> str:
    """Generate tokens autoregressively up to max_new_tokens or EOS while staying <= context_length."""
    rng = np.random.default_rng(seed)
    input_ids = tokenizer.encode(prompt, add_bos=True)

    # Keep prompt within context_length - 1 so at least 1 token can be generated
    if len(input_ids) >= model.context_length:
        input_ids = input_ids[-(model.context_length - 1) :]

    generated_ids: list[int] = []
    cur_ids = list(input_ids)

    for _ in range(max_new_tokens):
        if len(cur_ids) >= model.context_length:
            break
        x = tf.constant([cur_ids], dtype=tf.int32)
        logits = model(x, training=False)
        next_logits = logits[0, -1, :].numpy()
        next_id = sample_next_token(next_logits, temperature=temperature, top_k=top_k, rng=rng)
        if next_id == tokenizer.eos_id:
            break
        cur_ids.append(next_id)
        generated_ids.append(next_id)

    return tokenizer.decode(generated_ids).strip()
