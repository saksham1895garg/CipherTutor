"""Token stream dataset builders for causal pretraining and supervised Q&A fine-tuning."""

import json
from pathlib import Path
import numpy as np
import tensorflow as tf

from src.data.train_tokenizer import CipherTokenizer


def encode_text_to_windows(
    text_path: str | Path,
    tokenizer: CipherTokenizer,
    seq_len: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode a plain text corpus into fixed-length (input, target, mask) windows."""
    text = Path(text_path).read_text(encoding="utf-8")
    token_ids = tokenizer.encode(text, add_bos=True, add_eos=True)

    window_len = seq_len + 1
    num_windows = len(token_ids) // window_len
    if num_windows == 0:
        # Pad single short stream
        arr = np.full((1, window_len), tokenizer.pad_id, dtype=np.int32)
        usable = min(len(token_ids), window_len)
        arr[0, :usable] = token_ids[:usable]
    else:
        trimmed = token_ids[: num_windows * window_len]
        arr = np.array(trimmed, dtype=np.int32).reshape(num_windows, window_len)

    inputs = arr[:, :-1]
    targets = arr[:, 1:]
    loss_mask = (targets != tokenizer.pad_id).astype(np.float32)
    return inputs, targets, loss_mask


def make_tf_dataset(
    inputs: np.ndarray,
    targets: np.ndarray,
    loss_mask: np.ndarray,
    batch_size: int = 2,
    shuffle: bool = True,
    seed: int = 42,
) -> tf.data.Dataset:
    """Create a batched tf.data.Dataset from NumPy arrays."""
    ds = tf.data.Dataset.from_tensor_slices((inputs, targets, loss_mask))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(inputs), 2048), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size, drop_remainder=len(inputs) >= batch_size)
    return ds.prefetch(tf.data.AUTOTUNE)


def format_sft_example(
    question: str,
    answer: str,
    tokenizer: CipherTokenizer,
    context_text: str = "",
    seq_len: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Format one Q&A example with assistant-token-only loss masking.

    Prompt:
        [BOS] <|context|> {context_text} <|user|> {question} <|assistant|> {answer} [EOS]
    Loss mask is 1.0 ONLY for target positions corresponding to `{answer} [EOS]`,
    and 0.0 for prompt/context/question/pad tokens.
    """
    if context_text.strip():
        prompt_str = f"<|context|> {context_text.strip()} <|user|> {question.strip()} <|assistant|>"
    else:
        prompt_str = f"<|user|> {question.strip()} <|assistant|>"

    prompt_ids = [tokenizer.bos_id] + tokenizer.encode(prompt_str)
    answer_ids = tokenizer.encode(" " + answer.strip()) + [tokenizer.eos_id]

    full_ids = prompt_ids + answer_ids
    max_len = seq_len + 1
    if len(full_ids) > max_len:
        # Keep question + answer intact by trimming context first if over budget
        excess = len(full_ids) - max_len
        if context_text.strip():
            # Rebuild without overflowing context
            prompt_no_ctx = [tokenizer.bos_id] + tokenizer.encode(
                f"<|user|> {question.strip()} <|assistant|>"
            )
            full_ids = prompt_no_ctx + answer_ids
            prompt_ids = prompt_no_ctx
        if len(full_ids) > max_len:
            full_ids = full_ids[:max_len]

    pad_len = max_len - len(full_ids)
    padded = full_ids + [tokenizer.pad_id] * pad_len

    x = np.array(padded[:-1], dtype=np.int32)
    y = np.array(padded[1:], dtype=np.int32)

    # Targets start at index 1 of `padded`; assistant tokens begin at index len(prompt_ids) in `padded`,
    # which corresponds to target index `len(prompt_ids) - 1`.
    mask = np.zeros(seq_len, dtype=np.float32)
    ans_start_in_targets = max(0, len(prompt_ids) - 1)
    ans_end_in_targets = min(seq_len, len(full_ids) - 1)
    if ans_end_in_targets > ans_start_in_targets:
        mask[ans_start_in_targets:ans_end_in_targets] = 1.0
    mask[y == tokenizer.pad_id] = 0.0

    return x, y, mask


def load_verified_sft_dataset(
    jsonl_path: str | Path,
    tokenizer: CipherTokenizer,
    seq_len: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Load ONLY examples with status == 'verified' from jsonl_path."""
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Verified SFT dataset not found: {path}")

    xs, ys, ms = [], [], []
    skipped_unverified = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("status") != "verified":
                skipped_unverified += 1
                continue
            x, y, m = format_sft_example(
                question=item["question"],
                answer=item["answer"],
                tokenizer=tokenizer,
                context_text=item.get("evidence_text", ""),
                seq_len=seq_len,
            )
            xs.append(x)
            ys.append(y)
            ms.append(m)

    if not xs:
        raise ValueError(
            f"No examples with status=='verified' found in {path} (skipped {skipped_unverified} unreviewed/blocked)."
        )
    return np.stack(xs), np.stack(ys), np.stack(ms), skipped_unverified
