"""Tests for TF-IDF retrieval improvements, negation preservation, and SFT gating."""

import json
import numpy as np
import pytest

from src.data.train_tokenizer import CipherTokenizer
from src.retrieval.tfidf_retriever import (
    TfidfCourseRetriever,
    build_grounded_prompt,
    format_citation,
    tokenize_for_tfidf,
)
from src.training.dataset import format_sft_example, load_verified_sft_dataset
from src.training.sft import run_sft
from src.utils import configure_gpu


@pytest.fixture(scope="module")
def tokenizer():
    return CipherTokenizer("tokenizer/tokenizer.model")


@pytest.fixture(scope="module")
def retriever():
    r = TfidfCourseRetriever()
    r.load_or_build()
    return r


def test_tfidf_preserves_negation_words():
    toks = tokenize_for_tfidf("Why is a digital signature not encryption without a key nor except no hash?")
    for neg in ("not", "without", "nor", "except", "no"):
        assert neg in toks
    assert "why" not in toks
    assert "digital" in toks
    assert "signature" in toks


def test_retrieval_hmac_surfaces_explanatory_section(retriever):
    hits = retriever.search("How does HMAC work?", top_k=3)
    assert len(hits) >= 1
    top = hits[0]
    assert "hmac" in top.get("section", "").lower() or "hmac" in top["text"].lower()
    assert "review questions" not in top.get("section", "").lower()


def test_retrieval_des_not_secure(retriever):
    hits = retriever.search("Why is DES not considered secure?", top_k=3)
    assert len(hits) >= 1
    combined = " ".join((h.get("chapter", "") + " " + h.get("section", "") + " " + h["text"]).lower() for h in hits)
    assert "des" in combined
    assert "review questions" not in hits[0].get("section", "").lower()


def test_retrieval_rsa_vs_aes(retriever):
    hits = retriever.search("What is the difference between RSA and AES?", top_k=3)
    assert len(hits) >= 1
    combined = " ".join((h.get("chapter", "") + " " + h["text"]).lower() for h in hits)
    assert "rsa" in combined


def test_retrieval_digital_signature_not_encryption(retriever):
    hits = retriever.search("Why is a digital signature not encryption?", top_k=3)
    assert len(hits) >= 1
    assert "digital signature" in (hits[0].get("chapter", "") + " " + hits[0]["text"]).lower()


def test_tfidf_retrieval_returns_citations(retriever):
    hits = retriever.search("How does AES SubBytes work?", top_k=3)
    assert len(hits) >= 1
    top = hits[0]
    assert "source_title" in top
    assert "pdf_page" in top
    assert "PDF p." in format_citation(top)


def test_prompt_preserves_question_within_512_tokens(tokenizer, retriever):
    q = "What is the difference between ECB and CBC block cipher modes of operation?"
    passages = retriever.search(q, top_k=3)
    prompt, used = build_grounded_prompt(
        q, passages, tokenizer, context_length=512, reserve_new_tokens=160
    )
    toks = tokenizer.encode(prompt, add_bos=True)
    assert q in prompt
    assert len(toks) <= 512 - 160 + 2
    assert len(used) >= 1


def test_sft_assistant_only_loss_mask(tokenizer):
    x, y, mask = format_sft_example(
        question="What is HMAC?",
        answer="HMAC is a keyed hash MAC.",
        tokenizer=tokenizer,
        context_text="HMAC combines a secret key with a hash function.",
        seq_len=128,
    )
    assert x.shape == (128,)
    assert y.shape == (128,)
    assert mask.shape == (128,)

    assistant_id = tokenizer.sp.piece_to_id("<|assistant|>")
    pos_assistant = int(np.where(x == assistant_id)[0][0])
    assert np.all(mask[:pos_assistant] == 0.0)
    assert np.sum(mask[pos_assistant:]) > 0
    assert np.all(mask[y == tokenizer.pad_id] == 0.0)


def test_sft_rejects_unreviewed_data(tmp_path, tokenizer):
    draft_file = tmp_path / "draft_only.jsonl"
    draft_file.write_text(
        json.dumps({"question": "Q?", "answer": "A.", "evidence_text": "E", "status": "needs_review"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="status=='verified'"):
        load_verified_sft_dataset(draft_file, tokenizer, seq_len=128)


def test_sft_synthetic_pipeline_end_to_end(tmp_path):
    configure_gpu(verbose=False)
    synth_file = tmp_path / "synth_verified.jsonl"
    examples = [
        {
            "question": "Define AES block size.",
            "answer": "AES operates on 128-bit blocks.",
            "evidence_text": "The Advanced Encryption Standard uses a 128-bit block size.",
            "status": "verified",
        },
        {
            "question": "What does HMAC provide?",
            "answer": "HMAC provides message authentication using a cryptographic hash and secret key.",
            "evidence_text": "HMAC uses a secret key and a hash function for authentication.",
            "status": "verified",
        },
        {
            "question": "Unreviewed item should be skipped.",
            "answer": "Ignore me.",
            "evidence_text": "Ignore.",
            "status": "needs_review",
        },
    ]
    synth_file.write_text("\n".join(json.dumps(e) for e in examples) + "\n", encoding="utf-8")

    meta = run_sft(
        verified_jsonl_path=synth_file,
        init_checkpoint_path="",
        output_ckpt_dir=tmp_path / "sft_ckpt",
        epochs_override=1,
    )
    assert meta["verified_examples"] == 2
    assert meta["skipped_unverified"] == 1
    assert (tmp_path / "sft_ckpt" / "model.weights.h5").exists()
    assert np.isfinite(meta["history"][0]["train_loss"])
