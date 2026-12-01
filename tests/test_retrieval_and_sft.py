"""Tests for OOAD TF-IDF retrieval, negation preservation, and SFT gating."""

import json
import numpy as np
import pytest

from src.data.train_tokenizer import OOADTokenizer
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
    return OOADTokenizer("tokenizer/tokenizer.model")


@pytest.fixture(scope="module")
def retriever():
    r = TfidfCourseRetriever()
    r.load_or_build()
    return r


def test_tfidf_preserves_negation_words():
    toks = tokenize_for_tfidf("Why is an abstract class not instantiated without subclasses nor except no interface?")
    for neg in ("not", "without", "nor", "except", "no"):
        assert neg in toks
    assert "why" not in toks
    assert "abstract" in toks
    assert "class" in toks


def test_retrieval_aggregation_vs_composition(retriever):
    hits = retriever.search("What is the difference between aggregation and composition?", top_k=3)
    assert len(hits) >= 1
    assert hits[0]["source_id"] == "blaha_rumbaugh_ooad_2e"
    combined = " ".join((h.get("section", "") + " " + h["text"]).lower() for h in hits)
    assert "aggregation" in combined
    assert "composition" in combined


def test_retrieval_inheritance(retriever):
    hits = retriever.search("Explain inheritance with an example.", top_k=3)
    assert len(hits) >= 1
    combined = " ".join((h.get("chapter", "") + " " + h.get("section", "") + " " + h["text"]).lower() for h in hits)
    assert "inheritance" in combined


def test_retrieval_sequence_diagram(retriever):
    hits = retriever.search("How does a sequence diagram work?", top_k=3)
    assert len(hits) >= 1
    combined = " ".join((h.get("chapter", "") + " " + h.get("section", "") + " " + h["text"]).lower() for h in hits)
    assert "sequence" in combined


def test_retrieval_domain_analysis(retriever):
    hits = retriever.search("What is domain analysis?", top_k=3)
    assert len(hits) >= 1
    assert "domain analysis" in (hits[0].get("chapter", "") + " " + hits[0]["text"]).lower()


def test_tfidf_retrieval_returns_citations(retriever):
    hits = retriever.search("What is multiplicity in class modeling?", top_k=3)
    assert len(hits) >= 1
    top = hits[0]
    assert "source_title" in top
    assert "pdf_page" in top
    assert "Book p" in format_citation(top)


def test_prompt_preserves_question_within_512_tokens(tokenizer, retriever):
    q = "What is the difference between aggregation and composition in UML class modeling?"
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
        question="What is polymorphism?",
        answer="Polymorphism means the same operation may behave differently for different classes.",
        tokenizer=tokenizer,
        context_text="Polymorphism means that the same operation may behave differently for different classes.",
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
            "question": "What is a class in OO modeling?",
            "answer": "A class describes a group of objects with the same attributes, operations, relationships, and semantics.",
            "evidence_text": "A class describes a group of objects with the same properties, behavior, and relationships.",
            "status": "verified",
        },
        {
            "question": "What does multiplicity specify?",
            "answer": "Multiplicity specifies the number of instances of one class that may relate to a single instance of an associated class.",
            "evidence_text": "Multiplicity specifies the number of instances of one class that may relate to a single instance of an associated class.",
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
