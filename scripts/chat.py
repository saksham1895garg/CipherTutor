"""Interactive command-line interface for OOAD Tutor AI."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.train_tokenizer import OOADTokenizer
from src.inference.generate import generate_answer, load_trained_model
from src.retrieval.tfidf_retriever import (
    TfidfCourseRetriever,
    build_grounded_prompt,
    format_citation,
)


def answer_question(
    question: str,
    model,
    tokenizer: OOADTokenizer,
    retriever: TfidfCourseRetriever,
    context_length: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    retrieval_top_k: int,
) -> None:
    """Retrieve textbook passages, generate a grounded response, and print citations."""
    passages = retriever.search(question, top_k=retrieval_top_k)
    prompt, used_passages = build_grounded_prompt(
        question=question,
        passages=passages,
        tokenizer=tokenizer,
        context_length=context_length,
        reserve_new_tokens=max_new_tokens,
    )

    response = generate_answer(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )

    print("\n--- Retrieved Textbook Passages ---")
    if not passages:
        print("No matching passages found in the OOAD textbook corpus.")
    else:
        for i, p in enumerate(passages, 1):
            print(f"[{i}] (score={p['cosine_similarity']:.3f}) {format_citation(p)}")
            print(f"    {p['text'][:260]}...")

    print("\n--- OOAD Tutor AI Model Response ---")
    print(response if response else "[Empty generation]")

    print("\n--- Source References ---")
    if used_passages:
        for i, p in enumerate(used_passages, 1):
            print(f"  [{i}] {format_citation(p)}")
    else:
        print("  (None included in prompt)")
    print(
        "\n[Note: OOAD Tutor AI uses an experimental 5.62M-parameter pretrained-only model "
        "(no SFT yet). Always verify answers against the cited textbook pages above.]\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="OOAD Tutor AI CLI (Object-Oriented Analysis and Design)")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/pretrain/best/model.weights.h5",
        help="Path to trained model weights (.weights.h5)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--retrieval-top-k", type=int, default=3)
    parser.add_argument("--query", type=str, default=None, help="Run a single non-interactive query and exit.")
    args = parser.parse_args()

    try:
        model, cfg = load_trained_model(args.checkpoint)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    tok_path = Path("tokenizer/tokenizer.model")
    if not tok_path.exists():
        print(f"ERROR: Tokenizer not found at {tok_path}", file=sys.stderr)
        return 1
    tokenizer = OOADTokenizer(tok_path)

    retriever = TfidfCourseRetriever()
    retriever.load_or_build()

    ctx_len = cfg["model"]["context_length"]
    if args.query:
        answer_question(
            args.query,
            model,
            tokenizer,
            retriever,
            ctx_len,
            args.max_new_tokens,
            args.temperature,
            args.top_k,
            args.retrieval_top_k,
        )
        return 0

    print("OOAD Tutor AI CLI ready. Ask an Object-Oriented Analysis and Design question, or 'exit' to quit.")
    while True:
        try:
            q = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        answer_question(
            q,
            model,
            tokenizer,
            retriever,
            ctx_len,
            args.max_new_tokens,
            args.temperature,
            args.top_k,
            args.retrieval_top_k,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
