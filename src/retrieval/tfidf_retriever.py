"""Lightweight TF-IDF + cosine similarity retriever over OOAD textbook chunks."""

import json
import re
from pathlib import Path
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data.train_tokenizer import OOADTokenizer


# Curated conversational / question-framing stop words.
# Deliberately EXCLUDES negation terms (not, no, nor, without, except, never, neither, cannot)
# and technical terms so OOAD semantics are preserved.
QUERY_STOP_WORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "am", "do", "does", "did", "doing", "has", "have", "had", "having",
        "how", "what", "why", "when", "where", "which", "who", "whom", "whose",
        "can", "could", "would", "should", "may", "might", "will", "shall",
        "explain", "describe", "state", "identify", "define", "list", "give",
        "tell", "show", "discuss", "considered", "work", "works", "used",
        "difference", "between", "in", "on", "at", "to", "for", "of", "by",
        "with", "from", "as", "into", "about", "that", "this", "these", "those",
        "it", "its", "they", "their", "them", "we", "our", "you", "your",
        "he", "she", "his", "her", "and", "or", "if", "then", "than", "so",
        "such", "there", "here", "also", "very", "more", "most", "some", "any",
        "example",
    }
)

NEGATION_WORDS = frozenset({"not", "no", "nor", "without", "except", "never", "neither", "cannot"})


def is_review_or_problem_chunk(chunk: dict) -> bool:
    """Detect end-of-chapter exercise / answers / review sections for mild downweighting."""
    meta = f"{chunk.get('chapter', '')} {chunk.get('section', '')}".lower()
    if any(
        k in meta
        for k in (
            "exercises",
            "answers to selected exercises",
            "bibliographic notes",
            "references",
            "review questions",
            "problems",
        )
    ):
        return True
    txt_head = chunk.get("text", "")[:160].lower()
    if re.search(r"\b\d+\.\d+\s+(?:what|why|how|explain|describe|show|draw|prepare)\b", txt_head):
        return True
    return False


def tokenize_for_tfidf(text: str) -> list[str]:
    """Tokenize preserving hyphenated OOAD terms, alphanumeric tokens, and negations."""
    raw_tokens = re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower())
    tokens = []
    for tok in raw_tokens:
        if tok in QUERY_STOP_WORDS and tok not in NEGATION_WORDS:
            continue
        tokens.append(tok)
        if "-" in tok:
            for part in tok.split("-"):
                if part and part not in QUERY_STOP_WORDS:
                    tokens.append(part)
    return tokens


class TfidfCourseRetriever:
    """Source-grounded TF-IDF retriever (zero neural embeddings or pretrained models)."""

    def __init__(
        self,
        chunks_path: str | Path = "data/processed/chunks.jsonl",
        index_dir: str | Path = "data/processed/retrieval_index",
    ):
        self.chunks_path = Path(chunks_path)
        self.index_dir = Path(index_dir)
        self.chunks: list[dict] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        self.priorities: np.ndarray | None = None
        self.section_weights: np.ndarray | None = None

    def build_index(self, save: bool = True) -> None:
        """Load chunks.jsonl and fit a negation-preserving, heading-aware TF-IDF matrix."""
        self.chunks = []
        with open(self.chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.chunks.append(json.loads(line))

        if not self.chunks:
            raise RuntimeError(f"No chunks found in {self.chunks_path}")

        texts = [
            f"{c.get('chapter', '')} {c.get('section', '')} "
            f"{c.get('chapter', '')} {c.get('section', '')} "
            f"{c['text']}"
            for c in self.chunks
        ]
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize_for_tfidf,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            max_df=0.85,
            min_df=2,
            sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform(texts)
        self.priorities = np.array(
            [float(c.get("retrieval_priority", 1.0)) for c in self.chunks], dtype=np.float32
        )
        # Downweight exercise/selected-answer sections (0.45x) without removing them entirely
        self.section_weights = np.array(
            [0.45 if is_review_or_problem_chunk(c) else 1.0 for c in self.chunks],
            dtype=np.float32,
        )

        if save:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.vectorizer, self.index_dir / "tfidf_vectorizer.joblib")
            joblib.dump(self.matrix, self.index_dir / "tfidf_matrix.joblib")
            joblib.dump(self.priorities, self.index_dir / "priorities.joblib")
            joblib.dump(self.section_weights, self.index_dir / "section_weights.joblib")

    def load_or_build(self) -> None:
        """Load prebuilt TF-IDF artifacts if present, otherwise rebuild."""
        vec_p = self.index_dir / "tfidf_vectorizer.joblib"
        mat_p = self.index_dir / "tfidf_matrix.joblib"
        pri_p = self.index_dir / "priorities.joblib"
        sec_p = self.index_dir / "section_weights.joblib"
        if vec_p.exists() and mat_p.exists() and pri_p.exists() and sec_p.exists() and self.chunks_path.exists():
            self.chunks = [
                json.loads(ln)
                for ln in self.chunks_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.vectorizer = joblib.load(vec_p)
            self.matrix = joblib.load(mat_p)
            self.priorities = joblib.load(pri_p)
            self.section_weights = joblib.load(sec_p)
        else:
            self.build_index(save=True)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Return top_k passages ranked by (cosine_similarity * source_priority * section_weight)."""
        if self.vectorizer is None or self.matrix is None or self.section_weights is None:
            self.load_or_build()

        q_vec = self.vectorizer.transform([query])
        raw_sims = cosine_similarity(q_vec, self.matrix).ravel()
        weighted_scores = raw_sims * self.priorities * self.section_weights

        top_indices = np.argsort(weighted_scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if raw_sims[idx] <= 0.0:
                continue
            c = dict(self.chunks[int(idx)])
            c["cosine_similarity"] = float(raw_sims[int(idx)])
            c["section_weight"] = float(self.section_weights[int(idx)])
            c["weighted_score"] = float(weighted_scores[int(idx)])
            results.append(c)
        return results


def format_citation(passage: dict) -> str:
    """Format a human-readable citation preserving book page vs PDF page."""
    parts = [passage["source_title"]]
    if passage.get("chapter"):
        parts.append(passage["chapter"])
    if passage.get("section") and passage["section"] != passage.get("chapter"):
        parts.append(passage["section"])
    if passage.get("printed_book_page") is not None:
        if passage.get("printed_page_end") or (
            passage.get("printed_book_page_end") and passage["printed_book_page_end"] != passage["printed_book_page"]
        ):
            parts.append(
                f"Book pp. {passage['printed_book_page']}-{passage['printed_book_page_end']} "
                f"(PDF pp. {passage['pdf_page']}-{passage['pdf_page_end']})"
            )
        else:
            parts.append(f"Book p. {passage['printed_book_page']} (PDF p. {passage['pdf_page']})")
    else:
        parts.append(f"PDF p. {passage['pdf_page']}")
    return " | ".join(parts)


def build_grounded_prompt(
    question: str,
    passages: list[dict],
    tokenizer: OOADTokenizer,
    context_length: int = 512,
    reserve_new_tokens: int = 160,
) -> tuple[str, list[dict]]:
    """Construct a prompt that preserves the full question and fits retrieved evidence within context_length."""
    max_prompt_tokens = max(64, context_length - reserve_new_tokens)
    suffix = f" <|user|> {question.strip()} <|assistant|>"
    suffix_tokens = len(tokenizer.encode(suffix, add_bos=True))

    if suffix_tokens >= max_prompt_tokens:
        return suffix.strip(), []

    remaining = max_prompt_tokens - suffix_tokens
    included: list[dict] = []
    context_pieces: list[str] = ["<|context|>"]
    cur_ctx_tokens = len(tokenizer.encode("<|context|>"))

    for p in passages:
        snippet = f"[{p['source_id']}, p.{p.get('printed_book_page') or p['pdf_page']}] {p['text']}"
        sn_toks = tokenizer.encode(" " + snippet)
        if cur_ctx_tokens + len(sn_toks) <= remaining:
            context_pieces.append(snippet)
            cur_ctx_tokens += len(sn_toks)
            included.append(p)
        else:
            if not included and remaining - cur_ctx_tokens > 30:
                allow = remaining - cur_ctx_tokens
                trimmed = tokenizer.decode(sn_toks[:allow])
                if trimmed.strip():
                    context_pieces.append(trimmed.strip())
                    included.append(p)
            break

    if not included:
        return suffix.strip(), []

    prompt = " ".join(context_pieces) + suffix
    return prompt, included


if __name__ == "__main__":
    ret = TfidfCourseRetriever()
    ret.build_index(save=True)
    for q in [
        "Explain inheritance with an example.",
        "What is the difference between aggregation and composition?",
        "Explain class, state and interaction models.",
        "How does a sequence diagram work?",
        "What is domain analysis?",
    ]:
        hits = ret.search(q, top_k=3)
        print(f"\nQ: {q}")
        for i, h in enumerate(hits, 1):
            print(f"  [{i}] score={h['weighted_score']:.3f} (cos={h['cosine_similarity']:.3f}, w={h['section_weight']}) | {format_citation(h)}")
