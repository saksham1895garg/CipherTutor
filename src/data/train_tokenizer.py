"""Train and validate a custom SentencePiece BPE tokenizer on the cleaned OOAD training corpus."""

import json
from pathlib import Path
import sentencepiece as spm
from src.utils import load_config


TOKENIZER_DIR = Path("tokenizer")


class OOADTokenizer:
    """Thin wrapper around SentencePieceProcessor for OOAD Tutor AI."""

    def __init__(self, model_path: str | Path = TOKENIZER_DIR / "tokenizer.model"):
        self.model_path = Path(model_path)
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(self.model_path))

        self.pad_id = self.sp.pad_id()
        self.unk_id = self.sp.unk_id()
        self.bos_id = self.sp.bos_id()
        self.eos_id = self.sp.eos_id()
        self.vocab_size = self.sp.get_piece_size()

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = self.sp.encode(text, out_type=int)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def encode_pieces(self, text: str) -> list[str]:
        return self.sp.encode(text, out_type=str)

    def decode(self, ids: list[int]) -> str:
        clean_ids = [int(i) for i in ids if int(i) not in (self.pad_id, self.bos_id, self.eos_id)]
        return self.sp.decode(clean_ids)


def train_sentencepiece_tokenizer(
    train_text_path: Path = Path("data/processed/train.txt"),
    val_text_path: Path = Path("data/processed/val.txt"),
    output_dir: Path = TOKENIZER_DIR,
    config_path: Path = Path("configs/project_config.json"),
) -> dict:
    """Train SentencePiece BPE strictly on OOAD train.txt and run domain verification tests."""
    cfg = load_config(config_path)
    tcfg = cfg["tokenizer"]
    output_dir.mkdir(parents=True, exist_ok=True)
    model_prefix = str(output_dir / "tokenizer")

    # Train ONLY on train_text_path; never touch val_text_path during tokenizer training.
    spm.SentencePieceTrainer.train(
        input=str(train_text_path),
        model_prefix=model_prefix,
        vocab_size=tcfg["vocab_size"],
        model_type=tcfg["model_type"],
        character_coverage=tcfg["character_coverage"],
        byte_fallback=tcfg["byte_fallback"],
        pad_id=tcfg["pad_id"],
        unk_id=tcfg["unk_id"],
        bos_id=tcfg["bos_id"],
        eos_id=tcfg["eos_id"],
        user_defined_symbols=tcfg["user_defined_symbols"],
        max_sentence_length=16384,
        input_sentence_size=200000,
        shuffle_input_sentence=True,
        seed_sentencepiece_size=1000000,
        num_threads=4,
    )

    with open(output_dir / "tokenizer_config.json", "w", encoding="utf-8") as f:
        json.dump(tcfg, f, indent=2)

    tok = OOADTokenizer(output_dir / "tokenizer.model")

    test_phrases = [
        "Object-oriented modeling",
        "Encapsulation",
        "Inheritance",
        "Polymorphism",
        "Class diagrams",
        "State diagrams",
        "Sequence diagrams",
        "Aggregation",
        "Use cases",
        "Domain analysis",
        "multiplicity 0..* and generalization",
        "<|context|> Evidence <|user|> What is polymorphism? <|assistant|> Polymorphism means...",
    ]

    phrase_results = []
    unk_count = 0
    roundtrip_failures = 0
    for p in test_phrases:
        ids = tok.encode(p)
        pieces = tok.encode_pieces(p)
        decoded = tok.decode(ids)
        has_unk = tok.unk_id in ids
        if has_unk:
            unk_count += 1
        rt_ok = decoded == p
        if not rt_ok:
            roundtrip_failures += 1
        phrase_results.append(
            {
                "input": p,
                "token_count": len(ids),
                "pieces": pieces,
                "ids": ids,
                "decoded": decoded,
                "roundtrip_exact": rt_ok,
                "contains_unk": has_unk,
            }
        )

    train_text = train_text_path.read_text(encoding="utf-8")
    val_text = val_text_path.read_text(encoding="utf-8")
    train_tokens = len(tok.encode(train_text))
    val_tokens = len(tok.encode(val_text))

    report = {
        "project_name": "OOAD Tutor AI",
        "corpus": "Object-Oriented Modeling and Design with UML (2nd Edition) - Blaha & Rumbaugh",
        "vocab_size": tok.vocab_size,
        "special_ids": {
            "pad_id": tok.pad_id,
            "unk_id": tok.unk_id,
            "bos_id": tok.bos_id,
            "eos_id": tok.eos_id,
            "context_id": tok.sp.piece_to_id("<|context|>"),
            "user_id": tok.sp.piece_to_id("<|user|>"),
            "assistant_id": tok.sp.piece_to_id("<|assistant|>"),
        },
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "unk_phrase_count": unk_count,
        "roundtrip_failures": roundtrip_failures,
        "tests": phrase_results,
    }
    with open(output_dir / "tokenizer_test_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    summary_path = Path("data/processed/dataset_summary.json")
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["total_train_tokens"] = train_tokens
        summary["total_val_tokens"] = val_tokens
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return report


if __name__ == "__main__":
    rep = train_sentencepiece_tokenizer()
    print(
        f"OOAD Tokenizer trained: vocab_size={rep['vocab_size']} | "
        f"train_tokens={rep['train_tokens']:,} | val_tokens={rep['val_tokens']:,} | "
        f"unk_phrases={rep['unk_phrase_count']} | roundtrip_failures={rep['roundtrip_failures']}"
    )
    for t in rep["tests"]:
        print(f"  {t['input'][:32]:32s} -> {t['token_count']:2d} toks | rt={t['roundtrip_exact']} | {t['pieces']}")
