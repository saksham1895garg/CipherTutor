"""Evaluate TF-IDF retrieval on the 7-question benchmark and a broader 5-unit CSEG3040 benchmark."""

import json
from pathlib import Path
from src.retrieval.tfidf_retriever import TfidfCourseRetriever, format_citation


EVAL_QUESTIONS_7 = [
    ("What are the four transformations in each round of AES?", ["aes", "subbytes", "shiftrows", "mixcolumns"]),
    ("Explain how HMAC uses a cryptographic hash function and secret key.", ["hmac", "hash", "key"]),
    ("How does the RSA encryption and decryption algorithm work?", ["rsa", "public", "private"]),
    ("What is the purpose of Diffie-Hellman key exchange?", ["diffie", "hellman", "key"]),
    ("What fields are contained in an X.509 digital certificate?", ["x.509", "certificate"]),
    ("How does Kerberos authenticate clients using a Ticket Granting Ticket?", ["kerberos", "ticket"]),
    ("What is a Feistel cipher structure in DES?", ["feistel", "des"]),
]

EVAL_QUESTIONS_5_UNITS = [
    # Unit I: Introduction & Classical Cryptography
    ("Unit 1", "What is the difference between active and passive security attacks?", ["active", "passive", "attack"]),
    ("Unit 1", "Explain the Caesar cipher and its cryptanalysis limitations.", ["caesar", "shift", "cipher"]),
    ("Unit 1", "What is steganography and how does it differ from cryptography?", ["steganography", "hide", "hidden", "cover"]),
    # Unit II: Symmetric-Key Cryptography
    ("Unit 2", "Why is DES not considered secure?", ["des", "56-bit", "key", "exhaustive", "brute"]),
    ("Unit 2", "What are the advantages of Counter (CTR) block cipher mode?", ["ctr", "counter", "parallel"]),
    ("Unit 2", "Explain Shannon's concepts of confusion and diffusion.", ["confusion", "diffusion", "shannon"]),
    # Unit III: Number Theory & Public-Key Cryptography
    ("Unit 3", "State Fermat's Little Theorem and Euler's totient function.", ["fermat", "euler", "totient", "prime"]),
    ("Unit 3", "What is the difference between RSA and AES?", ["rsa", "aes", "symmetric", "public-key", "asymmetric"]),
    ("Unit 3", "Why is a digital signature not encryption?", ["signature", "authentic", "private", "sign", "hash"]),
    # Unit IV: Hash Functions, MACs & Authentication
    ("Unit 4", "How does HMAC work?", ["hmac", "hash", "ipad", "opad", "key"]),
    ("Unit 4", "What are preimage resistance and collision resistance in hash functions?", ["collision", "preimage", "hash"]),
    ("Unit 4", "Explain the role of the Ticket Granting Server in Kerberos.", ["kerberos", "ticket", "tgs"]),
    # Unit V: Network Security
    ("Unit 5", "How does the TLS handshake protocol establish a secure session?", ["tls", "handshake", "session", "cipher"]),
    ("Unit 5", "How does an IPsec Virtual Private Network protect IP packets?", ["ipsec", "vpn", "tunnel", "esp", "ah"]),
    ("Unit 5", "Compare packet-filtering firewalls and stateful inspection firewalls.", ["firewall", "packet", "stateful", "filter"]),
]


def _score_suite(retriever: TfidfCourseRetriever, items: list[tuple]) -> dict:
    results = []
    hit1 = 0
    hit3 = 0
    for entry in items:
        if len(entry) == 2:
            unit, q, expected = "Core", entry[0], entry[1]
        else:
            unit, q, expected = entry

        passages = retriever.search(q, top_k=3)
        def _matches(p_list):
            blob = " ".join(p["text"].lower() + " " + p.get("chapter", "").lower() + " " + p.get("section", "").lower() for p in p_list)
            return [t for t in expected if t in blob]

        m1 = _matches(passages[:1]) if passages else []
        m3 = _matches(passages) if passages else []
        is_hit1 = len(m1) > 0
        is_hit3 = len(m3) > 0
        if is_hit1:
            hit1 += 1
        if is_hit3:
            hit3 += 1

        results.append(
            {
                "unit": unit,
                "question": q,
                "hit_at_1": is_hit1,
                "hit_at_3": is_hit3,
                "matched_top1": m1,
                "matched_top3": m3,
                "top_results": [
                    {
                        "source_id": p["source_id"],
                        "citation": format_citation(p),
                        "cosine_similarity": round(p["cosine_similarity"], 4),
                        "section_weight": p.get("section_weight", 1.0),
                        "weighted_score": round(p["weighted_score"], 4),
                        "excerpt": p["text"][:240],
                    }
                    for p in passages
                ],
            }
        )

    n = len(items)
    return {
        "total_questions": n,
        "hits_at_1": hit1,
        "hit_at_1_rate": round(hit1 / n, 4),
        "hits_at_3": hit3,
        "hit_at_3_rate": round(hit3 / n, 4),
        "results": results,
    }


def evaluate_retrieval(output_path: Path = Path("logs/retrieval_eval.json")) -> dict:
    """Run both the 7-question and 15-question 5-unit retrieval benchmarks."""
    retriever = TfidfCourseRetriever()
    retriever.build_index(save=True)

    bench7 = _score_suite(retriever, EVAL_QUESTIONS_7)
    bench15 = _score_suite(retriever, EVAL_QUESTIONS_5_UNITS)

    report = {
        "benchmark_7": bench7,
        "benchmark_15_5units": bench15,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = evaluate_retrieval()
    b7 = rep["benchmark_7"]
    b15 = rep["benchmark_15_5units"]
    print(f"7-Q Benchmark : Hit@1={b7['hits_at_1']}/{b7['total_questions']} ({b7['hit_at_1_rate']*100:.1f}%) | Hit@3={b7['hits_at_3']}/{b7['total_questions']} ({b7['hit_at_3_rate']*100:.1f}%)")
    print(f"15-Q 5-Unit   : Hit@1={b15['hits_at_1']}/{b15['total_questions']} ({b15['hit_at_1_rate']*100:.1f}%) | Hit@3={b15['hits_at_3']}/{b15['total_questions']} ({b15['hit_at_3_rate']*100:.1f}%)")
    print("\n--- Manual Inspection of Top-1 Hits (15-Q 5-Unit) ---")
    for r in b15["results"]:
        top = r["top_results"][0] if r["top_results"] else {}
        print(f"  [{r['unit']}] {r['question'][:48]:48s} | H1={r['hit_at_1']} | {top.get('citation', 'NONE')[:72]}")
