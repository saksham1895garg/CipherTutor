"""Evaluate TF-IDF retrieval on textbook-grounded OOAD benchmark questions."""

import json
from pathlib import Path
from src.retrieval.tfidf_retriever import TfidfCourseRetriever, format_citation


EVAL_QUESTIONS_OOAD = [
    ("Class Modeling", "What is multiplicity in class modeling?", ["multiplicity", "link", "association", "one", "many"]),
    ("Inheritance", "Explain inheritance with an example.", ["inheritance", "subclass", "superclass", "generalization"]),
    ("Aggregation", "What is the difference between aggregation and composition?", ["aggregation", "composition", "assembly", "part"]),
    ("Three Models", "Explain class, state and interaction models.", ["class model", "state model", "interaction model"]),
    ("State Modeling", "What is a state diagram and what are transitions and guard conditions?", ["state", "transition", "guard", "event"]),
    ("Use Cases", "What are use cases and actors in interaction modeling?", ["use case", "actor", "interaction"]),
    ("Sequence Diagrams", "How does a sequence diagram work?", ["sequence", "lifeline", "message", "object"]),
    ("Activity Diagrams", "How do activity diagrams model workflow and concurrency?", ["activity", "fork", "merge", "swimlane", "control"]),
    ("Domain Analysis", "What is domain analysis and how is a domain class model built?", ["domain analysis", "domain class", "problem statement"]),
    ("System Design", "What happens during system design and subsystem decomposition?", ["system design", "subsystem", "architecture"]),
    ("Class Design", "What is the purpose of class design and refactoring?", ["class design", "algorithm", "refactoring", "optimization"]),
    ("Databases", "How are inheritance and associations implemented in relational databases?", ["database", "table", "foreign key", "relational"]),
]


def evaluate_retrieval(output_path: Path = Path("logs/retrieval_eval.json")) -> dict:
    """Run the OOAD retrieval benchmark and record Hit@1, Hit@3, and citations."""
    retriever = TfidfCourseRetriever()
    retriever.build_index(save=True)

    results = []
    hit1 = 0
    hit3 = 0
    for topic, q, expected in EVAL_QUESTIONS_OOAD:
        passages = retriever.search(q, top_k=3)

        def _matches(p_list):
            blob = " ".join(
                p["text"].lower() + " " + p.get("chapter", "").lower() + " " + p.get("section", "").lower()
                for p in p_list
            )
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
                "topic": topic,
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

    n = len(EVAL_QUESTIONS_OOAD)
    report = {
        "project_name": "OOAD Tutor AI",
        "total_questions": n,
        "hits_at_1": hit1,
        "hit_at_1_rate": round(hit1 / n, 4),
        "hits_at_3": hit3,
        "hit_at_3_rate": round(hit3 / n, 4),
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = evaluate_retrieval()
    print(
        f"OOAD Retrieval Eval: Hit@1={rep['hits_at_1']}/{rep['total_questions']} ({rep['hit_at_1_rate']*100:.1f}%) "
        f"| Hit@3={rep['hits_at_3']}/{rep['total_questions']} ({rep['hit_at_3_rate']*100:.1f}%)"
    )
    for r in rep["results"]:
        top = r["top_results"][0] if r["top_results"] else {}
        print(f"  [{r['topic']:17s}] H1={r['hit_at_1']} | {top.get('citation', 'NONE')[:78]}")
