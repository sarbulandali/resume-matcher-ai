"""Offline benchmark: keyword baseline vs hybrid matcher.

Golden-style synthetic set following docs/golden-eval-set.md:
4 role families x 10 candidates, graded relevance labels 0-3,
including hard negatives (similar title, wrong stack), keyword-
stuffed and sparse fresh-grad resumes. Both rankers score the
 exact same pairs; ties break deterministically by candidate id.
Run: python scripts/benchmark_hybrid.py
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from matcher.ranking.hybrid_matcher import keyword_baseline_score, score_match

FAMILIES = [
    {"name": "Backend", "mandatory": ["python", "fastapi", "sql", "pytest", "rest-api"],
     "preferred": ["docker", "postgresql"],
     "text": "python fastapi sql pytest rest api backend services docker postgresql",
     "related": "python flask rest api sql pytest docker microservices",
     "wrong": "java spring boot oracle backend engineer microservices"},
    {"name": "AI/ML", "mandatory": ["python", "scikit-learn", "pandas", "numpy", "sql"],
     "preferred": ["pytorch", "mlflow"],
     "text": "python scikit-learn pandas numpy sql machine learning models pytorch mlflow",
     "related": "python pandas numpy statistics regression models sql",
     "wrong": "excel powerpoint reporting analyst dashboards presentations"},
    {"name": "Frontend", "mandatory": ["javascript", "react", "html", "css", "typescript"],
     "preferred": ["nextjs", "tailwind"],
     "text": "javascript react html css typescript frontend components nextjs tailwind",
     "related": "javascript vue html css frontend components interfaces",
     "wrong": "wordpress php themes plugins website maintenance"},
    {"name": "Data", "mandatory": ["sql", "python", "pandas", "etl", "statistics"],
     "preferred": ["airflow", "dbt"],
     "text": "sql python pandas etl statistics data pipelines airflow dbt",
     "related": "sql excel statistics reporting data cleaning analysis",
     "wrong": "sales crm leads outreach quotas accounts"},
]

# (id suffix, label, mandatory matched, preferred matched, years, text kind)
# Ids are alphabetical, so baseline ties resolve in listed id order:
# stuffed/sparse resumes tie with stronger ones on keyword overlap.
TEMPLATES = [
    ("m-ideal", 3, 5, 2, 2, "job"),
    ("n-strong", 3, 5, 1, 2, "related"),
    ("o-adjacent", 2, 4, 2, 2, "related"),
    ("a-stuffed", 1, 3, 0, 0, "stuffed"),
    ("b-sparse", 1, 3, 0, 0, "sparse"),
    ("c-rampup", 2, 3, 2, 2, "related"),
    ("d-freshgrad", 1, 2, 2, 0, "sparse"),
    ("e-adjacent", 1, 2, 1, 1, "related"),
    ("f-hardneg", 0, 1, 0, 2, "wrong"),
    ("g-unrelated", 0, 0, 0, 5, "wrong"),
]


def build_candidates(family):
    texts = {
        "job": family["text"],
        "related": family["related"],
        "stuffed": (family["text"] + " ") * 6,
        "sparse": " ".join(family["mandatory"][:2]) + " coursework project",
        "wrong": family["wrong"],
    }
    candidates = []
    for suffix, label, n_mand, n_pref, years, kind in TEMPLATES:
        candidates.append({
            "id": f"{family['name']}-{suffix}",
            "label": label,
            "skills": family["mandatory"][:n_mand] + family["preferred"][:n_pref],
            "years": years,
            "text": texts[kind],
        })
    return candidates


def precision_at_k(labels, k=5):
    return sum(1 for label in labels[:k] if label >= 2) / k


def ndcg_at_k(labels, k=10):
    dcg = sum((2 ** label - 1) / math.log2(rank + 2)
              for rank, label in enumerate(labels[:k]))
    ideal = sorted(labels, reverse=True)
    idcg = sum((2 ** label - 1) / math.log2(rank + 2)
               for rank, label in enumerate(ideal[:k]))
    return dcg / idcg if idcg else 0.0


def main():
    totals = {"baseline": [0.0, 0.0], "hybrid": [0.0, 0.0]}
    for family in FAMILIES:
        candidates = build_candidates(family)
        baseline = sorted(
            candidates,
            key=lambda c: (-keyword_baseline_score(c["skills"], family["mandatory"]), c["id"]),
        )
        hybrid = sorted(
            candidates,
            key=lambda c: (-score_match(
                c["skills"], family["mandatory"], family["preferred"],
                job_text=family["text"], resume_text=c["text"],
                candidate_years=c["years"], required_years=2)["score"], c["id"]),
        )
        for name, ranked in (("baseline", baseline), ("hybrid", hybrid)):
            labels = [c["label"] for c in ranked]
            totals[name][0] += precision_at_k(labels, 5)
            totals[name][1] += ndcg_at_k(labels, 10)
    n = len(FAMILIES)
    print("| Ranker | Precision@5 | NDCG@10 |")
    print("|---|---|---|")
    for name in ("baseline", "hybrid"):
        p5, ndcg = totals[name][0] / n, totals[name][1] / n
        label = "Keyword baseline" if name == "baseline" else "Hybrid matcher"
        print(f"| {label} | {p5:.3f} | {ndcg:.3f} |")


if __name__ == "__main__":
    main()
