"""Explainable hybrid ranker: skill overlap + TF-IDF + experience fit.

score = 0.55*required + 0.15*preferred + 0.20*tfidf + 0.10*experience
Mandatory cap: missing >=50% of required skills caps score at 0.49.
Protected attributes are never features.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from matcher.taxonomy.normalizer import extract_skills, normalize_skills

WEIGHTS = {"required_overlap": 0.55, "preferred_overlap": 0.15, "tfidf_cosine": 0.20, "experience_fit": 0.10}
MANDATORY_CAP = 0.49
_TOKEN = re.compile(r"[a-z0-9+#.]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())


def tfidf_cosine(text_a: str, text_b: str, corpus: list[str] | None = None) -> float:
    docs = corpus or [text_a, text_b]
    n = len(docs)
    df = Counter()
    for doc in docs:
        df.update(set(_tokens(doc)))
    def vector(text: str) -> dict[str, float]:
        counts = Counter(_tokens(text))
        total = max(sum(counts.values()), 1)
        return {t: (c / total) * (math.log((1 + n) / (1 + df[t])) + 1.0) for t, c in counts.items()}
    va, vb = vector(text_a), vector(text_b)
    dot = sum(va[t] * vb.get(t, 0.0) for t in va)
    na = math.sqrt(sum(v * v for v in va.values()))
    nb = math.sqrt(sum(v * v for v in vb.values()))
    return dot / (na * nb) if na and nb else 0.0


def experience_fit(years_exp: float, target_years: float = 2.0) -> float:
    if target_years <= 0:
        return 1.0
    return max(0.0, min(1.0, float(years_exp or 0) / target_years))


def score_candidate(candidate: dict, job: dict, corpus: list[str] | None = None) -> dict:
    cand_skills = set(normalize_skills(candidate.get("raw_skills", [])))
    if candidate.get("resume_text"):
        cand_skills.update(extract_skills(candidate["resume_text"])["canonical_skills"])
    required = set(normalize_skills(job.get("required_skills", [])))
    preferred = set(normalize_skills(job.get("preferred_skills", [])))
    matched_required = sorted(cand_skills & required)
    missing_required = sorted(required - cand_skills)
    matched_preferred = sorted(cand_skills & preferred)
    req_overlap = len(matched_required) / len(required) if required else 0.0
    pref_overlap = len(matched_preferred) / len(preferred) if preferred else 0.0
    job_text = " ".join([job.get("title", ""), *job.get("required_skills", []), *job.get("preferred_skills", [])])
    tfidf = tfidf_cosine(candidate.get("resume_text", ""), job_text, corpus)
    exp = experience_fit(candidate.get("years_exp", 0), job.get("target_years", 2.0))
    breakdown = {"required_overlap": round(req_overlap, 4), "preferred_overlap": round(pref_overlap, 4), "tfidf_cosine": round(tfidf, 4), "experience_fit": round(exp, 4)}
    score = sum(WEIGHTS[k] * breakdown[k] for k in WEIGHTS)
    cap_applied = bool(required) and req_overlap < 0.5
    if cap_applied:
        score = min(score, MANDATORY_CAP)
    breakdown["mandatory_cap_applied"] = cap_applied
    tip = (f"Learn {missing_required[0]} and add a small project using it to close the main gap." if missing_required else "Strong coverage of required skills; highlight project evidence for them.")
    return {"candidate_id": candidate.get("candidate_id"), "job_id": job.get("job_id"), "score": round(score, 4), "matched_required": matched_required, "missing_required": missing_required, "matched_preferred": matched_preferred, "score_breakdown": breakdown, "upskilling_tip": tip}


def rank_candidates(candidates: list[dict], job: dict, top_k: int = 10) -> list[dict]:
    corpus = [c.get("resume_text", "") for c in candidates]
    scored = [score_candidate(c, job, corpus) for c in candidates]
    scored.sort(key=lambda r: (-r["score"], str(r["candidate_id"])))
    return scored[:top_k]


def precision_at_k(ranked_labels: list[int], k: int = 10, relevant: int = 2) -> float:
    top = ranked_labels[:k]
    return sum(1 for label in top if label >= relevant) / max(len(top), 1)


def ndcg_at_k(ranked_labels: list[int], k: int = 10) -> float:
    def dcg(labels: list[int]) -> float:
        return sum((2 ** label - 1) / math.log2(i + 2) for i, label in enumerate(labels[:k]))
    ideal = dcg(sorted(ranked_labels, reverse=True))
    return dcg(ranked_labels) / ideal if ideal else 0.0
