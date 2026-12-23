"""Hybrid keyword + semantic job matcher (Week 3).

final_score = (0.55*mandatory + 0.20*preferred + 0.15*tfidf_cosine
               + 0.10*experience) * 100
Guardrail: mandatory coverage < 0.50 caps the score at 55.0.
Weights, cap and TF-IDF settings live in config/ranking.json,
not as magic numbers in code.
"""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "ranking.json"


def load_config(path=None):
    with open(path or DEFAULT_CONFIG_PATH, encoding="utf-8") as fh:
        config = json.load(fh)
    total = sum(config["weights"].values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"ranking weights must sum to 1.0, got {total}")
    return config


def _norm(skills):
    return {str(s).strip().lower().replace("_", "-") for s in (skills or []) if str(s).strip()}


def _coverage(candidate, required):
    if not required:
        return 1.0
    return len(candidate & required) / len(required)


def experience_alignment(candidate_years, required_years):
    candidate_years = max(0.0, float(candidate_years or 0))
    required_years = max(0.0, float(required_years or 0))
    if required_years == 0:
        return 1.0
    if candidate_years < required_years:
        return candidate_years / required_years
    # Slight decay for large over-qualification, floored at 0.7.
    return max(0.7, 1.0 - 0.05 * (candidate_years - required_years))


def text_similarity(job_text, resume_text, config=None):
    """TF-IDF cosine similarity; sublinear_tf dampens keyword stuffing."""
    if not (job_text or "").strip() or not (resume_text or "").strip():
        return 0.0
    settings = (config or load_config()).get("tfidf", {})
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:
        return 0.0
    vectorizer = TfidfVectorizer(
        sublinear_tf=settings.get("sublinear_tf", True),
        ngram_range=tuple(settings.get("ngram_range", [1, 2])),
        stop_words=settings.get("stop_words", "english"),
    )
    try:
        matrix = vectorizer.fit_transform([job_text, resume_text])
    except ValueError:  # empty vocabulary after stop-word removal
        return 0.0
    return float(cosine_similarity(matrix[0], matrix[1])[0][0])


def keyword_baseline_score(candidate_skills, mandatory_skills):
    """Pure keyword-overlap baseline used in the benchmark comparison."""
    return round(100.0 * _coverage(_norm(candidate_skills), _norm(mandatory_skills)), 2)


def score_match(candidate_skills, mandatory_skills, preferred_skills=None,
                job_text="", resume_text="", candidate_years=0,
                required_years=0, config=None):
    config = config or load_config()
    weights = config["weights"]
    candidate = _norm(candidate_skills)
    mandatory = _norm(mandatory_skills)
    preferred = _norm(preferred_skills)
    values = {
        "mandatory_skill_coverage": _coverage(candidate, mandatory),
        "preferred_skill_coverage": _coverage(candidate, preferred),
        "text_similarity_cosine": text_similarity(job_text, resume_text, config),
        "experience_alignment": experience_alignment(candidate_years, required_years),
    }
    components = {
        name: {
            "value": round(value, 4),
            "weight": weights[name],
            "contribution_points": round(100.0 * weights[name] * value, 2),
        }
        for name, value in values.items()
    }
    score = sum(c["contribution_points"] for c in components.values())
    cap = config["mandatory_cap"]
    capped = values["mandatory_skill_coverage"] < cap["threshold"]
    if capped:
        score = min(score, float(cap["cap_score"]))
    return {
        "score": round(max(0.0, min(100.0, score)), 2),
        "matched_required_skills": sorted(candidate & mandatory),
        "missing_required_skills": sorted(mandatory - candidate),
        "matched_preferred_skills": sorted(candidate & preferred),
        "components": components,
        "mandatory_cap_applied": capped,
    }


def rank_candidates(job, candidates, config=None):
    """Rank candidate dicts for one job dict; ties break by candidate id."""
    ranked = []
    for candidate in candidates:
        result = score_match(
            candidate.get("skills", []),
            job.get("mandatory_skills", []),
            job.get("preferred_skills", []),
            job_text=job.get("text", ""),
            resume_text=candidate.get("text", ""),
            candidate_years=candidate.get("years", 0),
            required_years=job.get("required_years", 0),
            config=config,
        )
        ranked.append({"candidate_id": candidate.get("id"), **result})
    return sorted(ranked, key=lambda r: (-r["score"], str(r["candidate_id"])))
