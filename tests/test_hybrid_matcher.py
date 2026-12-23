"""Deterministic tests for the Week 3 hybrid matcher."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from matcher.ranking.hybrid_matcher import (
    keyword_baseline_score,
    load_config,
    rank_candidates,
    score_match,
)

MANDATORY = ["python", "fastapi", "sql", "pytest"]
PREFERRED = ["docker", "postgresql"]
JOB_TEXT = "Junior Python FastAPI engineer building REST APIs with SQL and Pytest"


def test_config_weights_sum_to_one():
    config = load_config()
    assert abs(sum(config["weights"].values()) - 1.0) < 1e-9
    assert config["mandatory_cap"] == {"threshold": 0.50, "cap_score": 55.0}


def test_perfect_match_scores_near_100_and_explains():
    result = score_match(
        MANDATORY + PREFERRED, MANDATORY, PREFERRED,
        job_text=JOB_TEXT, resume_text=JOB_TEXT,
        candidate_years=2, required_years=2,
    )
    assert 95.0 <= result["score"] <= 100.0
    assert result["matched_required_skills"] == sorted(MANDATORY)
    assert result["missing_required_skills"] == []
    assert result["mandatory_cap_applied"] is False


def test_mandatory_cap_limits_buzzword_resume():
    # Only 1 of 4 mandatory skills, but every preferred skill, perfect
    # text similarity and experience: uncapped would exceed 55.
    result = score_match(
        ["python"] + PREFERRED, MANDATORY, PREFERRED,
        job_text=JOB_TEXT, resume_text=JOB_TEXT,
        candidate_years=5, required_years=2,
    )
    assert result["mandatory_cap_applied"] is True
    assert result["score"] == 55.0
    assert result["missing_required_skills"] == ["fastapi", "pytest", "sql"]


def test_no_cap_at_exactly_half_mandatory_coverage():
    result = score_match(["python", "sql"], MANDATORY, [])
    assert result["mandatory_cap_applied"] is False


def test_score_and_components_stay_in_bounds():
    cases = [
        ([], MANDATORY, PREFERRED),
        (["java", "spring-boot"], MANDATORY, PREFERRED),
        (MANDATORY, MANDATORY, PREFERRED),
        (["python"] * 50, MANDATORY, PREFERRED),  # keyword stuffing
    ]
    for skills, mandatory, preferred in cases:
        result = score_match(skills, mandatory, preferred,
                             job_text=JOB_TEXT, resume_text="python " * 100)
        assert 0.0 <= result["score"] <= 100.0
        for component in result["components"].values():
            assert 0.0 <= component["value"] <= 1.0
            assert 0.0 <= component["contribution_points"] <= 100.0 * component["weight"] + 0.01


def test_related_experience_beats_keyword_baseline_tie():
    # Both miss FastAPI; the Flask REST candidate has stronger text
    # similarity and preferred skills, so hybrid ranks them first
    # while the pure keyword baseline ties them.
    job = {"mandatory_skills": MANDATORY, "preferred_skills": PREFERRED,
           "text": JOB_TEXT, "required_years": 2}
    flask_dev = {"id": "flask", "skills": ["python", "sql", "pytest", "docker"],
                 "text": "Python Flask REST APIs with SQL Pytest and Docker",
                 "years": 2}
    data_dev = {"id": "data", "skills": ["python", "sql", "pytest"],
                "text": "Python data analysis dashboards and reports",
                "years": 2}
    assert keyword_baseline_score(flask_dev["skills"], MANDATORY) == \
        keyword_baseline_score(data_dev["skills"], MANDATORY)
    ranked = rank_candidates(job, [data_dev, flask_dev])
    assert ranked[0]["candidate_id"] == "flask"


def test_hard_negative_scores_below_strong_match():
    strong = score_match(["python", "sql", "pytest"], MANDATORY, PREFERRED)
    hard_negative = score_match(["java", "spring-boot", "oracle"],
                                MANDATORY, PREFERRED)
    assert hard_negative["score"] < strong["score"]
    assert hard_negative["matched_required_skills"] == []
