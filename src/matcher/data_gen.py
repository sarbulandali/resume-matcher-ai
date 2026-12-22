"""Deterministic synthetic data generator. Seed=42 gives byte-identical output."""
from __future__ import annotations
import json, random
from datetime import datetime, timedelta, timezone
from pathlib import Path

CITIES = ["Lahore", "Karachi", "Islamabad", "Faisalabad", "Rawalpindi", "Multan", "Peshawar", "Remote"]
SKILL_VARIANTS = {
    "python": ["Python", "python ", "PYTHON", "py"],
    "sql": ["SQL", "sql", "Sql "],
    "javascript": ["JavaScript", "JS", "javascript"],
    "node": ["Node.js", "NodeJS", "node"],
    "react": ["React", "react.js", "ReactJS"],
    "machine learning": ["Machine Learning", "ML", "machine-learning"],
    "fastapi": ["FastAPI", "fastapi"],
    "docker": ["Docker", "docker "],
    "git": ["Git", "git", "GitHub"],
    "excel": ["Excel", "MS Excel"],
    "communication": ["Communication", "communication"],
    "data analysis": ["Data Analysis", "data-analysis", "Analytics"],
}
TITLES = ["Data Analyst", "ML Engineer", "Backend Developer", "Frontend Developer", "Data Scientist", "AI Intern"]
BASE_DATE = datetime(2026, 1, 1, tzinfo=timezone.utc)

def _messy(rng, skill):
    return rng.choice(SKILL_VARIANTS[skill])

def generate_dataset(seed=42, n_candidates=300, n_jobs=60, n_outcomes=1200):
    rng = random.Random(seed)
    skills = sorted(SKILL_VARIANTS)
    candidates = []
    for i in range(1, n_candidates + 1):
        years_exp = rng.choice([0, 0, 1, 1, 2, 3, 4, 5, 7, 10])
        k = rng.randint(1, 3) if years_exp == 0 else rng.randint(3, 8)
        raw = [_messy(rng, s) for s in rng.sample(skills, k)]
        city = rng.choice(CITIES)
        candidates.append({"candidate_id": f"C{i:04d}", "city": city, "years_exp": years_exp, "raw_skills": raw, "resume_text": f"Candidate based in {city} with {years_exp} years of experience. Skills: {', '.join(raw)}."})
    jobs = []
    for j in range(1, n_jobs + 1):
        required = rng.sample(skills, rng.randint(3, 5))
        rest = [s for s in skills if s not in required]
        preferred = rng.sample(rest, rng.randint(1, 3))
        jobs.append({"job_id": f"J{j:03d}", "title": rng.choice(TITLES), "required_skills": [_messy(rng, s) for s in required], "preferred_skills": [_messy(rng, s) for s in preferred], "created_at": (BASE_DATE + timedelta(days=rng.randint(0, 179))).isoformat()})
    lookup = {v.strip().lower(): k for k, vs in SKILL_VARIANTS.items() for v in vs}
    canon = lambda values: {lookup.get(v.strip().lower(), v.strip().lower()) for v in values}
    outcomes = []
    for _ in range(n_outcomes):
        cand, job = rng.choice(candidates), rng.choice(jobs)
        overlap = len(canon(cand["raw_skills"]) & canon(job["required_skills"]))
        score = overlap / max(len(job["required_skills"]), 1) + min(cand["years_exp"], 5) * 0.04
        outcomes.append({"candidate_id": cand["candidate_id"], "job_id": job["job_id"], "applied_at": (BASE_DATE + timedelta(days=rng.randint(0, 181), hours=rng.randint(0, 23))).isoformat(), "shortlisted": 1 if score + rng.uniform(-0.15, 0.15) > 0.45 else 0})
    outcomes.sort(key=lambda r: (r["applied_at"], r["candidate_id"], r["job_id"]))
    return {"candidates": candidates, "jobs": jobs, "outcomes": outcomes}

def write_jsonl(dataset, out_dir="data/synthetic"):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, rows in dataset.items():
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
        counts[name] = len(rows)
    return counts

if __name__ == "__main__":
    print(write_jsonl(generate_dataset(seed=42)))
