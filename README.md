# resume-matcher-ai

Applied AI & Machine Learning virtual internship project: a reproducible resume-to-job matching system built entirely on synthetic data. It ranks candidates for a job with explainable skill matching, serves results through FastAPI, and includes fairness and safety checks. No real personal data and no paid API keys are required; everything runs on a normal laptop CPU.

## 3-step setup

1. Clone and enter the repo: `git clone https://github.com/sarbulandali/resume-matcher-ai.git && cd resume-matcher-ai`
2. Create a venv and install pinned deps: `python -m venv .venv` then activate it (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on macOS/Linux) and run `pip install -r requirements.txt`
3. Generate data and run tests: `python src/matcher/data_gen.py` then `python -m pytest -q`

Expected sample output: `{'candidates': 300, 'jobs': 60, 'outcomes': 1200}` and all tests passing. Running the generator twice with seed 42 produces byte-identical JSONL files under `data/synthetic/`.

## Layout

- `src/matcher/data_gen.py` - seeded synthetic candidates (300), jobs (60) and outcomes (1,200) with messy skill strings, aliases and sparse fresh-grad profiles
- `src/matcher/taxonomy/` - Week 2 skill normalizer and resume parsing
- `src/matcher/ranking/` - Week 3 hybrid matcher and evaluation metrics
- `src/matcher/api/` - Week 3 FastAPI routes
- `src/matcher/safety/` - Week 4 fairness checks and prompt guardrails
- `tests/` - reproducibility, taxonomy, ranking, API and safety tests
- `docs/` - RFC, data dictionary, model card and walkthrough
- `requirements.txt` - pinned versions; `.env.example` - placeholder config only, never real keys

## Design principles

- Deterministic first: fixed seeds, sorted JSON keys, temporal train/test splits to avoid leakage.
- Explainable ranking: every score breaks down into matched/missing skills, not a black box.
- Fairness by design: protected attributes are never ranking features; selection-rate gaps are measured and reported.
- Safe advice: career suggestions are grounded in the candidate's own skills and refuse discriminatory or deceptive requests.
