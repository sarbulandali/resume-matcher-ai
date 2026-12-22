# RFC-001: Matching Pipeline
Status: Draft - Week 1 | Repo: https://github.com/sarbulandali/resume-matcher-ai

## 1. Context
Recruiters screening hundreds of resumes per role miss strong candidates because the same skill appears as 'Node.js', 'NodeJS' or 'node', and sparse fresh-grad resumes score near zero. The outcome to improve is shortlist quality: Precision@10 and NDCG@10 on held-out applications, with every ranking explainable as matched and missing skills.

## 2. Data inventory
- Candidates: 300 synthetic profiles (candidate_id, city, years_exp, raw_skills, resume_text), seeded (42), no real PII.
- Jobs: 60 roles (job_id, title, required_skills, preferred_skills, created_at) over 6 months.
- Outcomes: 1,200 applications (candidate_id, job_id, applied_at, shortlisted) used as labels.
Risks: synthetic labels encode my own overlap heuristic, so metrics measure pipeline correctness, not real-world hiring validity; city/years_exp can proxy for protected attributes and must never dominate ranking.

## 3. Proposed pipeline
resume text -> parse + normalize skills (taxonomy aliases, case/punctuation folding) -> hybrid score: 0.6 * required-skill overlap + 0.2 * preferred overlap + 0.2 * TF-IDF cosine(resume, job) -> FastAPI /match returns ranked candidates with matched/missing skills and score breakdown. Unknown skills are logged for taxonomy review, never silently dropped. A logistic-regression re-ranker on overlap/TF-IDF/experience features is compared against the rule baseline on a temporal split.

## 4. Alternatives considered
- Pure keyword overlap: transparent but fails on aliases and synonyms.
- Embeddings-only (sentence-transformers): better semantics, but opaque, heavier on low-spec laptops, and harder to explain to recruiters; kept as a later comparison.
- LLM scoring per resume: flexible but costly, non-deterministic and needs paid keys; rejected for this internship. Decision: hybrid rule + TF-IDF first, ML re-ranker second, embeddings only if metrics justify it.

## 5. Evaluation
Temporal split (train on earlier applied_at, test on later) to prevent leakage. Report Precision@10, NDCG@10, ROC-AUC and log-loss for baseline vs hybrid vs re-ranker, plus latency per /match call. Success bar: hybrid beats keyword baseline on NDCG@10 with no protected-attribute features.

## 6. Risks and mitigations
- Bias: exclude gender/age/name features; measure selection-rate gap by city and experience band; report, do not hide.
- Leakage: temporal split; features computed only from data available at applied_at.
- Drift: log unknown skills and score distribution weekly; retrain only on new labelled outcomes.
- Privacy: synthetic data only; .env placeholders; no secrets in repo.

## 7. Rollout and rollback
Ship behind a MATCHER_VERSION flag (v1 keyword, v2 hybrid). Compare metrics in shadow mode first; roll back by flipping the flag to v1, no data migration needed. Each week lands via a reviewed PR into main.
