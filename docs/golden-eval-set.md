# Golden Evaluation Set - Match Quality Test Set

Frozen benchmark to prove the Week 3 hybrid ranker beats keyword search. Every experiment is scored on this exact yardstick; the set is never used for training or tuning.

## 1. Four-tier labeling rubric (0-3)
Boundary rule first: count matched mandatory skills after taxonomy normalization. Reviewers label independently; target >=85% exact agreement, disagreements resolved by the boundary rules below, not by gut feel.

- 3 Ideal shortlist: matches >=80% of mandatory skills AND at least one preferred skill or deployed project evidence. Example (Junior Python/FastAPI role): Python, FastAPI, SQL, Pytest plus a deployed REST API project.
- 2 Strong match: matches 60-79% of mandatory skills, missing skills are adjacent/easy ramp-up. Example: Python, SQL, Flask/Django - missing FastAPI but framework experience transfers.
- 1 Adjacent/stretch: matches 30-59% of mandatory skills or has the core language in a different domain. Example: Python data analysis with Pandas/NumPy but zero backend/API experience.
- 0 Hard negative/mismatch: matches <30% of mandatory skills OR zero core-stack skills regardless of title. Example: 'Backend Engineer' title with Java Spring Boot + Oracle and zero Python for a Python role.
Seniority boundary: a candidate 3+ levels above the role with all skills is capped at 2 (overqualification/retention risk noted separately); a candidate missing the core language can never exceed 1.

## 2. Dataset composition and hard negatives
120 synthetic candidate-job pairs: 30 each across AI/ML, Backend, Frontend and Data role families. Label balance target: 25% label 3, 30% label 2, 25% label 1, 20% label 0. At least 24 hard negatives (similar title, wrong core stack: Java backend vs Python role, React-only vs ML role, Excel-only vs Data Scientist role), 24 sparse fresh-grad resumes (0 years, 1-3 skills, projects/coursework only), 12 seniority-gap pairs, and alias traps (NodeJS/Vue 3/sklearn spellings) so normalization is tested too. Each pair stores candidate_id, job_id, role_family, label, slice tags and a one-line labeling rationale.

## 3. Evaluation slices
Report Precision@10 and NDCG@10 overall and per slice: role family (AI/ML, Backend, Frontend, Data), fresh grad vs experienced, short (<80 words) vs long resume, hard-negative subset, and alias-trap subset. A model that wins overall but collapses on fresh grads or hard negatives is not accepted.

## 4. Governance, versioning and anti-leakage
The frozen file data/eval/golden_pairs.jsonl is immutable once released as golden-v1; its SHA-256 hash is recorded in this document's release commit and checked in tests, so any silent edit fails CI. Changes require a new version (golden-v2) with a changelog - never edit v1 in place. Golden pairs are excluded from all training/tuning data by candidate_id and job_id, and the temporal Jan-Apr/May/Jun split applies to historical outcomes separately. Labels contain no protected attributes; city and name are stripped before labeling to prevent bias leaking into ground truth.
