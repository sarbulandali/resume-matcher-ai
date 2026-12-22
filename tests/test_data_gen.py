import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from matcher.data_gen import generate_dataset

def test_seed_42_is_byte_identical():
    run1 = generate_dataset(seed=42)
    run2 = generate_dataset(seed=42)
    assert run1 == run2

def test_counts_and_schema():
    data = generate_dataset(seed=42)
    assert len(data["candidates"]) == 300
    assert len(data["jobs"]) == 60
    assert len(data["outcomes"]) == 1200
    assert {"candidate_id", "city", "years_exp", "raw_skills", "resume_text"} <= data["candidates"][0].keys()
    assert {"job_id", "title", "required_skills", "preferred_skills", "created_at"} <= data["jobs"][0].keys()
    assert all(o["shortlisted"] in (0, 1) for o in data["outcomes"])

def test_different_seed_differs():
    assert generate_dataset(seed=42) != generate_dataset(seed=7)
