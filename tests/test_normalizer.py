import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pytest
from matcher.taxonomy.normalizer import extract_skills, load_taxonomy, normalize_skills

def skills(text):
    return extract_skills(text)["canonical_skills"]

def test_taxonomy_size():
    tax = load_taxonomy()
    assert len(tax) >= 60
    assert sum(len(v) for v in tax.values()) >= 80

def test_messy_aliases():
    assert skills("NodeJS, Vue 3, C++, sklearn") == ["c++", "node", "scikit-learn", "vue"]

def test_canonical_forms():
    assert skills("Node.js, Vue.js, C++, scikit-learn") == ["c++", "node", "scikit-learn", "vue"]

def test_google_is_not_go():
    assert "go" not in skills("Google Sheets & good leadership")
    assert "leadership" in skills("Google Sheets & good leadership")

def test_react_is_not_r():
    assert skills("React") == ["react"]

def test_standalone_short_tokens():
    assert skills("Go, R, C, AI") == ["ai", "c", "go", "r"]

def test_punctuation_skills():
    assert skills("C# and .NET and ASP.NET") == [".net", "c#"]

def test_cpp_not_c():
    assert skills("C++") == ["c++"]

def test_duplicates_unique_sorted():
    assert skills("Python python PYTHON, SQL, python") == ["python", "sql"]

def test_empty_text():
    assert extract_skills("") == {"canonical_skills": [], "matched_aliases": []}
    assert extract_skills("   ") == {"canonical_skills": [], "matched_aliases": []}

def test_case_and_spacing():
    assert skills("  PYTHON ,  sql  ,Machine-Learning ") == ["machine learning", "python", "sql"]

def test_alias_variants():
    assert skills("JS, TS, Postgres, k8s, ML") == ["javascript", "kubernetes", "machine learning", "postgresql", "typescript"]

def test_matched_aliases_raw():
    result = extract_skills("I use NodeJS and sklearn")
    assert "NodeJS" in result["matched_aliases"]
    assert "sklearn" in result["matched_aliases"]

def test_no_false_positive_inside_words():
    assert skills("pythonic javascripts") == []

def test_normalize_skills_list():
    assert normalize_skills(["NodeJS", "Vue 3", "unknown-tool"]) == ["node", "vue"]

@pytest.mark.parametrize("text,expected", [
    ("Docker and Kubernetes on AWS", ["aws", "docker", "kubernetes"]),
    ("FastAPI with PostgreSQL and Redis", ["fastapi", "postgresql", "redis"]),
    ("Excel, Power BI and Tableau", ["excel", "power bi", "tableau"]),
])
def test_resume_sentences(text, expected):
    assert skills(text) == expected
