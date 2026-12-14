from src.preprocess import clean_text
from src.skills import extract_skills
from src.matcher import match_resumes


def test_clean_text_keeps_tech_tokens():
    out = clean_text("I know C++ and Node.js! Email me at a@b.com")
    assert "c++" in out and "node.js" in out and "a@b.com" not in out


def test_extract_skills_synonyms():
    s = extract_skills("Worked with sklearn, PyTorch and JS")
    assert {"scikit-learn", "pytorch", "javascript"} <= s


def test_matcher_ranks_relevant_resume_first():
    jd = "Looking for Python machine learning engineer with pandas and sql"
    resumes = {"good.txt": "Python developer, machine learning, pandas, SQL projects",
               "bad.txt": "Recruitment and payroll executive with onboarding experience"}
    res = match_resumes(jd, resumes)
    assert res[0]["resume"] == "good.txt"
    assert res[0]["final_score"] > res[1]["final_score"]
