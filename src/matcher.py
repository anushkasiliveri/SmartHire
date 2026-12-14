"""Resume <-> job description matching (TF-IDF + skill overlap)."""
from typing import List, Dict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocess import clean_text
from src.skills import extract_skills

TEXT_WEIGHT = 0.65
SKILL_WEIGHT = 0.35


def match_resumes(job_description: str, resumes: Dict[str, str],
                  text_weight: float = TEXT_WEIGHT, skill_weight: float = SKILL_WEIGHT) -> List[dict]:
    """resumes: {name: raw_text}. Returns a list of result dicts sorted by final score."""
    if not job_description.strip() or not resumes:
        return []
    names = list(resumes)
    docs = [clean_text(job_description)] + [clean_text(resumes[n]) for n in names]
    tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    matrix = tfidf.fit_transform(docs)
    sims = cosine_similarity(matrix[0:1], matrix[1:]).ravel()

    jd_skills = extract_skills(job_description)
    results = []
    for name, sim in zip(names, sims):
        r_skills = extract_skills(resumes[name])
        matched = sorted(jd_skills & r_skills)
        missing = sorted(jd_skills - r_skills)
        overlap = len(matched) / len(jd_skills) if jd_skills else 0.0
        final = text_weight * float(sim) + skill_weight * overlap
        results.append({"resume": name, "final_score": round(final * 100, 1),
                        "text_similarity": round(float(sim) * 100, 1),
                        "skill_overlap": round(overlap * 100, 1),
                        "matched_skills": matched, "missing_skills": missing,
                        "extra_skills": sorted(r_skills - jd_skills)})
    return sorted(results, key=lambda d: d["final_score"], reverse=True)
