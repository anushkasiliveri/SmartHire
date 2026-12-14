"""Generate a small SYNTHETIC resume dataset so the project runs out of the box.

For real results, download the Kaggle 'Resume Dataset' (UpdatedResumeDataSet.csv,
columns: Category, Resume) and save it as data/resume_dataset.csv.
"""
import random
import pandas as pd

CATEGORY_SKILLS = {
    "Data Science": ["python", "machine learning", "pandas", "numpy", "scikit-learn", "statistics",
                     "deep learning", "sql", "data visualization", "nlp", "tensorflow"],
    "Web Development": ["html", "css", "javascript", "react", "node.js", "typescript", "rest api",
                        "angular", "git", "sql", "mongodb"],
    "Java Developer": ["java", "spring boot", "sql", "rest api", "hibernate", "maven", "junit",
                       "microservices", "git", "mysql"],
    "DevOps Engineer": ["docker", "kubernetes", "aws", "jenkins", "linux", "ci/cd", "terraform",
                        "git", "bash", "azure"],
    "Testing": ["selenium", "manual testing", "junit", "pytest", "test cases", "jira", "agile",
                "sql", "unit testing", "api testing"],
    "HR": ["recruitment", "talent acquisition", "onboarding", "payroll", "communication",
           "employee engagement", "excel", "sourcing", "leadership"],
}
COMMON = ["communication", "teamwork", "git", "excel", "agile", "problem solving"]
TEMPLATES = [
    "Experienced professional with hands-on knowledge of {s}. Worked on projects using {s2}.",
    "Skills: {s}. Completed internship where I applied {s2} to real business problems.",
    "Built and delivered solutions with {s}. Familiar with {s2}. Strong team player.",
    "Career objective: grow as a specialist. Technical skills include {s} and {s2}.",
]


def generate(n_per_class: int = 60, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for cat, skills in CATEGORY_SKILLS.items():
        for _ in range(n_per_class):
            own = rng.sample(skills, rng.randint(4, 7))
            noise = rng.sample(COMMON, rng.randint(1, 3))
            # 15% of resumes borrow skills from another category (makes the task non-trivial)
            if rng.random() < 0.15:
                other = rng.choice([c for c in CATEGORY_SKILLS if c != cat])
                noise += rng.sample(CATEGORY_SKILLS[other], 3)
            text = " ".join(rng.choice(TEMPLATES).format(s=", ".join(own[:3] + noise[:1]),
                                                       s2=", ".join(own[3:] + noise[1:]))
                            for _ in range(3))
            rows.append({"Category": cat, "Resume": text})
    return pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    generate().to_csv("data/resume_dataset.csv", index=False)
    print("Sample dataset written to data/resume_dataset.csv")
