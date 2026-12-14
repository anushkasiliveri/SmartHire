"""Career guidance: predicted role + skill gap + learning suggestions."""
import os
import joblib

from src.preprocess import clean_text
from src.skills import extract_skills
import json

MODEL_PATH = "models/best_model.joblib"
PROFILE_PATH = "models/category_skills.json"

LEARNING_TIPS = {
    "python": "Practice with Python basics + small projects (Kaggle Learn / CS50P).",
    "machine learning": "Take Andrew Ng's ML Specialization; implement models with scikit-learn.",
    "deep learning": "Try the deeplearning.ai Deep Learning Specialization or fast.ai.",
    "sql": "Practice queries on LeetCode/HackerRank SQL sets.",
    "docker": "Containerize one of your own projects and push it to Docker Hub.",
    "kubernetes": "Follow the official Kubernetes basics tutorial (minikube).",
    "aws": "Do the AWS Cloud Practitioner learning path.",
    "react": "Build a small CRUD app following the official React docs.",
    "git": "Learn branching/PRs and publish projects on GitHub.",
    "statistics": "Revise probability, hypothesis testing and distributions (Khan Academy).",
    "nlp": "Build a text-classification project with spaCy / Hugging Face.",
    "tensorflow": "Follow the TensorFlow/Keras beginner tutorials.",
}


def load_model():
    return joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


def predict_category(model, resume_text: str, top_k: int = 3):
    """Return list of (category, probability-like score) for the top_k categories."""
    if model is None:
        return []
    x = [clean_text(resume_text)]
    clf = model.named_steps["clf"]
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(x)[0]
    else:  # LinearSVC -> use decision function, softmax-normalise
        import numpy as np
        d = model.decision_function(x)[0]
        d = d * 3  # temperature scaling so scores are easier to read
        e = np.exp(d - d.max())
        scores = e / e.sum()
    ranked = sorted(zip(clf.classes_, scores), key=lambda t: t[1], reverse=True)
    return [(str(c), float(s)) for c, s in ranked[:top_k]]


def skill_gap(resume_text: str, target_category: str):
    """Skills typical for the target role that the resume lacks."""
    profiles = {}
    if os.path.exists(PROFILE_PATH):
        with open(PROFILE_PATH) as f:
            profiles = json.load(f)
    target = set(profiles.get(target_category, []))
    have = extract_skills(resume_text)
    return sorted(target - have), sorted(target & have)


def suggestions(missing):
    return [(m, LEARNING_TIPS.get(m, f"Search for a beginner course + mini project on '{m}'.")) for m in missing]
