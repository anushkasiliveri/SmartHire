"""Train and compare resume-category classifiers.

Usage:  python -m src.train
Reads data/resume_dataset.csv (columns: Category, Resume). If missing, creates a synthetic sample.
Outputs: models/best_model.joblib, reports/metrics.csv, reports/confusion_matrix.png,
         reports/classification_report.txt
"""
import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, ConfusionMatrixDisplay,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.preprocess import clean_text
from src.sample_data import generate
from src.skills import extract_skills
import json
from collections import Counter

DATA_PATH = "data/resume_dataset.csv"
MODEL_PATH = "models/best_model.joblib"


def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        print("No dataset found -> generating synthetic sample data (replace with Kaggle data!)")
        os.makedirs("data", exist_ok=True)
        generate().to_csv(DATA_PATH, index=False)
    df = pd.read_csv(DATA_PATH)
    if "Resume" not in df.columns and "Resume_str" in df.columns:  # Kaggle 'Resume.csv' format
        df = df.rename(columns={"Resume_str": "Resume"})
    df = df.dropna(subset=["Category", "Resume"])
    df["clean"] = df["Resume"].apply(clean_text)
    return df


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Linear SVM": LinearSVC(),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    }


def build_profiles(df, top_n=12):
    """For each category: the skills most common in its resumes (used for skill-gap analysis)."""
    profiles = {}
    for cat, grp in df.groupby("Category"):
        counts = Counter()
        for text in grp["Resume"]:
            counts.update(extract_skills(text))
        profiles[cat] = [skill for skill, c in counts.most_common(top_n) if c / len(grp) >= 0.10]
    with open("models/category_skills.json", "w") as f:
        json.dump(profiles, f, indent=2)
    print("Saved category skill profiles to models/category_skills.json")


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["Category"], test_size=0.2, random_state=42, stratify=df["Category"])

    results, fitted = [], {}
    for name, clf in get_models().items():
        pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True)),
                         ("clf", clf)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="weighted", zero_division=0)
        results.append({"model": name, "accuracy": accuracy_score(y_test, pred),
                        "precision": p, "recall": r, "f1": f1})
        fitted[name] = (pipe, pred)
        print(f"{name:22s} acc={results[-1]['accuracy']:.3f}  f1={f1:.3f}")

    res = pd.DataFrame(results).sort_values("f1", ascending=False)
    res.round(4).to_csv("reports/metrics.csv", index=False)
    best = res.iloc[0]["model"]
    pipe, pred = fitted[best]
    print(f"\nBest model: {best}")

    with open("reports/classification_report.txt", "w") as f:
        f.write(f"Best model: {best}\n\n" + classification_report(y_test, pred, zero_division=0))
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, xticks_rotation=45, cmap="Blues")
    ax.set_title(f"Confusion matrix - {best}")
    plt.tight_layout()
    plt.savefig("reports/confusion_matrix.png", dpi=150)

    build_profiles(df)
    joblib.dump(pipe, MODEL_PATH, compress=3)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
