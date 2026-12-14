# SmartHire - Resume Matching and Career Guidance using Machine Learning

An AI/ML internship project that (1) ranks resumes against a job description and
(2) gives candidates career guidance: best-fit roles, skill gaps and learning suggestions.

## Features
- **Resume classification (ML):** TF-IDF + 4 compared models (Logistic Regression, Linear SVM, Naive Bayes, Random Forest); the best model by F1 is saved automatically.
- **Resume-JD matching:** TF-IDF cosine similarity (65%) + skill overlap (35%), weights adjustable in the app.
- **Skill extraction:** 50+ skills with synonyms (e.g. `sklearn` -> scikit-learn, `JS` -> javascript).
- **Career guidance:** predicted career paths with confidence, missing skills and how to learn them.
- **Inputs:** PDF, DOCX and TXT resumes. **Output:** ranked table, chart, CSV export.
- **Streamlit web app** + unit tests.

## Project structure
```
SmartHire/
├── app.py                # Streamlit app
├── data/                 # resume_dataset.csv (Category, Resume)
├── models/               # best_model.joblib, category_skills.json
├── reports/              # metrics.csv, confusion_matrix.png, classification_report.txt
├── src/
│   ├── preprocess.py     # text cleaning
│   ├── skills.py         # skill dictionary + extraction
│   ├── parser.py         # PDF/DOCX/TXT reader
│   ├── train.py          # train + compare models
│   ├── matcher.py        # resume <-> JD scoring
│   ├── guidance.py       # role prediction, skill gap, tips
│   └── sample_data.py    # synthetic demo data generator
├── sample_resumes/
├── tests/test_basic.py
└── requirements.txt
```

## Setup (Windows)
```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.train
streamlit run app.py
```
(Mac/Linux: `python3 -m venv .venv && source .venv/bin/activate`.)

## Dataset
Kaggle **"Resume Dataset"** by Snehaan Bhawal (resumes from livecareer.com): 2,484 resumes in 24 job categories
(e.g. INFORMATION-TECHNOLOGY, HR, ENGINEERING, FINANCE, TEACHER). The `Resume_str` and `Category` columns of
`Resume.csv` are saved as `data/resume_dataset.csv` (columns `Category`, `Resume`).
`python -m src.train` also accepts the original `Resume.csv` format (`Resume_str` column).
If no dataset file exists, a small synthetic demo dataset is generated automatically.

## Results
80/20 stratified train-test split, TF-IDF (1-2 grams) features, 24 classes:

| Model | Accuracy | F1 (weighted) |
|---|---|---|
| **Linear SVM (best)** | **70.4%** | **0.690** |
| Random Forest | 69.6% | 0.666 |
| Logistic Regression | 63.6% | 0.608 |
| Naive Bayes | 54.3% | 0.496 |

Full details: `reports/metrics.csv`, `reports/classification_report.txt`, `reports/confusion_matrix.png`.
With 24 overlapping categories (e.g. FINANCE / BANKING / ACCOUNTANT) some confusion is expected.

## Screenshots
Add your screenshots to the `screenshots/` folder and link them here:
```
![Ranking](screenshots/ranking.png)
![Career Guidance](screenshots/guidance.png)
```

## Sample files for testing
`sample_resumes/` contains fictional resumes and a job description to try the matching tab.

## How the matching score works
Final score = 0.65 x TF-IDF cosine similarity + 0.35 x (matched JD skills / total JD skills).
The weights are design choices, not validated hiring criteria.

## Limitations and ethics
- Scanned/image PDFs are not OCR processed.
- Keyword/skill matching can miss synonyms not in the dictionary.
- Never rank using sensitive traits (gender, age, religion, etc.). Scores support, not replace, human review.

## Future work
Sentence-transformer embeddings, OCR, bias evaluation, SQLite history, deployment on Streamlit Community Cloud.

## Run tests
```
python -m pytest
```
