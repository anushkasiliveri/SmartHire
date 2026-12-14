"""SmartHire - Streamlit app.  Run:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from src.guidance import load_model, predict_category, skill_gap, suggestions
from src.matcher import match_resumes
from src.parser import read_resume

st.set_page_config(page_title="SmartHire", page_icon="📄", layout="wide")
st.title("📄 SmartHire")
st.caption("Resume Matching and Career Guidance using Machine Learning")

model = load_model()
tab1, tab2 = st.tabs(["🔎 Resume Matching (for recruiters)", "🧭 Career Guidance (for candidates)"])

with tab1:
    c1, c2 = st.columns(2)
    jd = c1.text_area("Paste the job description", height=250)
    files = c2.file_uploader("Upload resumes (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"],
                             accept_multiple_files=True, key="match_files")
    with st.expander("Score weights"):
        tw = st.slider("Text similarity weight", 0.0, 1.0, 0.65, 0.05)
        sw = 1.0 - tw
        st.write(f"Skill overlap weight: **{sw:.2f}**")
    if st.button("Rank resumes", type="primary"):
        if not jd.strip() or not files:
            st.warning("Please add a job description and at least one resume.")
        else:
            resumes = {f.name: read_resume(f, f.name) for f in files}
            results = match_resumes(jd, resumes, tw, sw)
            df = pd.DataFrame(results)
            st.subheader("Ranking")
            show = df.copy()
            show["matched_skills"] = show["matched_skills"].apply(", ".join)
            show["missing_skills"] = show["missing_skills"].apply(", ".join)
            st.dataframe(show[["resume", "final_score", "text_similarity", "skill_overlap",
                               "matched_skills", "missing_skills"]], use_container_width=True)
            st.bar_chart(df.set_index("resume")["final_score"])
            st.download_button("Download CSV", show.to_csv(index=False), "smarthire_results.csv")
    st.info("Scores are decision-support only, not a prediction of job performance. "
            "Human review is required.")

with tab2:
    up = st.file_uploader("Upload your resume", type=["pdf", "docx", "txt"], key="guide_file")
    if up:
        text = read_resume(up, up.name)
        if model is None:
            st.error("No trained model found. Run `python -m src.train` first.")
        else:
            preds = predict_category(model, text)
            st.subheader("Best-fit career paths")
            for cat, score in preds:
                st.write(f"**{cat}** - {score*100:.1f}% confidence")
            top = preds[0][0]
            missing, have = skill_gap(text, top)
            st.subheader(f"Skill gap for: {top}")
            st.write("✅ Skills you have:", ", ".join(have) or "-")
            st.write("❌ Skills to build:", ", ".join(missing) or "None - great coverage!")
            if missing:
                st.subheader("How to learn them")
                for skill, tip in suggestions(missing):
                    st.write(f"- **{skill}**: {tip}")
