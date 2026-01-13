import streamlit as st
import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2
import docx2txt
import io

# ================================
# Text Extraction
# ================================

def extract_text_from_pdf(file):
    text = ""
    reader = PyPDF2.PdfReader(file)
    for page in reader.pages:
        text += page.extract_text() or ""
    return text


def extract_text_from_docx(file):
    return docx2txt.process(file)


def extract_resume_text(file, filename):
    if filename.endswith(".pdf"):
        return extract_text_from_pdf(file)
    elif filename.endswith(".docx"):
        return extract_text_from_docx(file)
    return ""


# ================================
# Text Cleaning
# ================================

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)

    stop_words = set(stopwords.words('english'))
    words = [w for w in text.split() if w not in stop_words]

    return " ".join(words)


# ================================
# Resume Ranking
# ================================

def rank_resumes(resumes, resume_names, job_description):
    job_description = clean_text(job_description)
    resumes = [clean_text(r) for r in resumes]

    documents = [job_description] + resumes

    vectorizer = TfidfVectorizer(
        max_df=0.85,
        ngram_range=(1, 2)
    )
    tfidf_matrix = vectorizer.fit_transform(documents)

    similarity_scores = cosine_similarity(
        tfidf_matrix[0:1], tfidf_matrix[1:]
    ).flatten()

    result = pd.DataFrame({
        "Resume": resume_names,
        "Match Score (%)": (similarity_scores * 100).round(2)
    })

    return result.sort_values(by="Match Score (%)", ascending=False)


# ================================
# Streamlit UI
# ================================

st.set_page_config(page_title="AI Resume Shortlisting Tool", layout="wide")

st.title("📄 AI Resume Shortlisting System")
st.write("Upload resumes and enter a job description to rank candidates automatically.")

job_description = st.text_area(
    "📝 Enter Job Description",
    height=200,
    placeholder="Paste job description here..."
)

uploaded_files = st.file_uploader(
    "📂 Upload Resumes (PDF or DOCX)",
    type=["pdf", "docx"],
    accept_multiple_files=True
)

if st.button("🔍 Rank Resumes"):
    if not job_description or not uploaded_files:
        st.warning("Please upload resumes and enter a job description.")
    else:
        resumes = []
        resume_names = []

        for file in uploaded_files:
            text = extract_resume_text(file, file.name)
            if text.strip():
                resumes.append(text)
                resume_names.append(file.name)

        if resumes:
            result = rank_resumes(resumes, resume_names, job_description)
            st.success("✅ Resume ranking completed!")

            st.dataframe(result, use_container_width=True)

            csv = result.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇ Download Results as CSV",
                csv,
                "resume_shortlisting_results.csv",
                "text/csv"
            )
        else:
            st.error("Could not extract text from uploaded resumes.")
