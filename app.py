import streamlit as st
import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity
from train_model import clean_resume_text, extract_skills

st.set_page_config(page_title="Resume Screening System", page_icon="📄", layout="wide")

@st.cache_resource
def load_models():
    try:
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            tfidf = pickle.load(f)
        df_resumes = pd.read_pickle('processed_resumes.pkl')
        return tfidf, df_resumes
    except Exception as e:
        st.error(f"Error loading models: {e}. Please ensure train_model.py has been run.")
        return None, None

def get_skill_gap(jd_skills, resume_skills):
    jd_set = set([s.strip() for s in jd_skills.split(',') if s.strip()])
    res_set = set([s.strip() for s in resume_skills.split(',') if s.strip()])
    
    matched = jd_set.intersection(res_set)
    missing = jd_set.difference(res_set)
    return list(matched), list(missing)

def main():
    st.title("📄 ML Resume Screening System")
    st.markdown("Automate candidate shortlisting based on job descriptions.")

    tfidf, df_resumes = load_models()
    
    if tfidf is None or df_resumes is None:
        return

    st.subheader("📝 Job Description")
    jd_text = st.text_area("Paste the job description here...", height=200, placeholder="e.g. Looking for a Data Scientist with 4 years in Python, Machine Learning, SQL, and Pandas.")

    if st.button("Screen Resumes", type="primary"):
        if not jd_text.strip():
            st.warning("Please enter a job description.")
            return
            
        with st.spinner("Analyzing resumes..."):
            cleaned_jd = clean_resume_text(jd_text)
            jd_skills = extract_skills(cleaned_jd)
            jd_vector = tfidf.transform([cleaned_jd])
            
            resume_vectors = tfidf.transform(df_resumes['Cleaned_Resume'])
            
            similarities = cosine_similarity(jd_vector, resume_vectors).flatten()
            df_resumes['Similarity_Score'] = similarities * 100
            
            ranked_resumes = df_resumes.sort_values(by='Similarity_Score', ascending=False)
            
            st.success(f"Successfully screened {len(df_resumes)} resumes!")
            
            st.subheader("🏆 Top Ranked Candidates")
            
            for idx, row in ranked_resumes.iterrows():
                score = row['Similarity_Score']
                
                with st.expander(f"🏅 Candidate {row.get('ID', idx)} - {row.get('Category', 'Unknown')} (Match: {score:.1f}%)"):
                    matched_skills, missing_skills = get_skill_gap(jd_skills, row['Extracted_Skills'])
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("**✅ Matched Skills**")
                        if matched_skills:
                            st.write(", ".join(matched_skills))
                        else:
                            st.write("None")
                    with col2:
                        st.markdown("**❌ Missing Skills (Skill Gap)**")
                        if missing_skills:
                            st.write(", ".join(missing_skills))
                        else:
                            st.write("None")
                    
                    st.markdown("**Candidate Skills Identified:**")
                    st.write(row['Extracted_Skills'] if row['Extracted_Skills'] else "No technical skills found")
                    
                    st.markdown("**Original Resume Snippet:**")
                    st.write(row['Resume_str'][:500] + "...")

if __name__ == '__main__':
    main()
