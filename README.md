# 📄 Machine Learning Resume Screening System

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0%2B-red)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-0.24%2B-orange)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-green)

A Natural Language Processing (NLP) system designed to automate candidate shortlisting. This application mathematically compares thousands of resumes against a given Job Description (JD) to recommend the best candidates, reducing recruiter workload and improving hiring accuracy. 

Supported by a custom Machine Learning model trained on **2,400+ real-world resumes**.

---

## 🎯 Key Features
- **Natural Language Parsing:** Automatically cleans resumes by removing stop words, special characters, and formatting anomalies.
- **Skill Extraction Pipeline:** Scans text to extract explicit technical and soft skills.
- **TF-IDF & Cosine Similarity:** Transforms text data into dense numerical vectors to mathematically score candidate relevance.
- **Skill Gap Analysis:** Notifies recruiters of exactly which required skills the candidate possesses (Matched) and lacks (Missing).
- **Interactive UI:** A highly intuitive, web-based Streamlit application.

---

## 🛠️ Technology Stack
- **Core Language:** Python
- **Machine Learning & NLP:** Scikit-learn, NLTK
- **Data Manipulation:** Pandas, NumPy
- **Frontend / UI:** Streamlit
- **Serialization:** Pickle

---

## 📊 Dataset
The model was trained on the `snehaanbhawal/resume-dataset` from Kaggle, consisting of unstructured text from over 2,400 distinct professional resumes spanning various categories including IT, Data Science, Sales, Consulting, and Engineering.

*(Note: Ensure `Resume.csv` is loaded into the project root directory before retraining)*

---

## 🚀 Getting Started

### 1. Installation
Clone the repository and install the required dependencies:
```bash
git clone https://github.com/your-username/resume-screening-system.git
cd resume-screening-system
pip install -r requirements.txt
```

### 2. (Optional) Retrain the Model
If you add new data to `Resume.csv`, you can rebuild the `.pkl` ML models:
```bash
python train_model.py
```
*This script will generate `tfidf_vectorizer.pkl` and `processed_resumes.pkl`.*

### 3. Launch the Application
Start the Streamlit application:
```bash
streamlit run app.py
```
Navigate to `http://localhost:8501/` in your browser.

---

## 💡 Usage Example
1. Copy a Job Description matching your hiring criteria. For example:
> *"We are looking for a Data Scientist with 3+ years of experience in Python, SQL, and Machine Learning. Experience with Pandas, Sci-kit Learn and NLP is required."*
2. Paste it into the **Job Description** text area in the web app.
3. Click **Screen Resumes**.
4. Review the top candidates ranked by mathematically-calculated fit percentages, alongside their explicit Skill Gap analysis!

---

## 📝 License
This project is licensed under the MIT License.
