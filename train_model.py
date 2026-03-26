import pandas as pd
import numpy as np
import re
import pickle
import os
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Predefined skills to extract from resume text since skill extraction models can be heavy
TECH_SKILLS = [
    'python', 'sql', 'machine learning', 'data science', 'nlp', 'deep learning',
    'java', 'c++', 'javascript', 'react', 'node.js', 'aws', 'azure', 'gcp',
    'docker', 'kubernetes', 'tensorflow', 'pytorch', 'scikit-learn', 'pandas',
    'numpy', 'keras', 'git', 'linux', 'bash', 'tableau', 'power bi', 'excel',
    'agile', 'scrum', 'project management', 'communication', 'leadership'
]

def clean_resume_text(text):
    """
    Cleans resume text by removing urls, special characters, and extra spaces.
    Converts text to lowercase.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Remove URLs
    text = re.sub(r'http\S+\s*', ' ', text)
    # Remove RT and cc
    text = re.sub('RT|cc', ' ', text)
    # Remove hashtags
    text = re.sub(r'#\S+', '', text)
    # Remove mentions
    text = re.sub(r'@\S+', '  ', text)
    # Remove special characters
    text = re.sub(r'[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', text)
    text = re.sub(r'[^\x00-\x7f]',r' ', text) 
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove stop words
    words = text.split()
    cleaned_words = [word for word in words if word not in stop_words]
    return ' '.join(cleaned_words)

def extract_skills(text):
    """
    Extracts predefined skills found in the text.
    """
    text = text.lower()
    found_skills = [skill for skill in TECH_SKILLS if skill in text]
    return ", ".join(found_skills)

def load_data():
    """
    Tries to load Resume.csv, otherwise returns a mock dataset.
    """
    # Specifically handling the Kaggle Snehaanbhawal/resume-dataset structure
    file_path = "Resume.csv"
    if os.path.exists(file_path):
        print(f"Loading dataset from {file_path}...")
        try:
            df = pd.read_csv(file_path)
            # The Kaggle dataset usually has 'Resume_str' for text and 'Category' for Job Role.
            if 'Resume_str' in df.columns:
                return df[['ID', 'Category', 'Resume_str']].copy()
            else:
                print("Dataset doesn't have 'Resume_str' column. Using raw format.")
                return df
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
    
    print("Resume.csv not found or unreadable. Using mock dataset.")
    data = {
        'ID': [1, 2, 3, 4, 5],
        'Category': ['Data Science', 'Web Developer', 'DevOps', 'Project Manager', 'Machine Learning'],
        'Resume_str': [
            "Experienced Data Scientist with 4 years in Python, Machine Learning, SQL, and Pandas. Developed predictive models.",
            "Full Stack Web Developer. Skilled in JavaScript, React, Node.js, and MongoDB. Built responsive web applications.",
            "DevOps Engineer with expertise in AWS, Docker, Kubernetes, and Linux administration. Implementing CI/CD pipelines.",
            "Certified Project Manager with strong Agile and Scrum experience. Excellent communication and leadership skills.",
            "Machine Learning Engineer specialized in deep learning, NLP, TensorFlow, PyTorch, and Python. Published 2 NLP papers."
        ]
    }
    return pd.DataFrame(data)

def main():
    print("Starting Resume Pipeline...")
    df = load_data()
    
    # Check if necessary columns exist
    text_col = 'Resume_str' if 'Resume_str' in df.columns else df.columns[-1]
    
    print("Cleaning resume texts...")
    df['Cleaned_Resume'] = df[text_col].apply(clean_resume_text)
    
    print("Extracting skills...")
    df['Extracted_Skills'] = df['Cleaned_Resume'].apply(extract_skills)
    
    print("Vectorizing text data...")
    tfidf = TfidfVectorizer(max_features=1000)
    # Fit the vectorizer on the cleaned resume texts
    tfidf.fit(df['Cleaned_Resume'])
    
    # Save the vectorizer and processed data
    print("Saving models to pkl files...")
    with open('tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(tfidf, f)
        
    df.to_pickle('processed_resumes.pkl')
    
    print("Pipeline completed successfully! Saved tfidf_vectorizer.pkl and processed_resumes.pkl.")

if __name__ == '__main__':
    main()
