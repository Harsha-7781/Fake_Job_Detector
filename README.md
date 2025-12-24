# Fake Job Detection System 🕵️‍♂️

This is a machine learning–based mini project that predicts whether a job posting is **Real or Fake** using Natural Language Processing (NLP).

## 📌 Features
- User inputs job details (title, description, company profile, requirements)
- Predicts Real / Fake job
- Displays confidence scores
- Shows warning for suspicious jobs
- Includes disclaimer for ethical use

## 🧠 Technologies Used
- Python
- Scikit-learn
- NLP (TF-IDF Vectorization)
- Streamlit

## ⚙️ How It Works
1. Job details are combined into a single text
2. Text is vectorized using TF-IDF
3. A Logistic Regression model predicts job authenticity
4. Probability-based logic is used to classify jobs

## ▶️ How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
