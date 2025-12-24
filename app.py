import streamlit as st
import pickle

# Load model and vectorizer
model = pickle.load(open("fake_job_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

with open("model_accuracy.txt", "r") as f:
    model_accuracy = float(f.read())


st.title("🕵️ Fake Job Detection System")
st.write("Enter job details to check whether the job is Real or Fake")

job_title = st.text_input("Job Title")
job_description = st.text_area("Job Description")
company_profile = st.text_area("Company Profile")
requirements = st.text_area("Requirements")

if st.button("Check Job"):

    # Combine all user inputs
    combined_text = job_title + " " + job_description + " " + company_profile + " " + requirements

    if combined_text.strip() == "":
        st.warning("Please enter job details")
    else:
        # Convert text to vector
        text_vector = vectorizer.transform([combined_text])

        # Get prediction probabilities
        prediction_probs = model.predict_proba(text_vector)[0]
        classes = model.classes_

        # Identify indexes safely
        fake_index = list(classes).index(1)
        real_index = list(classes).index(0)

        fake_prob = prediction_probs[fake_index] * 100
        real_prob = prediction_probs[real_index] * 100

        # Fraud-style decision rule
        st.write(f"🔎 Real Probability: {real_prob:.2f}%")
        st.write(f"🔎 Fake Probability: {fake_prob:.2f}%")

        if fake_prob >= 25:
             st.error(
                    "⚠️ This job shows **suspicious patterns**.\n\n"
                    f"Fake Confidence: {fake_prob:.2f}%\n\n"
                   "Please verify carefully before trusting this job."
                )
        else:
            st.success(
                f"✅ This job looks REAL\n\n"
                f"Real Confidence: {real_prob:.2f}%"
            )

st.warning(
    "⚠️ Disclaimer:\n\n"
    "This system is NOT 100% accurate.\n"
    "Predictions are based on a machine learning model and should be used "
    "ONLY for reference purposes.\n\n"
    "Please do your own verification before trusting any job offer."
)
