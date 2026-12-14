import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="CreditScore risk", page_icon="📊", layout="wide")

st.markdown("""
<style>
.stApp {background-color:#f4f7fb;}
.block-container {max-width:1150px;padding-top:2rem;}
.hero {background:linear-gradient(120deg,#102a43,#176b87);padding:28px;border-radius:18px;color:white;}
.hero h1 {color:white;margin:0;}
.hero p {color:#e6f4f7;}
div[data-testid="stMetric"] {background:white;padding:16px;border-radius:12px;border:1px solid #e5eaf0;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>📊 CreditScore risk</h1>
<p>AI-powered credit risk prediction dashboard</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load("credit_score_model.joblib")

try:
    model = load_model()
    st.success("Prediction model loaded successfully")
except Exception as e:
    st.error("Model file not found. Upload credit_score_model.joblib in the notebook and run again.")
    st.stop()

st.subheader("Applicant Details")
st.write("Enter the applicant information below.")

with st.form("applicant_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        person_age = st.number_input("Age", 18, 100, 30)
        person_income = st.number_input("Annual income", min_value=0, value=50000, step=1000)
        person_home_ownership = st.selectbox("Home ownership", ["RENT","OWN","MORTGAGE","OTHER"])
        person_emp_length = st.number_input("Employment length (years)", 0.0, 60.0, 5.0, 0.5)
    with c2:
        loan_intent = st.selectbox("Loan purpose", ["PERSONAL","EDUCATION","MEDICAL","VENTURE","HOMEIMPROVEMENT","DEBTCONSOLIDATION"])
        loan_grade = st.selectbox("Loan grade", ["A","B","C","D","E","F","G"], index=1)
        loan_amnt = st.number_input("Loan amount", min_value=0, value=10000, step=500)
        loan_int_rate = st.number_input("Interest rate (%)", 0.0, 100.0, 10.0, 0.25)
    with c3:
        loan_percent_income = st.number_input("Loan / income ratio", 0.0, 10.0, 0.20, 0.01)
        cb_person_default_on_file = st.selectbox("Previous default recorded", ["N","Y"])
        cb_person_cred_hist_length = st.number_input("Credit history length (years)", 0, 80, 5)

    submitted = st.form_submit_button("Predict Credit Risk", use_container_width=True)

if submitted:
    applicant = pd.DataFrame([{
        "person_age": person_age,
        "person_income": person_income,
        "person_home_ownership": person_home_ownership,
        "person_emp_length": person_emp_length,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_default_on_file": cb_person_default_on_file,
        "cb_person_cred_hist_length": cb_person_cred_hist_length
    }])
    try:
        applicant = applicant.reindex(columns=list(model.feature_names_in_))
        predicted_class = int(model.predict(applicant)[0])
        default_probability = float(model.predict_proba(applicant)[0][1])

        st.divider()
        st.subheader("Prediction Result")
        m1, m2 = st.columns(2)
        m1.metric("Estimated default probability", f"{default_probability:.1%}")
        m2.metric("Model output", "Higher predicted risk" if predicted_class == 1 else "Lower predicted risk")
        st.progress(min(max(default_probability, 0.0), 1.0))
        if predicted_class == 1:
            st.warning("The model predicts a higher likelihood of default for this example.")
        else:
            st.success("The model predicts a lower likelihood of default for this example.")
    except Exception as err:
        st.error(f"Prediction error: {err}")

st.divider()
st.caption("credit scoring risk predicting system.")
