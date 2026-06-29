import streamlit as st
import numpy as np
import joblib

st.set_page_config(
    page_title="Multi Disease Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>

/* Main background */
.stApp{
    background-color:#f5f7fa;
}

/* Sidebar */
section[data-testid="stSidebar"]{
    background-color:#0E1117;
}

/* Sidebar text */
section[data-testid="stSidebar"] *{
    color:white;
}

/* Buttons */
div.stButton > button:first-child{
    background-color:#FF4B4B;
    color:white;
    border-radius:10px;
    height:50px;
    width:100%;
    font-size:18px;
    font-weight:bold;
}

div.stButton > button:hover{
    background-color:#E63946;
}

/* Headers */
h1,h2,h3{
    color:#1D3557;
}

/* Success */
div[data-testid="stSuccess"]{
    background-color:#d4edda;
}

/* Error */
div[data-testid="stAlert"]{
    border-radius:10px;
}

</style>
""", unsafe_allow_html=True)
st.markdown("""
<h1 style='text-align:center;color:#1D3557;'>
🏥 Multi Disease Prediction System
</h1>
""", unsafe_allow_html=True)

st.markdown(
"<h4 style='text-align:center;color:gray;'>Predict Heart Disease, Diabetes and Breast Cancer using Machine Learning</h4>",
unsafe_allow_html=True
)
st.sidebar.markdown("---")

st.sidebar.header("📊 Model Accuracies")

st.sidebar.success("Heart Disease : 92%")
st.sidebar.success("Diabetes : 82%")
st.sidebar.success("Breast Cancer : 97.37%")

st.sidebar.markdown("---")

st.sidebar.header("⚙ Algorithms Used")

st.sidebar.write("✔ Logistic Regression")
st.sidebar.write("✔ SVM")
st.sidebar.write("✔ Random Forest")
st.sidebar.write("✔ XGBoost")


#load models
heart_model = joblib.load("models/heart_model.pkl")
heart_scaler = joblib.load("models/heart_scaler.pkl")

diabetes_model = joblib.load("models/diabetes_model.pkl")
diabetes_scaler = joblib.load("models/diabetes_scaler.pkl")

breast_model = joblib.load("models/breast_model.pkl")
breast_scaler = joblib.load("models/breast_scaler.pkl")

selected = st.sidebar.selectbox(
    "Select Disease",
    (
        "Heart Disease Prediction",
        "Diabetes Prediction",
        "Breast Cancer Prediction"
    )
)

if selected == "Heart Disease Prediction":

    st.header("❤️ Heart Disease Prediction")

    col1, col2 = st.columns(2)

    with col1:

        age = st.slider("Age", 1, 100, 30)

        sex = st.selectbox(
            "Sex",
            ("Female", "Male")
        )
        sex = 0 if sex == "Female" else 1

        cp = st.selectbox(
         "Chest Pain Type",
         [1,2,3,4]
        )

        trestbps = st.slider(
            "Resting Blood Pressure",
            80, 200, 120
        )

        chol = st.slider(
            "Cholesterol",
            100, 600, 200
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar",
            [0, 1]
        )

        restecg = st.selectbox(
            "Rest ECG",
            [0, 1, 2]
        )

    with col2:

        thalach = st.slider(
            "Maximum Heart Rate",
            60, 220, 150
        )

        exang = st.selectbox(
            "Exercise Induced Angina",
            [0, 1]
        )

        oldpeak = st.number_input(
            "Old Peak",
            min_value=0.0,
            max_value=10.0,
            value=1.0
        )

        slope = st.selectbox(
            "Slope",
             [1,2,3]
        )

        ca = st.selectbox(
            "Number of Major Vessels",
             [0,1,2,3]
        )

        thal = st.selectbox(
            "Thal",
            [3,6,7]
        )

    if st.button("Predict Heart Disease"):

        input_data = np.array([[
               age, sex, cp, trestbps,
               chol, fbs, restecg,
               thalach, exang, oldpeak,
               slope, ca, thal
        ]])

        input_data = heart_scaler.transform(input_data)
        prediction = heart_model.predict(input_data)

        if prediction[0] == 1:
            st.error("⚠️ Heart Disease Detected")
        else:
            st.success("✅ No Heart Disease Detected")

if selected == "Diabetes Prediction":

    st.header("🩸 Diabetes Prediction")

    col1, col2 = st.columns(2)

    with col1:

        Pregnancies = st.slider(
            "Pregnancies",
            0, 20, 1
        )

        Glucose = st.slider(
            "Glucose",
            0, 200, 100
        )

        BloodPressure = st.slider(
            "Blood Pressure",
            0, 140, 70
        )

        SkinThickness = st.slider(
            "Skin Thickness",
            0, 100, 20
        )

    with col2:

        Insulin = st.slider(
            "Insulin",
            0, 900, 80
        )

        BMI = st.number_input(
            "BMI",
            min_value=0.0,
            max_value=70.0,
            value=25.0
        )

        DiabetesPedigreeFunction = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            value=0.5
        )

        Age = st.slider(
            "Age",
            1, 100, 30
        )

    if st.button("Predict Diabetes"):

        input_data = np.array([[
            Pregnancies,
            Glucose,
            BloodPressure,
            SkinThickness,
            Insulin,
            BMI,
            DiabetesPedigreeFunction,
            Age
        ]])

        input_data = diabetes_scaler.transform(input_data)

        prediction = diabetes_model.predict(input_data)

        if prediction[0] == 1:
            st.error("⚠️ Diabetic")
        else:
            st.success("✅ Non-Diabetic")


if selected == "Breast Cancer Prediction":

    st.header("🎗 Breast Cancer Prediction")

    col1, col2 = st.columns(2)

    with col1:
        radius_mean = st.number_input("Radius Mean", value=14.0)
        texture_mean = st.number_input("Texture Mean", value=19.0)
        perimeter_mean = st.number_input("Perimeter Mean", value=90.0)
        area_mean = st.number_input("Area Mean", value=600.0)
        smoothness_mean = st.number_input("Smoothness Mean", value=0.1)

    with col2:
        compactness_mean = st.number_input("Compactness Mean", value=0.1)
        concavity_mean = st.number_input("Concavity Mean", value=0.1)
        concave_points_mean = st.number_input("Concave Points Mean", value=0.05)
        symmetry_mean = st.number_input("Symmetry Mean", value=0.18)
        fractal_dimension_mean = st.number_input("Fractal Dimension Mean", value=0.06)

    if st.button("Predict Breast Cancer"):

        # Remaining features filled with average/default values
        input_data = np.array([[
            radius_mean,
            texture_mean,
            perimeter_mean,
            area_mean,
            smoothness_mean,
            compactness_mean,
            concavity_mean,
            concave_points_mean,
            symmetry_mean,
            fractal_dimension_mean,

            0.4, 1.2, 2.8, 40.0, 0.005,
            0.02, 0.03, 0.01, 0.02, 0.003,

            16.0, 25.0, 110.0, 850.0, 0.14,
            0.25, 0.30, 0.12, 0.28, 0.08
        ]])

        input_data = breast_scaler.transform(input_data)

        prediction = breast_model.predict(input_data)

        if prediction[0] == 1:
            st.error("⚠️ Malignant Tumor Detected")
        else:
            st.success("✅ Benign Tumor")


st.markdown("---")

st.markdown(
"""
<div style='text-align:center;color:gray'>
Multi Disease Prediction System
<br>
</div>
""",
unsafe_allow_html=True
)