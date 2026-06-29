## Disease Prediction From Medical Data

The **Disease Prediction From Medical Data** is a Machine Learning-based web application developed to predict the likelihood of **Heart Disease**, **Diabetes**, and **Breast Cancer** using patient medical data. The system analyzes user-provided health parameters and generates disease predictions using trained classification models. It provides a simple, interactive, and user-friendly interface built with **Streamlit**, making disease prediction fast and accessible.
The project applies multiple Machine Learning algorithms, including **Logistic Regression, Support Vector Machine (SVM), Random Forest, and XGBoost**. Each disease model is trained, evaluated, and the best-performing model is selected and saved for prediction. The application also includes data preprocessing, feature scaling, model evaluation, and real-time prediction.
The entire project was developed in a **Python Virtual Environment (myenv)** to ensure isolated dependency management, package compatibility, and reproducibility of the project across different systems.

---

# Features
* Predicts Heart Disease
* Predicts Diabetes
* Predicts Breast Cancer
* Interactive Streamlit web interface
* Real-time prediction
* Automatic feature scaling
* Multiple Machine Learning algorithms
* Best model selection based on accuracy
* Clean and responsive user interface

---

# Technologies Used
* Python
* Streamlit
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* Joblib

---

# Machine Learning Algorithms
* Logistic Regression
* Support Vector Machine (SVM)
* Random Forest
* XGBoost

---

# Datasets Used
* Heart Disease Dataset (UCI Machine Learning Repository)
* PIMA Indians Diabetes Dataset
* Breast Cancer Wisconsin Diagnostic Dataset

---

# Project Structure
```text
Disease-Prediction-System
│
├── app.py
├── requirements.txt
├── README.md
│
├── data
│   ├── heart.csv
│   ├── diabetes.csv
│   └── breast_cancer.csv
│
├── models
│   ├── heart_model.pkl
│   ├── heart_scaler.pkl
│   ├── diabetes_model.pkl
│   ├── diabetes_scaler.pkl
│   ├── breast_model.pkl
│   └── breast_scaler.pkl
│
├── notebooks
│   ├── heart_eda.py
│   ├── train_heart_model.py
│   ├── train_diabetes_model.py
│   └── train_breast_model.py
│
├── screenshots
│
└── myenv
```

---

# Installation
1. Clone the repository.
2. Create a virtual environment.
In terminal,
python -m venv myenv

3. Activate the virtual environment.
myenv\Scripts\activate


4. Install dependencies.
pip install -r requirements.txt

5. Run the application.
streamlit run app.py
---

# How It Works

1. The user selects a disease prediction module.
2. The user enters the required medical parameters.
3. The application preprocesses and scales the input data.
4. The trained Machine Learning model predicts the disease status.
5. The prediction result is displayed instantly through the Streamlit interface.

---

# Conclusion

The  Disease Prediction From Medical Data demonstrates the practical application of Machine Learning in healthcare by predicting multiple diseases from patient data. It combines data preprocessing, model training, evaluation, and deployment into a single interactive web application. Using a virtual environment ensures consistent dependency management and makes the project easy to run and maintain across different development systems.
