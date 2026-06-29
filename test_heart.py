import joblib
import numpy as np

heart_model = joblib.load("models/heart_model.pkl")
heart_scaler = joblib.load("models/heart_scaler.pkl")

# Put your Streamlit values here
input_data = np.array([[
    63,1,3,145,233,1,0,150,1,2.3,0,0,1
]])

input_data = heart_scaler.transform(input_data)

prediction = heart_model.predict(input_data)

print("Prediction =", prediction)