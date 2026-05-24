import streamlit as st
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import numpy as np

st.set_page_config(page_title='Energy Consumption Predictor', layout='centered')
st.title('Energy Consumption Prediction App')

# Load the original dataset to fit the preprocessors (LabelEncoder and StandardScaler)
# This ensures consistency with how the model was trained
try:
    original_df = pd.read_csv('train_energy_data.csv')
except FileNotFoundError:
    st.error('`train_energy_data.csv` not found. Please ensure it is in the same directory as this script.')
    st.stop()

# Initialize and fit LabelEncoders for categorical columns
le_building_type = LabelEncoder()
le_day_of_week = LabelEncoder()

original_df['Building Type'] = le_building_type.fit_transform(original_df['Building Type'])
original_df['Day of Week'] = le_day_of_week.fit_transform(original_df['Day of Week'])

# Prepare data for StandardScaler fitting
X_original = original_df.drop('Energy Consumption', axis=1)

# Initialize and fit StandardScaler
scaler = StandardScaler()
scaler.fit(X_original)

# Load the trained model
try:
    model = joblib.load('energy_consumption_pred_model.pkl')
except FileNotFoundError:
    st.error('`energy_consumption_pred_model.pkl` not found. Please ensure the model file is available.')
    st.stop()

st.markdown('### Enter the building details to predict energy consumption')

# Streamlit input widgets
building_type = st.selectbox('Building Type', le_building_type.classes_)
square_footage = st.number_input('Square Footage', min_value=100, max_value=100000, value=5000)
number_of_occupants = st.slider('Number of Occupants', min_value=1, max_value=200, value=50)
appliances_used = st.slider('Appliances Used (in hours)', min_value=0, max_value=100, value=20)
average_temperature = st.number_input('Average Temperature (in Celsius)', min_value=-20.0, max_value=40.0, value=20.0, step=0.1)
day_of_week = st.selectbox('Day of Week', le_day_of_week.classes_)

if st.button('Predict Energy Consumption'):
    # Encode categorical features
    encoded_building_type = le_building_type.transform([building_type])[0]
    encoded_day_of_week = le_day_of_week.transform([day_of_week])[0]

    # Create a DataFrame for prediction
    input_data = pd.DataFrame([[encoded_building_type, square_footage, number_of_occupants, 
                                appliances_used, average_temperature, encoded_day_of_week]],
                              columns=X_original.columns)

    # Scale the input features
    scaled_input_data = scaler.transform(input_data)

    # Make prediction
    prediction = model.predict(scaled_input_data)[0]

    st.success(f'### Predicted Energy Consumption: {prediction:.2f} kWh')
    st.balloons()

st.markdown('Made with ❤️ by Suraj Rastogi')

