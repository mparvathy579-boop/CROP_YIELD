
from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Project folder path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')


# Home Page
@app.route('/')
def home():
    return render_template('index.html')


# About Page
@app.route('/about')
def about():
    return render_template('about.html')


# Crop Details Page
@app.route('/details', methods=['POST'])
def details():

    crop = request.form.get('crop')

    if not crop:
        return "Please select a crop"

    return render_template('details.html', crop=crop)


# Prediction Route
@app.route('/predict', methods=['POST'])
def predict():

    crop = request.form.get('crop')

    if not crop:
        return "Please select a crop"

    # Supported crop models
    crop_models = {
        'Rice': 'rice_model.pkl',
        'Potato': 'potato_model.pkl',
        'Wheat': 'wheat_model.pkl',
        'Cotton': 'cotton_model.pkl',
        'Maize': 'maize_model.pkl',
        'Sugarcane': 'sugarcane_model.pkl'
    }

    if crop not in crop_models:
        return "Invalid crop selected"

    # Load selected model
    model_path = os.path.join(MODEL_DIR, crop_models[crop])

    if not os.path.exists(model_path):
        return "Model file not found: " + model_path

    try:

        model = joblib.load(model_path)

        form_data = request.form

        # Numeric columns
        numeric_columns = [
            'N',
            'P',
            'K',
            'Soil_pH',
            'Soil_Moisture',
            'Organic_Carbon',
            'Temperature',
            'Humidity',
            'Rainfall',
            'Sunlight_Hours',
            'Wind_Speed',
            'Altitude',
            'Fertilizer_Used',
            'Pesticide_Used'
        ]

        numeric_values = {}

        # Convert numeric values
        for column in numeric_columns:

            value = form_data.get(column, '').strip()

            # Wind Speed and Altitude are optional
            if column in ('Wind_Speed', 'Altitude') and value == '':
                numeric_values[column] = float('nan')

            elif value == '':
                return "Please enter " + column

            else:
                numeric_values[column] = float(value)

        # Categorical columns
        categorical_columns = [
            'Soil_Type',
            'Region',
            'Season',
            'Irrigation_Type'
        ]

        categorical_values = {}

        for column in categorical_columns:

            value = form_data.get(column, '').strip()

            if value == '':
                return "Please select " + column

            categorical_values[column] = value

        # Prepare input data for model
        input_data = pd.DataFrame([{
            'N': numeric_values['N'],
            'P': numeric_values['P'],
            'K': numeric_values['K'],
            'Soil_pH': numeric_values['Soil_pH'],
            'Soil_Moisture': numeric_values['Soil_Moisture'],
            'Organic_Carbon': numeric_values['Organic_Carbon'],
            'Soil_Type': categorical_values['Soil_Type'],
            'Temperature': numeric_values['Temperature'],
            'Humidity': numeric_values['Humidity'],
            'Rainfall': numeric_values['Rainfall'],
            'Sunlight_Hours': numeric_values['Sunlight_Hours'],
            'Wind_Speed': numeric_values['Wind_Speed'],
            'Region': categorical_values['Region'],
            'Altitude': numeric_values['Altitude'],
            'Season': categorical_values['Season'],
            'Irrigation_Type': categorical_values['Irrigation_Type'],
            'Fertilizer_Used': numeric_values['Fertilizer_Used'],
            'Pesticide_Used': numeric_values['Pesticide_Used']
        }])

        # Predict crop yield
        prediction = model.predict(input_data)[0]

        # Display only 8 selected inputs
        input_details = {
            'Nitrogen': numeric_values['N'],
            'Phosphorus': numeric_values['P'],
            'Potassium': numeric_values['K'],
            'Region': categorical_values['Region'],
            'Season': categorical_values['Season'],
            'Fertilizer Used': numeric_values['Fertilizer_Used'],
            'Pesticide Used': numeric_values['Pesticide_Used'],
            'Irrigation Type': categorical_values['Irrigation_Type']
        }

        # Show result page
        return render_template(
            'result.html',
            crop=crop,
            prediction=round(float(prediction), 2),
            input_details=input_details
        )

    except ValueError:
        return "Please enter valid numeric values."

    except Exception as e:
        return "Prediction Error: " + str(e)


# Run Flask Application
if __name__ == '__main__':
    app.run(debug=True)
