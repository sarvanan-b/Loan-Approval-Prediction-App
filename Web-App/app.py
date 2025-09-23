from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import os
import sys

app = Flask(__name__)

# Load the trained model and label encoders
def load_model():
    try:
        # Get the directory of the current script
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # Load from Web-App/models
        model_path = os.path.join(current_dir, 'models', 'loan_approval_model.pkl')
        encoders_path = os.path.join(current_dir, 'models', 'label_encoders.pkl')
        
        # Convert to absolute paths
        model_path = os.path.abspath(model_path)
        encoders_path = os.path.abspath(encoders_path)
        
        print(f"Loading model from: {model_path}")
        print(f"Loading encoders from: {encoders_path}")
        
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        with open(encoders_path, 'rb') as f:
            encoders = pickle.load(f)
        
        return model, encoders
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

# Load model and encoders at startup
model, encoders = load_model()

if model is None or encoders is None:
    print("Failed to load model. Please ensure the model files exist.")
    sys.exit(1)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        data = request.form
        
        # Clean and prepare input features
        def clean_number(value):
            # Remove commas and convert to int
            if isinstance(value, str):
                return int(value.replace(',', ''))
            return int(value)
        
        # Prepare input features in the same order as training
        features = [
            int(data['no_of_dependents']),
            data['education'],
            data['self_employed'],
            clean_number(data['income_annum']),
            clean_number(data['loan_amount']),
            int(data['loan_term']),
            int(data['cibil_score']),
            clean_number(data['residential_assets_value']),
            clean_number(data['commercial_assets_value']),
            clean_number(data['luxury_assets_value']),
            clean_number(data['bank_asset_value'])
        ]
        
        # Encode categorical features
        education_encoder = encoders['education']
        self_employed_encoder = encoders['self_employed']
        
        # Transform categorical features
        features[1] = education_encoder.transform([features[1]])[0]  # education
        features[2] = self_employed_encoder.transform([features[2]])[0]  # self_employed
        
        # Convert to numpy array and reshape
        features_array = np.array(features).reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(features_array)[0]
        prediction_proba = model.predict_proba(features_array)[0]
        
        # Decode prediction
        loan_status_encoder = encoders['loan_status']
        prediction_label = loan_status_encoder.inverse_transform([prediction])[0]
        
        # Get confidence score
        confidence = max(prediction_proba) * 100
        
        result = {
            'prediction': prediction_label,
            'confidence': round(confidence, 2),
            'approved': prediction_label == 'Approved'
        }
        
        return render_template('result.html', result=result)
        
    except Exception as e:
        print(f"Prediction error: {e}")
        return render_template('error.html', error=str(e))

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
