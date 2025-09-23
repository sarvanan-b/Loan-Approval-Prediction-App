# Loan Approval Prediction Web Application

A Flask web application that predicts loan approval status using a trained Random Forest machine learning model.

## Features

- **Modern Web Interface**: Beautiful, responsive design with Bootstrap 5
- **Real-time Prediction**: Instant loan approval predictions
- **High Accuracy**: 98.2% accuracy using Random Forest model
- **User-friendly Form**: Intuitive input form with validation
- **Detailed Results**: Shows prediction with confidence score
- **Mobile Responsive**: Works on all devices

## Prerequisites

- Python 3.7 or higher
- pip (Python package installer)

## Installation

1. **Navigate to the Web-App directory:**
   ```bash
   cd Web-App
   ```

2. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure the ML model is saved:**
   - Run the Jupyter notebook in the `Ml-Model` folder
   - Execute the last cell to save the trained model and encoders

## Running the Application

1. **Start the Flask application:**
   ```bash
   python app.py
   ```

2. **Open your web browser and go to:**
   ```
   http://localhost:5000
   ```

## Usage

1. **Fill out the loan application form** with the following information:
   - Personal details (dependents, education, employment status)
   - Financial information (income, loan amount, loan term)
   - Asset information (residential, commercial, luxury, bank assets)
   - CIBIL score

2. **Click "Predict Loan Approval"** to get instant results

3. **View the prediction** with confidence score and detailed information

## Model Information

- **Algorithm**: Random Forest Classifier
- **Accuracy**: 98.2%
- **Features**: 11 input features
- **Training Data**: 4,269 loan applications
- **Test Split**: 80% training, 20% testing

## Input Features

1. Number of Dependents
2. Education Level (Graduate/Not Graduate)
3. Self Employed Status (Yes/No)
4. Annual Income
5. Loan Amount
6. Loan Term (Years)
7. CIBIL Score (300-900)
8. Residential Assets Value
9. Commercial Assets Value
10. Luxury Assets Value
11. Bank Asset Value

## File Structure

```
Web-App/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── templates/            # HTML templates
│   ├── base.html         # Base template
│   ├── index.html        # Home page with form
│   ├── result.html       # Prediction results
│   └── error.html        # Error page
└── static/
    └── style.css         # Custom CSS styling
```

## Troubleshooting

### Model Loading Issues
- Ensure the model files (`loan_approval_model.pkl` and `label_encoders.pkl`) exist in the `Web-App/models` folder
- Run the notebook/script in `Ml-Model` (e.g., `save_model.py`) to generate these files if they don't exist

### Port Already in Use
- If port 5000 is busy, change the port in `app.py`:
  ```python
  app.run(debug=True, host='0.0.0.0', port=5001)  # Change to different port
  ```

### Form Validation Errors
- Ensure all required fields are filled
- CIBIL score must be between 300-900
- All numeric fields should contain valid numbers

## API Endpoints

- `GET /` - Home page with loan application form
- `POST /predict` - Process form data and return prediction

## Technologies Used

- **Backend**: Flask (Python web framework)
- **Frontend**: HTML5, CSS3, Bootstrap 5, JavaScript
- **Machine Learning**: scikit-learn, pandas, numpy
- **Model**: Random Forest Classifier
- **Styling**: Custom CSS with gradients and animations

## License

This project is for educational and demonstration purposes.
