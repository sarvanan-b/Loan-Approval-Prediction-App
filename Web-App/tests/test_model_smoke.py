import os
import pickle
import numpy as np


def test_model_loads_and_predicts():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    webapp_dir = os.path.dirname(current_dir)

    model_path = os.path.join(webapp_dir, 'models', 'loan_approval_model.pkl')
    encoders_path = os.path.join(webapp_dir, 'models', 'label_encoders.pkl')

    assert os.path.exists(model_path), f"Missing model file: {model_path}"
    assert os.path.exists(encoders_path), f"Missing encoders file: {encoders_path}"

    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(encoders_path, 'rb') as f:
        encoders = pickle.load(f)

    assert 'education' in encoders and 'self_employed' in encoders and 'loan_status' in encoders

    # Build a minimal valid feature vector matching training order
    # [no_of_dependents, education, self_employed, income_annum, loan_amount,
    #  loan_term, cibil_score, residential_assets_value, commercial_assets_value,
    #  luxury_assets_value, bank_asset_value]

    education_encoded = encoders['education'].transform(['Graduate'])[0]
    self_emp_encoded = encoders['self_employed'].transform(['No'])[0]

    features = [
        0,                     # no_of_dependents
        education_encoded,     # education
        self_emp_encoded,      # self_employed
        500000,                # income_annum
        200000,                # loan_amount
        10,                    # loan_term
        750,                   # cibil_score
        1000000,               # residential_assets_value
        500000,                # commercial_assets_value
        100000,                # luxury_assets_value
        300000                 # bank_asset_value
    ]

    X = np.array(features).reshape(1, -1)

    # Should not raise and should return valid proba vector
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)

    assert y_pred.shape == (1,)
    assert y_proba.shape[0] == 1 and y_proba.shape[1] >= 2


