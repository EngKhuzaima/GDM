# =============================================================================
# FILE: predict.py
# PURPOSE: All the machine learning logic lives here — completely separate
#          from the web server. This is intentional: if you ever want to
#          swap the model or test predictions in isolation, you do it here
#          without touching the web server code at all.
#
# THINK OF IT AS: The doctor's brain.
#   app.py asks "what's the result for this patient?"
#   predict.py runs the entire ML pipeline and returns the answer.
#
# TWO FUNCTIONS:
#   load_pipeline()      — loads the .pkl and .h5 files from disk
#   predict_patient()    — takes raw patient data, returns prediction dict
# =============================================================================

import os
import pickle
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Suppress TensorFlow verbose startup messages
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# This import MUST happen before importing IterativeImputer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer


# =============================================================================
# STEP 1 — LOAD THE TRAINED MODEL FILES
# =============================================================================

def load_pipeline():
    """
    Loads the trained model pipeline from disk.

    Returns the pipeline dict if successful, or None if files are missing.
    The pipeline dict contains:
      - imputer        : IterativeImputer trained on the dataset
      - scaler         : StandardScaler fitted on training data
      - feature_cols   : list of the 15 original feature names
      - all_features   : list of 20 features (15 + 5 engineered)
      - rf_model       : trained Random Forest
      - xgb_model      : trained XGBoost
      - lgb_model      : trained LightGBM
      - dnn_model      : trained Keras neural network
      - meta_learner   : trained Logistic Regression (stacking combiner)
    """
    base_dir = os.environ.get('GDM_BASE_DIR', os.path.dirname(os.path.abspath(__file__)))
    pkl_path = os.path.join(base_dir, 'models', 'gdm_hybrid_model_pakistan.pkl')
    h5_path  = os.path.join(base_dir, 'models', 'gdm_dnn_model.h5')

    # Check that files exist before trying to load them
    if not os.path.exists(pkl_path):
        print(f"ERROR: Cannot find {pkl_path}")
        print("  Make sure you downloaded it from Google Colab and placed it")
        print("  in the same folder as app.py")
        return None

    try:
        # Load the main pipeline (all sklearn models + imputer + scaler)
        with open(pkl_path, 'rb') as f:
            pipeline = pickle.load(f)
        print(f"Model pipeline loaded from: {pkl_path}")

        # Load the Keras DNN (it has its own file format)
        if os.path.exists(h5_path):
            import tensorflow as tf
            pipeline['dnn_model'] = tf.keras.models.load_model(h5_path)
            print(f"Neural network loaded from: {h5_path}")
        else:
            print(f"WARNING: {h5_path} not found. Using DNN from .pkl file.")

        return pipeline

    except Exception as e:
        print(f"ERROR loading model: {e}")
        return None


# =============================================================================
# STEP 2 — FEATURE ENGINEERING (Pakistani Population Adaptation)
# CRITICAL: This function MUST be identical to the one used during training.
# If you change it here, predictions will be wrong because the model was
# trained with a different set of input features.
# =============================================================================

def engineer_pakistani_features(X_df):
    """
    Adds 5 Pakistani-population-adapted features to the input DataFrame.
    These features encode clinical knowledge about Pakistani metabolic risk
    that is not present in the original Indian dataset.

    Parameter: X_df — DataFrame with the 15 original clinical features
    Returns:   DataFrame with 20 features (15 original + 5 new)
    """
    X = X_df.copy()

    # Feature 1: South Asian BMI category
    # Standard WHO: overweight = BMI >= 25. South Asian cutoff: BMI >= 23.
    # This shift matters because Pakistani patients face higher diabetes
    # risk at lower BMI values than what WHO standards assume.
    def bmi_category(bmi):
        if bmi < 23:     return 0   # Normal
        elif bmi < 27.5: return 1   # Overweight (South Asian threshold)
        else:            return 2   # Obese

    X['adjusted_BMI_category'] = X['BMI'].apply(bmi_category)

    # Feature 2: Dietary risk score (proxy for high-carb Pakistani diet)
    # Combines BMI, sedentary lifestyle, and prediabetes into a 0-4 scale
    X['dietary_risk_score'] = (
        (X['BMI'] >= 23).astype(int) +
        X['SedentaryLifestyle'].astype(int) +
        X['Prediabetes'].astype(int) +
        (X['BMI'] >= 27.5).astype(int)
    )

    # Feature 3: Metabolic syndrome index (0-3 scale)
    # High BP + high blood sugar + obesity = classic metabolic syndrome
    X['metabolic_syndrome_index'] = (
        (X['SysBP'] >= 130).astype(int) +
        (X['OGTT'] >= 140).astype(int) +
        (X['BMI'] >= 27.5).astype(int)
    )

    # Feature 4: Insulin resistance proxy
    # OGTT and BMI together signal stronger insulin resistance than either alone
    X['insulin_resistance_proxy'] = (X['OGTT'] * X['BMI']) / 1000.0

    # Feature 5: Composite GDM risk (0-4 scale)
    # Each of these is an independent clinically established GDM risk factor
    X['composite_gdm_risk'] = (
        X['FamilyHistory'].astype(int) +
        X['PCOS'].astype(int) +
        X['Prediabetes'].astype(int) +
        (X['BMI'] >= 23).astype(int)
    )

    return X


# =============================================================================
# STEP 3 — MAIN PREDICTION FUNCTION
# =============================================================================

def predict_patient(form_data, pipeline):
    """
    Takes raw patient data from the web form, runs the full ML pipeline,
    and returns a prediction dictionary ready to send back to the browser.

    Parameters
    ----------
    form_data : dict  — raw values from the HTML form (strings and numbers)
    pipeline  : dict  — the loaded model pipeline from load_pipeline()

    Returns
    -------
    dict with keys:
      probability    : float — GDM probability as a percentage (e.g. 67.3)
      risk_level     : str   — 'low', 'moderate', or 'high'
      risk_label     : str   — human-readable label
      risk_advice    : str   — clinical action recommendation
      components     : dict  — individual model probabilities
      risk_flags     : dict  — which clinical risk factors are present
    """

    if pipeline is None:
        return {'error': 'Model not loaded. Check that .pkl and .h5 files are present.'}

    # ---- Helper: safely parse a number, return NaN if blank or invalid ----
    def safe_float(key, default=np.nan):
        val = form_data.get(key)
        if val is None or val == '' or val == 'null':
            return default
        try:
            return float(val)
        except (ValueError, TypeError):
            return default

    def safe_int(key, default=0):
        val = form_data.get(key)
        try:
            return int(float(val))
        except (ValueError, TypeError):
            return default

    # ---- Build the patient feature dictionary ----
    # Keys must exactly match what was used during training (FEATURE_COLS)
    patient_dict = {
        'Age':               safe_float('age'),
        'Pregnancies':       safe_float('pregnancies'),
        'PrevGestations':    safe_float('prev_gestations'),
        'BMI':               safe_float('bmi'),
        'HDL':               safe_float('hdl'),          # allowed to be NaN
        'FamilyHistory':     safe_int('family_history'),
        'PrenatalLoss':      safe_int('prenatal_loss'),
        'LargeChild':        safe_int('large_child'),
        'PCOS':              safe_int('pcos'),
        'SysBP':             safe_float('sys_bp'),        # allowed to be NaN
        'DiaBP':             safe_float('dia_bp'),
        'OGTT':              safe_float('ogtt'),          # allowed to be NaN
        'Hemoglobin':        safe_float('hemoglobin'),
        'SedentaryLifestyle':safe_int('sedentary'),
        'Prediabetes':       safe_int('prediabetes'),
    }

    # ---- Validate required fields ----
    required = ['Age', 'Pregnancies', 'BMI', 'Hemoglobin', 'DiaBP']
    for field in required:
        if np.isnan(patient_dict[field]) if isinstance(patient_dict[field], float) else False:
            return {'error': f'Required field missing: {field}'}

    feat_cols = pipeline['feature_cols']

    # ---- Step A: Impute missing values ----
    # IterativeImputer fills in blanks using the relationships between features.
    # It was trained on the full 3,525 patient dataset, so it knows how to
    # estimate e.g. SysBP from BMI and Age when SysBP is missing.
    patient_df = pd.DataFrame([patient_dict])[feat_cols]
    patient_imputed_arr = pipeline['imputer'].transform(patient_df)
    patient_imputed_df  = pd.DataFrame(patient_imputed_arr, columns=feat_cols)

    # Round binary (yes/no) columns back to 0 or 1
    binary_cols = ['FamilyHistory', 'PrenatalLoss', 'LargeChild',
                   'PCOS', 'SedentaryLifestyle', 'Prediabetes']
    for col in binary_cols:
        patient_imputed_df[col] = int(round(float(patient_imputed_df[col].iloc[0])))

    # ---- Step B: Engineer Pakistani features ----
    patient_eng = engineer_pakistani_features(patient_imputed_df)

    # ---- Step C: Scale features ----
    # StandardScaler normalises values so the model sees them consistently.
    # We use the scaler fitted during training — NOT a new one.
    patient_scaled = pipeline['scaler'].transform(patient_eng)

    # ---- Step D: Get probability from each base model ----
    rf_prob  = float(pipeline['rf_model'].predict_proba(patient_scaled)[0, 1])
    xgb_prob = float(pipeline['xgb_model'].predict_proba(patient_scaled)[0, 1])
    lgb_prob = float(pipeline['lgb_model'].predict_proba(patient_scaled)[0, 1])
    dnn_prob = float(pipeline['dnn_model'].predict(patient_scaled)[0, 0])

    # ---- Step E: Meta-learner combines all 4 probabilities ----
    # The meta-learner (Logistic Regression) was trained to optimally weight
    # each model's probability. This produces the final hybrid prediction.
    meta_input = np.array([[rf_prob, xgb_prob, lgb_prob, dnn_prob]])
    final_prob = float(pipeline['meta_learner'].predict_proba(meta_input)[0, 1])
    final_pct  = round(final_prob * 100, 1)

    # ---- Step F: Assign risk category ----
    if final_prob < 0.30:
        risk_level  = 'low'
        risk_label  = 'Low Risk'
        risk_advice = ('Routine prenatal monitoring advised. '
                       'Repeat OGTT at 24–28 weeks gestation.')
    elif final_prob < 0.60:
        risk_level  = 'moderate'
        risk_label  = 'Moderate Risk'
        risk_advice = ('OGTT screening recommended immediately. '
                       'Dietary counselling and lifestyle intervention advised.')
    else:
        risk_level  = 'high'
        risk_label  = 'High Risk'
        risk_advice = ('Immediate clinical evaluation required. '
                       'Refer to endocrinologist. Begin glucose monitoring protocol.')

    # ---- Step G: Build risk flags for display in the UI ----
    # These highlight which specific factors drove the risk score up.
    bmi = float(patient_dict.get('BMI', 0))
    risk_flags = {
        'bmi_risk':       bmi >= 23,
        'ogtt_risk':      float(patient_dict.get('OGTT', 0) or 0) >= 140,
        'bp_risk':        float(patient_dict.get('SysBP', 0) or 0) >= 130,
        'pcos':           int(patient_dict.get('PCOS', 0)) == 1,
        'prediabetes':    int(patient_dict.get('Prediabetes', 0)) == 1,
        'family_history': int(patient_dict.get('FamilyHistory', 0)) == 1,
    }

    return {
        'probability':  final_pct,
        'raw_prob':     round(final_prob, 4),
        'risk_level':   risk_level,
        'risk_label':   risk_label,
        'risk_advice':  risk_advice,
        'components': {
            'Random Forest':   round(rf_prob  * 100, 1),
            'XGBoost':         round(xgb_prob * 100, 1),
            'LightGBM':        round(lgb_prob * 100, 1),
            'Neural Network':  round(dnn_prob * 100, 1),
        },
        'risk_flags': risk_flags,
    }
