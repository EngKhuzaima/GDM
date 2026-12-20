# 🩺 Gestational Diabetes Mellitus (GDM) Clinical Predictor
### *Pakistani Population-Adapted Hybrid Machine Learning Stacking Classifier & Clinical Portal*

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg?style=flat-square&logo=python)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-2.3+-green.svg?style=flat-square&logo=flask)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3.0-orange.svg?style=flat-square&logo=scikitlearn)](https://scikit-learn.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12+-orange.svg?style=flat-square&logo=tensorflow)](https://www.tensorflow.org/)
[![SQLite](https://img.shields.io/badge/SQLite-3-blue?style=flat-square&logo=sqlite)](https://sqlite.org/)
[![License](https://img.shields.io/badge/License-Proprietary-red.svg?style=flat-square)](#)

A state-of-the-art, fully offline clinical portal designed for obstetricians and endocrinologists to predict the risk of Gestational Diabetes Mellitus (GDM) in patients. The system utilizes a sophisticated **Hybrid ML Stacking Ensemble** trained on clinical patient data, adapted specifically for the metabolic risk profiles of the Pakistani population.

---

## 🌟 Key Features

*   **🧠 Advanced Stacking Ensemble AI**: Leverages predictions from 4 distinct models (**Random Forest, XGBoost, LightGBM, and a Deep Neural Network**) combined via a Meta-Learner (Logistic Regression) to calculate GDM probability.
*   **🇵🇰 Pakistani Population Adaptation**: Incorporates 5 custom-engineered metabolic features that shift risk cutoffs (e.g., South Asian BMI categories, local dietary risk factors) to dramatically improve accuracy for regional patients.
*   **🛡️ 100% Offline & Private**: Zero external APIs or cloud dependency. All machine learning logic, prediction code, and databases run 100% locally on the clinic computer to guarantee total patient data privacy (HIPAA compliance by design).
*   **📊 Clinical Analytics Dashboard**: Real-time performance comparisons, overall clinic caseload statistics, model metrics, and global feature importance charts built with interactive **Chart.js**.
*   **📁 Patient History Registry**: Auto-saving auditing trail powered by an embedded **SQLite** database, enabling medical practitioners to view, filter, and search past assessments.
*   **📄 Printable PDF Medical Reports**: Dedicated printer-friendly clean medical report layouts with automated styling for physical printing or export to PDF directly from the browser (`Ctrl + P`).

---

## 🗺️ System Architecture

The following diagram illustrates how patient clinical inputs travel through our local system to yield diagnostic percentages, risk advice, and an audit trail:

```mermaid
graph TD
    A["👩‍⚕️ Doctor Forms (index.html)"] -->|Sends JSON Form Data| B["⚡ Flask REST Server (app.py)"]
    B -->|Invokes| C["🧠 ML Pipeline (predict.py)"]
    C -->|1. Data Imputation| C1["Iterative Imputer (Random Forest)"]
    C1 -->|2. Feature Engineering| C2["Pakistani Risk Adapters"]
    C2 -->|3. Feature Scaling| C3["Standard Scaler"]
    C3 -->|4. Base Models Prediction| D["Base Classifiers"]
    
    D -->|Probability| D1["Random Forest Model (.pkl)"]
    D -->|Probability| D2["XGBoost Model (.pkl)"]
    D -->|Probability| D3["LightGBM Model (.pkl)"]
    D -->|Probability| D4["TensorFlow DNN (.h5)"]
    
    D1 & D2 & D3 & D4 -->|Combined Probabilities| E["Logistic Regression Meta-Learner"]
    E -->|Calculates Final Risk %| F["Final Probability & Risk Levels"]
    
    F -->|Returns Prediction Result| B
    B -->|Saves Audit Trail| G[("🗄️ patients.db (SQLite)")]
    B -->|Renders UI Response| A
```

---

## 📂 Project Directory Structure

Here is a breakdown of the key files in the workspace and what they do:

```bash
GDM_Folder/
│
├── data/
│   └── Gestational Diabetic Dat Set.xlsx  # Raw clinical historical dataset
│
├── models/
│   ├── gdm_hybrid_model_pakistan.pkl     # Imputer, Scaler, Sklearn & Stacking Meta-learner
│   └── gdm_dnn_model.h5                   # Trained Keras Deep Neural Network model
│
├── static/
│   ├── css/
│   │   └── styles.css                     # Modern, premium medical styling & print rules
│   └── js/
│       └── app.js                         # Dynamic meter animations, form submission, and charts
│
├── templates/
│   ├── index.html                         # Home page (interactive diagnostic form)
│   ├── dashboard.html                     # Visual medical metrics & global model comparison
│   ├── history.html                       # Historic patient database viewer
│   └── report.html                        # Minimalist, clean, printable patient medical report
│
├── app.py                                 # Main Flask server (URL routing & REST endpoints)
├── predict.py                             # Core AI model pipeline, imputation, scaling, & prediction
├── database.py                            # SQLite database schema, operations, and audit saving
├── train_models.py                        # Headless script to retrain the ML pipeline locally
├── requirements.txt                       # Explicit Python dependency manifest
├── run_app.ps1                            # PowerShell quick start script
└── How_To_Run.txt                         # Detailed text guide for starting up the project
```

---

## 📐 Pakistani Population Adaptation (Feature Engineering)

Standard ML models fail to accurately predict diabetes in South Asian populations because traditional clinical cutoffs (such as Western BMI limits) underrepresent regional metabolic risk. Our system fixes this by engineering **5 customized features**:

| Engineered Feature | Clinical Rationale & Metric |
| :--- | :--- |
| **Adjusted BMI Category** | Standard WHO overweight starts at 25. The South Asian threshold is adjusted to **23.0** (0 = Normal, 1 = Overweight, 2 = Obese) due to higher cardiovascular risk at lower BMIs. |
| **Dietary Risk Score** | Combines BMI, sedentary lifestyle, and prediabetes into a **0–4 scale** acting as a proxy for the high-carbohydrate Pakistani diet. |
| **Metabolic Syndrome Index** | A **0–3 composite score** representing the classic risk triad: High Blood Pressure (SysBP $\ge 130$), High Blood Sugar (OGTT $\ge 140$), and Obesity (BMI $\ge 27.5$). |
| **Insulin Resistance Proxy** | Calculated as $(\text{OGTT} \times \text{BMI}) / 1000$ to represent the synergistic effect of obesity and glucose levels. |
| **Composite GDM Risk** | A **0–4 count** of independent established predictors present in the patient: Family History, PCOS, Prediabetes, and BMI $\ge 23$. |

---

## ⚙️ Installation & Setup

Follow these simple steps to set up the project on your local machine:

### 1. Prerequisites
Make sure you have **Python 3.9, 3.10, or 3.11** installed on your system. You can check by running:
```powershell
python --version
```

### 2. Set Up a Virtual Environment (Recommended)
Open a terminal in the project directory (`d:\AI & Biomedical\GDM_Folder`) and create a Python virtual environment:
```powershell
# Create virtual environment named 'gdm_env'
python -m venv gdm_env

# Activate the virtual environment
# On Windows (PowerShell):
.\gdm_env\Scripts\Activate.ps1

# On macOS/Linux:
source gdm_env/bin/activate
```

### 3. Install Dependencies
Install all the required Python libraries using the `requirements.txt` file:
```powershell
pip install -r requirements.txt
```

### 4. Train the ML Models
If the model files in `models/` are not generated yet, or if you wish to retrain them on your raw dataset, run the headless model training script:
```powershell
python train_models.py
```
*This will impute the raw spreadsheet data, apply SMOTE to balance classifications, engineer metabolic features, and save the pipeline outputs inside the `models/` folder.*

---

## 🚀 Running the Web Application

Once the models are trained, starting the web application is incredibly simple.

### Quick Start (PowerShell Script)
If you are on Windows, simply double-click the PowerShell shortcut script or run it in your console:
```powershell
.\run_app.ps1
```

### Manual Run
Alternatively, with your virtual environment active, run:
```powershell
python app.py
```

After starting, you will see output in the terminal indicating the server is running:
```text
==================================================
  Starting GDM Clinic System ...
==================================================
Model pipeline loaded from: models\gdm_hybrid_model_pakistan.pkl
Neural network loaded from: models\gdm_dnn_model.h5
Database ready: patients.db
==================================================
  System ready!
  Open your browser: http://localhost:5000
==================================================

  Other devices on same WiFi: http://192.168.1.15:5000
```

Open your web browser (Google Chrome, Microsoft Edge, etc.) and navigate to:
👉 **[http://localhost:5000](http://localhost:5000)**

---

## 📈 Guide to Clinical Predictors & Ranges

When filling out a patient's evaluation in the portal, use this guide as a standard reference:

| Clinical Feature | Field Name | Unit / Type | Standard Normal Range | Critical threshold / Note |
| :--- | :--- | :--- | :--- | :--- |
| **Age** | `Age` | Years | - | High risk $\ge 35$ |
| **Pregnancies** | `Pregnancies` | Count | - | Total number of gestations |
| **Previous Gestations** | `PrevGestations`| Count | - | Number of pregnancies carried to term |
| **BMI** | `BMI` | $kg/m^2$ | $18.5 - 22.9$ | South Asian Overweight $\ge 23$ |
| **HDL Cholesterol** | `HDL` | $mg/dL$ | $> 50$ | Low HDL $< 50$ (*Optional field*) |
| **Systolic BP** | `SysBP` | $mmHg$ | $< 120$ | Elevated $\ge 120$, High $\ge 130$ (*Optional*) |
| **Diastolic BP** | `DiaBP` | $mmHg$ | $< 80$ | High $\ge 80$ |
| **OGTT Glucose** | `OGTT` | $mg/dL$ | $< 140$ | Prediabetes $140-199$, GDM $\ge 200$ (*Optional*) |
| **Hemoglobin** | `Hemoglobin` | $g/dL$ | $12.0 - 16.0$ | Low (Anemia) $< 11.0$ |
| **Family History** | `FamilyHistory` | Yes / No | No | Close family history of Type 2 Diabetes |
| **Prenatal Loss**| `PrenatalLoss`  | Yes / No | No | Unexplained historical pregnancy loss |
| **Large Child** | `LargeChild`    | Yes / No | No | Historical birth weight $> 4.0\text{ kg}$ |
| **PCOS** | `PCOS`          | Yes / No | No | Polycystic Ovary Syndrome diagnosis |
| **Sedentary** | `Sedentary`     | Yes / No | No | $< 150$ minutes active exercise per week |
| **Prediabetes** | `Prediabetes`   | Yes / No | No | Diagnosed borderline high blood glucose |

---

## 📊 Model Assessment Levels

The Meta-Learner outputs a final GDM probability percentage that is mapped to three severity bands:

*   🟢 **Low Risk ($<30\%$)**: Routine prenatal monitoring advised. Repeat standard glucose checks at 24–28 weeks gestation.
*   🟡 **Moderate Risk ($30\% - 59\%$)**: Immediate Oral Glucose Tolerance Test (OGTT) screening recommended. Introduce nutritional counseling and exercise modifications.
*   🔴 **High Risk ($\ge 60\%$)**: Urgent clinical assessment requested. Refer to endocrinology and initialize continuous blood glucose tracking immediately.

---

## 🔒 Security & Data Compliance
This application stores patient diagnostics inside `patients.db` via a flat SQL schema. It does not use telemetry, analytics cookies, or external web beacons. Because patient data never leaves your physical local computer:
1. It is entirely secure from cloud database breaches.
2. It continues functioning during local internet outages.
3. It keeps clinical workflow data completely compliant with regional patient confidentiality practices.
#   G D M  
 #   G D M  
 