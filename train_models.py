import os
import pickle
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

print("Starting Headless Model Training...")

# 1. Load Data
df_raw = pd.read_excel(r"D:\AI & Biomedical\GDM_Folder\data\Gestational Diabetic Dat Set.xlsx")
df = df_raw.drop(columns=['Case Number'])
RENAME_MAP = {
    'Age': 'Age', 'No of Pregnancy': 'Pregnancies', 'Gestation in previous Pregnancy': 'PrevGestations',
    'BMI': 'BMI', 'HDL': 'HDL', 'Family History': 'FamilyHistory', 'unexplained prenetal loss': 'PrenatalLoss',
    'Large Child or Birth Default': 'LargeChild', 'PCOS': 'PCOS', 'Sys BP': 'SysBP', 'Dia BP': 'DiaBP',
    'OGTT': 'OGTT', 'Hemoglobin': 'Hemoglobin', 'Sedentary Lifestyle': 'SedentaryLifestyle',
    'Prediabetes': 'Prediabetes', 'Class Label(GDM /Non GDM)': 'GDM'
}
df.rename(columns=RENAME_MAP, inplace=True)

FEATURE_COLS = [c for c in df.columns if c != 'GDM']
X_raw = df[FEATURE_COLS].copy()
y = df['GDM'].copy()

# 2. Impute Missing Values
print("Imputing missing values...")
imputer = IterativeImputer(estimator=RandomForestRegressor(n_estimators=50, random_state=42),
                           max_iter=5, random_state=42, initial_strategy='median')
X_imputed_array = imputer.fit_transform(X_raw)
X_imputed = pd.DataFrame(X_imputed_array, columns=FEATURE_COLS)

for col in ['FamilyHistory', 'PrenatalLoss', 'LargeChild', 'PCOS', 'SedentaryLifestyle', 'Prediabetes']:
    X_imputed[col] = X_imputed[col].round().astype(int).clip(0, 1)

# 3. SMOTE
print("Applying SMOTE...")
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_imputed, y)

# 4. Feature Engineering (Pakistani Population)
print("Engineering features...")
def engineer_pakistani_features(X_df):
    X = X_df.copy()
    X['adjusted_BMI_category'] = X['BMI'].apply(lambda bmi: 0 if bmi < 23 else (1 if bmi < 27.5 else 2))
    X['dietary_risk_score'] = (X['BMI'] >= 23).astype(int) + X['SedentaryLifestyle'].astype(int) + X['Prediabetes'].astype(int) + (X['BMI'] >= 27.5).astype(int)
    X['metabolic_syndrome_index'] = (X['SysBP'] >= 130).astype(int) + (X['OGTT'] >= 140).astype(int) + (X['BMI'] >= 27.5).astype(int)
    X['insulin_resistance_proxy'] = (X['OGTT'] * X['BMI']) / 1000.0
    X['composite_gdm_risk'] = X['FamilyHistory'].astype(int) + X['PCOS'].astype(int) + X['Prediabetes'].astype(int) + (X['BMI'] >= 23).astype(int)
    return X

X_eng = engineer_pakistani_features(pd.DataFrame(X_smote, columns=FEATURE_COLS))
ALL_FEATURES = X_eng.columns.tolist()

# 5. Scale Features
print("Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_eng)

# 6. Train Base Models
print("Training Base Models...")
base_models = {
    'RF' : RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    'XGB': XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, use_label_encoder=False, eval_metric='logloss', random_state=42, n_jobs=-1),
    'LGB': LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=42, n_jobs=-1, verbose=-1)
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_train = np.zeros((X_scaled.shape[0], len(base_models)))

for col_idx, (name, model) in enumerate(base_models.items()):
    print(f"  Training {name} with CV for OOF predictions...")
    for tr_idx, val_idx in skf.split(X_scaled, y_smote):
        model.fit(X_scaled[tr_idx], y_smote.iloc[tr_idx])
        oof_train[val_idx, col_idx] = model.predict_proba(X_scaled[val_idx])[:, 1]
    # Final full train
    model.fit(X_scaled, y_smote)
    print(f"  [OK] {name} trained.")

# 7. Train Keras DNN
print("Training Deep Neural Network...")
n_gdm = int(np.sum(y_smote == 1))
n_non_gdm = int(np.sum(y_smote == 0))
class_weight_dict = {0: (n_gdm + n_non_gdm) / (2.0 * n_non_gdm), 1: (n_gdm + n_non_gdm) / (2.0 * n_gdm)}

def build_dnn(input_dim):
    model = Sequential([
        BatchNormalization(input_shape=(input_dim,)),
        Dense(128, activation='relu'), BatchNormalization(), Dropout(0.3),
        Dense(64, activation='relu'), BatchNormalization(), Dropout(0.2),
        Dense(32, activation='relu'), Dropout(0.1),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['AUC'])
    return model

dnn_model = build_dnn(X_scaled.shape[1])
dnn_train_probs = np.zeros(X_scaled.shape[0])

# DNN OOF predictions to prevent leakage in stacking
print("  Training DNN with CV for OOF predictions...")
for tr_idx, val_idx in skf.split(X_scaled, y_smote):
    dnn_cv = build_dnn(X_scaled.shape[1])
    dnn_cv.fit(X_scaled[tr_idx], y_smote.iloc[tr_idx], epochs=30, batch_size=64, class_weight=class_weight_dict, verbose=0)
    dnn_train_probs[val_idx] = dnn_cv.predict(X_scaled[val_idx], verbose=0).flatten()

# Final DNN full train
print("  Final full DNN train...")
dnn_model.fit(X_scaled, y_smote, epochs=100, batch_size=64, class_weight=class_weight_dict, verbose=0)
print("  [OK] DNN trained.")

# 8. Train Meta-Learner (Stacking)
print("Training Meta-Learner...")
meta_train = np.column_stack([oof_train, dnn_train_probs])
meta_learner = LogisticRegression(C=1.0, max_iter=500, random_state=42)
meta_learner.fit(meta_train, y_smote)

# 9. Save Models
print("Saving pipeline and models...")
gdm_pipeline = {
    'imputer': imputer,
    'scaler': scaler,
    'feature_cols': FEATURE_COLS,
    'all_features': ALL_FEATURES,
    'rf_model': base_models['RF'],
    'xgb_model': base_models['XGB'],
    'lgb_model': base_models['LGB'],
    'dnn_model': dnn_model,
    'meta_learner': meta_learner
}

save_dir = r"D:\AI & Biomedical\GDM_Folder\models"
os.makedirs(save_dir, exist_ok=True)

with open(os.path.join(save_dir, 'gdm_hybrid_model_pakistan.pkl'), 'wb') as f:
    pickle.dump(gdm_pipeline, f)

dnn_model.save(os.path.join(save_dir, 'gdm_dnn_model.h5'))

print("✅ SUCCESS! All models trained and saved to models/ directory.")
