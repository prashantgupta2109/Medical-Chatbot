"""
retrain_model.py
================
Retrains the disease classification model (Stacking Ensemble) from scratch
using the local dataset, compatible with the installed scikit-learn version.
Run this script once to regenerate models/fitted_model.pickle.

Usage:
    python retrain_model.py
"""

import os
import pickle

# Resolve the script's own directory so paths work from any CWD
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

import numpy as np
import pandas as pd
import warnings

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import StackingClassifier

warnings.filterwarnings("ignore")

print("=" * 60)
print("  Medical Symptom Assistant - Model Retraining Script")
print("=" * 60)

# ── 1. Load dataset ────────────────────────────────────────────
print("\n[1/4] Loading dataset from data/dataset.csv ...")
df = pd.read_csv(os.path.join(BASE_DIR, "data", "dataset.csv"))
print(f"      Raw dataset shape: {df.shape}")

# ── 2. Preprocess: pivot symptom strings into binary one-hot ──
print("[2/4] Preprocessing: building binary symptom matrix ...")

# Collect all unique symptom names across all Symptom_N columns
symptom_cols = [c for c in df.columns if c.startswith("Symptom_")]
all_symptoms_series = df[symptom_cols].values.flatten()

# Clean: strip spaces, lowercase, drop NaN
all_symptoms_clean = set()
for val in all_symptoms_series:
    if pd.notna(val):
        cleaned = str(val).strip().lower().replace(" ", "_")
        all_symptoms_clean.add(cleaned)

list_of_symptoms = sorted(list(all_symptoms_clean))
print(f"      Total unique symptoms found : {len(list_of_symptoms)}")

# Build binary matrix: one row per record, one col per symptom
def build_binary_row(row_symptoms, symptom_list):
    row_set = set()
    for s in row_symptoms:
        if pd.notna(s):
            row_set.add(str(s).strip().lower().replace(" ", "_"))
    return [1 if s in row_set else 0 for s in symptom_list]

symptom_data = df[symptom_cols].values
binary_rows = [build_binary_row(row, list_of_symptoms) for row in symptom_data]

examples = np.array(binary_rows, dtype=np.float32)
labels   = df["Disease"].str.strip().values

print(f"      Feature matrix shape : {examples.shape}")
print(f"      Unique disease labels: {len(np.unique(labels))}")

# Re-save symptoms list so app.py uses the same column order
with open(os.path.join(BASE_DIR, "data", "list_of_symptoms.pickle"), "wb") as f:
    pickle.dump(list_of_symptoms, f)
print("      data/list_of_symptoms.pickle re-saved.")

# ── 3. Build Stacking Ensemble (mirrors model_training.ipynb) ──
print("\n[3/4] Training Stacking Ensemble classifier ...")
print("      This may take a few minutes - please wait ...")

level0 = [
    ("lr",     LogisticRegression(solver="liblinear", C=0.03, max_iter=1000)),
    ("knn",    KNeighborsClassifier(n_neighbors=6, metric="cosine")),
    ("dctree", DecisionTreeClassifier(splitter="random", max_depth=34, random_state=42)),
    ("svm",    SVC(C=0.1, probability=True)),
]
level1 = LogisticRegression(max_iter=1000)

model = StackingClassifier(estimators=level0, final_estimator=level1, cv=5, n_jobs=-1)
model.fit(examples, labels)
print("      Training complete!")

# Quick sanity check
sample = ["stomach_pain", "headache"]
x_test = np.array([1 if s in sample else 0 for s in list_of_symptoms], dtype=np.float32).reshape(1, -1)
predicted = model.predict(x_test)[0]
print(f"      Sanity check for {sample}: predicted -> '{predicted}'")

# ── 4. Save the retrained model ───────────────────────────────
print("\n[4/4] Saving retrained model to models/fitted_model.pickle ...")
with open(os.path.join(BASE_DIR, "models", "fitted_model.pickle"), "wb") as f:
    pickle.dump(model, f)

print("\n" + "=" * 60)
print("  Model retrained and saved successfully!")
print("      You can now run:  streamlit run app.py")
print("=" * 60)
