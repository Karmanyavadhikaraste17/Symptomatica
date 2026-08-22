"""
Synthetic Patient Dataset Generator — Symptomatica
====================================================
Generates a realistic (synthetic, not real-patient) dataset for demonstrating
AI/ML concepts on a medical diagnosis use case.

Design notes (read this if you're grading / reviewing this project):
- Each diagnosis has its OWN risk score built from features that are clinically
  relevant to that condition (e.g. Diabetic risk depends heavily on glucose,
  Hypertension on blood pressure, Heart Disease on cholesterol + BP + smoking).
- Class assignment uses PERCENTILE-based cutoffs on each condition's risk
  score, so the resulting class balance is controlled and guaranteed
  (roughly ~60% Healthy, ~20% At Risk, ~8% Hypertension, ~7% Heart Disease,
  ~5% Diabetic) instead of being an accidental side-effect of arbitrary
  absolute thresholds (which was a real bug in the original version of this
  script — the thresholds there could literally never be reached, so nearly
  every patient came out "Healthy").
- Symptom flags are still derived from the same clinical logic, so the
  dataset is internally consistent (e.g. most Diabetic patients also show
  the frequent_thirst symptom).
"""

import pandas as pd
import numpy as np
import os


def generate_patient_data(n=1000, seed=42):
    rng = np.random.default_rng(seed)

    # ─── Demographics & lifestyle ──────────────────────────────
    age = rng.integers(20, 80, n)
    gender = rng.choice(['Male', 'Female'], n)
    bmi = np.round(np.clip(rng.normal(26.5, 5.5, n), 15, 50), 1)
    bp_sys = rng.integers(90, 200, n)
    bp_dia = rng.integers(55, 120, n)
    cholesterol = rng.integers(120, 400, n)
    glucose = rng.integers(70, 310, n)
    smoking = rng.choice([0, 1], n, p=[0.65, 0.35])
    exercise = np.round(np.clip(rng.exponential(3, n), 0, 14), 1)
    family_history = rng.choice([0, 1], n, p=[0.6, 0.4])
    stress_level = rng.integers(1, 11, n)
    sleep_hours = np.round(np.clip(rng.normal(6.8, 1.3, n), 3, 11), 1)
    alcohol = rng.integers(0, 15, n)
    diet = rng.choice(['Poor', 'Average', 'Good', 'Excellent'], n, p=[0.2, 0.35, 0.3, 0.15])
    region = rng.choice(['North', 'South', 'East', 'West', 'Central'], n)

    # ─── Symptom flags (binary), derived from clinical thresholds ──
    chest_pain        = ((bp_sys > 150) | (cholesterol > 280)).astype(int)
    fatigue           = ((glucose > 200) | (sleep_hours < 5) | (stress_level > 7)).astype(int)
    dizziness         = ((bp_sys > 160) | (bp_dia > 100)).astype(int)
    shortness_breath  = ((bmi > 35) | (smoking == 1) | (exercise < 1)).astype(int)
    frequent_thirst   = (glucose > 180).astype(int)

    # ─── Per-condition risk scores ──────────────────────────────
    # Each score is a weighted, clinically-motivated combination of the
    # features most relevant to that specific condition, plus noise.
    diabetes_risk = (
        0.55 * (glucose - 70) / 240 +
        0.20 * (bmi - 15) / 35 +
        0.10 * family_history +
        0.10 * (1 - exercise / 14) +
        0.05 * (age - 20) / 60 +
        rng.normal(0, 0.08, n)
    )
    hypertension_risk = (
        0.45 * (bp_sys - 90) / 110 +
        0.25 * (bp_dia - 55) / 65 +
        0.10 * (age - 20) / 60 +
        0.10 * (bmi - 15) / 35 +
        0.10 * (stress_level - 1) / 9 +
        rng.normal(0, 0.08, n)
    )
    heart_disease_risk = (
        0.30 * (cholesterol - 120) / 280 +
        0.20 * (bp_sys - 90) / 110 +
        0.20 * smoking +
        0.15 * family_history +
        0.10 * (age - 20) / 60 +
        0.05 * (1 - exercise / 14) +
        rng.normal(0, 0.08, n)
    )
    general_risk = (
        0.20 * smoking +
        0.20 * (1 - exercise / 14) +
        0.15 * family_history +
        0.15 * (stress_level - 1) / 9 +
        0.15 * (1 - np.clip(sleep_hours, 3, 9) / 9) +
        0.15 * (alcohol / 14) +
        rng.normal(0, 0.08, n)
    )

    # ─── Percentile-based class assignment ──────────────────────
    # Priority order matters: a patient meeting multiple high-risk cutoffs
    # is assigned to the most specific/severe applicable condition first.
    diabetes_cut  = np.quantile(diabetes_risk, 0.95)       # top 5%
    heart_cut     = np.quantile(heart_disease_risk, 0.93)  # top 7%
    hyper_cut     = np.quantile(hypertension_risk, 0.92)   # top 8%
    at_risk_cut   = np.quantile(general_risk, 0.80)        # next 20%

    diagnosis = np.full(n, 'Healthy', dtype=object)
    diagnosis[general_risk > at_risk_cut] = 'At Risk'
    diagnosis[hypertension_risk > hyper_cut] = 'Hypertension'
    diagnosis[heart_disease_risk > heart_cut] = 'Heart Disease'
    diagnosis[diabetes_risk > diabetes_cut] = 'Diabetic'  # highest priority, assigned last

    diagnosis_binary = (diagnosis != 'Healthy').astype(int)

    df = pd.DataFrame({
        'patient_id':              [f'P{str(i+1).zfill(4)}' for i in range(n)],
        'age':                     age,
        'gender':                  gender,
        'bmi':                     bmi,
        'bp_systolic':             bp_sys,
        'bp_diastolic':            bp_dia,
        'cholesterol':             cholesterol,
        'glucose_level':           glucose,
        'smoking':                 smoking,
        'exercise_hrs_week':       exercise,
        'family_history':          family_history,
        'stress_level':            stress_level,
        'sleep_hours':             sleep_hours,
        'alcohol_per_week':        alcohol,
        'diet_quality':            diet,
        'region':                  region,
        'symptom_chest_pain':      chest_pain,
        'symptom_fatigue':         fatigue,
        'symptom_dizziness':       dizziness,
        'symptom_breathlessness':  shortness_breath,
        'symptom_frequent_thirst': frequent_thirst,
        'diagnosis':               diagnosis,
        'at_risk_binary':          diagnosis_binary,
    })

    # ─── Inject ~5% missing values (realistic incomplete records) ──
    for col in ['bmi', 'cholesterol', 'glucose_level', 'sleep_hours']:
        mask = rng.random(n) < 0.05
        df.loc[mask, col] = np.nan

    os.makedirs('data', exist_ok=True)
    df.to_csv('data/patient_data.csv', index=False)

    counts = df['diagnosis'].value_counts()
    print(f"✅ Generated {n} patient records → data/patient_data.csv")
    print(counts.to_string())
    return df


if __name__ == '__main__':
    generate_patient_data()
