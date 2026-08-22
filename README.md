# 🧬 Symptomatica

**An AI-powered medical diagnosis platform that demonstrates all 7 core AI/ML modules — search, knowledge representation, probability, data preparation, classical ML, and deep learning — through one live, interactive application.**

Built as an AI/ML coursework project (ECE background), Symptomatica takes the standard "textbook" AI/ML syllabus and implements every concept against a single, cohesive use case — medical diagnosis — instead of scattering it across disconnected assignments. Every number on screen is computed live from real data and real algorithms; nothing is hardcoded or decorative.

---

## 🧠 What This Actually Is (in plain terms)

Imagine a very well-read friend who has studied the health records of 1,000 patients. Every time someone new tells them their age, blood pressure, sugar level, and lifestyle habits, they compare that person against the patterns they've seen before and give an informed opinion: *"People with numbers like yours tended to be healthy"* or *"this combination usually meant elevated risk — worth getting checked."*

Symptomatica automates exactly that comparison — and then goes one step further: it doesn't just give you the answer, it **shows you seven different ways an AI system can arrive at that answer**, from simple rule-based logic all the way to a trained neural network, so you can see how each technique actually works, not just what it outputs.

---

## 📸 Screenshots

**Home Dashboard** — live overview of the active dataset, diagnosis distribution, and module roadmap
![Dashboard](docs/screenshots/01_dashboard.png)

**Module 2 — Real BFS/DFS Search** — pick a goal diagnosis and watch the actual graph traversal, with genuine visit order and path found
![Search Algorithm](docs/screenshots/02_search_algorithm.png)

**Module 6 — Live Model Training** — six classifiers trained and compared on the real held-out test split, with live feature importance
![ML Training](docs/screenshots/03_ml_training.png)

**Module 6 — Full Diagnosis Predictor** — genuine multi-class prediction with a per-outcome probability breakdown and downloadable report
![Diagnosis Predictor](docs/screenshots/04_diagnosis_predictor.png)

---

## 🎯 Purpose & Outcome

**Purpose:** turn AI/ML theory into something hands-on and demonstrable. Rather than reading about Bayes' theorem or BFS/DFS in isolation, this project runs them on a real (synthetic) medical dataset so the concepts are tangible, testable, and explainable in a viva or portfolio review.

**Outcome:** a fully working web app where you can
- click "Train Model" and watch real training happen (not a pre-recorded result),
- enter a hypothetical patient's vitals and get a genuine, probability-scored diagnosis,
- upload your **own** dataset and run the entire pipeline on it,
- and download an actual patient report summarizing a prediction.

---

## 📚 The 7 Modules

| Module | AI/ML Topic | What You See |
|--------|-------------|--------------|
| **M1** | Foundations of AI | PEAS framework for the diagnostic agent, a live rationality-score calculator, agent architecture comparison |
| **M2** | Problem-Solving by Search | A **real BFS/DFS traversal engine** running on an actual graph — pick a goal diagnosis and watch genuine visit order, path, and node counts (not a static picture) |
| **M3** | Knowledge Representation | A rule-based inference engine, a knowledge graph, and First-Order Logic predicates over the medical domain |
| **M4** | Probability & Uncertainty | Bayesian diagnosis updates, confidence intervals, and Decision Theory (Maximum Expected Utility) |
| **M5** | Data Preparation | Missing-value imputation, normalization, one-hot encoding, and adjustable PCA (dimensionality reduction) |
| **M6** | Learning from Examples | Naïve Bayes, KNN, Decision Tree, Random Forest, and K-Means clustering — trained and compared live, **plus a genuine multi-class Diagnosis Predictor** (see below) |
| **M7** | Deep Learning | An MLP neural network with architecture visualization, SVM/kernel methods, and a **live-computed comparison table** across all six models |

### 🩺 Full Diagnosis Predictor (Module 6)

Every other prediction tool in typical student projects (and in the earlier tabs here) only answers a binary question — *at risk or not?* This tab trains a real **Random Forest multi-class classifier** on the actual diagnosis labels (Healthy / At Risk / Hypertension / Heart Disease / Diabetic), reports honest accuracy against a "always guess the majority class" baseline instead of a bare percentage, shows the full confusion matrix, and lets you enter a patient's vitals to get a genuine probability breakdown across every possible outcome — with a downloadable plain-text patient report.

### 📤 Bring Your Own Data

The **"Use My Own Data"** page lets you upload any patient/health CSV and run every module on it instead of the synthetic demo set:

1. Upload a CSV — any column names.
2. Symptomatica auto-suggests which of your columns map to each required field (age, BMI, blood pressure, cholesterol, etc.) using keyword matching. Review and correct before applying.
3. Click **Apply** — types are coerced, missing fields are filled sensibly, and every module (including the ML/DL trainers) now runs on your data.
4. If your file has no diagnosis/outcome column, Symptomatica derives a rough **estimated** risk label from vitals — clearly marked "(estimated)" everywhere it appears, never presented as a real diagnosis.

Every label, metric, and chart throughout the app adapts automatically to whatever's actually in your data (class count, dataset size, which optional columns exist) rather than assuming the synthetic dataset's exact shape.

---

## ✨ What Makes This Different From a Typical Student Project

1. **No hardcoded numbers.** A lot of "AI dashboard" projects have accuracy figures typed in by hand. Here, every metric is computed at the moment you click Train — results can shift slightly run to run, which is normal, honest ML behavior.
2. **Real search, not a static diagram.** The BFS/DFS visualization runs an actual algorithm on an actual graph and reports what it genuinely found.
3. **Multi-class, not just binary.** Most simple projects predict yes/no. This one genuinely distinguishes between five different diagnoses.
4. **Bring-your-own-data.** Rare in student projects — this isn't a locked demo. Any health CSV can be mapped and run through the same pipeline.
5. **Debugged like real software.** Dependency issues, edge cases (small datasets, missing optional columns, single-class data), and crashes were systematically hunted down and fixed — not just tested on the "happy path."
6. **Honest about uncertainty.** Wherever the app is estimating rather than using a real provided label, it says so explicitly — this is a coursework demo, not a medical device, and it never claims otherwise.

---

## 🗂️ Project Structure

```
Symptomatica_repo/
├── app.py               ← Main Streamlit application (all 7 modules + upload page)
├── generate_data.py     ← Synthetic patient dataset generator
├── data/                ← patient_data.csv is generated here (not committed)
├── requirements.txt     ← Python dependencies
└── README.md
```

---

## 🚀 Quick Start (VS Code)

### 1. Clone the repo and open the folder in VS Code

### 2. Create a virtual environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Generate the dataset
```bash
python generate_data.py
```

### 5. Run the app
```bash
streamlit run app.py
```

The app opens at **http://localhost:8501** 🎉

---

## ☁️ Deploy on Streamlit Cloud (Free)

1. Push this repo to GitHub (see steps below).
2. Go to [share.streamlit.io](https://share.streamlit.io).
3. Click **"New app"** → select your repo → set `app.py` as the main file.
4. Click **Deploy** — live in a couple of minutes.

> `data/patient_data.csv` is not committed to GitHub — the app generates it automatically via `generate_data.py` on first run.

---

## 📊 Dataset

1,000 synthetic patient records with:
- **Demographics:** age, gender, region
- **Vitals:** BMI, blood pressure (systolic/diastolic), cholesterol, glucose
- **Lifestyle:** smoking, exercise, sleep, alcohol, diet quality, stress
- **Medical history:** family history
- **Symptoms:** chest pain, fatigue, dizziness, breathlessness, frequent thirst
- **Labels:** diagnosis (Healthy / At Risk / Diabetic / Hypertension / Heart Disease)

Each diagnosis class is generated from its own clinically-motivated risk score (e.g., Diabetic risk is driven mainly by glucose, Hypertension by blood pressure) with percentile-based cutoffs, so the classes are meaningfully represented and internally consistent — not an accidental artifact of arbitrary thresholds.

---

## 🛠️ Tech Stack

- **Streamlit** — UI framework
- **Plotly** — interactive visualizations
- **Scikit-learn** — ML algorithms
- **Pandas / NumPy** — data manipulation

No `matplotlib` dependency — all table styling is done with a lightweight, dependency-free color-gradient function to avoid a hidden install requirement.

---

## ⚠️ Disclaimer

This is an academic coursework project built entirely on **synthetic data**. It is not a medical device and must never be used for real clinical decisions. Any diagnosis label shown for uploaded data without real outcome labels is an algorithmic estimate, clearly marked as such.

---

*A comprehensive, hands-on demonstration of AI/ML concepts applied to healthcare diagnostics.*
