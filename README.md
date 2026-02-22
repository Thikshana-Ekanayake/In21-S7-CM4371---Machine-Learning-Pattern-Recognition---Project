# 🩸 Alpha-Thalassemia Carrier Screening Tool

A web application that predicts whether a patient is an **alpha-thalassemia carrier** or **normal** based on blood test parameters. Built with **Flask**, **LightGBM**, and **SHAP** for explainable predictions.

## Features

- Enter 15 blood parameters (FBC + HPLC values) through a clean web interface
- Get an instant prediction with confidence score
- View a SHAP waterfall plot explaining which features influenced the prediction

## Input Parameters

| Parameter | Unit |
|-----------|------|
| Sex | Male / Female |
| Haemoglobin (Hb) | g/dL |
| PCV / Haematocrit | % |
| RBC | ×10¹²/L |
| MCV | fL |
| MCH | pg |
| MCHC | g/dL |
| RDW | % |
| WBC | ×10⁹/L |
| Neutrophils | % |
| Lymphocytes | % |
| Platelets | ×10⁹/L |
| HbA | % |
| HbA2 | % |
| HbF | % |

## Getting Started

### Prerequisites

- **Python 3.10+** or **Docker**

### Option 1 — Run with Python

1. **Clone the repository**
   ```bash
   git clone <repo-url>
   cd ml-project
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment**

   - Windows (PowerShell):
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - macOS / Linux:
     ```bash
     source .venv/bin/activate
     ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Run the app**
   ```bash
   python app.py
   ```

6. Open **http://localhost:3000** in your browser.

### Option 2 — Run with Docker

1. **Build the image**
   ```bash
   docker build -t thal-screening .
   ```

2. **Run the container**
   ```bash
   docker run -p 3000:3000 thal-screening
   ```

3. Open **http://localhost:3000** in your browser.

## Project Structure

```
ml-project/
├── app.py              # Flask web app + model training pipeline
├── data/
│   └── alphanorm.csv   # Dataset (blood parameters + phenotype labels)
├── notebook.ipynb      # Exploratory analysis & model development notebook
├── report.md           # Project report
├── requirements.txt    # Python dependencies
├── Dockerfile          # Docker image definition
└── .dockerignore       # Files excluded from Docker build
```

## How It Works

1. On startup, the app trains a **LightGBM** classifier using the dataset in `data/alphanorm.csv`
2. The training pipeline includes: duplicate removal → label encoding → median imputation → outlier clipping → standard scaling → SMOTE oversampling
3. When a user submits blood parameters, the model returns a prediction with class probabilities
4. A **SHAP TreeExplainer** generates a waterfall plot showing which features drove the prediction

## Tech Stack

- **Flask** — Web framework
- **LightGBM** — Gradient-boosted tree classifier
- **SHAP** — Model explainability
- **scikit-learn** — Preprocessing & train/test split
- **imbalanced-learn** — SMOTE oversampling
- **pandas / NumPy** — Data handling
