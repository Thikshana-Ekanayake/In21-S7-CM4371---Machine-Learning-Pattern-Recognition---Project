"""
Alpha-Thalassemia Carrier Screening — Flask Web App
=====================================================
Front-end integration for the trained LightGBM model.
Allows users to input blood parameters and view predictions + SHAP explanations.
Run:  python app.py   →  http://localhost:3000
"""

import warnings
warnings.filterwarnings("ignore")

import os, io, base64
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import Flask, render_template_string, request, jsonify
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier

# ─── Train model on startup (same pipeline as notebook) ─────────────────────────
def load_and_train():
    df = pd.read_csv("data/alphanorm.csv")
    df_proc = df.copy()
    df_proc.drop_duplicates(inplace=True)

    df_proc["sex"] = LabelEncoder().fit_transform(df_proc["sex"])

    le_target = LabelEncoder()
    df_proc["phenotype"] = le_target.fit_transform(df_proc["phenotype"])

    for col in df_proc.columns[df_proc.isnull().any()]:
        df_proc[col] = df_proc[col].fillna(df_proc[col].median())

    num_features = df_proc.select_dtypes(include=[np.number]).columns.drop("phenotype").tolist()
    for col in num_features:
        lo, hi = df_proc[col].quantile(0.01), df_proc[col].quantile(0.99)
        df_proc[col] = df_proc[col].clip(lower=lo, upper=hi)

    X = df_proc.drop(columns=["phenotype"])
    y = df_proc["phenotype"]
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    scaler = StandardScaler()
    scaler.fit(X_train)
    X_train_scaled = pd.DataFrame(scaler.transform(X_train), columns=feature_names)

    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train_scaled, y_train)

    model = LGBMClassifier(n_estimators=100, random_state=42, verbose=-1)
    model.fit(X_res, y_res)

    explainer = shap.TreeExplainer(model)

    return model, scaler, explainer, le_target, feature_names


print("Training model ...")
model, scaler, explainer, le_target, feature_names = load_and_train()
print("Model ready!")

# ─── Flask app ───────────────────────────────────────────────────────────────────
app = Flask(__name__)

# ─── Feature metadata for the form ──────────────────────────────────────────────
FIELDS = [
    ("sex",   "Sex",                   "select", None,   None,   None,  None),
    ("hb",    "Haemoglobin (g/dL)",    "number", 10.0,   4.0,   20.0,  0.1),
    ("pcv",   "PCV / Haematocrit (%)", "number", 35.0,  10.0,   60.0,  0.1),
    ("rbc",   "RBC (x10^12/L)",        "number",  4.5,   2.0,    8.0,  0.01),
    ("mcv",   "MCV (fL)",             "number", 80.0,  40.0,  120.0,  0.1),
    ("mch",   "MCH (pg)",             "number", 27.0,  15.0,   40.0,  0.1),
    ("mchc",  "MCHC (g/dL)",          "number", 33.0,  20.0,   45.0,  0.1),
    ("rdw",   "RDW (%)",              "number", 13.0,   8.0,   25.0,  0.1),
    ("wbc",   "WBC (x10^9/L)",        "number",  7.0,   2.0,   20.0,  0.1),
    ("neut",  "Neutrophils (%)",      "number", 50.0,  10.0,   90.0,  0.1),
    ("lymph", "Lymphocytes (%)",      "number", 35.0,   5.0,   80.0,  0.1),
    ("plt",   "Platelets (x10^9/L)",  "number", 250.0, 50.0, 1200.0, 1.0),
    ("hba",   "HbA (%)",              "number", 87.0,  50.0,  100.0,  0.1),
    ("hba2",  "HbA2 (%)",             "number",  2.5,   0.0,   10.0,  0.1),
    ("hbf",   "HbF (%)",              "number",  0.5,   0.0,   30.0,  0.01),
]

# ─── Single-file HTML template ──────────────────────────────────────────────────
HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Alpha-Thalassemia Screening</title>
<style>
  :root{--bg:#f0f2f6;--card:#fff;--primary:#e74c5e;--primary-light:#fce4ec;
        --green:#43a047;--green-light:#e8f5e9;--text:#333;--muted:#888;--border:#dde}
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:'Segoe UI',system-ui,sans-serif;background:var(--bg);color:var(--text);
       display:flex;min-height:100vh}
  .sidebar{width:340px;background:var(--card);border-right:1px solid var(--border);
           padding:28px 22px;overflow-y:auto;position:fixed;top:0;bottom:0}
  .sidebar h2{font-size:1.15rem;margin-bottom:18px;color:var(--primary)}
  .field{margin-bottom:14px}
  .field label{display:block;font-size:.82rem;font-weight:600;margin-bottom:4px;color:#555}
  .field input,.field select{width:100%;padding:8px 10px;border:1px solid var(--border);
           border-radius:6px;font-size:.9rem;background:#fafbfc}
  .field input:focus,.field select:focus{outline:none;border-color:var(--primary)}
  .btn{width:100%;padding:12px;border:none;border-radius:8px;font-size:1rem;font-weight:700;
       cursor:pointer;color:#fff;background:var(--primary);margin-top:10px;transition:.2s}
  .btn:hover{opacity:.9;transform:translateY(-1px)}
  .main{margin-left:340px;flex:1;padding:36px 42px;max-width:960px}
  .main h1{font-size:1.6rem;margin-bottom:6px}
  .main .subtitle{color:var(--muted);margin-bottom:28px;font-size:.92rem;line-height:1.5}
  .result-grid{display:grid;grid-template-columns:1fr 1fr;gap:24px;margin-top:20px}
  .card{background:var(--card);border-radius:12px;padding:24px;box-shadow:0 1px 4px rgba(0,0,0,.07)}
  .card h3{font-size:1rem;margin-bottom:12px;color:#555}
  .prediction-label{font-size:1.35rem;font-weight:700;margin-bottom:8px;padding:10px 16px;border-radius:8px}
  .pred-carrier{color:var(--primary);background:var(--primary-light)}
  .pred-normal{color:var(--green);background:var(--green-light)}
  .confidence{font-size:2rem;font-weight:800;margin:10px 0 4px}
  .conf-sub{font-size:.82rem;color:var(--muted)}
  .prob-table{width:100%;border-collapse:collapse;margin-top:10px;font-size:.88rem}
  .prob-table th,.prob-table td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--border)}
  .prob-table th{color:var(--muted);font-weight:600}
  .shap-img{width:100%;border-radius:8px;margin-top:8px}
  .info-box{background:#e3f2fd;border-radius:10px;padding:18px 22px;color:#1565c0;font-size:.9rem;margin-top:20px}
  .spinner{display:inline-block;width:18px;height:18px;border:3px solid #ccc;
           border-top-color:var(--primary);border-radius:50%;animation:spin .6s linear infinite;
           vertical-align:middle;margin-right:8px}
  @keyframes spin{to{transform:rotate(360deg)}}
  #loading{display:none;margin-top:14px;font-size:.9rem;color:var(--muted)}
  .footer{margin-top:32px;padding-top:16px;border-top:1px solid var(--border);
          font-size:.8rem;color:var(--muted)}
  @media(max-width:800px){
    .sidebar{position:relative;width:100%;border-right:none;border-bottom:1px solid var(--border)}
    .main{margin-left:0}
    body{flex-direction:column}
    .result-grid{grid-template-columns:1fr}
  }
</style>
</head>
<body>

<aside class="sidebar">
  <h2>&#x1FA78; Patient Blood Parameters</h2>
  <form id="predictForm">
    {% for key, label, ftype, default, mn, mx, step in fields %}
    <div class="field">
      <label for="{{ key }}">{{ label }}</label>
      {% if ftype == "select" %}
        <select id="{{ key }}" name="{{ key }}">
          <option value="female">Female</option>
          <option value="male">Male</option>
        </select>
      {% else %}
        <input type="number" id="{{ key }}" name="{{ key }}"
               value="{{ default }}" min="{{ mn }}" max="{{ mx }}" step="{{ step }}">
      {% endif %}
    </div>
    {% endfor %}
    <button type="submit" class="btn">&#x1F52C; Predict</button>
    <div id="loading"><span class="spinner"></span>Running prediction...</div>
  </form>
</aside>

<div class="main">
  <h1>&#x1FA78; Alpha-Thalassemia Carrier Screening Tool</h1>
  <p class="subtitle">
    This app uses a <strong>LightGBM</strong> model trained on full blood count (FBC) and HPLC
    parameters to predict whether a patient is an <strong>alpha-thalassemia carrier</strong> or
    <strong>normal</strong>. Enter patient values on the left and click <strong>Predict</strong>.
  </p>

  <div id="placeholder" class="info-box">
    &#x1F448; Fill in the patient parameters and click <strong>Predict</strong> to get started.
  </div>

  <div id="results" style="display:none">
    <div class="result-grid">
      <div class="card">
        <h3>Prediction</h3>
        <div id="pred-badge" class="prediction-label"></div>
        <div class="confidence" id="conf-value"></div>
        <div class="conf-sub">Confidence</div>
        <table class="prob-table" style="margin-top:16px">
          <tr><th>Class</th><th>Probability</th></tr>
          <tr><td>Alpha Carrier</td><td id="prob0"></td></tr>
          <tr><td>Normal</td><td id="prob1"></td></tr>
        </table>
      </div>
      <div class="card">
        <h3>&#x1F50D; SHAP Explanation</h3>
        <p style="font-size:.82rem;color:var(--muted);margin-bottom:6px">
          Feature contributions to this prediction
        </p>
        <img id="shap-img" class="shap-img" alt="SHAP waterfall plot">
      </div>
    </div>
  </div>
  <div class="footer">Built with Flask &middot; Model: LightGBM &middot; Explanations: SHAP TreeExplainer</div>
</div>

<script>
document.getElementById("predictForm").addEventListener("submit", async function(e){
  e.preventDefault();
  const form = new FormData(this);
  const data = {};
  for(const [k,v] of form.entries()) data[k] = v;

  document.getElementById("loading").style.display = "block";
  document.getElementById("results").style.display = "none";
  document.getElementById("placeholder").style.display = "none";

  try{
    const res = await fetch("/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(data)
    });
    const j = await res.json();

    const badge = document.getElementById("pred-badge");
    if(j.label === "alpha carrier"){
      badge.textContent = "\uD83E\uDDEC " + "Alpha Carrier";
      badge.className = "prediction-label pred-carrier";
    } else {
      badge.textContent = "\u2705 Normal";
      badge.className = "prediction-label pred-normal";
    }

    document.getElementById("conf-value").textContent = j.confidence.toFixed(1) + " %";
    document.getElementById("prob0").textContent = (j.probabilities[0]*100).toFixed(1) + " %";
    document.getElementById("prob1").textContent = (j.probabilities[1]*100).toFixed(1) + " %";
    document.getElementById("shap-img").src = "data:image/png;base64," + j.shap_plot;

    document.getElementById("results").style.display = "block";
  }catch(err){
    alert("Prediction failed: " + err);
  }finally{
    document.getElementById("loading").style.display = "none";
  }
});
</script>
</body>
</html>
"""


# ─── Routes ──────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template_string(HTML, fields=FIELDS)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    row = {}
    for key, *_ in FIELDS:
        if key == "sex":
            row[key] = 0 if data[key] == "female" else 1
        else:
            row[key] = float(data[key])

    input_df = pd.DataFrame([row], columns=feature_names)
    input_scaled = pd.DataFrame(scaler.transform(input_df), columns=feature_names)

    pred_class = int(model.predict(input_scaled)[0])
    pred_proba = model.predict_proba(input_scaled)[0].tolist()
    label = le_target.inverse_transform([pred_class])[0]
    confidence = pred_proba[pred_class] * 100

    # SHAP waterfall → PNG base64
    shap_vals = explainer.shap_values(input_scaled)
    if isinstance(shap_vals, list):
        sv = shap_vals[pred_class]
    else:
        sv = shap_vals

    base_val = (
        explainer.expected_value[pred_class]
        if isinstance(explainer.expected_value, (list, np.ndarray))
        else explainer.expected_value
    )
    explanation = shap.Explanation(
        values=sv[0],
        base_values=float(base_val),
        data=input_scaled.iloc[0].values,
        feature_names=feature_names,
    )
    fig, ax = plt.subplots(figsize=(7, 5))
    shap.plots.waterfall(explanation, max_display=15, show=False)
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    shap_b64 = base64.b64encode(buf.read()).decode("utf-8")

    return jsonify({
        "label": label,
        "confidence": confidence,
        "probabilities": pred_proba,
        "shap_plot": shap_b64,
    })


if __name__ == "__main__":
    print("Server running at http://localhost:3000")
    app.run(host="0.0.0.0", port=3000, debug=False)
