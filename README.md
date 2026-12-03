# Which AI Lab Fits Your Mind? — Big Five ML & Streamlit App

An end-to-end machine learning project that predicts a personality archetype from 19 **IPIP Big Five** questions and 3 demographic inputs, then matches the user with an AI lab persona in an interactive **Streamlit** app.

![App questionnaire](assets/app_questionnaire.png)

## Results at a Glance

| | |
| :--- | :--- |
| **Dataset** | 19,719 raw responses → 19,491 after cleaning |
| **Features** | 19 Likert items (1–5) + `age`, `gender`, `hand` |
| **Target** | 4 archetypes: `Moderate`, `Resilient`, `Overcontroller`, `Undercontroller` |
| **Final model** | Stacking Ensemble (MLP + HistGradientBoosting + Logistic Regression → Logistic Regression meta-learner) |
| **Holdout test** | Macro F1 **0.840** · Accuracy **0.890** · Balanced Accuracy **0.832** · Weighted F1 **0.887** |
| **Experiment tracking** | MLflow (local SQLite store) |

---

## How It Works

### 1. EDA & Cleaning — [`eda.ipynb`](eda.ipynb)
- Loads `Data/data.csv` (item definitions and target rules in [`Data/codebook.txt`](Data/codebook.txt)).
- Generates an automated profile report with `data_profiling` (saved locally to `reports/data_profile.html`).
- Audits missing values, implicit zeros, the target and demographic distributions, age outliers, item correlations (finding the reverse-scored items `E4`, `E10`, `N2` and `N4`), duplicates, and straight-line responses.
- Cleaning pipeline: drops exact duplicates, all-zero rows, straight-liners (`std == 0`), invalid ages (`< 13` or `> 100`), and rows missing `gender`/`hand`.
- Exports `Data/cleaned_data.csv`.

### 2. Modeling — [`modeling.ipynb`](modeling.ipynb)
- Stratified 80/20 train/test split (15,592 / 3,899 rows).
- Preprocessing with a `ColumnTransformer`: median impute + `StandardScaler` for numeric columns; most-frequent impute + `OneHotEncoder` + `StandardScaler` for categorical columns.
- **Baseline screening:** compares 11 candidate models (XGBoost, MLP, HistGradientBoosting, linear, discriminant and stacking models, among others) with 5-fold CV on Macro F1. The top 3 go through to tuning.
- **Hyperparameter tuning:** `hyperopt` (15 trials per model). The Stacking Ensemble wins with a CV Macro F1 of 0.822.
- **Final evaluation:** fits once on the train set, evaluates on the untouched test set, and exports:
  - `models/original_pipeline.joblib`
  - `models/original_label_encoder.joblib`
- Every CV run, tuning trial and the final model are logged to **MLflow** as nested runs.

### 3. Interactive App — [`app.py`](app.py)
- A 3-slide questionnaire (About You → statements) with a progress bar across all 22 inputs.
- Loads the saved pipeline, predicts the archetype, and shows the matching AI lab persona in a results dialog:

| Archetype | AI Lab | Persona |
| :--- | :--- | :--- |
| `Resilient` | Gemini (Google) | The Steady Ecosystem Builder |
| `Overcontroller` | Anthropic (Claude) | The Thoughtful Safety Architect |
| `Undercontroller` | Grok (xAI) | The Unfiltered Maverick |
| `Moderate` | OpenAI (ChatGPT) | The Everyday Explorer |

---

## Project Structure

```text
├── app.py                     # Streamlit web application
├── eda.ipynb                  # EDA, data cleaning, and cleaned dataset export
├── modeling.ipynb             # Model screening, tuning, MLflow tracking, and export
├── requirements.txt           # Python dependencies
├── Data/
│   ├── codebook.txt           # Item text, scale (1–5), and target rules
│   ├── data.csv               # Raw IPIP Big Five dataset
│   └── cleaned_data.csv       # Output of eda.ipynb, input to modeling.ipynb
├── models/
│   ├── original_pipeline.joblib
│   └── original_label_encoder.joblib
└── assets/
    ├── robot_*.jpg            # Persona images used in the app
    ├── app_questionnaire.png  # App screenshot
    ├── eda_findings.png       # EDA summary figure
    └── 1.–5. Model *.png      # MLflow screenshots: runs, evaluation, params,
                               # classification report, confusion matrix
```

Local-only outputs are git-ignored: `reports/`, `mlruns/`, `mlartifacts/` and `mlflow.db`.

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/VABUX/ai-personality-match.git
cd ai-personality-match
```

### 2. Create and activate a virtual environment

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Streamlit App

The trained model files are already in `models/`, so you can start the app right away:

```bash
streamlit run app.py
```

Then open the local URL shown in your terminal (usually `http://localhost:8501`).

---

## Re-running the Notebooks (Optional)

1. Create the git-ignored output folder used by the profiling report:
   ```bash
   mkdir -p reports
   ```
2. Run **`eda.ipynb`** to explore the data and regenerate `Data/cleaned_data.csv`.
3. Run **`modeling.ipynb`** to retrain and tune the models and re-export the `.joblib` files in `models/`.
4. Browse the experiments in the MLflow UI:
   ```bash
   mlflow ui --backend-store-uri sqlite:///mlflow.db
   ```

---

## Dataset & Features

- **19 personality items** (`N1`–`N10`, `E1`, `E3`–`E5`, `E7`, `E9`–`E10`, `C4`, `A4`), each rated 1–5 (`1 = Disagree` to `5 = Agree`). Values are the raw answers; reverse-scored items are not flipped.
- **3 demographic features:** `age`, `gender` (`Male`, `Female`, `Other`) and `hand` (`Right`, `Left`, `Both`).
- **Target:** an archetype derived from OCEAN z-scores (full rules in `Data/codebook.txt`):
  - `Resilient`: Neuroticism < −0.5
  - `Overcontroller`: Extraversion < −0.5 **and** Neuroticism > 0.5
  - `Undercontroller`: Conscientiousness < −0.2 **and** Agreeableness < −0.2
  - `Moderate`: the default when no other rule matches

  The data has 4 classes, with class shares of about 43% / 31% / 14% / 12% (`Moderate` / `Resilient` / `Overcontroller` / `Undercontroller`). That is why the split is stratified and Macro F1 is the selection metric.
