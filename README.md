# Which AI Lab Fits Your Mind? — Big Five ML & Streamlit App

An end-to-end machine learning project and interactive **Streamlit** web application that predicts your personality archetype from 19 **IPIP Big Five** personality questions and 3 demographic inputs, then matches you with an AI lab persona.

## How It Works

1. **Data & Preprocessing (`preprocessing.ipynb`)**
   - Starts from `Data/data.csv` (see `Data/codebook.txt` for item definitions and target rules).
   - Performs Exploratory Data Analysis (EDA), missing-value checks, distribution/correlation analysis, and data cleaning, then exports `Data/cleaned_data.csv`.
2. **Model Training (`model_original.ipynb`)**
   - Splits the cleaned dataset into train/test sets and builds a scikit-learn preprocessing + classification pipeline.
   - Screens baseline models using 5-fold cross-validation, tunes hyperparameters with `hyperopt`, evaluates on the test set, and exports:
     - `models/original_pipeline.joblib`
     - `models/original_label_encoder.joblib`
3. **Interactive App (`app.py`)**
   - Loads the saved pipeline and label encoder to classify users into one of five personality archetypes derived from OCEAN z-scores (`Resilient`, `Overcontroller`, `Undercontroller`, or `Moderate`), mapped to an AI lab persona (Google Gemini, Anthropic Claude, xAI Grok, or OpenAI).

---

## Project Structure

```text
├── app.py                     # Streamlit web application
├── preprocessing.ipynb        # EDA, data cleaning, and cleaned dataset export
├── model_original.ipynb       # Model screening, hyperparameter tuning, and export
├── requirements.txt           # Python dependencies
├── .streamlit/
│   └── config.toml            # Streamlit theme/UI configuration
├── Data/
│   ├── codebook.txt           # Feature descriptions, scale (1–5), and target rules
│   └── data.csv               # Processed IPIP Big Five dataset
├── models/
│   ├── original_pipeline.joblib
│   └── original_label_encoder.joblib
└── assets/                    # Persona images used in the Streamlit UI
```

---

## Getting Started

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd "ML Learning Project"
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

Pre-trained model artifacts are already included in `models/`, so you can launch the app right away:

```bash
streamlit run app.py
```

Then open the local URL printed in your terminal (typically `http://localhost:8501`).

---

## Re-running the Notebooks (Optional)

If you want to reproduce the EDA, preprocessing, or model training from scratch:

1. Open and run **`preprocessing.ipynb`** to inspect the data and generate `Data/cleaned_data.csv`.
2. Open and run **`model_original.ipynb`** to retrain, tune, and re-export the `.joblib` files in `models/`.

---

## Dataset & Features

- **19 Personality Items** (`N1`–`N10`, `E1`, `E3`–`E5`, `E7`, `E9`–`E10`, `C4`, `A4`) rated on a 1–5 scale (`1 = Disagree` to `5 = Agree`).
- **3 Demographic Features**: `age`, `gender` (`Male`, `Female`, `Other`), and `hand` (`Right`, `Left`, `Both`).
- **5 Target Archetypes**: `Moderate`, `Resilient`, `Overcontroller`, `Undercontroller`, and `Reserved` (defined from OCEAN z-score thresholds in `Data/codebook.txt`).