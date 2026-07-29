# Automated ER Triage Optimizer

Automating Emergency Room (ER) triage classification using PySpark, PCA dimensionality
reduction, and a distributed Random Forest classifier. Patients self-report symptoms;
the pipeline predicts a **RED / YELLOW / GREEN** triage priority.

Based on the paper *"Automating ER Triage using PCA Optimization in PySpark"*
(Hasan, Islam Refat, Shoishab, Farjana — BRAC University). See `paper/` for the full writeup.

> ⚠️ **Research prototype.** Trained on a *synthetic* dataset (DDXPlus-derived, via Kaggle).
> Not validated for clinical use. Any real deployment would require expert clinical review
> and safety evaluation — see Limitations in the paper.

---

## Project layout

```
automated-er-triage-optimizer/
├── README.md
├── requirements.txt
├── notebooks/
│   └── automated-er-optimizer.ipynb   # end-to-end exploratory notebook (Kaggle-ready)
├── src/
│   ├── config.py                      # paths, column lists, constants
│   ├── data_pipeline.py                # ingestion, cleaning, distributed joins
│   ├── train.py                        # builds + trains + evaluates all 6 model variants
│   └── predict.py                      # load a saved model, score a new patient
├── app/
│   └── app.py                          # Streamlit demo: symptom self-report -> triage priority
├── data/
│   └── README.md                       # how to download the dataset
├── models/                             # trained pipeline models get saved here (gitignored)
├── tests/
│   └── test_data_pipeline.py           # sanity checks for the cleaning/join logic
└── paper/
    └── An_Automated_ER_Triage_Optimizer.pdf
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

You also need Java 8/11/17 installed and on `JAVA_HOME` for PySpark to run locally.

## 1. Get the data

Download the dataset from Kaggle (see `data/README.md` for exact steps), and place the
three CSVs (`patients.csv`, `patient_evidences.csv`, `diseases.csv`) under `data/raw/`.

## 2. Train

```bash
python -m src.train --data-dir data/raw --model-dir models
```

This runs the full pipeline: ingest → clean → join → label → vectorize → PCA →
train all 6 model variants (LR, DT, RF, and their PCA-optimized counterparts) →
print a comparison table → save the best-performing pipeline (PCA-Optimized Random Forest)
to `models/pca_rf_model/`.

## 3. Predict on a new patient

```bash
python -m src.predict --model-dir models/pca_rf_model --symptoms E_55,E_101,E_204
```

Symptom codes come from the `evidence_id` column of `patient_evidences.csv`.

## 4. Run the demo app

```bash
streamlit run app/app.py
```

Opens a browser UI where a "patient" can self-report symptoms and instantly get back a
triage priority with a color-coded flag. If no trained model is found under `models/`,
the app falls back to a simple rule-based severity heuristic so the UI still works
end-to-end (clearly labeled as a fallback, not the ML model).

## Model performance (from the paper)

| Model                              | Accuracy | Precision | F1-Score |
|-------------------------------------|:--------:|:---------:|:--------:|
| Logistic Regression                 | 0.998*   | 0.998*    | 0.998*   |
| Decision Tree                       | 0.833    | 0.839     | 0.829    |
| Random Forest                       | 0.828    | 0.850     | 0.827    |
| PCA-Optimized Decision Tree         | 0.865    | 0.877     | 0.864    |
| **PCA-Optimized Random Forest**     | **0.933**| **0.938** | **0.933**|

\* The original notebook had an evaluation bug (see `notebooks/` history) that caused the
"PCA-Optimized Logistic Regression" row to silently re-evaluate the plain baseline's
predictions. That bug is fixed in this repo's `notebooks/automated-er-optimizer.ipynb`
and in `src/train.py` — re-run training to get the corrected PCA-LR numbers, which may
differ from 0.998.

## License

Code: MIT (see below). Dataset: CC BY 4.0, courtesy of Harrachi Mustapha on Kaggle,
derived from the DDXPlus dataset (Mila – Quebec AI Institute).
