# Dataset

This project uses the **Symptom-to-Disease Medical Dataset** by Harrachi Mustapha,
hosted on Kaggle, derived from the DDXPlus dataset (Mila – Quebec AI Institute).

Kaggle page:
https://www.kaggle.com/datasets/harrachimustapha/symptom-to-disease-medical-dataset

License: CC BY 4.0.

## Download via Kaggle CLI

```bash
pip install kaggle
# place your kaggle.json API token in ~/.kaggle/kaggle.json first
kaggle datasets download -d harrachimustapha/symptom-to-disease-medical-dataset -p data/raw --unzip
```

After downloading, you should have:

```
data/raw/
├── patients.csv
├── patient_evidences.csv
└── diseases.csv
```

(The published dataset has 7 subsets in total; this project only uses these 3 — see the
paper's "Dataset" section for the full schema.)

## Note on running in Kaggle notebooks

If you run `notebooks/automated-er-optimizer.ipynb` directly on Kaggle (rather than
locally), you can attach the dataset to the notebook via "Add Input" instead of
downloading it — the notebook already points at the standard
`/kaggle/input/datasets/harrachimustapha/symptom-to-disease-medical-dataset/...` path.
