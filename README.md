# AI Symptom Checker

A Flask web app that suggests a likely disease from a list of symptoms, and shows a description, precautions and common medications for it. It is a student machine learning project.

> **Not medical advice.** The model learned from a small, artificial dataset. Do not use it to diagnose or treat anyone.

## What it does

- **Symptom checker:** choose from 132 symptoms with autocomplete. The model picks one of 41 diseases and shows how confident it is.
- **Details for the result:** description, precautions and medications, read from CSV files.
- **About page:** interactive Plotly charts of the training data.
- **Contact page:** a static page with an FAQ.

## The model

A random forest from scikit-learn, trained in [`dataset+EDA+TRAINING.ipynb`](notebooks/dataset+EDA+TRAINING.ipynb) on `Training.csv`: 4,920 rows, 132 yes/no symptoms and 41 diseases.

The notebook reports 100% test accuracy. **That number says little about real use.** Only 304 of the 4,920 rows are different from each other, so nearly every test row was also in the training data. The 94% shown on the website is a fixed number in `app.py`, not a measurement.

## Run it

You need Python 3.11 and [Git LFS](https://git-lfs.com). The model file is 175 MB and stored with LFS. Without LFS you only get a small placeholder, and the app does not start.

```bash
git lfs install
git clone https://github.com/Kapurrrishabh/AI-medical.git
cd AI-medical
python3.11 -m venv .venv && source .venv/bin/activate
sed 's/^numpy==.*/numpy==1.26.4/' requirements.txt > requirements-local.txt
pip install -r requirements-local.txt
python app.py                    # http://127.0.0.1:5000
```

The `sed` line is needed because `requirements.txt` asks for NumPy 2.3.1, while scikit-learn 1.3.2 only works with NumPy below 2. Keep scikit-learn at 1.3.2: newer versions cannot use the saved model.

## Routes

| Route | Purpose |
|---|---|
| `/` | Symptom checker |
| `/predict` | Form target. Expects a comma-separated list in the field `symtoms` |
| `/api/symptoms` | All symptom names as JSON |
| `/about`, `/contact` | Information pages |

## Structure

```
app.py                  the web app
demo.py                 an alternative version that builds its label tables from the data
model/                  randomforest_new.pkl (used by the app) and svc.pkl
notebooks/              data analysis and training
notebooks/datasets/     symptoms, descriptions, precautions, medications, diets, workouts
templates/, static/     pages and styles
render.yaml             settings for Render
```

## Known issues

- `requirements.txt` cannot be installed as it is (see above).
- `render.yaml` downloads the model to `/var/data/model`, but the app reads it from `model/`.
