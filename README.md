# Explainable Multi-Disease Risk Prediction System

An MCA project that predicts a person's risk of six conditions (**diabetes**, **heart disease**, **chronic kidney disease**, **liver disease**, **thyroid disease** and **high-risk pregnancy**) using machine learning, and explains *why* it made each prediction using **SHAP**. Everything runs in a simple **Streamlit** web app.

> ⚠️ This is an educational project, not a medical device. Its predictions must not be used to diagnose or treat anyone.

---

## 1. What the project does (in plain words)

1. **Data**: six public, real medical datasets from the UCI Machine Learning Repository.
2. **Cleaning**: Pandas turns each dataset into a tidy table of numbers (text such as "yes"/"no" becomes 1/0, and the target becomes 1 = disease, 0 = no disease).
3. **Models**: for each disease we train three models and compare them:
   - **Logistic Regression**: a simple, classic baseline.
   - **Random Forest**: many decision trees that vote.
   - **XGBoost**: boosted trees, usually strong on tabular data.
4. **Evaluation**: each model is scored with 5-fold cross-validation and on a held-out test set (20% of the data the model never saw).
5. **Explainability (SHAP)**: for every prediction, SHAP shows how much each input pushed the risk up or down.
6. **Web app**: enter a patient's details, get a risk score, and see the explanation.

## 2. Folder structure

```
disease-risk-system/
├── Multi_Disease_Risk_Prediction.ipynb  ← the whole project as one Google Colab notebook
├── app.py                  ← the Streamlit web app (run this)
├── requirements.txt        ← Python libraries to install
├── data/
│   └── raw/                ← original datasets, one CSV per disease
├── src/
│   ├── config.py           ← describes each disease: file, target column, every input field
│   ├── data_prep.py        ← cleans the raw data with Pandas
│   ├── train.py            ← trains + compares the 3 models per disease, saves them, draws plots
│   ├── explain.py          ← SHAP helper functions used by train.py and app.py
│   └── download_data.py    ← (optional) re-downloads the datasets from UCI
├── models/                 ← saved trained models (.joblib) + best_models.json
└── reports/
    ├── metrics.csv         ← all scores for all models
    └── figures/            ← ROC curves, confusion matrices, SHAP plots
```

## 3. Easiest way: run it in Google Colab (nothing to install)

The file **`Multi_Disease_Risk_Prediction.ipynb`** does the whole project in one notebook: it downloads the data, cleans it, trains and compares the models, shows the results and SHAP explanations, and has a form where you can try your own predictions.

1. Go to **https://colab.research.google.com** and sign in with your Google account.
2. In the window that opens, click the **Upload** tab (or **File → Upload notebook**) and choose `Multi_Disease_Risk_Prediction.ipynb`.
3. Click **Runtime → Run all**. If Colab warns *"This notebook was not authored by Google"*, click **Run anyway**.
4. Wait about **3 to 5 minutes**. Each cell shows a green ✓ when it's done.
5. Scroll to **Step 8** at the bottom. Pick a disease, change values if you like, and click **Predict risk**.

To keep your own copy, use **File → Save a copy in Drive**. Colab forgets everything when you close it, so next time just **Run all** again.

## 4. Run it on your own computer (Streamlit web app)

You need **Python 3.12 or newer** (tested with 3.13; check with `python --version`). Python from the Microsoft Store works fine. Every library installs from ready-made Windows packages, so no C++ compiler is needed.

```bash
# 1. Go into the project folder
cd disease-risk-system

# 2. Create a virtual environment (a private space for this project's libraries)
python -m venv .venv
# Windows (Command Prompt or PowerShell):
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install the libraries
pip install -r requirements.txt

# 4. Start the web app
streamlit run app.py
```

Your browser opens at http://localhost:8501. Pick a disease on the left, fill in the form, and press **Predict risk**.

Tip: above the form you can choose **"Typical healthy person"** or **"Typical person with the disease"**. This fills every box with real median values from the dataset, which is handy for diseases with many lab tests (kidney has 24). Change any box after that.

**Windows troubleshooting**
- *PowerShell says "running scripts is disabled"* when activating: run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, answer `Y`, then activate again. Or use Command Prompt instead.
- *`streamlit` is not recognised*: make sure the venv is activated (you see `(.venv)` at the start of the line), or run `python -m streamlit run app.py`.

The trained models are already included, so step 4 works straight away. To **retrain** everything (about 2 minutes):

```bash
python -m src.train            # all six diseases
python -m src.train heart      # just one disease
```

If the app shows an error while loading a model (this can happen if you installed different library versions), simply run `python -m src.train` once and reload the page.

Other useful commands:

```bash
python -m src.data_prep        # clean the data and print a summary of each dataset
python -m src.download_data    # re-download the raw datasets from UCI (needs internet)
```

## 5. The datasets

| Disease | Dataset | Rows | Inputs | % with disease | Notes |
|---|---|---|---|---|---|
| Diabetes | [CDC Diabetes Health Indicators](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators) (US BRFSS 2015 survey) | 253,680 | 21 | 13.9% | Lifestyle and health survey answers, no missing values |
| Heart disease | [Heart Disease, Cleveland](https://archive.ics.uci.edu/dataset/45/heart+disease) | 303 | 13 | 45.9% | Clinical tests; the 0 to 4 severity score is turned into yes/no (any value above 0 = disease) |
| Chronic kidney disease | [Chronic Kidney Disease](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease) (Apollo Hospitals, India) | 400 | 24 | 62.5% | Blood and urine tests; about 10% of values are missing |
| Liver disease | [Indian Liver Patient Dataset (ILPD)](https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset) | 583 | 10 | 71.4% | Liver blood tests (bilirubin, enzymes, proteins) plus age and sex |
| Maternal health risk | [Maternal Health Risk](https://archive.ics.uci.edu/dataset/863/maternal+health+risk) (rural clinics, Bangladesh) | 452 | 6 | 24.8% | Pregnant women's age, blood pressure, blood sugar, temperature and heart rate; target = "high risk" pregnancy |
| Thyroid disease | [Thyroid Disease](https://archive.ics.uci.edu/dataset/102/thyroid+disease), file `thyroid0387` (Garvan Institute, Australia) | 7,658 | 18 | 11.6% | Hormone blood tests (TSH, T3, T4) and medical history; target = hyper- or hypothyroid |

**Why these?** They are free, widely cited in research papers, and cover different kinds of medical data: survey answers (diabetes), clinical and blood tests (heart, kidney, liver, thyroid) and routine pregnancy check-up measurements (maternal health). That variety is a strong point for a "multi-disease" report.

The famous *Pima Indians Diabetes* dataset was not used because it is no longer hosted by UCI and only has 768 rows of women of one community; the CDC dataset is much larger and more general.

## 6. Cleaning steps (`src/data_prep.py`)

- **Diabetes**: drop the `ID` column. Everything else is already numeric.
- **Heart**: create `target` = 1 if `num` > 0. The 6 missing values in `ca` and `thal` are kept as blanks.
- **Kidney**: remove stray tab characters (the raw file has `"ckd\t"` and `"\tno"`), convert text to numbers (`normal`/`abnormal` → 0/1, `yes`/`no` → 1/0, `good`/`poor` → 0/1), and `class` → `target`.
- **Liver**: `Gender` → 0/1, `Selector` (1 = liver patient, 2 = not) → `target`, rename `A/G Ratio` → `AG_Ratio`.
- **Maternal health**: 562 of the 1,014 rows are exact copies of other rows, so duplicates are removed (otherwise the same woman could be in both train and test, which inflates scores). A heart rate of 7 is treated as a typo (missing). `RiskLevel` "high risk" → 1, low or mid → 0.
- **Thyroid**: the raw file has no header and uses `?` for missing. The diagnosis code is turned into 1 = hyper- or hypothyroid (letters A to H) and 0 = no condition (`-`); rows with only other comments are dropped. Impossible ages (e.g. 455) become missing. The "was it measured?" flags, TBG (almost always missing) and referral source are not used.
- **Missing values** are filled with the **median** of the training data inside each model's pipeline, so the test set never "leaks" into training.

## 7. Results

Scores on the 20% test set (CV = mean ROC-AUC over 5-fold cross-validation on the training set). **Bold** = the model chosen for the app (best CV ROC-AUC).

| Disease | Model | CV ROC-AUC | Test ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Diabetes | Logistic Regression | 0.823 | 0.820 | 0.732 | 0.311 | 0.761 | 0.441 |
| Diabetes | Random Forest | 0.828 | 0.824 | 0.726 | 0.308 | 0.777 | 0.441 |
| Diabetes | **XGBoost** | **0.831** | **0.827** | 0.724 | 0.308 | 0.792 | 0.444 |
| Heart | **Logistic Regression** | **0.896** | **0.950** | 0.869 | 0.812 | 0.929 | 0.867 |
| Heart | Random Forest | 0.883 | 0.955 | 0.885 | 0.818 | 0.964 | 0.885 |
| Heart | XGBoost | 0.851 | 0.950 | 0.885 | 0.818 | 0.964 | 0.885 |
| Kidney | **Logistic Regression** | **1.000** | **1.000** | 0.975 | 1.000 | 0.960 | 0.980 |
| Kidney | Random Forest | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Kidney | XGBoost | 0.998 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Liver | Logistic Regression | 0.713 | 0.830 | 0.735 | 0.919 | 0.687 | 0.786 |
| Liver | **Random Forest** | **0.744** | **0.772** | 0.752 | 0.800 | 0.868 | 0.832 |
| Liver | XGBoost | 0.722 | 0.753 | 0.718 | 0.791 | 0.819 | 0.805 |
| Maternal health | Logistic Regression | 0.870 | 0.947 | 0.879 | 0.731 | 0.826 | 0.775 |
| Maternal health | Random Forest | 0.910 | 0.921 | 0.868 | 0.739 | 0.739 | 0.739 |
| Maternal health | **XGBoost** | **0.922** | **0.937** | 0.868 | 0.762 | 0.696 | 0.727 |
| Thyroid | Logistic Regression | 0.972 | 0.979 | 0.939 | 0.674 | 0.921 | 0.778 |
| Thyroid | **Random Forest** | **0.998** | **0.999** | 0.987 | 0.920 | 0.972 | 0.945 |
| Thyroid | XGBoost | 0.997 | 0.998 | 0.986 | 0.902 | 0.983 | 0.941 |

**How to read these numbers**

- **ROC-AUC**: how well the model ranks sick people above healthy ones. 0.5 = coin toss, 1.0 = perfect.
- **Precision**: of the people flagged as "at risk", how many really had the disease.
- **Recall**: of the people who really had the disease, how many were flagged. In screening, recall matters most, because missing a sick person is worse than a false alarm.
- **F1**: a balance of precision and recall.

**What the results tell us** (good points for your viva):

- **Diabetes** is the hardest task (AUC ≈ 0.83) because it uses only survey answers, not blood tests. Precision is low (≈ 0.31) because only 14% of people have diabetes, so many people flagged are false alarms; recall is high (≈ 0.79), which suits screening. XGBoost is best, but only slightly.
- **Heart disease**: all three models are close (test AUC ≈ 0.95). The simple Logistic Regression wins on cross-validation, showing that a complex model is not always better on small data.
- **Kidney disease**: near-perfect scores. This is a known property of this dataset (tests like haemoglobin, specific gravity and creatinine separate the two groups very clearly) and of its small size, so real-world performance would be lower. Mention this honestly in the report.
- **Liver disease** is hard (CV AUC ≈ 0.74). The ILPD blood tests overlap a lot between the two groups and the "not a liver patient" group is small (167 people), so even a "typical healthy" input gets a moderate score. Published papers on this dataset report similar numbers.
- **Maternal health**: good (AUC ≈ 0.92 for XGBoost) with only 6 simple measurements. SHAP shows blood sugar matters most, followed by body temperature, age and systolic blood pressure. Removing duplicates lowered the scores compared with many online notebooks, which report about 0.98 because the same rows end up in train and test.
- **Thyroid**: excellent (AUC ≈ 0.998). SHAP shows TSH is by far the most important test, followed by TT4, FTI and T3. This is exactly how doctors diagnose thyroid problems, a nice example of SHAP confirming the model learned sensible medicine.
- Models use **balanced class weights** so that the rarer "disease" class is not ignored. Because of this, the app's percentage is a *relative risk score*, not an exact probability.

Plots for every disease are in `reports/figures/`: `*_roc.png`, `*_confusion.png`, `*_shap_bar.png`, `*_shap_beeswarm.png`.

## 8. Explainability with SHAP (`src/explain.py`)

SHAP gives each input a number for each prediction:

- **positive** → that input *raised* the risk for this person
- **negative** → that input *lowered* the risk
- all the numbers add up from the average prediction to this person's prediction

The app shows:

- **Waterfall plot** (Predict tab): one patient's explanation, feature by feature.
- **Top 5 factors** in plain words, e.g. "🔺 High blood pressure = 1 → raises risk".
- **Bar plot** (What drives risk tab): which features matter most on average.
- **Beeswarm plot**: every dot is one test patient. Red = high value of that feature, blue = low. Dots on the right raised risk.

Example insights from the diabetes model: poor general health, high blood pressure, high BMI, older age and high cholesterol raise risk most; higher income lowers it.

Technical note: Logistic Regression uses `shap.LinearExplainer` and the tree models use `shap.TreeExplainer`. For Logistic Regression and XGBoost the SHAP values are in log-odds; for Random Forest they are in probability units.

## 9. Design choices and limitations

- Category codes (e.g. chest pain type 1 to 4) are kept as single numbers instead of one-hot columns, so each SHAP explanation maps to exactly one form field. One-hot encoding could slightly improve Logistic Regression.
- Hyperparameters are sensible defaults, not tuned. Adding `GridSearchCV` or Optuna tuning is a good "future work" item.
- The six conditions use different datasets with different inputs, so one patient cannot be scored for all of them at once. A future version could use a single dataset that covers several diseases for the same patients.
- Most datasets are small (heart, kidney, liver, maternal health) or self-reported (diabetes), and come from specific populations (USA, India, Australia, Bangladesh), so results may not transfer to other groups.

## 10. Ideas for future work

- Hyperparameter tuning and probability calibration.
- More diseases (e.g. breast cancer, Parkinson's, hepatitis C, stroke).
- A downloadable PDF report per patient.
- Fairness check: do the models work equally well for men and women, or across age groups?
- Deploy the app online with Streamlit Community Cloud.

## 11. Tech stack

Python · Pandas · NumPy · Scikit-learn · XGBoost · SHAP · Matplotlib · Streamlit · Joblib
