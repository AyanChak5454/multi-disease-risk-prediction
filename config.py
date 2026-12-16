"""
config.py - one place that describes every disease the system supports.

For each disease we store:
  * where the raw data lives and which UCI dataset it came from
  * which column is the target (1 = has the disease, 0 = does not)
  * a description of every input feature, used by the Streamlit form:
      - "number" features get a number box (min / max / default)
      - "choice" features get a dropdown that maps a readable label to a code

To add a new disease later, add one more entry to DISEASES and a matching
cleaning function in data_prep.py.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.2

YES_NO = {0: "No", 1: "Yes"}


def num(label, lo, hi, default, step=1.0, help=None):
    return {"type": "number", "label": label, "min": lo, "max": hi,
            "default": default, "step": step, "help": help}


def choice(label, options, default, help=None):
    return {"type": "choice", "label": label, "options": options,
            "default": default, "help": help}


# Feature lists for the liver, pregnancy and thyroid datasets.


LIVER_FEATURES = {
    "Age": num("Age (years)", 1, 100, 45.0, 1.0),
    "Gender": choice("Sex", {0: "Female", 1: "Male"}, 1),
    "TB": num("Total bilirubin (mg/dl)", 0.0, 112.0, 1.0, 0.1),
    "DB": num("Direct bilirubin (mg/dl)", 0.0, 29.5, 0.3, 0.01),
    "Alkphos": num("Alkaline phosphatase (IU/L)", 0.0, 3160.0, 208.0, 10.0),
    "Sgpt": num("ALT / SGPT (IU/L)", 0.0, 3000.0, 35.0, 1.0),
    "Sgot": num("AST / SGOT (IU/L)", 0.0, 7390.0, 42.0, 1.0),
    "TP": num("Total proteins (g/dl)", 0.0, 14.4, 6.6, 0.1),
    "ALB": num("Albumin (g/dl)", 0.0, 8.25, 3.1, 0.1),
    "AG_Ratio": num("Albumin / globulin ratio", 0.0, 4.2, 0.93, 0.01),
}



MATERNAL_FEATURES = {
    "Age": num("Age (years)", 10, 70, 26, 1.0),
    "SystolicBP": num("Systolic blood pressure (mm Hg)", 60, 200, 120, 1.0),
    "DiastolicBP": num("Diastolic blood pressure (mm Hg)", 40, 130, 80, 1.0),
    "BS": num("Blood sugar (mmol/L)", 3.0, 25.0, 7.5, 0.1),
    "BodyTemp": num("Body temperature (°F)", 95.0, 105.0, 98.0, 0.1),
    "HeartRate": num("Resting heart rate (beats/min)", 40, 140, 76, 1.0),
}

THYROID_FEATURES = {
    "age": num("Age (years)", 1, 100, 55, 1.0),
    "sex": choice("Sex", {0: "Female", 1: "Male"}, 0),
    "on_thyroxine": choice("Taking thyroxine", YES_NO, 0),
    "on_antithyroid": choice("Taking antithyroid medication", YES_NO, 0),
    "sick": choice("Currently sick", YES_NO, 0),
    "pregnant": choice("Pregnant", YES_NO, 0),
    "thyroid_surgery": choice("Had thyroid surgery", YES_NO, 0),
    "I131": choice("Had radioactive iodine (I-131) treatment", YES_NO, 0),
    "lithium": choice("Taking lithium", YES_NO, 0),
    "goitre": choice("Goitre (swollen thyroid)", YES_NO, 0),
    "tumor": choice("Thyroid tumour", YES_NO, 0),
    "hypopituitary": choice("Hypopituitarism", YES_NO, 0),
    "psych": choice("Psychiatric condition", YES_NO, 0),
    "TSH": num("TSH, thyroid stimulating hormone (mU/L)", 0.0, 600.0, 1.4, 0.01),
    "T3": num("T3, triiodothyronine (nmol/L)", 0.0, 20.0, 1.9, 0.01),
    "TT4": num("TT4, total thyroxine (nmol/L)", 0.0, 700.0, 104.0, 1.0),
    "T4U": num("T4U, thyroxine uptake", 0.0, 3.0, 0.96, 0.01),
    "FTI": num("FTI, free thyroxine index", 0.0, 900.0, 109.0, 1.0),
}


DISEASES = {
    # ------------------------------------------------------------------ #
    "diabetes": {
        "title": "Diabetes",
        "raw_file": "diabetes.csv",
        "source": "CDC Diabetes Health Indicators (UCI id 891, BRFSS 2015 survey)",
        "url": "https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators",
        "uci_id": 891,
        "target": "Diabetes_binary",
        "features": {
            "HighBP": choice("High blood pressure", YES_NO, 0),
            "HighChol": choice("High cholesterol", YES_NO, 0),
            "CholCheck": choice("Cholesterol check in last 5 years", YES_NO, 1),
            "BMI": num("Body Mass Index (BMI)", 12, 98, 27, 1.0),
            "Smoker": choice("Smoked at least 100 cigarettes in life", YES_NO, 0),
            "Stroke": choice("Ever had a stroke", YES_NO, 0),
            "HeartDiseaseorAttack": choice("Coronary heart disease or heart attack", YES_NO, 0),
            "PhysActivity": choice("Physical activity in last 30 days", YES_NO, 1),
            "Fruits": choice("Eats fruit daily", YES_NO, 1),
            "Veggies": choice("Eats vegetables daily", YES_NO, 1),
            "HvyAlcoholConsump": choice("Heavy alcohol consumption", YES_NO, 0),
            "AnyHealthcare": choice("Has any health coverage", YES_NO, 1),
            "NoDocbcCost": choice("Skipped a doctor visit due to cost (last year)", YES_NO, 0),
            "GenHlth": choice("General health", {1: "Excellent", 2: "Very good", 3: "Good",
                                                 4: "Fair", 5: "Poor"}, 2),
            "MentHlth": num("Days of poor mental health (last 30)", 0, 30, 0, 1.0),
            "PhysHlth": num("Days of poor physical health (last 30)", 0, 30, 0, 1.0),
            "DiffWalk": choice("Serious difficulty walking or climbing stairs", YES_NO, 0),
            "Sex": choice("Sex", {0: "Female", 1: "Male"}, 0),
            "Age": choice("Age group", {1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39",
                                        5: "40-44", 6: "45-49", 7: "50-54", 8: "55-59",
                                        9: "60-64", 10: "65-69", 11: "70-74", 12: "75-79",
                                        13: "80 or older"}, 8),
            "Education": choice("Education level", {1: "Never attended school", 2: "Grades 1-8",
                                                    3: "Grades 9-11", 4: "High school graduate",
                                                    5: "Some college", 6: "College graduate"}, 5),
            "Income": choice("Household income", {1: "< $10k", 2: "$10k-15k", 3: "$15k-20k",
                                                  4: "$20k-25k", 5: "$25k-35k", 6: "$35k-50k",
                                                  7: "$50k-75k", 8: "> $75k"}, 6),
        },
    },
    # ------------------------------------------------------------------ #
    "heart": {
        "title": "Heart disease",
        "raw_file": "heart.csv",
        "source": "Heart Disease, Cleveland Clinic subset (UCI id 45)",
        "url": "https://archive.ics.uci.edu/dataset/45/heart+disease",
        "uci_id": 45,
        "target": "target",
        "features": {
            "age": num("Age (years)", 18, 100, 55, 1.0),
            "sex": choice("Sex", {0: "Female", 1: "Male"}, 1),
            "cp": choice("Chest pain type", {1: "Typical angina", 2: "Atypical angina",
                                             3: "Non-anginal pain", 4: "No chest pain (asymptomatic)"}, 3),
            "trestbps": num("Resting blood pressure (mm Hg)", 80, 220, 130, 1.0),
            "chol": num("Serum cholesterol (mg/dl)", 100, 600, 240, 1.0),
            "fbs": choice("Fasting blood sugar > 120 mg/dl", YES_NO, 0),
            "restecg": choice("Resting ECG", {0: "Normal", 1: "ST-T wave abnormality",
                                              2: "Left ventricular hypertrophy"}, 0),
            "thalach": num("Maximum heart rate achieved", 60, 220, 150, 1.0),
            "exang": choice("Chest pain during exercise", YES_NO, 0),
            "oldpeak": num("ST depression during exercise (oldpeak)", 0.0, 7.0, 1.0, 0.1),
            "slope": choice("Slope of peak exercise ST segment", {1: "Upsloping", 2: "Flat",
                                                                  3: "Downsloping"}, 1),
            "ca": choice("Major vessels coloured by fluoroscopy", {0: "0", 1: "1", 2: "2", 3: "3"}, 0),
            "thal": choice("Thalassemia test", {3: "Normal", 6: "Fixed defect",
                                                7: "Reversible defect"}, 3),
        },
    },
    # ------------------------------------------------------------------ #
    "kidney": {
        "title": "Chronic kidney disease",
        "raw_file": "kidney.csv",
        "source": "Chronic Kidney Disease, Apollo Hospitals India (UCI id 336)",
        "url": "https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease",
        "uci_id": 336,
        "target": "target",
        "features": {
            "age": num("Age (years)", 2, 100, 46, 1.0),
            "bp": num("Blood pressure (mm Hg, diastolic)", 50, 180, 70, 1.0),
            "sg": choice("Urine specific gravity", {1.005: "1.005", 1.010: "1.010", 1.015: "1.015",
                                                    1.020: "1.020", 1.025: "1.025"}, 1.020),
            "al": choice("Urine albumin (0-5)", {i: str(i) for i in range(6)}, 0),
            "su": choice("Urine sugar (0-5)", {i: str(i) for i in range(6)}, 0),
            "rbc": choice("Red blood cells in urine", {0: "Normal", 1: "Abnormal"}, 0),
            "pc": choice("Pus cells in urine", {0: "Normal", 1: "Abnormal"}, 0),
            "pcc": choice("Pus cell clumps", {0: "Not present", 1: "Present"}, 0),
            "ba": choice("Bacteria in urine", {0: "Not present", 1: "Present"}, 0),
            "bgr": num("Blood glucose random (mg/dl)", 20, 500, 108, 1.0),
            "bu": num("Blood urea (mg/dl)", 1, 400, 33, 1.0),
            "sc": num("Serum creatinine (mg/dl)", 0.4, 80.0, 0.9, 0.1),
            "sod": num("Sodium (mEq/L)", 100, 165, 141, 1.0),
            "pot": num("Potassium (mEq/L)", 2.0, 50.0, 4.5, 0.1),
            "hemo": num("Haemoglobin (g/dl)", 3.0, 18.0, 15.0, 0.1),
            "pcv": num("Packed cell volume (%)", 9, 55, 46, 1.0),
            "wbcc": num("White blood cell count (cells/cumm)", 2000, 27000, 7500, 100.0),
            "rbcc": num("Red blood cell count (millions/cmm)", 2.0, 8.0, 5.3, 0.1),
            "htn": choice("Hypertension", YES_NO, 0),
            "dm": choice("Diabetes mellitus", YES_NO, 0),
            "cad": choice("Coronary artery disease", YES_NO, 0),
            "appet": choice("Appetite", {0: "Good", 1: "Poor"}, 0),
            "pe": choice("Pedal (foot) oedema", YES_NO, 0),
            "ane": choice("Anaemia", YES_NO, 0),
        },
    },
    # ------------------------------------------------------------------ #
    "liver": {
        "title": "Liver disease",
        "raw_file": "liver.csv",
        "source": "Indian Liver Patient Dataset, ILPD (UCI id 225)",
        "url": "https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset",
        "uci_id": 225,
        "target": "target",
        "features": LIVER_FEATURES,
    },
    # ------------------------------------------------------------------ #
    "maternal": {
        "title": "Maternal health risk (pregnancy)",
        "raw_file": "maternal.csv",
        "source": "Maternal Health Risk, rural Bangladesh clinics (UCI id 863)",
        "url": "https://archive.ics.uci.edu/dataset/863/maternal+health+risk",
        "uci_id": 863,
        "target": "target",
        "features": MATERNAL_FEATURES,
    },
    # ------------------------------------------------------------------ #
    "thyroid": {
        "title": "Thyroid disease",
        "raw_file": "thyroid0387.data",
        "source": "Thyroid Disease, Garvan Institute, Australia, thyroid0387 file (UCI id 102)",
        "url": "https://archive.ics.uci.edu/dataset/102/thyroid+disease",
        "uci_id": 102,
        "zip_url": "https://archive.ics.uci.edu/static/public/102/thyroid+disease.zip",
        "target": "target",
        "features": THYROID_FEATURES,
    },
}


def feature_names(disease):
    return list(DISEASES[disease]["features"].keys())


def feature_labels(disease):
    return [f["label"] for f in DISEASES[disease]["features"].values()]
