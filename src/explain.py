"""
explain.py - SHAP helpers shared by the training script and the Streamlit app.

SHAP (SHapley Additive exPlanations) splits one prediction into a contribution
per feature: positive values push the risk up, negative values push it down.
For Logistic Regression and XGBoost, contributions are in "log-odds" units (they
add up to the model's raw score). For Random Forest they are in probability units.
The app always shows the final predicted probability next to the plot.

Each trained model is saved as a "bundle" (a dict) containing:
  pipeline    - sklearn Pipeline: imputer -> (scaler) -> model
  model_name  - "Logistic Regression", "Random Forest" or "XGBoost"
  background  - ~200 training rows, already imputed/scaled, used by SHAP
"""
import numpy as np
import shap


def _prep(bundle, X):
    """Run every pipeline step except the final model (imputing, scaling)."""
    return bundle["pipeline"][:-1].transform(X)


def make_explainer(bundle):
    model = bundle["pipeline"][-1]
    if bundle["model_name"] == "Logistic Regression":
        bg = bundle["background"]
        return shap.LinearExplainer(model, shap.maskers.Independent(bg, max_samples=len(bg)))
    if bundle["model_name"] == "Random Forest":
        # Explain probability-space output against a background sample so
        # base value + contributions = predicted probability of disease.
        return shap.TreeExplainer(model, bundle["background"], model_output="probability")
    # XGBoost: log-odds output, exact and fast.
    return shap.TreeExplainer(model)


def explain(bundle, X, explainer=None):
    """Return a shap.Explanation for the positive class (disease = 1).

    `data` holds the patient's values after missing-value filling but BEFORE
    scaling, so plots show real units (e.g. BMI 31, not 0.73 standard deviations).
    """
    explainer = explainer or make_explainer(bundle)
    Xt = _prep(bundle, X)
    sv = explainer(Xt)
    values = sv.values
    base = sv.base_values
    if values.ndim == 3:  # (rows, features, classes) -> take class 1
        values = values[:, :, 1]
        base = base[:, 1]
    imputed_raw = bundle["pipeline"].named_steps["impute"].transform(X)
    return shap.Explanation(
        values=values,
        base_values=np.broadcast_to(base, (values.shape[0],)).astype(float),
        data=imputed_raw,
        feature_names=bundle["feature_labels"],
    )


def top_factors(expl_row, k=5):
    """Plain-language list of the k biggest contributions for one patient."""
    order = np.argsort(-np.abs(expl_row.values))[:k]
    out = []
    for i in order:
        v = expl_row.values[i]
        out.append({
            "feature": expl_row.feature_names[i],
            "value": expl_row.data[i],
            "effect": "raises risk" if v > 0 else "lowers risk",
            "shap": float(v),
        })
    return out
