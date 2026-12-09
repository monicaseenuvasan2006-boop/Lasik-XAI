"""Explainability: SHAP (global + per-patient), stability checks and counterfactual plan search.

Run as a script to produce all XAI figures/metrics in outputs/. Imported by app.py.
"""
import itertools
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from xgboost import XGBClassifier

from features import FEATURES, LABELS, derive

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
FIG = ROOT / "outputs" / "figures"
NAMES = [LABELS[c] for c in FEATURES]

# Planning parameters a surgeon can actually change (kept inside the training range)
GRID = {
    "optical_zone": [6.0, 6.25, 6.5, 6.75, 7.0],
    "flap_thickness": [90.0, 100.0, 110.0, 120.0],
    "correction_fraction": [1.0, 0.9, 0.8],
}


# ----------------------------------------------------------------------------- SHAP helpers
def tree_shap(model, X):
    """SHAP values + base value for the positive class / regression output."""
    expl = shap.TreeExplainer(model)
    sv = expl.shap_values(X)
    ev = expl.expected_value
    if isinstance(sv, list):
        sv, ev = sv[1], np.ravel(ev)[1]
    else:
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv, ev = sv[:, :, 1], np.ravel(ev)[1]
        else:
            ev = np.ravel(ev)[0]
    return sv, float(ev)


def shap_unit(model):
    return "log-odds" if isinstance(model, XGBClassifier) else (
        "probability" if hasattr(model, "predict_proba") else "dioptres")


def make_explanation(model, X):
    sv, base = tree_shap(model, X[FEATURES])
    return shap.Explanation(values=sv, base_values=np.full(len(X), base),
                            data=X[FEATURES].to_numpy(), feature_names=NAMES)


def risk_tier(p, meta):
    if p >= meta["risk_threshold_high"]:
        return "High"
    return "Moderate" if p >= meta["risk_threshold_moderate"] else "Low"


def top_drivers(exp_row, k=3):
    """Plain-language top risk-raising and risk-lowering drivers for one patient."""
    order = np.argsort(exp_row.values)
    def fmt(i):
        return f"{exp_row.feature_names[i]} = {exp_row.data[i]:.2f}"
    up = [fmt(i) for i in order[::-1][:k] if exp_row.values[i] > 0]
    down = [fmt(i) for i in order[:k] if exp_row.values[i] < 0]
    return up, down


# ----------------------------------------------------------------------------- counterfactuals
def counterfactuals(row: dict, risk_model, outcome_model, meta, top=5):
    """Search planning adjustments (optical zone, flap thickness, correction fraction).

    Goal: move the patient down at least one risk tier. Ranked by how small the change is.
    Also reports the predicted post-op SE, because under-correcting trades safety for residual error.
    """
    cur = derive(pd.DataFrame([row]))[FEATURES]
    p_cur = float(risk_model.predict_proba(cur)[:, 1][0])
    tier = risk_tier(p_cur, meta)
    if tier == "Low":
        return tier, p_cur, pd.DataFrame()
    target = meta["risk_threshold_high"] if tier == "High" else meta["risk_threshold_moderate"]

    cands = []
    for oz, fl, cf in itertools.product(*GRID.values()):
        r = dict(row)
        r.update(optical_zone=oz, flap_thickness=fl, correction_fraction=cf)
        cands.append(r)
    C = derive(pd.DataFrame(cands))
    risk = risk_model.predict_proba(C[FEATURES])[:, 1]
    post = outcome_model.predict(C[FEATURES])

    out = pd.DataFrame({
        "Optical zone (mm)": C["optical_zone"], "Flap (µm)": C["flap_thickness"],
        "Correction (%)": (C["correction_fraction"] * 100).round(0),
        "Ablation (µm)": C["ablation_depth"].round(0), "RSB (µm)": C["rsb"].round(0),
        "PTA (%)": (C["pta"] * 100).round(1),
        "Ectasia risk (%)": (risk * 100).round(1), "Pred. post-op SE (D)": post.round(2),
    })
    d_oz = (C["optical_zone"] - row["optical_zone"]).abs()
    d_fl = (C["flap_thickness"] - row["flap_thickness"]).abs()
    d_cf = (C["correction_fraction"] - row["correction_fraction"]).abs()
    out["_n"] = (d_oz > 0).astype(int) + (d_fl > 0).astype(int) + (d_cf > 0).astype(int)
    out["_dist"] = d_oz / 1.0 + d_fl / 30.0 + d_cf / 0.2
    out["Reaches target"] = risk < target
    out["Residual > 0.5 D"] = np.abs(post) > 0.5
    out = out[(out["_n"] > 0) & (risk < p_cur)]
    hit = out[out["Reaches target"]].sort_values(["_n", "_dist", "Ectasia risk (%)"])
    best = hit if len(hit) else out.sort_values("Ectasia risk (%)")
    return tier, p_cur, best.head(top).drop(columns=["_n", "_dist"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- global analysis
def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def stability(X_tr, y_tr, X_te, make_model, B=10):
    """Bootstrap-retrain stability of global SHAP importance rankings."""
    rng = np.random.default_rng(0)
    imps = []
    for b in range(B):
        idx = rng.integers(0, len(X_tr), len(X_tr))
        m = make_model().set_params(random_state=b)
        m.fit(X_tr.iloc[idx], y_tr.iloc[idx])
        sv, _ = tree_shap(m, X_te.iloc[:1000])
        imps.append(np.abs(sv).mean(0))
    rhos = [spearmanr(imps[i], imps[j])[0] for i in range(B) for j in range(i + 1, B)]
    tops = [set(np.argsort(v)[::-1][:3]) for v in imps]
    overlap = np.mean([len(tops[i] & tops[j]) / 3 for i in range(B) for j in range(i + 1, B)])
    return dict(mean_pairwise_spearman=float(np.mean(rhos)), top3_overlap=float(overlap), bootstraps=B)


def main():
    from train import make_cls_models, make_reg_models

    FIG.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ROOT / "models" / "meta.json").read_text())
    risk_m = joblib.load(ROOT / "models" / "risk_model.joblib")
    out_m = joblib.load(ROOT / "models" / "outcome_model.joblib")
    tr, te = pd.read_csv(ROOT / "data" / "train.csv"), pd.read_csv(ROOT / "data" / "test.csv")
    Xtr, Xte = derive(tr)[FEATURES], derive(te)[FEATURES]
    results = {}

    # ---- global SHAP (beeswarm + bar) for both models
    for tag, model, unit_title in [("risk", risk_m, "Ectasia risk"), ("outcome", out_m, "Post-op SE")]:
        exp = make_explanation(model, Xte)
        unit = shap_unit(model)
        plt.figure()
        shap.plots.beeswarm(exp, max_display=12, show=False)
        plt.title(f"{unit_title}: SHAP summary ({unit})")
        _save(plt.gcf(), f"shap_summary_{tag}.png")
        plt.figure()
        shap.plots.bar(exp, max_display=12, show=False)
        plt.title(f"{unit_title}: mean |SHAP|")
        _save(plt.gcf(), f"shap_bar_{tag}.png")
        mean_abs = np.abs(exp.values).mean(0)
        results[f"{tag}_top_features"] = [
            (NAMES[i], round(float(mean_abs[i]), 4)) for i in np.argsort(mean_abs)[::-1][:6]]

    # ---- dependence plots for the risk model
    sv, _ = tree_shap(risk_m, Xte)
    for feat, color_feat in [("rsb", "age"), ("pta", "topo_asymmetry"), ("age", "rsb")]:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        sc = ax.scatter(Xte[feat], sv[:, FEATURES.index(feat)], c=Xte[color_feat], s=9, cmap="coolwarm")
        fig.colorbar(sc, label=LABELS[color_feat])
        ax.axhline(0, color="k", lw=0.6)
        ax.set(xlabel=LABELS[feat], ylabel="SHAP value (log-odds of ectasia)",
               title=f"Effect of {LABELS[feat]}")
        _save(fig, f"shap_dependence_{feat}.png")

    # ---- individual explanations: highest- and lowest-risk test patients
    p_te = risk_m.predict_proba(Xte)[:, 1]
    exp_te = make_explanation(risk_m, Xte)
    for tag, i in [("highest_risk", int(np.argmax(p_te))), ("lowest_risk", int(np.argmin(p_te)))]:
        plt.figure()
        shap.plots.waterfall(exp_te[i], max_display=10, show=False)
        plt.title(f"{tag.replace('_', ' ').title()} patient (predicted risk {p_te[i]:.1%})")
        _save(plt.gcf(), f"shap_waterfall_{tag}.png")

    # ---- sanity checks: do explanations point the clinically expected way?
    expected = {"rsb": -1, "pta": +1, "age": -1, "topo_asymmetry": +1}
    checks = {}
    for f, sign in expected.items():
        rho = spearmanr(Xte[f], sv[:, FEATURES.index(f)])[0]
        checks[f] = dict(spearman=round(float(rho), 3), expected_sign=sign, passed=bool(np.sign(rho) == sign))
    for f in ["dry_eye_history", "sex"]:  # should be ~irrelevant to ectasia in this data
        mean_abs = float(np.abs(sv[:, FEATURES.index(f)]).mean())
        checks[f] = dict(mean_abs_shap=round(mean_abs, 4), expected="near zero", passed=mean_abs < 0.1)
    results["clinical_direction_checks"] = checks

    # ---- stability of explanations under bootstrap retraining
    results["stability_risk_xgb"] = stability(Xtr, tr["ectasia"], Xte, make_cls_models()["XGBoost"].__class__)
    results["stability_outcome_xgb"] = stability(Xtr, tr["post_op_se"], Xte, make_reg_models()["XGBoost"].__class__)

    # ---- counterfactual demo on the highest-risk patient
    row = te.iloc[int(np.argmax(p_te))][[c for c in tr.columns if c not in ("post_op_se", "ectasia")]].to_dict()
    tier, p_cur, cf = counterfactuals(row, risk_m, out_m, meta)
    cf.to_csv(ROOT / "outputs" / "counterfactual_example.csv", index=False)
    results["counterfactual_example"] = dict(tier=tier, risk=round(p_cur, 4), n_options=len(cf))

    (ROOT / "outputs" / "xai_results.json").write_text(json.dumps(results, indent=2, default=float))
    print(json.dumps(results, indent=2, default=float))
    print("\nCounterfactual example:\n", cf.to_string())


if __name__ == "__main__":
    main()
