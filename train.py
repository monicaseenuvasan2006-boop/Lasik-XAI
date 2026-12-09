"""Train and evaluate the outcome (regression) and ectasia-risk (classification) models."""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from data_gen import load_or_create
from features import FEATURES, derive

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
ROOT = Path(__file__).parent
TREE_MODELS = {"Random Forest", "XGBoost"}  # only these are deployed (TreeSHAP explainable)
TARGET_SENSITIVITY = 0.90


def make_reg_models():
    return {
        "Ridge (baseline)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=SEED),
        "XGBoost": XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.8, random_state=SEED, n_jobs=-1),
    }


def make_cls_models():
    return {
        "Logistic Regression (baseline)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, eval_metric="logloss", random_state=SEED, n_jobs=-1),
    }


def reg_metrics(y, p):
    return dict(
        MAE=float(mean_absolute_error(y, p)),
        RMSE=float(np.sqrt(mean_squared_error(y, p))),
        R2=float(r2_score(y, p)),
        pct_pred_within_0_5D=float(np.mean(np.abs(np.asarray(y) - p) <= 0.5) * 100),
    )


def thr_for_sensitivity(y, p, sens=TARGET_SENSITIVITY):
    """Highest threshold (=max specificity) that still reaches the target sensitivity."""
    _, tpr, thr = roc_curve(y, p)
    return float(thr[np.where(tpr >= sens)[0][0]])


def cls_metrics(y, p, thr):
    tn, fp, fn, tp = confusion_matrix(y, (p >= thr).astype(int)).ravel()
    return dict(
        AUC=float(roc_auc_score(y, p)),
        AUPRC=float(average_precision_score(y, p)),
        Brier=float(brier_score_loss(y, p)),
        threshold=float(thr),
        sensitivity=float(tp / (tp + fn)),
        specificity=float(tn / (tn + fp)),
        PPV=float(tp / (tp + fp)) if (tp + fp) else float("nan"),
    )


def main():
    for sub in ("models", "outputs/figures", "data"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)

    df = load_or_create()
    X_all = derive(df)[FEATURES]
    y_reg, y_cls = df["post_op_se"], df["ectasia"]

    idx_tr, idx_te = train_test_split(df.index, test_size=0.2, stratify=y_cls, random_state=SEED)
    Xtr, Xte = X_all.loc[idx_tr], X_all.loc[idx_te]
    df.loc[idx_tr].to_csv(ROOT / "data" / "train.csv", index=False)
    df.loc[idx_te].to_csv(ROOT / "data" / "test.csv", index=False)
    print(f"Train {len(Xtr)} | Test {len(Xte)} | ectasia prevalence {y_cls.mean():.3f}")

    # ------------------------------------------------------------ outcome regression
    kf = KFold(5, shuffle=True, random_state=SEED)
    reg_rows, reg_fitted, reg_oof = [], {}, {}
    for name, model in make_reg_models().items():
        oof = cross_val_predict(model, Xtr, y_reg.loc[idx_tr], cv=kf)
        model.fit(Xtr, y_reg.loc[idx_tr])
        cv_m = reg_metrics(y_reg.loc[idx_tr], oof)
        te_m = reg_metrics(y_reg.loc[idx_te], model.predict(Xte))
        reg_rows.append({"model": name, **{f"CV_{k}": v for k, v in cv_m.items()},
                         **{f"Test_{k}": v for k, v in te_m.items()}})
        reg_fitted[name], reg_oof[name] = model, oof
    reg_df = pd.DataFrame(reg_rows).set_index("model")
    best_reg = reg_df.loc[reg_df.index.isin(TREE_MODELS), "CV_MAE"].idxmin()

    # ------------------------------------------------------------ ectasia classification
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cls_rows, cls_fitted, cls_oof, cls_thr = [], {}, {}, {}
    for name, model in make_cls_models().items():
        oof = cross_val_predict(model, Xtr, y_cls.loc[idx_tr], cv=skf, method="predict_proba")[:, 1]
        thr = thr_for_sensitivity(y_cls.loc[idx_tr], oof)
        model.fit(Xtr, y_cls.loc[idx_tr])
        cv_m = cls_metrics(y_cls.loc[idx_tr], oof, thr)
        te_m = cls_metrics(y_cls.loc[idx_te], model.predict_proba(Xte)[:, 1], thr)
        cls_rows.append({"model": name, **{f"CV_{k}": v for k, v in cv_m.items() if k != "threshold"},
                         **{f"Test_{k}": v for k, v in te_m.items()}})
        cls_fitted[name], cls_oof[name], cls_thr[name] = model, oof, thr
    cls_df = pd.DataFrame(cls_rows).set_index("model")
    best_cls = cls_df.loc[cls_df.index.isin(TREE_MODELS), "CV_AUC"].idxmax()

    # ------------------------------------------------------------ save tables
    reg_df.round(4).to_csv(ROOT / "outputs" / "regression_comparison.csv")
    cls_df.round(4).to_csv(ROOT / "outputs" / "classification_comparison.csv")
    print("\n=== Post-op spherical equivalent (regression) ===")
    print(reg_df.round(3).to_string())
    print("\n=== Ectasia risk (classification; threshold = 90% CV sensitivity) ===")
    print(cls_df.round(3).to_string())
    print(f"\nDeployed: outcome -> {best_reg} | risk -> {best_cls}")

    # ------------------------------------------------------------ figures
    rm, cm = reg_fitted[best_reg], cls_fitted[best_cls]
    y_te_reg, y_te_cls = y_reg.loc[idx_te], y_cls.loc[idx_te]
    pred_te = rm.predict(Xte)
    p_te = cm.predict_proba(Xte)[:, 1]

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_te_reg, pred_te, s=8, alpha=0.4)
    lims = [min(y_te_reg.min(), pred_te.min()), max(y_te_reg.max(), pred_te.max())]
    ax.plot(lims, lims, "k--", lw=1)
    ax.fill_between(lims, [l - 0.5 for l in lims], [l + 0.5 for l in lims], color="green", alpha=0.08, label="±0.5 D")
    ax.set(xlabel="Actual post-op SE (D)", ylabel="Predicted post-op SE (D)", title=f"Outcome model: {best_reg}")
    ax.legend()
    fig.tight_layout(); fig.savefig(ROOT / "outputs/figures/outcome_pred_vs_actual.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    for name, m in cls_fitted.items():
        pp = m.predict_proba(Xte)[:, 1]
        fpr, tpr, _ = roc_curve(y_te_cls, pp)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_te_cls, pp):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="1 - Specificity", ylabel="Sensitivity", title="Ectasia risk ROC (test set)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(ROOT / "outputs/figures/risk_roc.png", dpi=200); plt.close(fig)

    frac_pos, mean_pred = calibration_curve(y_te_cls, p_te, n_bins=8, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(mean_pred, frac_pos, "o-", label=best_cls)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
    ax.set(xlabel="Predicted probability", ylabel="Observed frequency", title="Calibration (test set)")
    ax.legend()
    fig.tight_layout(); fig.savefig(ROOT / "outputs/figures/risk_calibration.png", dpi=200); plt.close(fig)

    # ------------------------------------------------------------ persist deployed models + metadata
    joblib.dump(rm, ROOT / "models" / "outcome_model.joblib")
    joblib.dump(cm, ROOT / "models" / "risk_model.joblib")
    resid = y_reg.loc[idx_tr].to_numpy() - reg_oof[best_reg]
    thr = cls_thr[best_cls]
    meta = dict(
        features=FEATURES,
        outcome_model=best_reg, risk_model=best_cls,
        risk_threshold_high=thr, risk_threshold_moderate=thr / 2,
        target_sensitivity=TARGET_SENSITIVITY,
        residual_q05=float(np.quantile(resid, 0.05)), residual_q95=float(np.quantile(resid, 0.95)),
        prevalence=float(y_cls.mean()),
        train_ranges={c: [float(Xtr[c].min()), float(Xtr[c].max())] for c in FEATURES},
        test_metrics=dict(outcome=reg_metrics(y_te_reg, pred_te), risk=cls_metrics(y_te_cls, p_te, thr)),
    )
    (ROOT / "models" / "meta.json").write_text(json.dumps(meta, indent=2))
    print("\nSaved models, metrics tables and figures.")


if __name__ == "__main__":
    main()
