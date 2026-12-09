"""Synthetic LASIK cohort generator.

IMPORTANT: this data is SIMULATED from published clinical rules of thumb
(thin residual stromal bed, high percent tissue altered, young age, abnormal
topography, extreme keratometry -> higher ectasia risk; higher attempted
correction -> slight under-correction). It validates the pipeline, not clinical
truth. Ectasia prevalence is deliberately enriched (~12%) so a classifier has
enough positives to learn from. Replace data/synthetic_lasik.csv with real,
ethics-approved, anonymised data using the same columns to retrain.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from features import RAW, derive

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "synthetic_lasik.csv"
# Multiplies the risk log-odds so the simulated risk factors are more decisive
# (less irreducible label noise). A modelling choice of the simulator, not a clinical finding.
RISK_SIGNAL_SCALE = 2.0


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def generate(n: int = 5000, seed: int = 42, target_prevalence: float = 0.12) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(31, 8, n), 18, 55).round(0)
    sex = rng.binomial(1, 0.5, n)
    se_pre = -np.clip(rng.gamma(4.0, 1.1, n) + 0.5, 0.75, 10.0)
    cyl_mag = np.clip(rng.exponential(0.6, n), 0, 3.0)
    cylinder = -(np.round(cyl_mag * 4) / 4)
    sphere = np.round((se_pre - cylinder / 2.0) * 4) / 4
    cct = np.clip(rng.normal(545, 30, n), 460, 640).round(0)
    k_mean = np.clip(rng.normal(43.5, 1.5, n), 38, 50).round(1)
    pupil = np.clip(rng.normal(5.5, 0.9, n), 3.5, 8.0).round(1)
    optical_zone = rng.choice([6.0, 6.25, 6.5, 6.75, 7.0], n, p=[0.15, 0.20, 0.35, 0.20, 0.10])
    flap = rng.choice([90.0, 100.0, 110.0, 120.0], n, p=[0.15, 0.30, 0.40, 0.15])
    frac = rng.choice([1.0, 0.9, 0.8], n, p=[0.85, 0.10, 0.05])
    dry = rng.binomial(1, 0.20, n)
    # 90% normal topography, 10% suspicious
    topo = np.where(rng.random(n) < 0.10, rng.beta(5, 4, n), rng.beta(2, 9, n)).round(2)

    df = pd.DataFrame(dict(
        age=age, sex=sex, sphere=sphere, cylinder=cylinder, cct=cct, k_mean=k_mean,
        pupil_size=pupil, optical_zone=optical_zone, flap_thickness=flap,
        correction_fraction=frac, dry_eye_history=dry, topo_asymmetry=topo,
    ))
    d = derive(df)
    se = d["spherical_equiv"].to_numpy()

    # ---- Outcome: residual spherical equivalent at 3 months (D) ----
    resid = se * (1 - frac) + 0.04 * se * frac + 0.01 * (age - 31)
    sd = 0.20 + 0.04 * np.abs(se)
    df["post_op_se"] = np.round(resid + rng.normal(0, sd), 2)

    # ---- Risk: ectasia (binary) ----
    z = (
        0.035 * np.maximum(0, 330 - d["rsb"].to_numpy())
        + 15.0 * np.maximum(0, d["pta"].to_numpy() - 0.35)
        + 0.08 * np.maximum(0, 30 - age)
        + 3.0 * topo
        + 0.35 * np.maximum(0, k_mean - 46)
        + 0.35 * np.maximum(0, 41 - k_mean)
        + 0.8 * (cct < 500)
    )
    z = RISK_SIGNAL_SCALE * z  # sharpen the simulated signal (lower label noise)
    lo, hi = -40.0, 10.0
    for _ in range(80):  # bisection on the intercept to hit the target prevalence
        mid = (lo + hi) / 2
        if _sigmoid(z + mid).mean() > target_prevalence:
            hi = mid
        else:
            lo = mid
    df["ectasia"] = rng.binomial(1, _sigmoid(z + (lo + hi) / 2))
    return df[RAW + ["post_op_se", "ectasia"]]


def load_or_create() -> pd.DataFrame:
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(DATA_PATH, index=False)
    return df


if __name__ == "__main__":
    df = generate()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(df)} rows -> {DATA_PATH}")
    print(df.describe().T[["mean", "std", "min", "max"]].round(2))
    print("Ectasia prevalence:", round(df["ectasia"].mean(), 3))
