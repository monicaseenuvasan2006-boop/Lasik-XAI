"""Shared feature definitions and clinical derived features for the LASIK XAI project."""
import pandas as pd

# Raw inputs a clinician would enter
RAW = [
    "age", "sex", "sphere", "cylinder", "cct", "k_mean", "pupil_size",
    "optical_zone", "flap_thickness", "correction_fraction",
    "dry_eye_history", "topo_asymmetry",
]
# Derived from the raw inputs (never entered by hand)
DERIVED = ["spherical_equiv", "ablation_depth", "rsb", "pta"]
FEATURES = RAW + DERIVED

LABELS = {
    "age": "Age (years)",
    "sex": "Sex (1=male)",
    "sphere": "Sphere (D)",
    "cylinder": "Cylinder (D)",
    "cct": "Central corneal thickness (µm)",
    "k_mean": "Mean keratometry (D)",
    "pupil_size": "Pupil size (mm)",
    "optical_zone": "Optical zone (mm)",
    "flap_thickness": "Flap thickness (µm)",
    "correction_fraction": "Planned correction fraction",
    "dry_eye_history": "Dry-eye history",
    "topo_asymmetry": "Topographic asymmetry index",
    "spherical_equiv": "Spherical equivalent (D)",
    "ablation_depth": "Ablation depth (µm)",
    "rsb": "Residual stromal bed (µm)",
    "pta": "Percent tissue altered",
}


def derive(df: pd.DataFrame) -> pd.DataFrame:
    """Add clinically meaningful derived features.

    Ablation depth uses the Munnerlyn approximation:
        depth (µm) ~= optical_zone(mm)^2 * |SE (D)| / 3
    RSB = CCT - flap - ablation depth.
    PTA = (flap + ablation depth) / CCT.
    """
    d = df.copy()
    d["spherical_equiv"] = d["sphere"] + d["cylinder"] / 2.0
    d["ablation_depth"] = (
        d["optical_zone"] ** 2 * d["spherical_equiv"].abs() * d["correction_fraction"] / 3.0
    )
    d["rsb"] = d["cct"] - d["flap_thickness"] - d["ablation_depth"]
    d["pta"] = (d["flap_thickness"] + d["ablation_depth"]) / d["cct"]
    return d
