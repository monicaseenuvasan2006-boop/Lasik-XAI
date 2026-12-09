# Explainable AI-Based Clinical Decision Support System for Personalized LASIK Outcome and Risk Prediction

A working prototype that predicts (1) post-operative spherical equivalent and (2) ectasia risk for a
LASIK candidate, and explains every prediction with SHAP and counterfactual plan options.

> **Research prototype, not a medical device.** The data are *simulated* from published clinical rules
> of thumb. Results demonstrate the pipeline, not real-world clinical accuracy.

## Quick start

```bash
pip install -r requirements.txt
python data_gen.py      # 1. synthetic cohort  -> data/synthetic_lasik.csv
python train.py         # 2. train + evaluate  -> models/, outputs/*.csv, outputs/figures/
python explain.py       # 3. XAI analysis      -> outputs/figures/shap_*.png, outputs/xai_results.json
streamlit run app.py    # 4. decision-support app
```

## Project layout

| File | Purpose |
|---|---|
| `features.py` | Feature list, labels, derived clinical features (ablation depth, RSB, PTA) |
| `data_gen.py` | Rule-based synthetic cohort (5,000 patients) |
| `train.py` | Baselines vs Random Forest vs XGBoost, 5-fold CV + held-out test, sensitivity-targeted threshold |
| `explain.py` | SHAP global/local plots, stability test, clinical-direction checks, counterfactual search |
| `app.py` | Streamlit entry point: sidebar navigation between pages |
| `common.py` | Shared state, model loading, styling helpers for the app |
| `views/` | App pages: Dashboard, New Patient (form), Risk Report, Explanation, Plan Options, Model & Validation |

## Design

- **Inputs:** age, sex, sphere, cylinder, CCT, mean K, pupil size, optical zone, flap thickness, planned
  correction fraction, dry-eye history, topographic asymmetry index.
- **Derived:** spherical equivalent, ablation depth (Munnerlyn: OZ² × |SE| / 3), residual stromal bed
  (CCT − flap − ablation), percent tissue altered.
- **Targets:** post-op SE (regression) and ectasia (classification, ~12% enriched prevalence).
- **Risk tiers:** *High* ≥ threshold giving 90% cross-validated sensitivity, *Moderate* ≥ half of it, else *Low*.
- **Explainability:** TreeSHAP (global beeswarm/bar, dependence, per-patient waterfall), bootstrap
  stability of feature rankings, direction-of-effect sanity checks, and a counterfactual grid search over
  surgeon-controllable settings (optical zone, flap thickness, correction fraction) that also reports the
  predicted residual refraction trade-off.

## Using real data

Replace `data/synthetic_lasik.csv` with an ethics-approved, anonymised file with columns:
`age, sex, sphere, cylinder, cct, k_mean, pupil_size, optical_zone, flap_thickness, correction_fraction,
dry_eye_history, topo_asymmetry, post_op_se, ectasia`, then rerun steps 2-4. Delete `data/train.csv`,
`data/test.csv` and `models/` first so everything is rebuilt.

## Known limitations

- Simulated data: model performance and "clinically sensible" explanations are partly by construction.
  `RISK_SIGNAL_SCALE` in `data_gen.py` sharpens the simulated risk signal (a simulator choice).
- Ectasia prevalence is enriched far above real-world rates (which are well under 1%).
- Counterfactuals are model-based associations over a coarse grid, not causal estimates.
- No external validation, no clinical evaluation.
