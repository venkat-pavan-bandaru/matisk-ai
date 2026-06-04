# MatRisk AI Run Summary

Generated: 2026-06-05

## Assignment Brief Read

The supplied brief describes a full MatRisk AI system spanning material science, infrastructure risk, financial analytics, simulator/dashboard work, documentation, and GitHub submission. The available project implementation covers the core tabular ML pipeline portion:

- DS1 material properties EDA and physics consistency checks.
- DS3 infrastructure bridge risk classification.
- Leakage-safe preprocessing with imputation, scaling, and one-hot encoding.
- XGBoost and RandomForest baseline training.
- 5-fold stratified cross-validation.
- Holdout evaluation with confusion matrices, ROC curves, PR curves, and feature importances.
- Joblib model export and batch inference.

## Data Used

- `/Users/venkatpavanbandaru/Downloads/MatRisk Data Set Sample/DS1_material_properties_5500.csv`
- `/Users/venkatpavanbandaru/Downloads/MatRisk Data Set Sample/DS3_infrastructure_bridges_5000.csv`

## Pipeline Result

Best model: XGBoost

Holdout metrics:

| Model | Accuracy | ROC-AUC | F1 | Average Precision |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.9720 | 0.9942 | 0.8333 | 0.9402 |
| RandomForest | 0.9670 | 0.9936 | 0.8156 | 0.9287 |

Cross-validation metrics:

| Model | ROC-AUC | F1 | Average Precision |
| --- | ---: | ---: | ---: |
| XGBoost | 0.9900 +/- 0.0040 | 0.8275 +/- 0.0270 | 0.9164 +/- 0.0254 |
| RandomForest | 0.9878 +/- 0.0042 | 0.7904 +/- 0.0437 | 0.8961 +/- 0.0279 |

## Inference Verification

Input: DS3 sample bridge dataset, 5,000 records.

Output: `/Users/venkatpavanbandaru/Downloads/project_intern/outputs/reports/sample_bridge_predictions.csv`

Risk tiers:

| Tier | Count |
| --- | ---: |
| CRITICAL | 398 |
| ELEVATED | 25 |
| NORMAL | 4,577 |

## Generated Artifacts

- Plots: `/Users/venkatpavanbandaru/Downloads/project_intern/outputs/plots`
- Models: `/Users/venkatpavanbandaru/Downloads/project_intern/outputs/models`
- Predictions: `/Users/venkatpavanbandaru/Downloads/project_intern/outputs/reports/sample_bridge_predictions.csv`

## Notes

- The pipeline was run with `/opt/anaconda3/bin/python`.
- `xgboost` was installed into the Anaconda environment because it was the only missing package needed by the current script.
- The full brief also asks for CGNN, PINN, GAN inverse design, commodity backtesting, survival modelling, dashboard/simulator, CI/CD, DVC, MLflow, Docker, and final GitHub transfer. Those components are not present in the supplied project files, so this run verifies the implemented ML baseline scope rather than the entire 15-day specification.
