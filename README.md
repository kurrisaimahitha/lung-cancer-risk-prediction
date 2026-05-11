# Lung Cancer Risk Prediction (ML)

End-to-end ML project for lung-cancer risk prediction with preprocessing, EDA, feature engineering, class-imbalance handling (SMOTE-ENN), mRMR feature selection, and multi-model training + evaluation.

## Features
- Data preprocessing (missing values, scaling)
- EDA utilities
- Feature engineering + selection (mRMR)
- Class imbalance handling: **SMOTE-ENN**
- Hyperparameter tuning
- Models: **KNN, SVM, Random Forest, XGBoost, LightGBM**
- Metrics: accuracy + ROC-AUC (AUC) + ROC curve

## Project Structure
- `src/train.py` : main training pipeline
- `src/modeling.py` : model definitions + hyperparameter tuning
- `src/preprocessing.py` : preprocessing + SMOTE-ENN + encoders
- `src/feature_selection.py` : mRMR implementation
- `src/evaluate.py` : evaluation + plots
- `src/config.py` : configuration
- `notebooks/` : optional exploration

## How to Run
1. Place your dataset CSV in `data/`.
   - Expected columns: `
     age, gender, smoking, ... , target`
   - Update `src/config.py` with your real column names.

2. Create venv and install deps:
```bash
cd lung-cancer-risk-prediction
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

3. Run training:
```bash
python src/train.py --data_csv data/dataset.csv
```

Outputs:
- `artifacts/metrics.json`
- `artifacts/roc_curves.png`
- trained model pipelines in `artifacts/models/`

## Notes
- If you don’t have a dataset yet, the code is prepared to work with any tabular dataset once you set the `target_column` and feature columns in `src/config.py`.

