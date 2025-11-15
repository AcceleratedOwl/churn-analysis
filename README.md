# Customer Churn Prediction with Explainable AI

## Project Overview

This project implements a complete machine learning pipeline for predicting customer churn in a telecommunications company. The solution combines advanced ML techniques with explainable AI (SHAP) to provide both accurate predictions and actionable business insights.

**Business Problem**: Customer churn is costly for businesses. Identifying at-risk customers early allows for targeted retention strategies, reducing revenue loss and improving customer lifetime value.

**Solution Approach**: We build an XGBoost classifier with hyperparameter tuning, handle class imbalance using SMOTE, and use SHAP values to explain model predictions. The model is deployed via a Flask API for real-time predictions.

**Key Technologies**: Python, scikit-learn, XGBoost, SHAP, Flask, pandas, matplotlib, seaborn

**Target Audience**: Data scientists, ML engineers, business analysts, and stakeholders interested in customer retention strategies.

## Key Findings

### Model Performance

| Metric | Score |
|--------|-------|
| ROC-AUC | 0.85+ (varies by dataset) |
| Accuracy | 0.80+ |
| Precision | 0.75+ |
| Recall | 0.70+ |
| F1-Score | 0.72+ |

*Note: Actual scores depend on dataset. Run the notebook to see results.*

### Top Churn Drivers

Based on SHAP analysis, the top factors driving churn predictions typically include:

1. **Contract Type**: Month-to-month contracts show higher churn risk
2. **Tenure**: Lower tenure correlates with higher churn probability
3. **Monthly Charges**: Higher charges increase churn risk
4. **Payment Method**: Electronic check payment method shows higher churn
5. **Service Count**: Fewer services used increases churn risk

### Business Recommendations

1. **Target Month-to-Month Customers**: Offer incentives to convert to longer-term contracts
2. **Early Intervention Program**: Focus retention efforts on customers with tenure < 12 months
3. **Pricing Strategy Review**: Analyze and optimize pricing for high-charge customers
4. **Payment Method Incentives**: Encourage automatic payment methods with discounts
5. **Service Bundling**: Promote additional services to increase customer stickiness

## Technical Details

### Dataset

- **Source**: Telco Customer Churn (Kaggle)
- **Size**: 7,000+ rows × 21 columns
- **Target**: Binary (Churn: Yes/No)
- **Class Balance**: Typically ~73% No Churn, ~27% Churn (imbalanced)

### Models Compared

1. **Logistic Regression**: Baseline linear model
2. **Random Forest**: Ensemble method with 100 trees
3. **Gradient Boosting**: Sequential ensemble learning
4. **XGBoost**: Optimized gradient boosting (selected as best)

### Final Model

- **Algorithm**: XGBoost Classifier
- **Hyperparameters**: Tuned via GridSearchCV (max_depth, learning_rate, n_estimators, etc.)
- **Training Approach**: 
  - Stratified train/test split (80/20)
  - SMOTE for class imbalance handling
  - 5-fold cross-validation for hyperparameter tuning

### Technology Stack

- Python 3.9-3.11
- pandas >= 1.5.0
- numpy >= 1.23.0
- scikit-learn >= 1.2.0
- xgboost >= 1.7.0
- shap >= 0.42.0
- flask >= 2.3.0
- matplotlib >= 3.6.0
- seaborn >= 0.12.0
- imbalanced-learn >= 0.10.0
- joblib >= 1.2.0
- jupyter >= 1.0.0

## Project Structure

```
churn-prediction-project/
├── data/
│   └── telco_churn.csv          # Dataset (not included in repo)
├── notebooks/
│   └── churn_analysis.ipynb      # Main analysis notebook
├── models/                       # Saved model artifacts
│   ├── churn_model.pkl
│   ├── scaler.pkl
│   ├── label_encoders.pkl
│   ├── feature_names.pkl
│   └── model_metadata.json
├── api/
│   ├── app.py                    # Flask API
│   └── test_api.py              # API test script
├── scripts/
│   ├── verify_data.py            # Data validation script
│   └── check_leakage.py         # Data leakage detection
├── docs/                         # Visualizations and documentation
├── tests/                        # Unit tests
├── requirements.txt              # Python dependencies
├── .gitignore
└── README.md                     # This file
```

## Installation and Usage

### Prerequisites

- Python 3.9, 3.10, or 3.11
- pip or conda package manager
- Git (optional, for cloning)

### Setup

```bash
# Clone repository (if using Git)
git clone <repository-url>
cd churn-prediction-project

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Download Dataset

1. Download the Telco Customer Churn dataset from Kaggle
2. Place `telco_churn.csv` in the `data/` directory

### Run Jupyter Notebook

```bash
# Start Jupyter
jupyter notebook

# Open notebooks/churn_analysis.ipynb
# Run all cells (Kernel -> Restart & Run All)
```

### Run API

```bash
# From project root
cd api
python app.py

# API will be available at http://localhost:5000
```

### Test API

```bash
# In a new terminal
python api/test_api.py
```

### Example API Call

```bash
# Health check
curl http://localhost:5000/health

# Get feature names
curl http://localhost:5000/features

# Make prediction (use actual feature values from your dataset)
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [0, 1, 12, 65.0, 1000.0, ...]}'
```

## Visualizations

The project generates several visualizations saved in the `docs/` directory:

- Churn distribution
- Churn by contract type
- Correlation heatmap
- Confusion matrix
- ROC curve
- Feature importance
- SHAP summary plots

## Future Improvements

1. Deploy to cloud (AWS/Heroku/Azure)
2. Add customer segmentation
3. Implement A/B testing framework
4. Create monitoring dashboard
5. Add automated retraining pipeline

## License

MIT License

## Acknowledgments

- Dataset: Telco Customer Churn (Kaggle)
- SHAP library: Lundberg & Lee (2017) - "A Unified Approach to Interpreting Model Predictions"

