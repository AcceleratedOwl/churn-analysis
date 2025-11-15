# Customer Churn Prediction with Explainable AI

## Project Overview

This project implements a complete machine learning pipeline for predicting customer churn in a banking/financial services context. The solution combines advanced ML techniques with explainable AI (SHAP) to provide both accurate predictions and actionable business insights.

**Business Problem**: Customer churn is costly for financial institutions. Identifying at-risk customers early allows for targeted retention strategies, reducing revenue loss and improving customer lifetime value. In banking, losing customers means losing deposits, loan opportunities, and fee revenue.

**Solution Approach**: We build an XGBoost classifier with hyperparameter tuning, handle class imbalance using SMOTE, and use SHAP values to explain model predictions. The model is deployed via a Flask API for real-time predictions.

**Key Technologies**: Python, scikit-learn, XGBoost, SHAP, Flask, pandas, matplotlib, seaborn

**Target Audience**: Data scientists, ML engineers, business analysts, and stakeholders interested in customer retention strategies for financial services.

## Key Findings

### Model Performance

Based on the analysis of the Churn_Modelling dataset:

| Metric | Score |
|--------|-------|
| ROC-AUC | 0.86 (Gradient Boosting) |
| Accuracy | 0.85+ |
| Precision | Varies by model |
| Recall | Varies by model |
| F1-Score | Varies by model |

**Best Baseline Model**: Gradient Boosting Classifier achieved ROC-AUC of 0.8600, demonstrating strong predictive performance for identifying customers at risk of churning.

### Dataset Characteristics

- **Total Records**: 10,000 customers
- **Churn Rate**: 20.37% (2,037 customers churned)
- **Retention Rate**: 79.63% (7,963 customers retained)
- **Class Imbalance**: Approximately 4:1 ratio (imbalanced dataset)

### Top Churn Drivers

Based on SHAP analysis and feature importance, the top factors driving churn predictions in banking context typically include:

1. **Credit Score**: Lower credit scores correlate with higher churn risk
2. **Age**: Customer age shows significant impact on retention
3. **Balance**: Account balance levels affect churn probability
4. **Tenure**: Shorter customer relationships (lower tenure) increase churn risk
5. **Geography**: Geographic location influences churn patterns
6. **IsActiveMember**: Inactive members show higher churn rates
7. **NumOfProducts**: Number of products/services used affects retention

### Business Recommendations

1. **Early Intervention Program**: Focus retention efforts on customers with tenure < 3 years
2. **Credit Score Monitoring**: Implement proactive outreach for customers with declining credit scores
3. **Balance-Based Strategies**: Develop targeted offers for customers with low or zero balances
4. **Product Bundling**: Encourage customers to use multiple products/services to increase stickiness
5. **Geographic Targeting**: Customize retention strategies based on geographic patterns
6. **Engagement Programs**: Re-engage inactive members with personalized offers and communication

## Technical Details

### Dataset

- **Source**: Churn_Modelling.csv (Banking Customer Churn Dataset)
- **Size**: 10,000 rows × 14 columns
- **Target Variable**: `Exited` (Binary: 0 = Retained, 1 = Churned)
- **Class Distribution**: 
  - Retained: 7,963 (79.63%)
  - Churned: 2,037 (20.37%)
- **Imbalance Ratio**: ~4:1 (imbalanced)

#### Features

**Numerical Features:**
- `CreditScore`: Credit score of the customer (350-850)
- `Age`: Age of the customer (18-92 years)
- `Tenure`: Number of years as bank customer (0-10 years)
- `Balance`: Account balance ($0 - $250,898)
- `NumOfProducts`: Number of bank products used (1-4)
- `HasCrCard`: Has credit card (0/1)
- `IsActiveMember`: Active membership status (0/1)
- `EstimatedSalary`: Estimated annual salary ($11.58 - $199,992)

**Categorical Features:**
- `Geography`: Customer location (France, Spain, Germany)
- `Gender`: Customer gender (Male, Female)

**Excluded Features:**
- `RowNumber`: Sequential row identifier
- `CustomerId`: Unique customer identifier
- `Surname`: Customer surname (not used for modeling)

### Models Compared

1. **Logistic Regression**: Baseline linear model (ROC-AUC: ~0.77)
2. **Random Forest**: Ensemble method with 100 trees (ROC-AUC: ~0.85)
3. **Gradient Boosting**: Sequential ensemble learning (ROC-AUC: 0.86) - **Best Baseline**
4. **XGBoost**: Optimized gradient boosting (ROC-AUC: ~0.84)

### Final Model

- **Algorithm**: XGBoost Classifier (after hyperparameter tuning)
- **Hyperparameters**: Tuned via GridSearchCV
  - `max_depth`: [3, 5, 7]
  - `learning_rate`: [0.01, 0.1, 0.3]
  - `n_estimators`: [100, 200]
  - `min_child_weight`: [1, 3, 5]
  - `subsample`: [0.8, 1.0]
  - `colsample_bytree`: [0.8, 1.0]
- **Training Approach**: 
  - Stratified train/test split (80/20)
  - SMOTE for class imbalance handling (selected as best strategy)
  - 5-fold cross-validation for hyperparameter tuning
  - Feature scaling using StandardScaler

### Feature Engineering

Created 5 derived features to improve model performance:

1. **balance_per_age**: Balance divided by (Age + 1) - spending capacity indicator
2. **is_new_customer**: Binary flag for tenure <= 2 years
3. **is_loyal_customer**: Binary flag for tenure >= 7 years
4. **credit_score_normalized**: Credit score normalized to 0-1 scale
5. **has_zero_balance**: Binary flag for zero balance customers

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
- openpyxl >= 3.0.0 (for Excel file reading)
- xlrd >= 2.0.0 (for Excel file reading)

## Project Structure

```
churn-prediction-project/
├── data/
│   ├── Churn_Modelling.csv          # Main dataset (10,000 records)
│   └── Churn_Modelling.xls          # Original Excel file
├── notebooks/
│   └── churn_analysis.ipynb         # Main analysis notebook
├── models/                          # Saved model artifacts
│   ├── churn_model.pkl              # Trained XGBoost model
│   ├── scaler.pkl                   # Feature scaler
│   ├── label_encoders.pkl           # Categorical encoders
│   ├── feature_names.pkl            # Feature names list
│   └── model_metadata.json          # Model metadata and performance
├── api/
│   ├── app.py                       # Flask API server
│   └── test_api.py                  # API test script
├── scripts/
│   ├── verify_data.py              # Data validation script
│   ├── check_leakage.py            # Data leakage detection
│   └── convert_data.py             # Excel to CSV converter
├── docs/                            # Visualizations and documentation
│   ├── churn_distribution.png
│   ├── churn_by_contract.png        # Churn by Geography
│   ├── tenure_charges_scatter.png   # Age vs Balance scatter
│   ├── correlation_heatmap.png
│   ├── churn_by_payment.png         # Churn by Gender
│   ├── charges_distribution.png      # Balance distribution
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── feature_importance.png
├── tests/                          # Unit tests
├── requirements.txt                 # Python dependencies
├── .gitignore
└── README.md                        # This file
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

### Dataset

The dataset `Churn_Modelling.csv` should already be in the `data/` directory. If you have the Excel version (`Churn_Modelling.xls`), you can convert it using:

```bash
python scripts/convert_data.py
```

### Verify Dataset

Before running the analysis, verify the dataset integrity:

```bash
python scripts/verify_data.py
```

This will check:
- File existence and readability
- Expected columns presence
- Row count (>7000)
- Missing values
- Duplicate rows
- Data types

### Check for Data Leakage

Run the leakage detection script:

```bash
python scripts/check_leakage.py
```

This checks for:
- Perfect correlations with target
- Suspicious feature names
- Zero variance features
- Constant features
- High-cardinality ID features

### Run Jupyter Notebook

```bash
# Start Jupyter
jupyter notebook

# Open notebooks/churn_analysis.ipynb
# Run all cells (Kernel -> Restart & Run All)
```

The notebook will:
1. Load and explore the Churn_Modelling.csv dataset
2. Perform exploratory data analysis with 6 visualizations
3. Clean and preprocess the data
4. Engineer 5 new features
5. Handle class imbalance (SMOTE, undersampling, combined)
6. Train 4 baseline models
7. Perform hyperparameter tuning
8. Evaluate final model with comprehensive metrics
9. Generate SHAP interpretability analysis
10. Save all model artifacts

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

### Example API Calls

```bash
# Health check
curl http://localhost:5000/health

# Get feature names
curl http://localhost:5000/features

# Make prediction
# Note: Feature order must match the model's expected input
# Example with 13 features (after encoding and scaling):
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": [619, 42, 2, 0.0, 1, 1, 1, 101348.88, 0.0, 0, 0, 0.0, 0]
  }'
```

## Visualizations

The project generates several visualizations saved in the `docs/` directory:

1. **Churn Distribution**: Bar chart showing retained vs churned customers
2. **Churn by Geography**: Churn rates across different geographic regions
3. **Age vs Balance Scatter**: Relationship between age, balance, and churn
4. **Correlation Heatmap**: Correlation matrix of numerical features
5. **Churn by Gender**: Churn rates by gender
6. **Balance Distribution**: Box plot showing balance distribution by churn status
7. **Confusion Matrix**: Model prediction accuracy visualization
8. **ROC Curve**: Receiver Operating Characteristic curve
9. **Feature Importance**: Top 10 most important features
10. **SHAP Summary Plots**: Global and local interpretability visualizations

## Model Interpretability

The project uses SHAP (SHapley Additive exPlanations) values to explain model predictions:

- **Global Interpretability**: Understanding which features are most important overall
- **Local Interpretability**: Explaining individual predictions for specific customers
- **Feature Dependencies**: Understanding how feature interactions affect predictions

This allows business stakeholders to:
- Understand why the model makes specific predictions
- Identify key risk factors for customer churn
- Develop targeted retention strategies
- Build trust in the model's decisions

## Future Improvements

1. **Cloud Deployment**: Deploy to AWS, Azure, or GCP for production use
2. **Customer Segmentation**: Add clustering to identify customer segments
3. **A/B Testing Framework**: Test retention strategies with controlled experiments
4. **Real-time Monitoring Dashboard**: Create dashboard for monitoring model performance
5. **Automated Retraining Pipeline**: Set up scheduled model retraining with new data
6. **Feature Store**: Implement feature store for consistent feature engineering
7. **Model Versioning**: Add MLflow or similar for model versioning and tracking
8. **API Authentication**: Add security and authentication to the API
9. **Batch Prediction**: Support batch predictions for multiple customers
10. **Cost-Benefit Analysis**: Integrate cost of retention actions vs. churn cost

## Performance Notes

- **Training Time**: Model training takes approximately 5-15 minutes depending on hyperparameter tuning
- **Prediction Time**: Real-time predictions via API are sub-second
- **Memory Usage**: Dataset requires ~2.4 MB memory
- **Scalability**: Model can handle larger datasets with appropriate infrastructure

## License

MIT License

## Acknowledgments

- **Dataset**: Churn_Modelling.csv (Banking Customer Churn Dataset)
- **SHAP Library**: Lundberg & Lee (2017) - "A Unified Approach to Interpreting Model Predictions"
- **XGBoost**: Chen & Guestrin (2016) - "XGBoost: A Scalable Tree Boosting System"
- **SMOTE**: Chawla et al. (2002) - "SMOTE: Synthetic Minority Over-sampling Technique"

## Contact

For questions, issues, or contributions, please open an issue in the repository.

---

**Note**: This project is designed for educational and portfolio purposes. For production use, additional considerations such as data privacy, model monitoring, and regulatory compliance should be addressed.
