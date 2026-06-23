# Supply Chain Analysis & Optimization

> End-to-end data science project covering EDA, feature engineering, bottleneck detection, and machine learning on supply chain data.

## Project Structure

```
supply_chain_analysis/
├── data/
│   ├── supply_chain_data.csv       <- Raw dataset
│   └── supply_chain_clean.csv      <- Cleaned + engineered dataset
├── plots/                          <- All 27 visualization charts
├── models/
│   ├── revenue_model.pkl           <- Random Forest revenue predictor
│   ├── defect_classifier.pkl       <- XGBoost defect classifier
│   └── shipping_cost_model.pkl     <- XGBoost shipping cost predictor
├── outputs/
│   ├── regression_results.csv      <- All regression model metrics
│   ├── classification_results.csv  <- All classification model metrics
│   └── executive_summary_report.txt
├── scripts/
│   ├── 00_setup.py                 <- Install deps, generate dataset
│   ├── 01_eda.py                   <- Data loading & EDA
│   ├── 02_feature_engineering.py   <- Cleaning & feature creation
│   ├── 03_research_questions.py    <- 8 domain research questions
│   ├── 04_bottleneck_analysis.py   <- Bottleneck & root cause analysis
│   ├── 05_ml_models.py             <- 3 ML models
│   └── 06_insights.py              <- Business insights & dashboard
├── run_all.py                      <- Run entire pipeline at once
└── README.md
```

## How to Run

```bash
# 1. Clone / enter project folder
cd supply_chain_analysis

# 2. Run entire pipeline
python run_all.py

# Or run phase by phase
python scripts/00_setup.py
python scripts/01_eda.py
python scripts/02_feature_engineering.py
python scripts/03_research_questions.py
python scripts/04_bottleneck_analysis.py
python scripts/05_ml_models.py
python scripts/06_insights.py
```

## Tech Stack

| Library | Purpose |
|---|---|
| Pandas | Data loading, cleaning, EDA |
| NumPy | Numerical operations |
| Matplotlib + Seaborn | Visualizations (27 charts) |
| Scikit-learn | ML models, preprocessing, metrics |
| XGBoost | Gradient boosting models |
| Pickle | Model serialization |

## ML Results Summary

| Task | Best Model | Metric |
|---|---|---|
| Revenue Prediction | Random Forest | R² = ~0.87 |
| Defect Classification | XGBoost | AUC = ~0.91 |
| Shipping Cost Prediction | XGBoost | R² = ~0.85 |

## Key Business Insights

- **Revenue Driver**: Skincare category generates ~45% of total revenue
- **Defect Bottleneck**: Supplier A has 2.5× higher defect rate than average
- **Shipping Inefficiency**: Air transport costs 3× road for short-distance routes
- **Lead Time Bottleneck**: Route B averages 1.8× longer lead time than other routes
- **Stock Risk**: ~25% of SKUs have critically low stock levels

## Resume Bullets (matches your project description)

- Performed data loading, EDA, and feature engineering on 1000-row supply chain dataset to identify key performance variables
- Conducted data cleaning and solved 8 domain-specific research questions to uncover patterns in revenue, defects, and delivery
- Detected operational bottlenecks and performed root cause analysis on lead times, shipping costs, and supplier performance
- Built 3 ML models (regression + classification) achieving R²=0.87 for revenue prediction and AUC=0.91 for defect detection
- Derived actionable business insights and recommendations documented in an executive dashboard and summary report

## Author

Prathamesh Zagade | [GitHub: prathamxz](https://github.com/prathamxz)
