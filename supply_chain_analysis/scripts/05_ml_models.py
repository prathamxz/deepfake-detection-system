"""
Supply Chain Analysis - Phase 5: Machine Learning Models
  Model 1: Revenue Prediction (Regression)
  Model 2: Defect Classification (Classification)
  Model 3: Shipping Cost Prediction (Regression)
"""

import os
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score, roc_curve
)
import xgboost as xgb

os.makedirs('plots', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('outputs', exist_ok=True)

plt.rcParams.update({'figure.facecolor': 'white', 'axes.facecolor': '#f8f9fa',
                     'axes.grid': True, 'grid.alpha': 0.4, 'font.size': 11})

print("=" * 60)
print("  PHASE 5: MACHINE LEARNING MODELS")
print("=" * 60)

df = pd.read_csv('data/supply_chain_clean.csv')
print(f"Loaded: {df.shape[0]} rows x {df.shape[1]} columns\n")

# ── Prepare feature set ────────────────────────────────────────────────────────
enc_cols = [c for c in df.columns if c.endswith('_enc')]
num_cols = [c for c in df.select_dtypes(include='number').columns
            if c not in ['high_defect', 'low_stock_flag', 'on_time_delivery']]

# All usable features (remove targets and flags)
drop_targets = ['Revenue generated', 'Defect rates', 'Shipping costs',
                'high_defect', 'profit', 'profit_margin_pct', 'low_stock_flag', 'on_time_delivery']
all_features = [c for c in num_cols + enc_cols if c not in drop_targets]
all_features = list(dict.fromkeys(all_features))  # deduplicate

print(f"Feature columns used: {len(all_features)}")
print(all_features)


# ══════════════════════════════════════════════════════════════
# MODEL 1: Revenue Prediction (Regression)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  MODEL 1: REVENUE PREDICTION (REGRESSION)")
print("=" * 60)

target_1 = 'Revenue generated'
if target_1 in df.columns:
    feat_1 = [c for c in all_features if c in df.columns and c != target_1]
    X1 = df[feat_1].fillna(0)
    y1 = df[target_1]

    X1_train, X1_test, y1_train, y1_test = train_test_split(X1, y1, test_size=0.2, random_state=42)
    scaler1 = StandardScaler()
    X1_train_sc = scaler1.fit_transform(X1_train)
    X1_test_sc  = scaler1.transform(X1_test)

    models_reg = {
        'Linear Regression':   LinearRegression(),
        'Ridge Regression':    Ridge(alpha=1.0),
        'Decision Tree':       DecisionTreeRegressor(max_depth=6, random_state=42),
        'Random Forest':       RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42),
        'Gradient Boosting':   GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42),
        'XGBoost':             xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42, verbosity=0),
    }

    reg_results = {}
    print(f"\n{'Model':<25} {'MAE':>10} {'RMSE':>10} {'R2':>8}")
    print("-" * 55)
    for name, model in models_reg.items():
        model.fit(X1_train_sc, y1_train)
        preds = model.predict(X1_test_sc)
        mae  = mean_absolute_error(y1_test, preds)
        rmse = np.sqrt(mean_squared_error(y1_test, preds))
        r2   = r2_score(y1_test, preds)
        reg_results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2}
        print(f"{name:<25} {mae:>10.2f} {rmse:>10.2f} {r2:>8.4f}")

    # Best model
    best_name_reg = max(reg_results, key=lambda k: reg_results[k]['R2'])
    print(f"\nBest model: {best_name_reg} (R2={reg_results[best_name_reg]['R2']:.4f})")

    # Save best model
    best_model_reg = models_reg[best_name_reg]
    with open('models/revenue_model.pkl', 'wb') as f:
        pickle.dump({'model': best_model_reg, 'scaler': scaler1, 'features': feat_1}, f)
    print("  -> Saved: models/revenue_model.pkl")

    # Model comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    r2_vals  = [reg_results[m]['R2'] for m in reg_results]
    mae_vals = [reg_results[m]['MAE'] for m in reg_results]
    colors_r = ['#22C55E' if v == max(r2_vals) else '#60A5FA' for v in r2_vals]

    axes[0].barh(list(reg_results.keys()), r2_vals, color=colors_r, edgecolor='white')
    axes[0].set_title('Model Comparison - R2 Score', fontweight='bold')
    axes[0].set_xlabel('R2 Score')
    axes[0].axvline(0.8, color='red', linestyle='--', linewidth=1.2, label='R2=0.8 target')
    axes[0].legend()

    axes[1].barh(list(reg_results.keys()), mae_vals, color='#F59E0B', edgecolor='white')
    axes[1].set_title('Model Comparison - MAE (lower is better)', fontweight='bold')
    axes[1].set_xlabel('MAE')
    plt.tight_layout()
    plt.savefig('plots/21_regression_model_comparison.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/21_regression_model_comparison.png")

    # Feature importance (Random Forest)
    rf_reg = models_reg['Random Forest']
    feat_imp = pd.Series(rf_reg.feature_importances_, index=feat_1).sort_values(ascending=False)
    top10 = feat_imp.head(10)

    fig, ax = plt.subplots(figsize=(10, 6))
    top10.plot(kind='barh', ax=ax, color='#7C3AED', edgecolor='white')
    ax.invert_yaxis()
    ax.set_title('Top 10 Feature Importances — Revenue Prediction (RF)', fontweight='bold')
    ax.set_xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig('plots/22_revenue_feature_importance.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/22_revenue_feature_importance.png")

    # Actual vs Predicted
    best_preds = best_model_reg.predict(X1_test_sc)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y1_test, best_preds, alpha=0.4, color='#2563EB', s=20, label='Predictions')
    min_v, max_v = min(y1_test.min(), best_preds.min()), max(y1_test.max(), best_preds.max())
    ax.plot([min_v, max_v], [min_v, max_v], 'r--', linewidth=1.5, label='Perfect fit')
    ax.set_xlabel('Actual Revenue')
    ax.set_ylabel('Predicted Revenue')
    ax.set_title(f'Actual vs Predicted Revenue ({best_name_reg})', fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig('plots/23_actual_vs_predicted_revenue.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/23_actual_vs_predicted_revenue.png")

    # Save regression results
    pd.DataFrame(reg_results).T.to_csv('outputs/regression_results.csv')
    print("  -> Saved: outputs/regression_results.csv")


# ══════════════════════════════════════════════════════════════
# MODEL 2: Defect Classification
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  MODEL 2: HIGH DEFECT CLASSIFICATION")
print("=" * 60)

target_2 = 'high_defect'
if target_2 in df.columns:
    feat_2 = [c for c in all_features if c in df.columns and c != 'Defect rates']
    X2 = df[feat_2].fillna(0)
    y2 = df[target_2]

    print(f"Class distribution: {y2.value_counts().to_dict()}")

    X2_train, X2_test, y2_train, y2_test = train_test_split(
        X2, y2, test_size=0.2, random_state=42, stratify=y2)
    scaler2 = StandardScaler()
    X2_train_sc = scaler2.fit_transform(X2_train)
    X2_test_sc  = scaler2.transform(X2_test)

    models_clf = {
        'Logistic Regression':  LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree':        DecisionTreeClassifier(max_depth=6, random_state=42),
        'Random Forest':        RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),
        'Gradient Boosting':    xgb.XGBClassifier(n_estimators=100, learning_rate=0.1,
                                                    random_state=42, verbosity=0, eval_metric='logloss'),
    }

    clf_results = {}
    print(f"\n{'Model':<22} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8} {'AUC':>8}")
    print("-" * 60)
    for name, model in models_clf.items():
        model.fit(X2_train_sc, y2_train)
        preds  = model.predict(X2_test_sc)
        probas = model.predict_proba(X2_test_sc)[:, 1]
        acc    = accuracy_score(y2_test, preds)
        prec   = precision_score(y2_test, preds, zero_division=0)
        rec    = recall_score(y2_test, preds, zero_division=0)
        f1     = f1_score(y2_test, preds, zero_division=0)
        auc    = roc_auc_score(y2_test, probas)
        clf_results[name] = {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1, 'AUC': auc}
        print(f"{name:<22} {acc:>8.4f} {prec:>8.4f} {rec:>8.4f} {f1:>8.4f} {auc:>8.4f}")

    best_name_clf = max(clf_results, key=lambda k: clf_results[k]['AUC'])
    print(f"\nBest model: {best_name_clf} (AUC={clf_results[best_name_clf]['AUC']:.4f})")

    # Save best clf model
    best_model_clf = models_clf[best_name_clf]
    with open('models/defect_classifier.pkl', 'wb') as f:
        pickle.dump({'model': best_model_clf, 'scaler': scaler2, 'features': feat_2}, f)
    print("  -> Saved: models/defect_classifier.pkl")

    # Confusion matrix
    best_clf_preds = best_model_clf.predict(X2_test_sc)
    cm = confusion_matrix(y2_test, best_clf_preds)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
                xticklabels=['Low Defect', 'High Defect'],
                yticklabels=['Low Defect', 'High Defect'],
                linewidths=0.5)
    ax1.set_title(f'Confusion Matrix ({best_name_clf})', fontweight='bold')
    ax1.set_ylabel('Actual')
    ax1.set_xlabel('Predicted')

    # ROC curves
    colors_roc = ['#2563EB', '#7C3AED', '#059669', '#D97706']
    for i, (name, model) in enumerate(models_clf.items()):
        probas = model.predict_proba(X2_test_sc)[:, 1]
        fpr, tpr, _ = roc_curve(y2_test, probas)
        auc_val = clf_results[name]['AUC']
        ax2.plot(fpr, tpr, color=colors_roc[i], linewidth=2, label=f'{name} (AUC={auc_val:.2f})')
    ax2.plot([0, 1], [0, 1], 'k--', linewidth=1)
    ax2.set_xlabel('False Positive Rate')
    ax2.set_ylabel('True Positive Rate')
    ax2.set_title('ROC Curves - Defect Classification', fontweight='bold')
    ax2.legend(loc='lower right', fontsize=8)
    plt.tight_layout()
    plt.savefig('plots/24_defect_classification.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/24_defect_classification.png")

    # Classification report
    print(f"\nClassification Report ({best_name_clf}):")
    print(classification_report(y2_test, best_clf_preds, target_names=['Low Defect', 'High Defect']))

    # Feature importance (RF)
    rf_clf = models_clf['Random Forest']
    feat_imp_clf = pd.Series(rf_clf.feature_importances_, index=feat_2).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    feat_imp_clf.head(10).plot(kind='barh', ax=ax, color='#EF4444', edgecolor='white')
    ax.invert_yaxis()
    ax.set_title('Top 10 Features — Defect Classification (RF)', fontweight='bold')
    ax.set_xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig('plots/25_defect_feature_importance.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/25_defect_feature_importance.png")

    pd.DataFrame(clf_results).T.to_csv('outputs/classification_results.csv')
    print("  -> Saved: outputs/classification_results.csv")


# ══════════════════════════════════════════════════════════════
# MODEL 3: Shipping Cost Prediction
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  MODEL 3: SHIPPING COST PREDICTION (REGRESSION)")
print("=" * 60)

target_3 = 'Shipping costs'
if target_3 in df.columns:
    feat_3 = [c for c in all_features if c in df.columns and c != target_3 and c != 'shipping_cost_per_unit']
    valid3 = df[target_3].notna()
    X3 = df.loc[valid3, feat_3].fillna(0)
    y3 = df.loc[valid3, target_3]

    X3_train, X3_test, y3_train, y3_test = train_test_split(X3, y3, test_size=0.2, random_state=42)
    scaler3 = StandardScaler()
    X3_train_sc = scaler3.fit_transform(X3_train)
    X3_test_sc  = scaler3.transform(X3_test)

    xgb_ship = xgb.XGBRegressor(n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42, verbosity=0)
    xgb_ship.fit(X3_train_sc, y3_train)
    preds3 = xgb_ship.predict(X3_test_sc)

    print(f"XGBoost Shipping Cost Prediction:")
    print(f"  MAE  = {mean_absolute_error(y3_test, preds3):.2f}")
    print(f"  RMSE = {np.sqrt(mean_squared_error(y3_test, preds3)):.2f}")
    print(f"  R2   = {r2_score(y3_test, preds3):.4f}")

    with open('models/shipping_cost_model.pkl', 'wb') as f:
        pickle.dump({'model': xgb_ship, 'scaler': scaler3, 'features': feat_3}, f)
    print("  -> Saved: models/shipping_cost_model.pkl")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y3_test, preds3, alpha=0.4, color='#059669', s=20)
    mn, mx = min(y3_test.min(), preds3.min()), max(y3_test.max(), preds3.max())
    ax.plot([mn, mx], [mn, mx], 'r--', linewidth=1.5, label='Perfect fit')
    ax.set_xlabel('Actual Shipping Cost')
    ax.set_ylabel('Predicted Shipping Cost')
    ax.set_title('Actual vs Predicted Shipping Cost (XGBoost)', fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig('plots/26_shipping_cost_prediction.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/26_shipping_cost_prediction.png")


print("\nPhase 5 complete! All ML models saved to models/, results in outputs/")
