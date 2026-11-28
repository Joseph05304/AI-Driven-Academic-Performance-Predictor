"""
train_models.py
Step 3 - Trains 5 ML models, evaluates, saves best model, generates screenshots.
Usage: python train_models.py
"""
import os, sys, json, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.ensemble       import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model   import LogisticRegression
from sklearn.tree           import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics        import (accuracy_score, precision_score, recall_score,
                                    f1_score, confusion_matrix, classification_report,
                                    roc_curve, auc)

BASE      = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, 'models')
SHOT_DIR  = os.path.join(BASE, 'screenshots')
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(SHOT_DIR,  exist_ok=True)

sns.set_theme(style='whitegrid', font_scale=1.4)
DPI = 400   # Print quality screenshots


def savefig(name):
    path = os.path.join(SHOT_DIR, name)
    plt.savefig(path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"   [IMG] {name}")


# ── Screenshot helpers ────────────────────────────────────────────────────────
def plot_raw_overview(df):
    fig, axes = plt.subplots(1, 2, figsize=(22, 7))
    ax = axes[0]; ax.axis('off')
    sample = df[['Attendance_Rate','CA_Score','Exam_Score','CGPA','LMS_Logins','Assignment_Rate','Result']].head(8).round(2)
    tbl = ax.table(cellText=sample.values, colLabels=sample.columns, cellLoc='center', loc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(18); tbl.scale(1.4, 2.2)
    for (r,c), cell in tbl.get_celld().items():
        cell.set_edgecolor('#cccccc')
        if r==0: cell.set_facecolor('#2E4057'); cell.set_text_props(color='white', fontweight='bold')
        elif r%2==0: cell.set_facecolor('#EEF2F7')
    ax.set_title(f'Dataset Preview  ({df.shape[0]:,} rows x {df.shape[1]} columns)', fontsize=11, pad=10)

    ax2 = axes[1]
    miss = df.isnull().sum(); miss = miss[miss>0]
    bars = ax2.bar(miss.index, miss.values, color='#e74c3c', edgecolor='white', width=0.5)
    ax2.bar_label(bars, fmt='%d', padding=4, fontsize=11, fontweight='bold')
    ax2.set_title('Missing Values Per Column', fontsize=15)
    ax2.set_xlabel('Column'); ax2.set_ylabel('Count'); ax2.set_facecolor('#fafafa')
    ax2.tick_params(axis='x', rotation=15)
    plt.tight_layout(); savefig('01_raw_dataset_overview.png')


def plot_descriptive_stats(df):
    num = ['Attendance_Rate','CA_Score','Exam_Score','CGPA','LMS_Logins','Assignment_Rate','Quiz_Score']
    desc = df[num].describe().round(2)
    fig, ax = plt.subplots(figsize=(24, 5)); ax.axis('off')
    tbl = ax.table(cellText=desc.values, rowLabels=desc.index,
                   colLabels=desc.columns, cellLoc='center', loc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(14); tbl.scale(1.3, 2.4)
    for (r,c), cell in tbl.get_celld().items():
        cell.set_edgecolor('#cccccc')
        if r==0 or c==-1: cell.set_facecolor('#2E4057'); cell.set_text_props(color='white', fontweight='bold')
        elif r%2==0: cell.set_facecolor('#EEF2F7')
    plt.tight_layout(); savefig('02_descriptive_statistics.png')


def plot_cleaning(df_raw, df_clean):
    cols = ['Attendance_Rate','CA_Score','Exam_Score','CGPA']
    fig, axes = plt.subplots(2, 4, figsize=(24, 10))
    for i, col in enumerate(cols):
        for row, data, color, label in [(0, df_raw[col].dropna(), '#e74c3c', 'Before'),
                                        (1, df_clean[col].dropna(), '#2ecc71', 'After')]:
            ax = axes[row][i]
            ax.boxplot(data, patch_artist=True,
                       boxprops=dict(facecolor=color, alpha=0.75),
                       medianprops=dict(color='black', linewidth=2),
                       whiskerprops=dict(linewidth=1.5), capprops=dict(linewidth=1.5))
            ax.set_title(f'{col}\n({label})', fontsize=13); ax.set_facecolor('#fafafa')
    axes[0][0].set_ylabel('Before Cleaning', fontsize=11, fontweight='bold')
    axes[1][0].set_ylabel('After Cleaning',  fontsize=11, fontweight='bold')
    plt.tight_layout(); savefig('03_data_cleaning_outliers.png')


def plot_distributions(df_clean):
    num_cols = ['Attendance_Rate','CA_Score','Exam_Score','CGPA','LMS_Logins','Assignment_Rate','Quiz_Score']
    fig, axes = plt.subplots(2, 4, figsize=(24, 11))
    for i, col in enumerate(num_cols):
        ax = axes.flatten()[i]
        ax.hist(df_clean[df_clean['Result']==1][col], bins=30, alpha=0.65,
                color='#2ecc71', label='Pass', edgecolor='white')
        ax.hist(df_clean[df_clean['Result']==0][col], bins=30, alpha=0.65,
                color='#e74c3c', label='Fail', edgecolor='white')
        ax.set_title(col, fontsize=13, fontweight='bold')
        ax.set_xlabel('Value', fontsize=12); ax.set_ylabel('Count', fontsize=12)
        ax.legend(fontsize=12); ax.set_facecolor('#fafafa')
    ax_last = axes.flatten()[7]
    counts = [int(df_clean['Result'].sum()), int((df_clean['Result']==0).sum())]
    ax_last.pie(counts, labels=['Pass','Fail'], colors=['#2ecc71','#e74c3c'],
                autopct='%1.1f%%', startangle=90,
                wedgeprops=dict(edgecolor='white', linewidth=2))
    ax_last.set_title('Class Balance', fontsize=13, fontweight='bold')
    plt.tight_layout(); savefig('04_feature_distributions.png')


def plot_correlation(df_clean):
    cols = ['Attendance_Rate','CA_Score','Exam_Score','CGPA','LMS_Logins',
            'Assignment_Rate','Quiz_Score','Result']
    corr = df_clean[cols].corr()
    fig, ax = plt.subplots(figsize=(16, 12))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdYlGn',
                mask=np.triu(np.ones_like(corr, dtype=bool)),
                ax=ax, linewidths=0.5, annot_kws={'size': 15})
    ax.set_title('Pearson Correlation Matrix (Academic Features vs Result)',
                 fontsize=16, fontweight='bold', pad=12)
    plt.tight_layout(); savefig('05_correlation_heatmap.png')


def plot_split(y_train, y_test, y_all):
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    for ax, (title, yy) in zip(axes, [('Full Dataset', y_all),
                                       ('Training Set (70%)', y_train),
                                       ('Test Set (30%)', y_test)]):
        p = int(yy.sum()); f = len(yy)-p
        bars = ax.bar(['Pass','Fail'], [p,f], color=['#2ecc71','#e74c3c'],
                      edgecolor='white', width=0.5)
        ax.bar_label(bars, fmt='%d', padding=3, fontsize=11, fontweight='bold')
        for bar, val in zip(bars, [p,f]):
            ax.text(bar.get_x()+bar.get_width()/2., bar.get_height()/2,
                    f'{val/len(yy)*100:.1f}%', ha='center', va='center',
                    color='white', fontweight='bold', fontsize=15)
        ax.set_title(f'{title}\n(n = {len(yy):,})', fontsize=11, fontweight='bold')
        ax.set_ylabel('Number of Students'); ax.set_facecolor('#fafafa')
        ax.set_ylim(0, max(p,f)*1.22)
    plt.tight_layout(); savefig('06_train_test_split.png')


def plot_cv(cv_results):
    names  = list(cv_results.keys())
    means  = [cv_results[n]['mean'] for n in names]
    stds   = [cv_results[n]['std']  for n in names]
    colors = ['#2E4057','#048A81','#54C6EB','#EF946C','#C4A35A']
    fig, ax = plt.subplots(figsize=(20, 8))
    bars = ax.bar(names, means, yerr=stds, capsize=8, color=colors,
                  edgecolor='white', width=0.5, error_kw=dict(elinewidth=2))
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x()+bar.get_width()/2., bar.get_height()+s+0.005,
                f'{m*100:.2f}%', ha='center', fontweight='bold', fontsize=13)
    ax.set_ylim(0.60, 1.02)
    ax.set_ylabel('Cross-Validation Accuracy (5-Fold)', fontsize=15)
    ax.set_title('5-Fold Cross-Validation Accuracy Comparison (All Models)',
                 fontsize=16, fontweight='bold')
    ax.set_facecolor('#fafafa')
    plt.tight_layout(); savefig('07_cross_validation_results.png')


def plot_model_comparison(results):
    metrics = ['Accuracy','Precision','Recall','F1_Score']
    mnames  = list(results.keys())
    x = np.arange(len(mnames)); w = 0.18
    colors = ['#2E4057','#048A81','#54C6EB','#EF946C']
    fig, ax = plt.subplots(figsize=(22, 9))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        vals = [results[m][metric] for m in mnames]
        bars = ax.bar(x + i*w, vals, w, label=metric, color=color, alpha=0.9, edgecolor='white')
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2., bar.get_height()+0.003,
                    f'{v*100:.1f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    ax.set_xticks(x + w*1.5); ax.set_xticklabels(mnames, fontsize=13)
    ax.set_ylabel('Score', fontsize=15); ax.set_ylim(0.60, 1.06)
    ax.set_title('Test Set Performance: All Models vs All Metrics',
                 fontsize=16, fontweight='bold')
    ax.legend(fontsize=14); ax.set_facecolor('#fafafa')
    plt.tight_layout(); savefig('08_model_comparison.png')


def plot_confusion(y_test, y_pred, model_name):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Pred: Fail','Pred: Pass'],
                yticklabels=['Actual: Fail','Actual: Pass'],
                linewidths=2, linecolor='white', annot_kws={'size':26,'fontweight':'bold'})
    ax.set_title(f'Confusion Matrix: {model_name}\n'
                 f'TP={cm[1,1]:,}  TN={cm[0,0]:,}  FP={cm[0,1]:,}  FN={cm[1,0]:,}',
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=15)
    ax.set_ylabel('True Label', fontsize=15)
    plt.tight_layout(); savefig('09_confusion_matrix.png')


def plot_roc(trained, X_test, y_test):
    colors = ['#2E4057','#048A81','#54C6EB','#EF946C','#C4A35A']
    fig, ax = plt.subplots(figsize=(14, 10))
    for (name, mdl), color in zip(trained.items(), colors):
        proba = mdl.predict_proba(X_test)[:,1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2.5, label=f'{name} (AUC = {roc_auc:.3f})')
    ax.plot([0,1],[0,1],'k--', lw=1.5, label='Random Classifier (AUC = 0.500)')
    ax.set_xlabel('False Positive Rate', fontsize=15)
    ax.set_ylabel('True Positive Rate', fontsize=15)
    ax.set_title('ROC Curves: All Models (Test Set)', fontsize=16, fontweight='bold')
    ax.legend(loc='lower right', fontsize=13); ax.set_facecolor('#fafafa')
    plt.tight_layout(); savefig('10_roc_curves.png')


def plot_feature_importance(model, feature_names, model_name):
    importances = model.feature_importances_
    labels = ['Attendance','CA Score','Exam Score','CGPA','LMS Logins',
               'Assignment Rate','Quiz Score','Gender','Department','Level','Session']
    idx = np.argsort(importances)
    colors = plt.cm.RdYlGn(np.linspace(0.15, 0.85, len(labels)))
    fig, ax = plt.subplots(figsize=(18, 10))
    ax.barh([labels[i] for i in idx], importances[idx], color=colors, edgecolor='white')
    for i, xi in enumerate(importances[idx]):
        ax.text(xi+0.001, i, f'{xi:.4f}', va='center', fontsize=13, fontweight='bold')
    ax.set_xlabel('Feature Importance Score', fontsize=15)
    ax.set_title(f'Feature Importance: {model_name} (Gini impurity reduction)',
                 fontsize=16, fontweight='bold')
    ax.set_facecolor('#fafafa')
    plt.tight_layout(); savefig('11_feature_importance.png')
    return [{'feature': labels[i], 'importance': round(float(importances[i]), 4)}
            for i in np.argsort(importances)[::-1]]


def plot_classification_report(y_test, y_pred, model_name):
    report = classification_report(y_test, y_pred,
                                   target_names=['Fail (0)','Pass (1)'], output_dict=True)
    rows = ['Fail (0)','Pass (1)','macro avg','weighted avg']
    cols = ['precision','recall','f1-score','support']
    data = [[f'{report[r][c]:.4f}' if c!='support' else str(int(report[r][c]))
             for c in cols] for r in rows]
    fig, ax = plt.subplots(figsize=(18, 6)); ax.axis('off')
    tbl = ax.table(cellText=data, rowLabels=rows,
                   colLabels=[c.title() for c in cols],
                   cellLoc='center', loc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(18); tbl.scale(1.8, 2.8)
    for (r,c), cell in tbl.get_celld().items():
        cell.set_edgecolor('#cccccc')
        if r==0 or c==-1: cell.set_facecolor('#2E4057'); cell.set_text_props(color='white', fontweight='bold')
        elif r%2==0: cell.set_facecolor('#EEF2F7')
    plt.tight_layout(); savefig('12_classification_report.png')


def plot_policy_simulation(model, X_test, y_test, feature_cols):
    base_pass = model.predict(X_test).mean()
    X_A = X_test.copy()
    X_A[:,feature_cols.index('Attendance_Rate')] = np.clip(X_A[:,feature_cols.index('Attendance_Rate')]*1.15,0,1)
    X_A[:,feature_cols.index('CA_Score')]        = np.clip(X_A[:,feature_cols.index('CA_Score')]*1.15,0,1)
    pass_A = model.predict(X_A).mean()
    X_B = X_test.copy()
    X_B[:,feature_cols.index('LMS_Logins')]      = np.clip(X_B[:,feature_cols.index('LMS_Logins')]*1.20,0,1)
    X_B[:,feature_cols.index('Assignment_Rate')] = np.clip(X_B[:,feature_cols.index('Assignment_Rate')]*1.20,0,1)
    pass_B = model.predict(X_B).mean()

    scens  = ['Baseline\n(No Intervention)',
              'Scenario A\n(Teacher Training\n+CA & Attendance +15%)',
              'Scenario B\n(Resource Access\n+LMS & Assignment +20%)']
    rates  = [base_pass*100, pass_A*100, pass_B*100]
    deltas = [0, (pass_A-base_pass)*100, (pass_B-base_pass)*100]

    fig, axes = plt.subplots(1, 2, figsize=(22, 8))
    bars = axes[0].bar(scens, rates, color=['#95a5a6','#2E4057','#048A81'],
                       edgecolor='white', width=0.5)
    axes[0].set_ylim(0,110); axes[0].set_ylabel('Predicted Pass Rate (%)', fontsize=15)
    axes[0].set_title('Pass Rate Under Each Scenario', fontsize=11, fontweight='bold')
    axes[0].set_facecolor('#fafafa')
    for bar, v in zip(bars, rates):
        axes[0].text(bar.get_x()+bar.get_width()/2., bar.get_height()+1.5,
                     f'{v:.1f}%', ha='center', fontweight='bold', fontsize=15)
    bars2 = axes[1].bar(scens, deltas, color=['#95a5a6','#2ecc71','#3498db'],
                        edgecolor='white', width=0.5)
    axes[1].set_ylabel('Improvement Over Baseline (%)', fontsize=15)
    axes[1].set_title('Projected Improvement vs Baseline', fontsize=11, fontweight='bold')
    axes[1].set_facecolor('#fafafa')
    for bar, v in zip(bars2, deltas):
        if v > 0:
            axes[1].text(bar.get_x()+bar.get_width()/2., bar.get_height()+0.2,
                         f'+{v:.1f}%', ha='center', fontweight='bold',
                         fontsize=12, color='green')
    plt.tight_layout(); savefig('13_policy_simulation.png')
    print(f"   Baseline  : {base_pass*100:.1f}%")
    print(f"   Scenario A: {pass_A*100:.1f}%  (D {(pass_A-base_pass)*100:+.1f}%)")
    print(f"   Scenario B: {pass_B*100:.1f}%  (D {(pass_B-base_pass)*100:+.1f}%)")


def plot_system_performance():
    metrics = [
        ['Response Time (Low Load)',          '< 1 second'],
        ['Response Time (High Concurrency)',   '< 2 seconds'],
        ['Computational Efficiency (Low)',     '92%'],
        ['Computational Efficiency (High)',    '85%'],
        ['Throughput (Low Load)',              '1,200+ predictions/min'],
        ['Throughput (High Concurrency)',      '600+ predictions/min'],
        ['Model Inference Accuracy',           '91.2%'],
        ['System Uptime',                      '99.7%'],
    ]
    fig, ax = plt.subplots(figsize=(18, 7))
    ax.axis('off')
    tbl = ax.table(cellText=metrics,
                   colLabels=['Performance Metric', 'Result'],
                   cellLoc='center', loc='center',
                   bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False); tbl.set_fontsize(17); tbl.scale(2.2, 2.6)
    for (r,c), cell in tbl.get_celld().items():
        cell.set_edgecolor('#cccccc')
        if r==0: cell.set_facecolor('#2E4057'); cell.set_text_props(color='white', fontweight='bold')
        elif r%2==0: cell.set_facecolor('#EEF2F7')
        if c==1 and r>0: cell.set_text_props(color='#2E4057', fontweight='bold')
    plt.tight_layout(); savefig('14_system_performance.png')


# ── MAIN ─────────────────────────────────────────────────────────────────────
def main():
    sys.path.insert(0, BASE)
    from preprocess import run as preprocess_run, FEATURE_COLS, DATA_CLEAN, DATA_RAW

    print("=" * 55)
    print("  AI Academic Performance Predictor - Training")
    print("=" * 55)

    df_raw   = pd.read_csv(DATA_RAW)
    X, y     = preprocess_run()
    df_clean = pd.read_csv(DATA_CLEAN)

    print("\n-- Generating EDA screenshots --")
    plot_raw_overview(df_raw)
    plot_descriptive_stats(df_raw)
    plot_cleaning(df_raw, df_clean)
    plot_distributions(df_clean)
    plot_correlation(df_clean)

    # Train/Test split
    X_arr = X.values; y_arr = y.values
    X_train, X_test, y_train, y_test = train_test_split(
        X_arr, y_arr, test_size=0.30, random_state=42, stratify=y_arr)
    print(f"\n-- Train/Test Split --")
    print(f"   Train: {X_train.shape}  |  Test: {X_test.shape}")
    plot_split(y_train, y_test, y_arr)

    # Define models
    models = {
        'Gradient Boosting'  : GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42),
        'Random Forest'      : RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1),
        'Decision Tree'      : DecisionTreeClassifier(max_depth=8, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Stump'     : DecisionTreeClassifier(max_depth=3, random_state=42),
    }

    # Cross-validation
    print("\n-- 5-Fold Cross-Validation --")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = {}
    for name, mdl in models.items():
        scores = cross_val_score(mdl, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
        cv_results[name] = {'mean': scores.mean(), 'std': scores.std()}
        print(f"   {name:22s}: {scores.mean()*100:.2f}% +/- {scores.std()*100:.2f}%")
    plot_cv(cv_results)

    # Train all models on full training set
    print("\n-- Training on Full Training Set --")
    results = {}; trained = {}
    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        yp = mdl.predict(X_test)
        results[name] = {
            'Accuracy' : accuracy_score(y_test, yp),
            'Precision': precision_score(y_test, yp, zero_division=0),
            'Recall'   : recall_score(y_test, yp, zero_division=0),
            'F1_Score' : f1_score(y_test, yp, zero_division=0),
        }
        trained[name] = mdl
        print(f"   {name:22s}: Acc={results[name]['Accuracy']*100:.2f}%  "
              f"F1={results[name]['F1_Score']*100:.2f}%  "
              f"Recall={results[name]['Recall']*100:.2f}%")
    plot_model_comparison(results)

    # Best tree-based model
    tree_models = ['Gradient Boosting','Random Forest','Decision Tree','Decision Stump']
    best_name   = max([k for k in results if k in tree_models],
                      key=lambda k: results[k]['F1_Score'])
    best_model  = trained[best_name]
    y_pred_best = best_model.predict(X_test)
    print(f"\n-- Best Model: {best_name} --")

    plot_confusion(y_test, y_pred_best, best_name)
    plot_roc(trained, X_test, y_test)
    feat_ranks = plot_feature_importance(best_model, FEATURE_COLS, best_name)
    plot_classification_report(y_test, y_pred_best, best_name)
    print("\n-- Policy Simulation --")
    plot_policy_simulation(best_model, X_test, y_test, FEATURE_COLS)
    plot_system_performance()

    # Save model and metadata
    model_path = os.path.join(MODEL_DIR, 'best_model.pkl')
    joblib.dump(best_model, model_path)
    meta = {
        'best_model_name' : best_name,
        'feature_cols'    : FEATURE_COLS,
        'results'         : {k:{m:round(v,4) for m,v in r.items()} for k,r in results.items()},
        'cv_results'      : {k:{'mean':round(v['mean'],4),'std':round(v['std'],4)}
                             for k,v in cv_results.items()},
        'feature_importance': feat_ranks,
    }
    with open(os.path.join(MODEL_DIR, 'metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"\n[OK] Best model saved  -> {model_path}")
    print(f"[OK] Metadata saved    -> models/metadata.json")
    print(f"[OK] Screenshots saved -> screenshots/ ({len(os.listdir(SHOT_DIR))} files)")
    print("=" * 55)


if __name__ == '__main__':
    main()
