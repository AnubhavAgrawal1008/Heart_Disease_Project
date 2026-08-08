import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
print("=" * 60)
print("  CARDIOVASCULAR DISEASE PREDICTOR v2 -- MAX ACCURACY")
print("=" * 60)

df = pd.read_csv(r"C:\Users\hp\Desktop\Heart_Disease_Project\cardio_train.csv", sep=';')
df.dropna(inplace=True)

df['age_years'] = (df['age'] / 365.25).astype(int)
df['gender'] = df['gender'] - 1
df['bmi'] = df['weight'] / ((df['height'] / 100) ** 2)
df['bp_ratio'] = df['ap_hi'] / (df['ap_lo'] + 0.001)
df['pulse_pressure'] = df['ap_hi'] - df['ap_lo']
df['map_bp'] = df['ap_lo'] + 0.333 * df['pulse_pressure']
df['bmi_smoke'] = df['bmi'] * df['smoke']
df['bmi_alco'] = df['bmi'] * df['alco']
df['age_bp'] = df['age_years'] * df['ap_hi']
df['bmi_chol'] = df['bmi'] * df['cholesterol']
df['age_bmi'] = df['age_years'] * df['bmi']
df['age_gluc'] = df['age_years'] * df['gluc']
df['bp_chol'] = df['ap_hi'] * df['cholesterol']
df['hr_area'] = df['height'] * df['weight'] / 10000
df['bp_product'] = df['ap_hi'] * df['ap_lo'] / 1000

df = df[(df['ap_hi'] > 60) & (df['ap_hi'] < 250)]
df = df[(df['ap_lo'] > 40) & (df['ap_lo'] < 200)]
df = df[(df['bmi'] > 10) & (df['bmi'] < 60)]
df = df[df['weight'] < 200]
df = df[df['height'] > 120]

base = ['age_years','gender','height','weight','ap_hi','ap_lo','cholesterol','gluc','smoke','alco','active']
eng = ['bmi','bp_ratio','pulse_pressure','map_bp','bmi_smoke','bmi_alco','age_bp','bmi_chol','age_bmi','age_gluc','bp_chol','hr_area','bp_product']
all_features = base + eng

X = df[all_features]
y = df['cardio']

print(f"\nDataset Summary ---------------------------------")
print(f"   Total samples  : {len(df):,}")
print(f"   No Disease (0) : {(y==0).sum():,} ({(y==0).mean()*100:.1f}%)")
print(f"   Disease    (1) : {(y==1).sum():,} ({(y==1).mean()*100:.1f}%)")
print(f"   Features used  : {len(all_features)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

print(f"\nTrain / Test Split ------------------------------")
print(f"   Training samples : {len(X_train):,}")
print(f"   Testing  samples : {len(X_test):,}")

print(f"\nTraining Models ---------------------------------")

rf = RandomForestClassifier(n_estimators=300, max_depth=15, min_samples_leaf=2,
                             min_samples_split=5, n_jobs=-1, random_state=42, class_weight='balanced')
print("   Training RandomForest (300 trees)...")
rf.fit(X_train_s, y_train)

gb1 = GradientBoostingClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.05,
    min_samples_leaf=5, subsample=0.8, random_state=42
)
print("   Training GradientBoosting v1 (300 est, depth=5)...")
gb1.fit(X_train_s, y_train)

gb2 = GradientBoostingClassifier(
    n_estimators=300, max_depth=8, learning_rate=0.03,
    min_samples_leaf=3, subsample=0.7, max_features='sqrt', random_state=42
)
print("   Training GradientBoosting v2 (300 est, depth=8)...")
gb2.fit(X_train_s, y_train)

mlp = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64), activation='relu', solver='adam',
    alpha=0.001, batch_size=256, max_iter=200, random_state=42, early_stopping=True
)
print("   Training Neural Network (256-128-64)...")
mlp.fit(X_train_s, y_train)

print("\n   --- Individual Results ---")
for name, m in [('RandomForest', rf), ('GBoost v1', gb1), ('GBoost v2', gb2), ('MLP', mlp)]:
    p = m.predict(X_test_s)
    a = accuracy_score(y_test, p)
    r = roc_auc_score(y_test, m.predict_proba(X_test_s)[:, 1])
    print(f"   {name:20s}  Acc: {a*100:.2f}%  AUC: {r:.4f}")

print("\n   Training Stacking Ensemble...")
estimators = [
    ('rf', rf), ('gb1', gb1), ('gb2', gb2), ('mlp', mlp)
]
stack = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    cv=3, stack_method='predict_proba', n_jobs=-1
)
stack.fit(X_train_s, y_train)

y_pred = stack.predict(X_test_s)
model = stack
best_name = "Stacking Ensemble (RF+GBv1+GBv2+MLP)"

y_proba = model.predict_proba(X_test_s)[:, 1]
acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)

print(f"\n{'='*60}")
print(f"  FINAL RESULTS")
print(f"{'='*60}")
print(f"   Algorithm        : {best_name}")
print(f"   Test Accuracy    : {acc*100:.2f}%")
print(f"   ROC-AUC          : {auc:.4f}")

cv = cross_val_score(model, X_train_s, y_train, cv=3, scoring='accuracy', n_jobs=-1)
print(f"   3-Fold CV Acc.   : {cv.mean()*100:.2f}% +/- {cv.std()*100:.2f}%")

print(f"\nClassification Report ---------------------------")
print(classification_report(y_test, y_pred, target_names=['No Disease', 'Disease']))

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle('Cardiovascular Disease Predictor v2 -- Max Accuracy\nStacking Ensemble (RF + GBoost v1/v2 + MLP)',
             fontsize=14, fontweight='bold')
fig.patch.set_facecolor('#F8F9FA')
R = '#E74C3C'; G = '#2ECC71'; B = '#3498DB'

ax = axes[0, 0]
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn',
            xticklabels=['No Disease','Disease'],
            yticklabels=['No Disease','Disease'],
            ax=ax, linewidths=1, cbar=False, annot_kws={'size':15,'weight':'bold'})
ax.set_title('Confusion Matrix', fontweight='bold', pad=10)
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')

ax = axes[0, 1]
fpr, tpr, _ = roc_curve(y_test, y_proba)
ax.plot(fpr, tpr, color=B, lw=2.5, label=f'AUC = {auc:.3f}')
ax.plot([0,1],[0,1],'k--',lw=1,alpha=0.4)
ax.fill_between(fpr, tpr, alpha=0.08, color=B)
ax.set_title('ROC Curve', fontweight='bold', pad=10)
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.legend(fontsize=11, loc='lower right'); ax.grid(True, alpha=0.3)

ax = axes[1, 0]
importances = pd.Series(gb1.feature_importances_, index=all_features).sort_values(ascending=False).head(12)
colors = [R if v > importances.median() else B for v in importances.values]
ax.barh(importances.index[::-1], importances.values[::-1],
        color=colors[::-1], edgecolor='white', linewidth=0.5)
ax.set_title('Top 12 Features (GBoost)', fontweight='bold', pad=10)
ax.set_xlabel('Importance'); ax.grid(axis='x', alpha=0.3)

ax = axes[1, 1]
proba_no  = y_proba[y_test == 0]
proba_yes = y_proba[y_test == 1]
ax.hist(proba_no,  bins=20, alpha=0.7, color=G,
        label=f'No Disease (n={len(proba_no)})', edgecolor='white')
ax.hist(proba_yes, bins=20, alpha=0.7, color=R,
        label=f'Disease (n={len(proba_yes)})', edgecolor='white')
ax.axvline(0.5, color='black', lw=1.8, linestyle='--', label='Threshold 0.5')
ax.set_title('Risk Score Distribution', fontweight='bold', pad=10)
ax.set_xlabel('Predicted Probability'); ax.set_ylabel('Count')
ax.legend(fontsize=10); ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
out_path = r"C:\Users\hp\Desktop\Heart_Disease_Project\heart_disease_analysis.png"
plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='#F8F9FA')
plt.close()
print(f"\nChart saved -> heart_disease_analysis.png")

def predict_patient(age, gender, height, weight, ap_hi, ap_lo,
                    cholesterol, gluc, smoke, alco, active):
    age_years = age; bmi = weight / ((height / 100) ** 2)
    bp_ratio = ap_hi / (ap_lo + 0.001); pulse_pressure = ap_hi - ap_lo
    map_bp = ap_lo + 0.333 * pulse_pressure; bmi_smoke = bmi * smoke
    bmi_alco = bmi * alco; age_bp = age_years * ap_hi
    bmi_chol = bmi * cholesterol; age_bmi = age_years * bmi
    age_gluc = age_years * gluc; bp_chol = ap_hi * cholesterol
    hr_area = height * weight / 10000; bp_product = ap_hi * ap_lo / 1000
    row = np.array([[age_years, gender, height, weight, ap_hi, ap_lo,
                     cholesterol, gluc, smoke, alco, active,
                     bmi, bp_ratio, pulse_pressure, map_bp, bmi_smoke, bmi_alco,
                     age_bp, bmi_chol, age_bmi, age_gluc, bp_chol, hr_area, bp_product]])
    row_s = scaler.transform(row)
    prob  = model.predict_proba(row_s)[0][1]
    pred  = model.predict(row_s)[0]
    if prob > 0.65:   level = "HIGH RISK"
    elif prob > 0.40: level = "MODERATE RISK"
    else:             level = "LOW RISK"
    return prob, pred, level

print("\nSample Predictions ------------------------------")
samples = [
    ("High Risk Profile", dict(age=60, gender=1, height=170, weight=90, ap_hi=160, ap_lo=100,
                                cholesterol=3, gluc=2, smoke=1, alco=1, active=0)),
    ("Healthy Young", dict(age=30, gender=0, height=165, weight=60, ap_hi=110, ap_lo=70,
                            cholesterol=1, gluc=1, smoke=0, alco=0, active=1)),
    ("Middle-Aged", dict(age=55, gender=1, height=175, weight=85, ap_hi=140, ap_lo=90,
                          cholesterol=2, gluc=1, smoke=0, alco=1, active=1)),
]

for name, kwargs in samples:
    prob, pred, level = predict_patient(**kwargs)
    print(f"\n   {name}")
    print(f"   Risk Score  : {prob*100:.1f}%")
    print(f"   Result      : {level}")
    print(f"   Diagnosis   : {'Disease Likely' if pred else 'Likely Healthy'}")

print("\n" + "=" * 60)
print(f"  FINAL MODEL ACCURACY : {acc*100:.2f}%  |  ROC-AUC : {auc:.3f}")
print("  Training done - model ready for use!")
print("=" * 60)

import joblib
joblib.dump(model, "heart_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("Model Saved Successfully!")
