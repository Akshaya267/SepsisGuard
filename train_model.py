import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, recall_score
import pickle
import warnings
warnings.filterwarnings('ignore')

def specificity_score(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return tn / (tn + fp)

print("="*60)
print("🩺 SEPSIS PREDICTION MODEL TRAINING")
print("="*60)

print("\n📂 Loading dataset...")
df = pd.read_csv("sepsis_500.csv")
print(f"✅ Dataset shape: {df.shape}")
print(f"✅ Features: {list(df.columns)}")
print(f"✅ Missing values: {df.isnull().sum().sum()}")

df = df.drop_duplicates()
print(f"✅ After removing duplicates: {df.shape}")

print("\n🔧 Engineering features...")
df['shock_index'] = df['heart_rate'] / df['bp']
df['temp_flag'] = (df['temperature'] > 38).astype(int)
df['wbc_flag'] = ((df['wbc'] > 12000) | (df['wbc'] < 4000)).astype(int)
df['oxy_flag'] = (df['oxygen'] < 94).astype(int)
df['age_risk'] = pd.cut(df['age'], bins=[0, 40, 65, 120], labels=[0, 1, 2]).astype(int)
df['hr_risk'] = ((df['heart_rate'] > 100) | (df['heart_rate'] < 60)).astype(int)
print("✅ Feature engineering complete!")

feature_columns = ['age', 'heart_rate', 'temperature', 'bp', 'oxygen', 'wbc',
                   'shock_index', 'temp_flag', 'wbc_flag', 'oxy_flag', 
                   'age_risk', 'hr_risk']
X = df[feature_columns]
y = df['sepsis']

print(f"\n Feature matrix shape: {X.shape}")
print(f" Target distribution:\n{y.value_counts()}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n Feature matrix shape: {X_train.shape[0]} samples")
print(f" Feature matrix shape: {X_test.shape[0]} samples")

print("\n Training Random Forest model...")
final_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)
final_model.fit(X_train, y_train)

y_pred = final_model.predict(X_test)
y_pred_proba = final_model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_proba)

print("\n" + "="*60)
print("📈 MODEL PERFORMANCE")
print("="*60)
print(f"🎯 Accuracy: {accuracy:.3f}")
print(f"🎯 ROC-AUC: {roc_auc:.3f}")
print(f"🎯 Sensitivity (Recall): {recall_score(y_test, y_pred):.3f}")
print(f"🎯 Specificity: {specificity_score(y_test, y_pred):.3f}")

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=['No Sepsis', 'Sepsis']))

print("\n📊 Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Quick cross-validation
cv_scores = cross_val_score(final_model, X_train, y_train, cv=5, scoring='roc_auc')
print(f"\n✅ Cross-validation ROC-AUC: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")

# Feature importance
feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': final_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n📊 Feature Importance:")
for idx, row in feature_importance.head(10).iterrows():
    print(f"   {row['feature']:15s}: {row['importance']:.3f}")

# Save model
print("\n💾 Saving model...")
with open("model.pkl", "wb") as f:
    pickle.dump(final_model, f)
print("✅ Model saved as 'model.pkl'")

with open("feature_names.pkl", "wb") as f:
    pickle.dump(feature_columns, f)
print("✅ Feature names saved")

print("\n" + "="*60)
print("✅ MODEL TRAINING COMPLETE!")
print("="*60)

# Test prediction example
print("\n🔮 Testing model with sample prediction...")
sample_data = np.array([[65, 110, 38.5, 85, 92, 15000,  # age, hr, temp, bp, oxy, wbc
                         110/85, 1, 1, 1, 2, 1]])  
sample_pred = final_model.predict(sample_data)
sample_proba = final_model.predict_proba(sample_data)
print(f"Sample patient (high risk signs): {'SEPSIS' if sample_pred[0] == 1 else 'NO SEPSIS'}")
print(f"Probability of sepsis: {sample_proba[0][1]:.2%}")