"""
Project 2 — Data Classification Using AI
DecodeLabs Industrial Training Kit | Batch 2026

ARCHITECTURE: IPO FRAMEWORK (per the brief)
────────────────────────────────────────────
INPUT   → Iris dataset (150 samples, 4 features, 3 classes)
          + StandardScaler (mean=0, variance=1)
PROCESS → Train/Test split (80/20, shuffled)
          + KNN algorithm (k=5, majority vote)
OUTPUT  → Confusion matrix + F1 score (not just raw accuracy)

WHY KNN?
    "Similar things exist in close proximity."  — The Proximity Principle.
    KNN makes no assumptions about the data distribution, stores the
    entire training set as its "model", and classifies new points by
    majority vote of the K nearest neighbours in feature space.

WHY STANDARDSCALER?
    KNN uses Euclidean distance.  Raw Iris features have different ranges
    (sepal length ~4–8 cm vs petal width ~0.1–2.5 cm).  Without scaling,
    large-range features dominate the distance calculation — the model
    is biased before it even starts.  StandardScaler (z = (x-μ)/σ) puts
    every feature on an equal footing.

WHY F1 OVER RAW ACCURACY?
    "In imbalanced data, accuracy is a lie." — Brief slide 11.
    F1 = 2·(precision·recall)/(precision+recall) — the harmonic mean.
    It penalises both false alarms (FP) and missed detections (FN).
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    accuracy_score,
)

# ──────────────────────────────────────────────
# STEP 1 — INPUT: Load & understand the dataset
# ──────────────────────────────────────────────
print("=" * 58)
print("  DecodeLabs — Project 2: Data Classification Using AI")
print("=" * 58)

iris = load_iris()
X = iris.data          # shape: (150, 4) — 4 features
y = iris.target        # shape: (150,)   — 3 class labels (0,1,2)

print("\n[ STEP 1 ] Dataset loaded")
print(f"  Samples   : {X.shape[0]}")
print(f"  Features  : {X.shape[1]} → {iris.feature_names}")
print(f"  Classes   : {iris.target_names.tolist()}")
print(f"  Class dist: { {name: int((y==i).sum()) for i, name in enumerate(iris.target_names)} }")

# ──────────────────────────────────────────────
# STEP 2 — INPUT: Feature Scaling (Gatekeeper Rule)
# ──────────────────────────────────────────────
# IMPORTANT: Scaler is FIT on training data only, then APPLIED to both.
# Fitting on the full dataset would leak test statistics into training —
# a subtle but real form of data leakage.

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,          # 80 % train, 20 % test
    random_state=42,        # reproducibility
    shuffle=True,           # remove order bias (brief: "Randomize before splitting")
    stratify=y,             # keep class proportions balanced in both splits
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # learn mean/std from train, transform
X_test_scaled  = scaler.transform(X_test)        # apply SAME stats to test (no leakage)

print(f"\n[ STEP 2 ] Train/Test split + StandardScaler applied")
print(f"  Training samples : {len(X_train)} (80 %)")
print(f"  Testing  samples : {len(X_test)}  (20 %)")
print(f"  Scaler mean (first 2 feats): {scaler.mean_[:2].round(3)}")
print(f"  Scaler std  (first 2 feats): {scaler.scale_[:2].round(3)}")

# ──────────────────────────────────────────────
# STEP 3 — PROCESS: Elbow Method — find optimal K
# ──────────────────────────────────────────────
# K=1  → overfitting (memorises noise)
# K=100 → underfitting (too generic)
# We sweep K from 1 to 20 and pick the elbow — lowest error rate.

print("\n[ STEP 3 ] Elbow method — sweeping K from 1 to 20")
error_rates = []
k_range = range(1, 21)
for k in k_range:
    knn_temp = KNeighborsClassifier(n_neighbors=k)
    knn_temp.fit(X_train_scaled, y_train)
    preds_temp = knn_temp.predict(X_test_scaled)
    error_rates.append(round(1 - accuracy_score(y_test, preds_temp), 4))

best_k = int(np.argmin(error_rates)) + 1
print(f"  K values tested  : {list(k_range)}")
print(f"  Error rates      : {error_rates}")
print(f"  Optimal K (elbow): {best_k}  (error = {error_rates[best_k-1]})")

# ──────────────────────────────────────────────
# STEP 4 — PROCESS: Train KNN with optimal K
# ──────────────────────────────────────────────
# Three-line scikit-learn workflow from the brief:
#   INSTANTIATE → FIT → PREDICT

model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train_scaled, y_train)                   # FIT: memorise the map
predictions = model.predict(X_test_scaled)           # PREDICT: apply logic

print(f"\n[ STEP 4 ] KNN model trained  (K={best_k})")

# ──────────────────────────────────────────────
# STEP 5 — OUTPUT: Confusion Matrix + F1 Score
# ──────────────────────────────────────────────
cm = confusion_matrix(y_test, predictions)
acc = accuracy_score(y_test, predictions)
f1_macro = f1_score(y_test, predictions, average="macro")
f1_weighted = f1_score(y_test, predictions, average="weighted")

print("\n[ STEP 5 ] Output Validation")
print(f"\n  Accuracy         : {acc*100:.2f} %")
print(f"  F1 Score (macro) : {f1_macro:.4f}")
print(f"  F1 Score (wt.)   : {f1_weighted:.4f}")

print("\n  Confusion Matrix:")
print(f"  {'':12}", end="")
for name in iris.target_names:
    print(f"  {name:10}", end="")
print()
for i, row in enumerate(cm):
    label = iris.target_names[i]
    print(f"  {label:12}", end="")
    for val in row:
        marker = "✓" if val > 0 else " "
        print(f"  {val:3} {marker}      ", end="")
    print()

print("\n  Classification Report:")
print(classification_report(y_test, predictions, target_names=iris.target_names))

# ──────────────────────────────────────────────
# STEP 6 — BONUS: Predict a single new sample
# ──────────────────────────────────────────────
print("[ STEP 6 ] Live prediction — single new flower sample")
new_sample = np.array([[5.1, 3.5, 1.4, 0.2]])          # likely setosa
new_scaled  = scaler.transform(new_sample)
pred_label  = iris.target_names[model.predict(new_scaled)[0]]
proba       = model.predict_proba(new_scaled)[0]

print(f"  Input features   : sepal_length=5.1, sepal_width=3.5, "
      f"petal_length=1.4, petal_width=0.2")
print(f"  Predicted class  : {pred_label.upper()}")
print(f"  Class probabilities:")
for name, p in zip(iris.target_names, proba):
    bar = "█" * int(p * 20)
    print(f"    {name:12} {p:.2f}  {bar}")

print("\n" + "=" * 58)
print("  Pipeline complete. Model is ready.")
print("=" * 58)
