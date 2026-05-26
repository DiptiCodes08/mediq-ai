"""
generate_confusion_matrix.py
────────────────────────────
Generates a confusion matrix, classification report, and accuracy metrics
for the MediQ AI Symptom Checker model.

Run from the ai-symptom-checker/ folder:
    python generate_confusion_matrix.py

Outputs:
    confusion_matrix.png        — full heatmap (41×41)
    confusion_matrix_report.txt — classification report (precision, recall, F1)
    feature_importance.png      — top 20 most important symptoms

Does NOT modify train_model.py, app.py, or any existing file.
"""

import pandas as pd
import numpy as np
import joblib
import os
import sys

# ── Check dependencies ────────────────────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")          # non-interactive backend (no display needed)
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    import seaborn as sns
    from sklearn.metrics import (
        confusion_matrix,
        classification_report,
        accuracy_score,
        ConfusionMatrixDisplay,
    )
except ImportError as e:
    print(f"\n[ERROR] Missing dependency: {e}")
    print("Install with:  pip install matplotlib seaborn scikit-learn pandas")
    sys.exit(1)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Load model and test data ──────────────────────────────────────────────────
print("Loading model and test data...")

model_path = os.path.join(BASE_DIR, "symptom_model.pkl")
test_path  = os.path.join(BASE_DIR, "Testing.csv")

if not os.path.exists(model_path):
    print(f"[ERROR] Model not found at {model_path}")
    print("   Run train_model.py first to generate symptom_model.pkl")
    sys.exit(1)

if not os.path.exists(test_path):
    print(f"[ERROR] Testing.csv not found at {test_path}")
    sys.exit(1)

model = joblib.load(model_path)
test_df = pd.read_csv(test_path)
test_df.drop(columns=["Unnamed: 133"], inplace=True, errors="ignore")

X_test = test_df.drop("prognosis", axis=1)
y_test = test_df["prognosis"]

# Align columns to model's expected features
X_test = X_test.reindex(columns=model.feature_names_in_, fill_value=0)

# ── Predictions ───────────────────────────────────────────────────────────────
print("Running predictions on test set...")
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n[OK] Accuracy on test set: {accuracy * 100:.2f}%")

# ── Classification Report ─────────────────────────────────────────────────────
report = classification_report(y_test, y_pred)
print("\nClassification Report:")
print(report)

report_path = os.path.join(BASE_DIR, "confusion_matrix_report.txt")
with open(report_path, "w") as f:
    f.write(f"MediQ AI Symptom Checker — Model Evaluation Report\n")
    f.write(f"{'='*55}\n\n")
    f.write(f"Test Set Accuracy: {accuracy * 100:.2f}%\n\n")
    f.write("Classification Report (Precision / Recall / F1-Score):\n")
    f.write("-" * 55 + "\n")
    f.write(report)
print(f"[TXT] Report saved to: confusion_matrix_report.txt")

# ── Confusion Matrix Heatmap ──────────────────────────────────────────────────
print("\nGenerating confusion matrix heatmap...")

labels = sorted(model.classes_)
cm = confusion_matrix(y_test, y_pred, labels=labels)

# Shorten long disease names for readability
def shorten(name, max_len=22):
    return name if len(name) <= max_len else name[:max_len - 1] + "…"

short_labels = [shorten(l) for l in labels]

fig, ax = plt.subplots(figsize=(22, 18))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=short_labels,
    yticklabels=short_labels,
    linewidths=0.4,
    linecolor="gray",
    cbar_kws={"shrink": 0.6},
    ax=ax,
)

ax.set_title(
    f"MediQ AI Symptom Checker — Confusion Matrix\n"
    f"Test Accuracy: {accuracy * 100:.2f}%  |  {len(y_test)} test samples  |  {len(labels)} diseases",
    fontsize=14,
    fontweight="bold",
    pad=16,
)
ax.set_xlabel("Predicted Disease", fontsize=11, labelpad=10)
ax.set_ylabel("Actual Disease", fontsize=11, labelpad=10)
ax.tick_params(axis="x", rotation=45, labelsize=7.5)
ax.tick_params(axis="y", rotation=0,  labelsize=7.5)

plt.tight_layout()
cm_path = os.path.join(BASE_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"[IMG]  Confusion matrix saved to: confusion_matrix.png")

# ── Per-class accuracy bar chart ──────────────────────────────────────────────
print("Generating per-class accuracy chart...")

per_class_correct = cm.diagonal()
per_class_total   = cm.sum(axis=1)
per_class_acc     = np.where(per_class_total > 0, per_class_correct / per_class_total * 100, 0)

sorted_idx = np.argsort(per_class_acc)
sorted_labels = [short_labels[i] for i in sorted_idx]
sorted_acc    = per_class_acc[sorted_idx]

colors = ["#d32f2f" if a < 80 else "#f57c00" if a < 95 else "#388e3c" for a in sorted_acc]

fig2, ax2 = plt.subplots(figsize=(10, 14))
bars = ax2.barh(sorted_labels, sorted_acc, color=colors, edgecolor="white", height=0.7)

for bar, val in zip(bars, sorted_acc):
    ax2.text(
        min(val + 0.5, 101), bar.get_y() + bar.get_height() / 2,
        f"{val:.0f}%", va="center", ha="left", fontsize=8, color="#333"
    )

ax2.set_xlim(0, 108)
ax2.set_xlabel("Accuracy (%)", fontsize=11)
ax2.set_title(
    "Per-Disease Classification Accuracy\n"
    "Green >= 95%   Orange 80-94%   Red < 80%",
    fontsize=13, fontweight="bold", pad=12
)
ax2.axvline(x=95, color="#388e3c", linestyle="--", linewidth=1, alpha=0.5, label="95% threshold")
ax2.axvline(x=80, color="#f57c00", linestyle="--", linewidth=1, alpha=0.5, label="80% threshold")
ax2.legend(fontsize=9, loc="lower right")
ax2.tick_params(axis="y", labelsize=8.5)
ax2.grid(axis="x", alpha=0.3)

plt.tight_layout()
acc_path = os.path.join(BASE_DIR, "per_class_accuracy.png")
plt.savefig(acc_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"[IMG]  Per-class accuracy chart saved to: per_class_accuracy.png")

# ── Feature Importance (Top 20 Symptoms) ─────────────────────────────────────
print("Generating feature importance chart...")

importances = model.feature_importances_
feature_names = model.feature_names_in_

top_n = 20
top_idx = np.argsort(importances)[::-1][:top_n]
top_names = [feature_names[i].replace("_", " ").title() for i in top_idx]
top_vals  = importances[top_idx]

fig3, ax3 = plt.subplots(figsize=(10, 8))
palette = sns.color_palette("Blues_r", top_n)
bars3 = ax3.barh(top_names[::-1], top_vals[::-1], color=palette[::-1], edgecolor="white")

for bar, val in zip(bars3, top_vals[::-1]):
    ax3.text(
        val + 0.0002, bar.get_y() + bar.get_height() / 2,
        f"{val:.4f}", va="center", ha="left", fontsize=8
    )

ax3.set_xlabel("Feature Importance (Mean Decrease in Impurity)", fontsize=10)
ax3.set_title(
    f"Top {top_n} Most Important Symptoms\n(Random Forest Feature Importance)",
    fontsize=13, fontweight="bold", pad=12
)
ax3.tick_params(axis="y", labelsize=9)
ax3.grid(axis="x", alpha=0.3)

plt.tight_layout()
fi_path = os.path.join(BASE_DIR, "feature_importance.png")
plt.savefig(fi_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"[IMG]  Feature importance chart saved to: feature_importance.png")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("[OK] All outputs generated successfully:")
print("   [OK] confusion_matrix.png        - 41x41 heatmap")
print(f"   [OK] per_class_accuracy.png      - per-disease accuracy bars")
print(f"   [OK] feature_importance.png      - top 20 symptoms")
print(f"   [OK] confusion_matrix_report.txt - full classification report")
print(f"\n   Model accuracy: {accuracy * 100:.2f}%")
print(f"   Test samples:   {len(y_test)}")
print(f"   Diseases:       {len(labels)}")
print("="*55)
