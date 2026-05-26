import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

print("Loading datasets...")
train = pd.read_csv("Training.csv")
test  = pd.read_csv("Testing.csv")

# Drop junk unnamed column if present
train.drop(columns=["Unnamed: 133"], inplace=True, errors="ignore")
test.drop(columns=["Unnamed: 133"],  inplace=True, errors="ignore")

print(f"Training rows: {len(train)}, Testing rows: {len(test)}")
print(f"Symptoms (features): {len(train.columns) - 1}")
print(f"Diseases: {train['prognosis'].nunique()}")
print(f"Disease list: {sorted(train['prognosis'].unique())}")

# Split into features (X) and labels (y)
X_train = train.drop("prognosis", axis=1)
y_train = train["prognosis"]

X_test = test.drop("prognosis", axis=1)
y_test = test["prognosis"]

# Train the model on Training.csv only
print("\nTraining RandomForest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate accuracy on Testing.csv (data model has never seen)
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"\nAccuracy on test data: {accuracy * 100:.2f}%")
print("\nDetailed report:")
print(classification_report(y_test, predictions))

# Save the trained model
joblib.dump(model, "symptom_model.pkl")

# IMPORTANT: Save feature names (symptom order)
joblib.dump(X_train.columns.tolist(), "feature_names.pkl")

print("\n Model saved as symptom_model.pkl")
print(" Feature names saved as feature_names.pkl")

print(f"   Features: {len(model.feature_names_in_)}")
print(f"   Diseases: {len(model.classes_)}")
print(f"   Feature names: {list(model.feature_names_in_)}")

