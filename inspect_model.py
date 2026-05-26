import joblib
import json

m = joblib.load("symptom_model.pkl")
print("Model type:", type(m))
print("n_features_in_:", m.n_features_in_)

fn = getattr(m, 'feature_names_in_', None)
if fn is not None:
    print("Has feature_names_in_: YES")
    print("First 20:", list(fn[:20]))
    print("All features:")
    print(json.dumps(list(fn), indent=2))
else:
    print("Has feature_names_in_: NO — model has no stored feature names")

# Check classes (disease labels)
classes = getattr(m, 'classes_', None)
if classes is not None:
    print("\nDisease classes:", list(classes))
