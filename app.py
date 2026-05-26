from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type,Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    return response

# ── Load model and extract feature names directly from it ────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "symptom_model.pkl")
model = joblib.load(MODEL_PATH)
FEATURE_SYMPTOMS = list(model.feature_names_in_)  # exact 377 features from model
print(f"✅ Model loaded. Features: {len(FEATURE_SYMPTOMS)}, Classes: {len(model.classes_)}")

# ── Disease → specialist mapping ─────────────────────────────────────────────
DISEASE_SPECIALIST = {
    "Fungal infection": "Dermatologist",
    "Allergy": "Allergist / Immunologist",
    "GERD": "Gastroenterologist",
    "Chronic cholestasis": "Gastroenterologist",
    "Drug Reaction": "Dermatologist",
    "Peptic ulcer disease": "Gastroenterologist",
    "AIDS": "Infectious Disease Specialist",
    "Diabetes": "Endocrinologist",
    "Gastroenteritis": "Gastroenterologist",
    "Bronchial Asthma": "Pulmonologist",
    "Hypertension ": "Cardiologist",
    "Migraine": "Neurologist",
    "Cervical spondylosis": "Orthopedic Surgeon",
    "Paralysis (brain hemorrhage)": "Neurologist",
    "Jaundice": "Hepatologist",
    "Malaria": "Infectious Disease Specialist",
    "Chicken pox": "General Physician",
    "Dengue": "Infectious Disease Specialist",
    "Typhoid": "Infectious Disease Specialist",
    "hepatitis A": "Hepatologist",
    "Hepatitis B": "Hepatologist",
    "Hepatitis C": "Hepatologist",
    "Hepatitis D": "Hepatologist",
    "Hepatitis E": "Hepatologist",
    "Alcoholic hepatitis": "Hepatologist",
    "Tuberculosis": "Pulmonologist",
    "Common Cold": "General Physician",
    "Pneumonia": "Pulmonologist",
    "Dimorphic hemmorhoids(piles)": "Proctologist",
    "Heart attack": "Cardiologist",
    "Varicose veins": "Vascular Surgeon",
    "Hypothyroidism": "Endocrinologist",
    "Hyperthyroidism": "Endocrinologist",
    "Hypoglycemia": "Endocrinologist",
    "Osteoarthritis": "Orthopedic Surgeon",
    "Arthritis": "Rheumatologist",
    "(vertigo) Paroymsal  Positional Vertigo": "ENT Specialist",
    "Acne": "Dermatologist",
    "Urinary tract infection": "Urologist",
    "Psoriasis": "Dermatologist",
    "Impetigo": "Dermatologist",
}

# ── Disease descriptions & precautions ───────────────────────────────────────
DISEASE_INFO = {
    "Fungal infection": {
        "description": "A skin infection caused by fungi causing itching, rash, and skin irritation.",
        "precautions": ["Keep skin clean and dry", "Use antifungal cream", "Wear breathable clothing", "Avoid sharing personal items"],
        "severity": "mild"
    },
    "Allergy": {
        "description": "An immune system reaction to a foreign substance causing sneezing, rash, or breathing difficulty.",
        "precautions": ["Identify and avoid allergens", "Take antihistamines", "Carry epinephrine if severe", "Consult an allergist"],
        "severity": "mild"
    },
    "GERD": {
        "description": "Stomach acid flows back into the esophagus causing heartburn and indigestion.",
        "precautions": ["Avoid spicy and fatty foods", "Eat smaller meals", "Don't lie down after eating", "Take antacids as needed"],
        "severity": "moderate"
    },
    "Chronic cholestasis": {
        "description": "Reduced bile flow from the liver causing jaundice, itching, and digestive issues.",
        "precautions": ["Avoid alcohol", "Follow a low-fat diet", "Take prescribed medication", "Regular liver checkups"],
        "severity": "high"
    },
    "Drug Reaction": {
        "description": "An adverse reaction to a medication causing skin rash, itching, or other symptoms.",
        "precautions": ["Stop the suspected medication", "Consult your doctor immediately", "Carry a list of drug allergies", "Seek emergency care if severe"],
        "severity": "moderate"
    },
    "Peptic ulcer disease": {
        "description": "Sores in the stomach lining or small intestine causing burning stomach pain.",
        "precautions": ["Avoid NSAIDs and aspirin", "Quit smoking", "Reduce alcohol intake", "Take prescribed antibiotics or antacids"],
        "severity": "moderate"
    },
    "AIDS": {
        "description": "Advanced stage of HIV infection that severely damages the immune system.",
        "precautions": ["Take antiretroviral therapy consistently", "Practice safe sex", "Avoid sharing needles", "Regular CD4 count monitoring"],
        "severity": "critical"
    },
    "Diabetes": {
        "description": "A metabolic disease causing high blood sugar due to insufficient insulin production or resistance.",
        "precautions": ["Monitor blood sugar regularly", "Follow a healthy diet", "Exercise daily", "Take prescribed medication"],
        "severity": "moderate"
    },
    "Gastroenteritis": {
        "description": "Inflammation of the stomach and intestines causing vomiting, diarrhea, and stomach cramps.",
        "precautions": ["Stay hydrated with ORS", "Eat bland foods", "Wash hands frequently", "Rest well"],
        "severity": "moderate"
    },
    "Bronchial Asthma": {
        "description": "A chronic lung condition causing airway inflammation and breathing difficulty.",
        "precautions": ["Carry your inhaler at all times", "Avoid triggers like dust and smoke", "Monitor peak flow", "Follow treatment plan"],
        "severity": "moderate"
    },
    "Hypertension ": {
        "description": "Persistently elevated blood pressure that can lead to heart disease and stroke.",
        "precautions": ["Reduce salt intake", "Exercise regularly", "Avoid stress", "Take prescribed medication"],
        "severity": "moderate"
    },
    "Migraine": {
        "description": "A neurological condition causing intense throbbing headaches with nausea and light sensitivity.",
        "precautions": ["Avoid triggers like bright light and stress", "Rest in a dark room", "Stay hydrated", "Take prescribed medication"],
        "severity": "moderate"
    },
    "Cervical spondylosis": {
        "description": "Age-related wear of spinal disks in the neck causing neck pain and stiffness.",
        "precautions": ["Do neck exercises", "Use ergonomic furniture", "Apply heat or cold packs", "Take prescribed pain relief"],
        "severity": "moderate"
    },
    "Paralysis (brain hemorrhage)": {
        "description": "Loss of muscle function due to bleeding in the brain requiring emergency treatment.",
        "precautions": ["Call emergency services immediately", "Control blood pressure", "Physiotherapy after stabilization", "Regular neurological monitoring"],
        "severity": "critical"
    },
    "Jaundice": {
        "description": "Yellowing of skin and eyes due to excess bilirubin, often indicating liver problems.",
        "precautions": ["Avoid alcohol", "Eat light meals", "Stay hydrated", "Consult a doctor immediately"],
        "severity": "high"
    },
    "Malaria": {
        "description": "A parasitic infection spread by mosquitoes causing recurring fever, chills, and flu-like symptoms.",
        "precautions": ["Take antimalarial medication", "Use mosquito nets", "Avoid stagnant water areas", "Consult a doctor immediately"],
        "severity": "high"
    },
    "Chicken pox": {
        "description": "A highly contagious viral infection causing an itchy blister-like rash all over the body.",
        "precautions": ["Isolate from others", "Avoid scratching blisters", "Take antihistamines for itching", "Rest well"],
        "severity": "moderate"
    },
    "Dengue": {
        "description": "A mosquito-borne viral disease causing high fever, severe headache, and joint pain.",
        "precautions": ["Use mosquito repellent", "Wear full-sleeve clothing", "Stay hydrated", "Seek immediate medical care"],
        "severity": "high"
    },
    "Typhoid": {
        "description": "A bacterial infection causing prolonged fever, weakness, and abdominal pain.",
        "precautions": ["Drink clean water only", "Eat properly cooked food", "Wash hands frequently", "Get vaccinated"],
        "severity": "high"
    },
    "hepatitis A": {
        "description": "A viral liver infection spread through contaminated food or water causing jaundice and fatigue.",
        "precautions": ["Get vaccinated", "Drink clean water", "Wash hands before eating", "Avoid raw or undercooked food"],
        "severity": "moderate"
    },
    "Hepatitis B": {
        "description": "A viral liver infection spread through blood or bodily fluids that can become chronic.",
        "precautions": ["Get vaccinated", "Practice safe sex", "Avoid sharing needles", "Regular liver monitoring"],
        "severity": "high"
    },
    "Hepatitis C": {
        "description": "A viral liver infection spread through blood contact that can lead to chronic liver disease.",
        "precautions": ["Avoid sharing needles", "Practice safe sex", "Take prescribed antiviral medication", "Regular liver checkups"],
        "severity": "high"
    },
    "Hepatitis D": {
        "description": "A liver infection that only occurs alongside Hepatitis B, making it more severe.",
        "precautions": ["Get Hepatitis B vaccine", "Avoid sharing needles", "Practice safe sex", "Regular liver monitoring"],
        "severity": "high"
    },
    "Hepatitis E": {
        "description": "A liver infection spread through contaminated water, usually self-limiting.",
        "precautions": ["Drink clean water", "Wash hands frequently", "Avoid raw food", "Rest and stay hydrated"],
        "severity": "moderate"
    },
    "Alcoholic hepatitis": {
        "description": "Liver inflammation caused by excessive alcohol consumption.",
        "precautions": ["Stop drinking alcohol completely", "Follow a nutritious diet", "Take prescribed medication", "Regular liver function tests"],
        "severity": "high"
    },
    "Tuberculosis": {
        "description": "A serious bacterial infection primarily affecting the lungs causing persistent cough and weight loss.",
        "precautions": ["Complete full antibiotic course", "Cover mouth when coughing", "Avoid crowded places", "Regular follow-up"],
        "severity": "high"
    },
    "Common Cold": {
        "description": "A viral infection of the upper respiratory tract causing runny nose, sore throat, and mild fever.",
        "precautions": ["Rest well", "Stay hydrated", "Avoid contact with others", "Take OTC cold medicine if needed"],
        "severity": "mild"
    },
    "Pneumonia": {
        "description": "An infection that inflames the air sacs in the lungs causing cough, fever, and difficulty breathing.",
        "precautions": ["Rest and stay warm", "Take prescribed antibiotics", "Stay hydrated", "Seek immediate medical care"],
        "severity": "high"
    },
    "Dimorphic hemmorhoids(piles)": {
        "description": "Swollen veins in the rectum or anus causing pain, bleeding, and discomfort.",
        "precautions": ["Eat high-fiber diet", "Drink plenty of water", "Avoid straining during bowel movements", "Use prescribed creams"],
        "severity": "moderate"
    },
    "Heart attack": {
        "description": "A medical emergency where blood flow to the heart is blocked causing chest pain and shortness of breath.",
        "precautions": ["Call emergency services immediately", "Chew aspirin if available", "Rest and stay calm", "Do not drive yourself"],
        "severity": "critical"
    },
    "Varicose veins": {
        "description": "Enlarged, twisted veins usually in the legs causing aching pain and swelling.",
        "precautions": ["Elevate legs when resting", "Exercise regularly", "Wear compression stockings", "Avoid prolonged standing"],
        "severity": "mild"
    },
    "Hypothyroidism": {
        "description": "An underactive thyroid gland causing fatigue, weight gain, and cold sensitivity.",
        "precautions": ["Take prescribed thyroid medication", "Regular blood tests", "Eat iodine-rich foods", "Exercise regularly"],
        "severity": "moderate"
    },
    "Hyperthyroidism": {
        "description": "An overactive thyroid gland causing weight loss, rapid heartbeat, and anxiety.",
        "precautions": ["Take prescribed medication", "Avoid iodine-rich foods", "Regular thyroid monitoring", "Manage stress"],
        "severity": "moderate"
    },
    "Hypoglycemia": {
        "description": "Low blood sugar causing shakiness, sweating, confusion, and in severe cases, loss of consciousness.",
        "precautions": ["Eat regular meals", "Carry fast-acting sugar (glucose tablets)", "Monitor blood sugar", "Consult an endocrinologist"],
        "severity": "high"
    },
    "Osteoarthritis": {
        "description": "Degeneration of joint cartilage causing pain, stiffness, and reduced mobility.",
        "precautions": ["Exercise gently", "Maintain healthy weight", "Use hot/cold therapy", "Take prescribed pain relief"],
        "severity": "moderate"
    },
    "Arthritis": {
        "description": "Inflammation of joints causing pain, swelling, and stiffness.",
        "precautions": ["Exercise regularly", "Maintain healthy weight", "Take prescribed anti-inflammatory medication", "Physical therapy"],
        "severity": "moderate"
    },
    "(vertigo) Paroymsal  Positional Vertigo": {
        "description": "A condition causing brief episodes of dizziness triggered by head position changes.",
        "precautions": ["Perform Epley maneuver exercises", "Move head slowly", "Avoid sudden position changes", "Consult an ENT specialist"],
        "severity": "mild"
    },
    "Acne": {
        "description": "A skin condition causing pimples, blackheads, and whiteheads due to clogged pores.",
        "precautions": ["Wash face twice daily", "Avoid touching face", "Use non-comedogenic products", "Consult a dermatologist"],
        "severity": "mild"
    },
    "Urinary tract infection": {
        "description": "A bacterial infection in the urinary system causing burning urination and frequent urge to urinate.",
        "precautions": ["Drink plenty of water", "Urinate frequently", "Maintain hygiene", "Take prescribed antibiotics"],
        "severity": "moderate"
    },
    "Psoriasis": {
        "description": "A chronic skin disease causing red, scaly patches due to rapid skin cell buildup.",
        "precautions": ["Moisturize regularly", "Avoid triggers", "Use prescribed topical treatments", "Manage stress"],
        "severity": "moderate"
    },
    "Impetigo": {
        "description": "A highly contagious bacterial skin infection causing red sores that rupture and form a crust.",
        "precautions": ["Keep sores clean and covered", "Take prescribed antibiotics", "Avoid touching sores", "Wash hands frequently"],
        "severity": "mild"
    },
}

DEFAULT_INFO = {
    "description": "A medical condition identified based on your reported symptoms. Please consult a qualified doctor for proper diagnosis and treatment.",
    "precautions": ["Consult a doctor promptly", "Rest and stay hydrated", "Monitor your symptoms", "Avoid self-medication"],
    "severity": "moderate"
}


@app.route("/symptoms", methods=["GET"])
def get_symptoms():
    """Return all 377 feature symptom names the model was trained on."""
    return jsonify({"symptoms": FEATURE_SYMPTOMS, "total": len(FEATURE_SYMPTOMS)})


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Accepts: { "symptom_names": ["cough", "fever", ...] }
         or: { "symptoms": [1, 0, 1, ...] }  (must be length 377)
    Returns: { disease, specialist, description, precautions, severity, confidence }
    """
    data = request.get_json()
    if not data:
        return jsonify({"error": "Request body is missing or not valid JSON"}), 400

    if "symptom_names" in data:
        names = data["symptom_names"]
        if not isinstance(names, list):
            return jsonify({"error": "'symptom_names' must be a list of strings"}), 400
        # Build binary vector aligned to model's exact feature order
        vector = [1 if s in names else 0 for s in FEATURE_SYMPTOMS]

    elif "symptoms" in data:
        vector = data["symptoms"]
        if not isinstance(vector, list):
            return jsonify({"error": "'symptoms' must be a list"}), 400
        if len(vector) != len(FEATURE_SYMPTOMS):
            return jsonify({"error": f"Expected {len(FEATURE_SYMPTOMS)} values, got {len(vector)}"}), 400
        if not all(v in (0, 1) for v in vector):
            return jsonify({"error": "'symptoms' must only contain 0 or 1 values"}), 400
    else:
        return jsonify({"error": "'symptom_names' or 'symptoms' key is required"}), 400

    if sum(vector) == 0:
        return jsonify({"error": "Please select at least one symptom"}), 400

    arr = np.array(vector).reshape(1, -1)
    disease = str(model.predict(arr)[0])

    try:
        proba = model.predict_proba(arr)[0]
        confidence = round(float(max(proba)) * 100, 1)
    except Exception:
        confidence = None

    info = DISEASE_INFO.get(disease, DEFAULT_INFO)
    specialist = DISEASE_SPECIALIST.get(disease, "General Physician")

    return jsonify({
        "disease": disease,
        "specialist": specialist,
        "description": info["description"],
        "precautions": info["precautions"],
        "severity": info["severity"],
        "confidence": confidence
    }), 200


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": True, "features": len(FEATURE_SYMPTOMS)}), 200


@app.route("/retrain", methods=["POST"])
def retrain():
    """
    POST /retrain
    Body: { "corrected_cases": [ { symptoms: [...], correctDisease: "..." }, ... ] }
    Combines original Training.csv with corrected cases and retrains the model.
    """
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
    global model, FEATURE_SYMPTOMS

    data = request.get_json()
    if not data or "corrected_cases" not in data:
        return jsonify({"error": "corrected_cases array is required"}), 400

    corrected = data["corrected_cases"]
    if not corrected:
        return jsonify({"error": "No corrected cases provided"}), 400

    try:
        base_dir = os.path.dirname(__file__)
        train_path = os.path.join(base_dir, "Training.csv")
        train_df = pd.read_csv(train_path)
        train_df.drop(columns=["Unnamed: 133"], inplace=True, errors="ignore")

        feature_cols = [c for c in train_df.columns if c != "prognosis"]

        # Build rows from corrected cases
        new_rows = []
        for case in corrected:
            symptoms_list = case.get("symptoms", [])
            correct_disease = case.get("correctDisease") or case.get("correct_disease", "")
            if not correct_disease:
                continue
            row = {col: (1 if col in symptoms_list else 0) for col in feature_cols}
            row["prognosis"] = correct_disease
            new_rows.append(row)

        if not new_rows:
            return jsonify({"error": "No valid corrected cases to add"}), 400

        corrected_df = pd.DataFrame(new_rows)
        combined_df  = pd.concat([train_df, corrected_df], ignore_index=True)

        X = combined_df.drop("prognosis", axis=1)
        y = combined_df["prognosis"]

        print(f"Retraining with {len(combined_df)} rows ({len(train_df)} original + {len(new_rows)} corrected)...")
        new_model = RandomForestClassifier(n_estimators=100, random_state=42)
        new_model.fit(X, y)

        # Evaluate on test set
        test_path = os.path.join(base_dir, "Testing.csv")
        test_df = pd.read_csv(test_path)
        test_df.drop(columns=["Unnamed: 133"], inplace=True, errors="ignore")
        X_test = test_df.drop("prognosis", axis=1)
        y_test = test_df["prognosis"]
        accuracy = round(accuracy_score(y_test, new_model.predict(X_test)) * 100, 2)

        # Save and hot-swap
        model_path = os.path.join(base_dir, "symptom_model.pkl")
        joblib.dump(new_model, model_path)
        model = new_model
        FEATURE_SYMPTOMS = list(model.feature_names_in_)

        print(f"✅ Retrain complete. Accuracy: {accuracy}%")
        return jsonify({
            "message": "Model retrained successfully",
            "original_rows": len(train_df),
            "corrected_rows": len(new_rows),
            "total_rows": len(combined_df),
            "accuracy": accuracy,
        }), 200

    except Exception as e:
        print(f"Retrain error: {e}")
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5001)
