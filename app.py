from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# ==========================================
# LOAD TRAINED MACHINE LEARNING MODEL
# ==========================================
# NOTE: The model was saved in Colab with joblib.dump(), not pickle.dump().
# It MUST be loaded with joblib.load() - using pickle.load() on a
# joblib-saved file causes "STACK_GLOBAL requires str" errors.

try:
    model = joblib.load("student_health_model.pkl")
    print("Model loaded successfully!")
    print("Expected feature columns:", list(model.feature_names_in_))

except Exception as e:
    print("Error loading model:", e)
    model = None


# ==========================================
# EXACT COLUMN ORDER THE MODEL WAS TRAINED ON
# ==========================================
# Taken directly from model.feature_names_in_.
# The model was trained on one-hot encoded columns (pandas get_dummies
# with dummy_na=True), plus a leftover "id" column that was accidentally
# left in the training data. We must recreate the exact same columns,
# in the exact same order, or predict() will raise a ValueError.

EXPECTED_COLUMNS = [
    "id",
    "sleep_duration",
    "heart_rate",
    "bmi",
    "calorie_expenditure",
    "step_count",
    "exercise_duration",
    "water_intake",
    "diet_type_balanced",
    "diet_type_non-veg",
    "diet_type_veg",
    "diet_type_nan",
    "stress_level_high",
    "stress_level_low",
    "stress_level_medium",
    "stress_level_nan",
    "sleep_quality_average",
    "sleep_quality_good",
    "sleep_quality_poor",
    "sleep_quality_nan",
    "physical_activity_level_active",
    "physical_activity_level_moderate",
    "physical_activity_level_sedentary",
    "physical_activity_level_nan",
    "smoking_alcohol_no",
    "smoking_alcohol_occasional",
    "smoking_alcohol_yes",
    "smoking_alcohol_nan",
    "gender_female",
    "gender_male",
    "gender_other",
    "gender_nan",
]

# Confirmed from training data value_counts() + LabelEncoder's default
# alphabetical ordering: ['at-risk', 'fit', 'unhealthy'] -> [0, 1, 2]
CLASS_LABELS = {
    0: "At-Risk",
    1: "Fit",
    2: "Unhealthy",
}


def build_input_row(form):
    """
    Build a single-row DataFrame that exactly matches the one-hot
    encoded column structure the model was trained on.
    """

    # start every column at 0
    row = {col: 0 for col in EXPECTED_COLUMNS}

    # numeric fields go in directly
    row["id"] = 0  # placeholder - not a real predictive feature
    row["sleep_duration"] = float(form["sleep_duration"])
    row["heart_rate"] = float(form["heart_rate"])
    row["bmi"] = float(form["bmi"])
    row["calorie_expenditure"] = float(form["calorie_expenditure"])
    row["step_count"] = float(form["step_count"])
    row["exercise_duration"] = float(form["exercise_duration"])
    row["water_intake"] = float(form["water_intake"])

    # categorical fields -> flip the matching one-hot column to 1
    diet_col = f"diet_type_{form['diet_type']}"
    if diet_col in row:
        row[diet_col] = 1

    stress_col = f"stress_level_{form['stress_level']}"
    if stress_col in row:
        row[stress_col] = 1

    sleep_q_col = f"sleep_quality_{form['sleep_quality']}"
    if sleep_q_col in row:
        row[sleep_q_col] = 1

    activity_col = f"physical_activity_level_{form['physical_activity_level']}"
    if activity_col in row:
        row[activity_col] = 1

    smoking_col = f"smoking_alcohol_{form['smoking_alcohol']}"
    if smoking_col in row:
        row[smoking_col] = 1

    gender_col = f"gender_{form['gender']}"
    if gender_col in row:
        row[gender_col] = 1

    # build DataFrame with columns in the EXACT order the model expects
    input_df = pd.DataFrame([row])[EXPECTED_COLUMNS]
    return input_df


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():
    return render_template("index.html")


# ==========================================
# PREDICTION
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        if model is None:
            return render_template(
                "index.html",
                error="Model could not be loaded."
            )

        input_data = build_input_row(request.form)

        print("\nInput data sent to model:")
        print(input_data)

        prediction_raw = model.predict(input_data)[0]
        prediction = CLASS_LABELS.get(prediction_raw, str(prediction_raw))

        print("Raw prediction:", prediction_raw, "-> Label:", prediction)

        return render_template(
            "index.html",
            prediction=prediction
        )

    except Exception as e:

        print("Prediction error:", e)

        return render_template(
            "index.html",
            error=f"Prediction error: {str(e)}"
        )


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":
    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )
