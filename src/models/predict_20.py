import pandas as pd
import joblib
from scipy.sparse import hstack, csr_matrix
from pathlib import Path


# ==========================================
# PROJECT PATH
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]


# ==========================================
# MODEL PATHS
# ==========================================

MODEL_DIR = BASE_DIR / "models" / "reduced20"

MODEL_PATH = MODEL_DIR / "balanced_xgboost_model_20.pkl"
ENCODER_PATH = MODEL_DIR / "encoder.pkl"
FEATURE_COLUMNS_PATH = MODEL_DIR / "feature_columns.pkl"


# ==========================================
# LOAD MODEL
# ==========================================

model = joblib.load(MODEL_PATH)

encoder = joblib.load(ENCODER_PATH)

feature_columns = joblib.load(
    FEATURE_COLUMNS_PATH
)


print("20-feature model loaded successfully!")
print("Expected processed features:", len(feature_columns))


# ==========================================
# 20 INPUT FEATURES
# ==========================================

NUMERICAL_COLUMNS = [
    "speed_limit",
    "number_of_vehicles",
    "number_of_casualties",
    "day_of_week",
    "month",
    "hour",
    "first_road_class",
    "junction_detail_historic",
    "pedestrian_crossing",
    "carriageway_hazards",
    "special_conditions_at_site",
    "did_police_officer_attend_scene_of_accident",
    "trunk_road_flag"
]


CATEGORICAL_COLUMNS = [
    "road_type",
    "junction_detail",
    "junction_control",
    "light_conditions",
    "weather_conditions",
    "road_surface_conditions",
    "urban_or_rural_area"
]


ALL_FEATURES = (
    NUMERICAL_COLUMNS +
    CATEGORICAL_COLUMNS
)


# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict_severity_20(data):

    # --------------------------------------
    # Create DataFrame
    # --------------------------------------

    df = pd.DataFrame([data])


    # --------------------------------------
    # Check Required Features
    # --------------------------------------

    missing_features = [
        feature
        for feature in ALL_FEATURES
        if feature not in df.columns
    ]

    if missing_features:

        raise ValueError(
            f"Missing features: {missing_features}"
        )


    # --------------------------------------
    # Arrange Columns
    # --------------------------------------

    df = df[ALL_FEATURES]


    # --------------------------------------
    # Numerical Data
    # --------------------------------------

    X_num = df[
        NUMERICAL_COLUMNS
    ].astype("float64")


    # --------------------------------------
    # Categorical Data
    # --------------------------------------

    X_cat = df[
        CATEGORICAL_COLUMNS
    ].astype(str)


    # --------------------------------------
    # One-Hot Encoding
    # --------------------------------------

    X_cat_encoded = encoder.transform(
        X_cat
    )


    print(
        "Categorical encoded shape:",
        X_cat_encoded.shape
    )


    # --------------------------------------
    # Combine Numerical + Categorical
    # --------------------------------------

    X_processed = hstack([
        csr_matrix(X_num.values),
        X_cat_encoded
    ]).tocsr()


    print(
        "Final processed shape:",
        X_processed.shape
    )


    # --------------------------------------
    # Feature Count Check
    # --------------------------------------

    if X_processed.shape[1] != len(
        feature_columns
    ):

        raise ValueError(
            "Feature count mismatch! "
            f"Expected {len(feature_columns)}, "
            f"got {X_processed.shape[1]}"
        )


    # --------------------------------------
    # Prediction
    # --------------------------------------

    prediction = model.predict(
        X_processed
    )


    # XGBoost labels:
    # 0 -> Fatal
    # 1 -> Serious
    # 2 -> Slight

    severity = int(prediction[0]) + 1


    return severity


# ==========================================
# TEST
# ==========================================

if __name__ == "__main__":

    print("\nTesting 20-feature prediction...\n")


    test_data = {

        "speed_limit": 30,

        "number_of_vehicles": 2,

        "number_of_casualties": 1,

        "day_of_week": 2,

        "month": 8,

        "hour": 18,

        "first_road_class": 3,

        "junction_detail_historic": 0,

        "pedestrian_crossing": 0,

        "carriageway_hazards": 0,

        "special_conditions_at_site": 0,

        "did_police_officer_attend_scene_of_accident": 1,

        "trunk_road_flag": 2,

        "road_type": "3",

        "junction_detail": "0",

        "junction_control": "2",

        "light_conditions": "1",

        "weather_conditions": "1",

        "road_surface_conditions": "1",

        "urban_or_rural_area": "1"
    }


    result = predict_severity_20(
        test_data
    )


    print("\n================================")
    print("20-FEATURE PREDICTION RESULT")
    print("================================")

    print(
        "Predicted Severity:",
        result
    )


    severity_names = {

        1: "Fatal",

        2: "Serious",

        3: "Slight"
    }


    print(
        "Severity Meaning:",
        severity_names[result]
    )