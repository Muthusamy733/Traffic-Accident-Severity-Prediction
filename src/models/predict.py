import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.sparse import hstack, csr_matrix


# =========================================================
# 1. PROJECT PATH
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[2]


# =========================================================
# 2. LOAD MODEL + ENCODER
# =========================================================

MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"
ENCODER_PATH = BASE_DIR / "models" / "encoder.pkl"
FEATURES_PATH = BASE_DIR / "models" / "feature_columns.pkl"

model = joblib.load(MODEL_PATH)
encoder = joblib.load(ENCODER_PATH)
feature_columns = joblib.load(FEATURES_PATH)

print("Model loaded successfully!")
print("Encoder loaded successfully!")
print("Feature columns loaded successfully!")
print("Expected features:", len(feature_columns))


# =========================================================
# 3. SAMPLE USER INPUT
# =========================================================

data = {
    "location_easting_osgr": 530000,
    "location_northing_osgr": 180000,
    "longitude": -0.125,
    "latitude": 51.500,

    "police_force": 1,

    "number_of_vehicles": 2,
    "number_of_casualties": 1,

    "day_of_week": 3,

    "local_authority_district": 1,

    "local_authority_ons_district": "E09000001",
    "local_authority_highway": "E09000001",
    "local_authority_highway_current": "E09000001",

    "first_road_class": 3,
    "first_road_number": 1,

    "road_type": 6,
    "speed_limit": 30,

    "junction_detail_historic": 0,
    "junction_detail": 1,
    "junction_control": 2,

    "second_road_class": 3,
    "second_road_number": 1,

    "pedestrian_crossing_human_control_historic": 0,
    "pedestrian_crossing_physical_facilities_historic": 0,
    "pedestrian_crossing": 0,

    "light_conditions": 1,
    "weather_conditions": 1,
    "road_surface_conditions": 1,

    "special_conditions_at_site": 0,

    "carriageway_hazards_historic": 0,
    "carriageway_hazards": 0,

    "urban_or_rural_area": 1,

    "did_police_officer_attend_scene_of_accident": 1,

    "trunk_road_flag": 2,

    "lsoa_of_accident_location": "E01000001",

    "month": 6,
    "day": 15,
    "is_weekend": 0,
    "hour": 14,

    "time_period": "Afternoon"
}


# =========================================================
# 4. CREATE DATAFRAME
# =========================================================

input_df = pd.DataFrame([data])

print("\nInput DataFrame created!")
print("Input shape:", input_df.shape)


# =========================================================
# 5. DEFINE COLUMNS
# =========================================================

categorical_columns = [
    "local_authority_ons_district",
    "local_authority_highway",
    "local_authority_highway_current",
    "lsoa_of_accident_location",
    "time_period"
]

numerical_columns = [
    "location_easting_osgr",
    "location_northing_osgr",
    "longitude",
    "latitude",
    "police_force",
    "number_of_vehicles",
    "number_of_casualties",
    "day_of_week",
    "local_authority_district",
    "first_road_class",
    "first_road_number",
    "road_type",
    "speed_limit",
    "junction_detail_historic",
    "junction_detail",
    "junction_control",
    "second_road_class",
    "second_road_number",
    "pedestrian_crossing_human_control_historic",
    "pedestrian_crossing_physical_facilities_historic",
    "pedestrian_crossing",
    "light_conditions",
    "weather_conditions",
    "road_surface_conditions",
    "special_conditions_at_site",
    "carriageway_hazards_historic",
    "carriageway_hazards",
    "urban_or_rural_area",
    "did_police_officer_attend_scene_of_accident",
    "trunk_road_flag",
    "month",
    "day",
    "hour",
    "is_weekend"
]


# =========================================================
# 6. CONVERT NUMERICAL DATA
# =========================================================

input_num = input_df[numerical_columns].astype("float64")


# =========================================================
# 7. ONE-HOT ENCODE CATEGORICAL DATA
# =========================================================

input_cat = encoder.transform(
    input_df[categorical_columns]
)

print("Categorical encoded shape:", input_cat.shape)


# =========================================================
# 8. COMBINE NUMERICAL + CATEGORICAL
# =========================================================

input_processed = hstack([
    csr_matrix(input_num.values),
    input_cat
]).tocsr()

print("Final processed shape:", input_processed.shape)


# =========================================================
# 9. CHECK FEATURE COUNT
# =========================================================

if input_processed.shape[1] != len(feature_columns):
    raise ValueError(
        f"Feature mismatch! "
        f"Expected {len(feature_columns)}, "
        f"but got {input_processed.shape[1]}"
    )

print("Feature count verified!")


# =========================================================
# 10. PREDICT
# =========================================================

prediction = model.predict(input_processed)

print("\nRaw model prediction:", prediction)


# Balanced XGBoost classes:
# 0 -> severity 1
# 1 -> severity 2
# 2 -> severity 3

severity = int(prediction[0]) + 1

print("\n===================================")
print("   TRAFFIC ACCIDENT PREDICTION")
print("===================================")
print("Predicted Severity:", severity)
print("===================================")
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from scipy.sparse import csr_matrix, hstack


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"
ENCODER_PATH = BASE_DIR / "models" / "encoder.pkl"
FEATURES_PATH = BASE_DIR / "models" / "feature_columns.pkl"


# ============================================================
# LOAD SAVED MODEL AND PREPROCESSING OBJECTS
# ============================================================

model = joblib.load(MODEL_PATH)
encoder = joblib.load(ENCODER_PATH)
feature_columns = joblib.load(FEATURES_PATH)


# ============================================================
# FEATURE DEFINITIONS
# ============================================================

categorical_columns = [
    "local_authority_ons_district",
    "local_authority_highway",
    "local_authority_highway_current",
    "lsoa_of_accident_location",
    "time_period"
]


# These are the numerical columns used during training.
numerical_columns = [
    "location_easting_osgr",
    "location_northing_osgr",
    "longitude",
    "latitude",
    "police_force",
    "number_of_vehicles",
    "number_of_casualties",
    "day_of_week",
    "local_authority_district",
    "first_road_class",
    "first_road_number",
    "road_type",
    "speed_limit",
    "junction_detail_historic",
    "junction_detail",
    "junction_control",
    "second_road_class",
    "second_road_number",
    "pedestrian_crossing_human_control_historic",
    "pedestrian_crossing_physical_facilities_historic",
    "pedestrian_crossing",
    "light_conditions",
    "weather_conditions",
    "road_surface_conditions",
    "special_conditions_at_site",
    "carriageway_hazards_historic",
    "carriageway_hazards",
    "urban_or_rural_area",
    "did_police_officer_attend_scene_of_accident",
    "trunk_road_flag",
    "month",
    "day",
    "is_weekend",
    "hour"
]


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_severity(data):
    """
    Predict traffic accident severity.

    Parameters
    ----------
    data : dict
        Accident information containing the 39 model input features.

    Returns
    -------
    int
        Predicted severity: 1, 2 or 3
    """

    # --------------------------------------------------------
    # Create DataFrame
    # --------------------------------------------------------

    df = pd.DataFrame([data])

    print("\nInput DataFrame created!")
    print("Input shape:", df.shape)


    # --------------------------------------------------------
    # Check required columns
    # --------------------------------------------------------

    required_columns = numerical_columns + categorical_columns

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing input columns: {missing_columns}"
        )


    # --------------------------------------------------------
    # Keep correct column order
    # --------------------------------------------------------

    df = df[required_columns]


    # --------------------------------------------------------
    # Numerical features
    # --------------------------------------------------------

    X_num = df[numerical_columns].copy()

    # Convert numerical values to float
    X_num = X_num.apply(pd.to_numeric, errors="coerce")

    # Check for invalid numerical values
    if X_num.isnull().any().any():
        invalid_columns = X_num.columns[
            X_num.isnull().any()
        ].tolist()

        raise ValueError(
            f"Invalid numerical values in: {invalid_columns}"
        )

    X_num = X_num.astype("float64")


    # --------------------------------------------------------
    # Categorical features
    # --------------------------------------------------------

    X_cat = df[categorical_columns].astype(str)

    X_cat_encoded = encoder.transform(X_cat)

    print(
        "Categorical encoded shape:",
        X_cat_encoded.shape
    )


    # --------------------------------------------------------
    # Convert numerical data to sparse matrix
    # --------------------------------------------------------

    X_num_sparse = csr_matrix(
        X_num.values,
        dtype=np.float64
    )


    # --------------------------------------------------------
    # Combine numerical + categorical features
    # --------------------------------------------------------

    X_processed = hstack(
        [
            X_num_sparse,
            X_cat_encoded
        ]
    ).tocsr()

    print(
        "Final processed shape:",
        X_processed.shape
    )


    # --------------------------------------------------------
    # Verify feature count
    # --------------------------------------------------------

    expected_features = len(feature_columns)

    if X_processed.shape[1] != expected_features:
        raise ValueError(
            f"Feature mismatch! "
            f"Expected {expected_features}, "
            f"but got {X_processed.shape[1]}"
        )

    print("Feature count verified!")


    # --------------------------------------------------------
    # Make prediction
    # --------------------------------------------------------

    prediction = model.predict(X_processed)

    print("\nRaw model prediction:", prediction)


    # --------------------------------------------------------
    # Convert XGBoost internal class
    #
    # Model classes:
    # 0 -> Severity 1
    # 1 -> Severity 2
    # 2 -> Severity 3
    # --------------------------------------------------------

    predicted_severity = int(prediction[0]) + 1

    return predicted_severity


# ============================================================
# TEST THE FILE DIRECTLY
# ============================================================

if __name__ == "__main__":

    print("===================================")
    print(" TRAFFIC ACCIDENT SEVERITY MODEL")
    print("===================================")

    print("\nModel loaded successfully!")
    print("Encoder loaded successfully!")
    print("Feature columns loaded successfully!")
    print(
        "Expected features:",
        len(feature_columns)
    )


    # --------------------------------------------------------
    # Sample accident input
    # --------------------------------------------------------

    sample_data = {

        "location_easting_osgr": 530000,
        "location_northing_osgr": 180000,

        "longitude": -0.1276,
        "latitude": 51.5074,

        "police_force": 1,

        "number_of_vehicles": 2,
        "number_of_casualties": 1,

        "day_of_week": 2,

        "first_road_class": 3,
        "first_road_number": 10,

        "road_type": 6,
        "speed_limit": 30,

        "junction_detail_historic": 0,
        "junction_detail": 1,
        "junction_control": 2,

        "second_road_class": 3,
        "second_road_number": 0,

        "pedestrian_crossing_human_control_historic": 0,
        "pedestrian_crossing_physical_facilities_historic": 0,
        "pedestrian_crossing": 0,

        "light_conditions": 1,
        "weather_conditions": 1,
        "road_surface_conditions": 1,

        "special_conditions_at_site": 0,

        "carriageway_hazards_historic": 0,
        "carriageway_hazards": 0,

        "urban_or_rural_area": 1,

        "did_police_officer_attend_scene_of_accident": 1,

        "trunk_road_flag": 0,

        "enhanced_severity_collision": 0,
        "collision_injury_based": 0,

        "collision_adjusted_severity_serious": 0,
        "collision_adjusted_severity_slight": 0,

        "month": 6,

        "local_authority_ons_district": "E09000001",
        "local_authority_highway": "E09000001",
        "local_authority_highway_current": "E09000001",

        "lsoa_of_accident_location": "E01000001",

        "time_period": "Afternoon"
    }


    # --------------------------------------------------------
    # Run prediction
    # --------------------------------------------------------

    result = predict_severity(sample_data)


    print("\n===================================")
    print("   TRAFFIC ACCIDENT PREDICTION")
    print("===================================")
    print("Predicted Severity:", result)
    print("===================================")