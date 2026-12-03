import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import hstack, csr_matrix, load_npz
from pathlib import Path


# ==========================================
# PROJECT PATH
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"
ENCODER_PATH = BASE_DIR / "models" / "encoder.pkl"
FEATURE_COLUMNS_PATH = BASE_DIR / "models" / "feature_columns.pkl"


# ==========================================
# LOAD MODEL
# ==========================================

model = joblib.load(MODEL_PATH)

encoder = joblib.load(ENCODER_PATH)

feature_columns = joblib.load(FEATURE_COLUMNS_PATH)


# ==========================================
# FEATURE LISTS
# ==========================================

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


categorical_columns = [
    "local_authority_ons_district",
    "local_authority_highway",
    "local_authority_highway_current",
    "lsoa_of_accident_location",
    "time_period"
]


# ==========================================
# SHAP EXPLAINER
# ==========================================

explainer = shap.TreeExplainer(model)


def explain_prediction(data):

    # Convert input dictionary to DataFrame
    df = pd.DataFrame([data])

    # Make sure columns are in correct order
    df = df[numerical_columns + categorical_columns]

    # Numerical data
    X_num = df[numerical_columns].astype("float64")

    # Categorical data
    X_cat = df[categorical_columns].astype(str)

    # Encode categorical features
    X_cat_encoded = encoder.transform(X_cat)

    # Combine numerical + categorical
    X_processed = hstack([
        csr_matrix(X_num.values),
        X_cat_encoded
    ]).tocsr()

    # Convert to dense for SHAP
    X_dense = X_processed.toarray().astype("float32")

    # Calculate SHAP values
    shap_values = explainer.shap_values(X_dense)

    # Get prediction
    prediction = model.predict(X_processed)[0]

    # ======================================
    # HANDLE SHAP OUTPUT
    # ======================================

    if isinstance(shap_values, list):

        class_index = int(prediction)

        values = shap_values[class_index][0]

    else:

        values = shap_values[0, :, int(prediction)]


    # ======================================
    # FEATURE IMPORTANCE
    # ======================================

    importance = abs(values)

    top_indices = importance.argsort()[::-1][:10]

    explanations = []

    for index in top_indices:

        explanations.append({
            "feature": feature_columns[index],
            "shap_value": float(values[index]),
            "importance": float(importance[index])
        })
    return {
        "prediction": int(prediction + 1),
        "top_features": explanations
    }
def create_shap_summary_plot():

    print("\nCreating SHAP Summary Plot...")

    # Load test data
    X_test = load_npz(
        BASE_DIR / "data" / "processed" / "X_test.npz"
    )

    # Use first 100 test samples
    X_shap = X_test[:100]

    # Convert sparse matrix to dense
    X_dense = X_shap.toarray().astype("float32")

    print("SHAP input shape:", X_dense.shape)

    # Calculate SHAP values
    shap_values = explainer.shap_values(X_dense)

    # Handle SHAP output format
    if isinstance(shap_values, list):
        values = shap_values[0]
    else:
        values = shap_values

    # Create output folder
    output_dir = BASE_DIR / "reports" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create summary plot
    plt.figure()

    shap.summary_plot(
        values,
        X_dense,
        feature_names=feature_columns,
        show=False
    )

    plt.tight_layout()

    output_path = output_dir / "shap_summary.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"SHAP Summary Plot saved to: {output_path}")
if __name__ == "__main__":

    print("Starting SHAP Explainability...")

    data = {
        "location_easting_osgr": 530000,
        "location_northing_osgr": 180000,
        "longitude": -0.1,
        "latitude": 51.5,
        "police_force": 1,
        "number_of_vehicles": 2,
        "number_of_casualties": 1,
        "day_of_week": 3,
        "local_authority_district": 1,
        "first_road_class": 3,
        "first_road_number": 100,
        "road_type": 6,
        "speed_limit": 30,
        "junction_detail_historic": 0,
        "junction_detail": 0,
        "junction_control": 0,
        "second_road_class": 6,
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
        "month": 8,
        "day": 18,
        "is_weekend": 0,
        "hour": 10,
        "local_authority_ons_district": "E06000001",
        "local_authority_highway": "A",
        "local_authority_highway_current": "A",
        "lsoa_of_accident_location": "E01000001",
        "time_period": "Morning"
    }
    create_shap_summary_plot()

    result = explain_prediction(data)

    print("\nPrediction:", result["prediction"])

    print("\nTop Important Features:")

    for i, feature in enumerate(result["top_features"], start=1):
        print(
            f"{i}. {feature['feature']} "
            f"| SHAP: {feature['shap_value']:.4f}"
        )

    
    
            

        