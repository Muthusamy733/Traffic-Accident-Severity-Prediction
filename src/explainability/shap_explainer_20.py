import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from scipy.sparse import hstack, csr_matrix, load_npz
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


print("20-feature SHAP model loaded successfully!")
print(
    "Expected processed features:",
    len(feature_columns)
)


# ==========================================
# FEATURE LISTS
# ==========================================

numerical_columns = [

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


categorical_columns = [

    "road_type",

    "junction_detail",

    "junction_control",

    "light_conditions",

    "weather_conditions",

    "road_surface_conditions",

    "urban_or_rural_area"
]


all_features = (
    numerical_columns +
    categorical_columns
)


# ==========================================
# SHAP EXPLAINER
# ==========================================

explainer = shap.TreeExplainer(model)


# ==========================================
# EXPLAIN ONE PREDICTION
# ==========================================

def explain_prediction_20(data):

    # --------------------------------------
    # Convert input to DataFrame
    # --------------------------------------

    df = pd.DataFrame([data])


    # --------------------------------------
    # Check missing features
    # --------------------------------------

    missing_features = [

        feature

        for feature in all_features

        if feature not in df.columns
    ]


    if missing_features:

        raise ValueError(
            f"Missing features: {missing_features}"
        )


    # --------------------------------------
    # Arrange columns
    # --------------------------------------

    df = df[all_features]


    # --------------------------------------
    # Numerical data
    # --------------------------------------

    X_num = df[
        numerical_columns
    ].astype("float64")


    # --------------------------------------
    # Categorical data
    # --------------------------------------

    X_cat = df[
        categorical_columns
    ].astype(str)


    # --------------------------------------
    # Encode categorical features
    # --------------------------------------

    X_cat_encoded = encoder.transform(
        X_cat
    )


    # --------------------------------------
    # Combine features
    # --------------------------------------

    X_processed = hstack([

        csr_matrix(X_num.values),

        X_cat_encoded

    ]).tocsr()


    print(
        "SHAP processed input shape:",
        X_processed.shape
    )


    # --------------------------------------
    # Verify feature count
    # --------------------------------------

    if X_processed.shape[1] != len(
        feature_columns
    ):

        raise ValueError(

            "SHAP feature count mismatch! "

            f"Expected {len(feature_columns)}, "

            f"got {X_processed.shape[1]}"
        )


    # --------------------------------------
    # Convert to dense
    # --------------------------------------

    X_dense = X_processed.toarray().astype(
        "float32"
    )


    # --------------------------------------
    # Calculate SHAP values
    # --------------------------------------

    shap_values = explainer.shap_values(
        X_dense
    )


    # --------------------------------------
    # Get prediction
    # --------------------------------------

    prediction = model.predict(
        X_processed
    )[0]


    # ======================================
    # HANDLE SHAP OUTPUT
    # ======================================

    if isinstance(shap_values, list):

        class_index = int(prediction)

        values = shap_values[
            class_index
        ][0]

    else:

        # New SHAP output format
        #
        # Possible shape:
        # (samples, features, classes)

        if len(shap_values.shape) == 3:

            values = shap_values[
                0,
                :,
                int(prediction)
            ]

        else:

            values = shap_values[0]


    # ======================================
    # FEATURE IMPORTANCE
    # ======================================

    importance = abs(values)


    top_indices = (
        importance
        .argsort()[::-1][:10]
    )


    explanations = []


    for index in top_indices:

        explanations.append({

            "feature":
                feature_columns[index],

            "shap_value":
                float(values[index]),

            "importance":
                float(importance[index])
        })


    return {

        "prediction":
            int(prediction + 1),

        "top_features":
            explanations
    }


# ==========================================
# CREATE SHAP SUMMARY PLOT
# ==========================================

def create_shap_summary_plot_20():

    print(
        "\nCreating 20-feature SHAP Summary Plot..."
    )


    # --------------------------------------
    # Load 20-feature test data
    # --------------------------------------

    X_test = load_npz(

        BASE_DIR /
        "data" /
        "processed" /
        "X_test_20.npz"
    )


    # --------------------------------------
    # Use first 100 samples
    # --------------------------------------

    X_shap = X_test[:100]


    # --------------------------------------
    # Convert to dense
    # --------------------------------------

    X_dense = X_shap.toarray().astype(
        "float32"
    )


    print(
        "SHAP input shape:",
        X_dense.shape
    )


    # --------------------------------------
    # Calculate SHAP values
    # --------------------------------------

    shap_values = explainer.shap_values(
        X_dense
    )


    # --------------------------------------
    # Handle SHAP output
    # --------------------------------------

    if isinstance(shap_values, list):

        # Use class 0 (Fatal)
        values = shap_values[0]

    else:

        if len(shap_values.shape) == 3:

            # Select Fatal class
            values = shap_values[
                :,
                :,
                0
            ]

        else:

            values = shap_values
            
    
    # --------------------------------------
    # Calculate Global SHAP Feature Importance
    # --------------------------------------

    if isinstance(shap_values, list):
        # SHAP output: list of arrays, one array per class
        global_values = np.mean(
            np.abs(np.stack(shap_values, axis=-1)),
            axis=(0, 2)
        )

    elif len(shap_values.shape) == 3:
        # Shape: (samples, features, classes)
        global_values = np.mean(
            np.abs(shap_values),
            axis=(0, 2)
        )

    else:
        # Shape: (samples, features)
        global_values = np.mean(
            np.abs(shap_values),
            axis=0
        )

    top_indices = global_values.argsort()[::-1][:10]

    print("\n20-Feature Global SHAP Top 10:")

    for i in top_indices:
        print(
            f"{feature_columns[i]}: "
            f"{global_values[i]:.4f}"
        )



    # ======================================
    # OUTPUT FOLDER
    # ======================================

    output_dir = (
        BASE_DIR /
        "reports" /
        "figures"
    )


    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # ======================================
    # CREATE SUMMARY PLOT
    # ======================================

    plt.figure(
        figsize=(10, 8)
    )


    shap.summary_plot(

        values,

        X_dense,

        feature_names=feature_columns,

        show=False
    )


    plt.tight_layout()


    output_path = (
        output_dir /
        "shap_summary_20.png"
    )


    plt.savefig(

        output_path,

        dpi=300,

        bbox_inches="tight"
    )


    plt.close()


    print(
        "\n20-feature SHAP Summary Plot saved to:"
    )

    print(output_path)


# ==========================================
# TEST DATA
# ==========================================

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


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print(
        "Starting 20-feature SHAP Explainability..."
    )


    # --------------------------------------
    # Create Summary Plot
    # --------------------------------------

    create_shap_summary_plot_20()


    # --------------------------------------
    # Explain One Prediction
    # --------------------------------------

    result = explain_prediction_20(
        test_data
    )


    print(
        "\nPrediction:",
        result["prediction"]
    )


    print(
        "\nTop Important Features:"
    )


    for i, feature in enumerate(

        result["top_features"],

        start=1

    ):

        print(

            f"{i}. "
            f"{feature['feature']} "
            f"| SHAP: "
            f"{feature['shap_value']:.4f}"
        )