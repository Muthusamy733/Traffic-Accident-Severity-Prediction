document.getElementById("predictionForm").addEventListener("submit", async function(event) {

    event.preventDefault();

    const loading = document.getElementById("loading");
    const result = document.getElementById("result");
    const severityText = document.getElementById("predictedSeverity");

    loading.style.display = "block";
    result.style.display = "none";


    // ============================
    // COLLECT 20-FEATURE MODEL DATA
    // ============================

    const data = {

        // Numerical features
        speed_limit: Number(
            document.getElementById("speed_limit").value
        ),

        number_of_vehicles: Number(
            document.getElementById("number_of_vehicles").value
        ),

        number_of_casualties: Number(
            document.getElementById("number_of_casualties").value
        ),

        day_of_week: Number(
            document.getElementById("day_of_week").value
        ),

        month: Number(
            document.getElementById("month").value
        ),

        hour: Number(
            document.getElementById("hour").value
        ),

        first_road_class: Number(
            document.getElementById("first_road_class").value
        ),

        junction_detail_historic: Number(
            document.getElementById("junction_detail_historic").value
        ),

        pedestrian_crossing: Number(
            document.getElementById("pedestrian_crossing").value
        ),

        carriageway_hazards: Number(
            document.getElementById("carriageway_hazards").value
        ),

        special_conditions_at_site: Number(
            document.getElementById("special_conditions_at_site").value
        ),

        did_police_officer_attend_scene_of_accident: Number(
            document.getElementById(
                "did_police_officer_attend_scene_of_accident"
            ).value
        ),

        trunk_road_flag: Number(
            document.getElementById("trunk_road_flag").value
        ),


        // ============================
        // CATEGORICAL FEATURES
        // Keep these as STRING
        // ============================

        road_type: document.getElementById("road_type").value,

        junction_detail: document.getElementById(
            "junction_detail"
        ).value,

        junction_control: document.getElementById(
            "junction_control"
        ).value,

        light_conditions: document.getElementById(
            "light_conditions"
        ).value,

        weather_conditions: document.getElementById(
            "weather_conditions"
        ).value,

        road_surface_conditions: document.getElementById(
            "road_surface_conditions"
        ).value,

        urban_or_rural_area: document.getElementById(
            "urban_or_rural_area"
        ).value
    };


    // ============================
    // SEND DATA TO FLASK
    // ============================

    try {

        const response = await fetch(
            "http://127.0.0.1:5000/predict", {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify(data)
            }
        );


        const resultData = await response.json();


        // Hide loading
        loading.style.display = "none";


        // ============================
        // SUCCESS
        // ============================

        if (resultData.success) {

            result.style.display = "block";


            // ============================
            // SEVERITY INFORMATION
            // ============================

            const severityInfo = {

                1: {
                    label: "Fatal",
                    color: "#dc2626",
                    bg: "#fef2f2"
                },

                2: {
                    label: "Serious",
                    color: "#ea580c",
                    bg: "#fff7ed"
                },

                3: {
                    label: "Slight",
                    color: "#16a34a",
                    bg: "#f0fdf4"
                }
            };


            const severity =
                severityInfo[resultData.predicted_severity] || {

                    label: "Unknown",
                    color: "#2563eb",
                    bg: "#eff6ff"

                };


            // ============================
            // SHOW PREDICTION
            // ============================

            severityText.innerHTML = `

                <span style="color:${severity.color};">

                    ${resultData.predicted_severity}
                    — ${severity.label}

                </span>

            `;


            result.style.background = severity.bg;

            result.style.borderColor = severity.color;


            // ============================
            // SHAP EXPLANATION
            // ============================

            let shapHTML = `

                <h3>Top Contributing Features</h3>

            `;


            const maxImportance = Math.max(

                ...resultData.top_features.map(
                    feature =>
                    Math.abs(feature.shap_value)
                )

            );


            resultData.top_features.forEach(
                (feature, index) => {

                    const value =
                        feature.shap_value;


                    const importance =
                        Math.abs(value);


                    const percentage =
                        maxImportance > 0 ?
                        (importance / maxImportance) * 100 :
                        0;


                    const direction =
                        value > 0 ?
                        "Increased prediction" :
                        "Decreased prediction";


                    const barClass =
                        value > 0 ?
                        "shap-positive" :
                        "shap-negative";


                    const sign =
                        value > 0 ?
                        "+" :
                        "";


                    shapHTML += `

                        <div class="shap-item">

                            <div class="shap-feature">

                                <span class="shap-feature-name">

                                    ${index + 1}.
                                    ${feature.feature}

                                </span>


                                <span class="shap-value">

                                    ${sign}${value.toFixed(4)}

                                </span>

                            </div>


                            <div class="shap-bar-container">

                                <div
                                    class="shap-bar ${barClass}"
                                    style="width: ${percentage}%;">
                                </div>

                            </div>


                            <small>

                                ${direction}

                            </small>

                        </div>

                    `;

                }
            );


            shapHTML += `

                <div class="shap-note">

                    SHAP values explain how each
                    feature contributed to this prediction.

                </div>

            `;


            // ============================
            // CREATE SHAP CONTAINER
            // ============================

            let shapContainer =
                document.getElementById(
                    "shapExplanation"
                );


            if (!shapContainer) {

                shapContainer =
                    document.createElement("div");


                shapContainer.id =
                    "shapExplanation";


                result.appendChild(
                    shapContainer
                );

            }


            shapContainer.innerHTML =
                shapHTML;

        }


        // ============================
        // BACKEND ERROR
        // ============================
        else {

            result.style.display = "block";


            severityText.innerHTML =
                "Error: " + resultData.error;

        }

    }


    // ============================
    // CONNECTION ERROR
    // ============================
    catch (error) {

        loading.style.display = "none";

        result.style.display = "block";


        severityText.innerHTML =
            "Unable to connect to Flask server.";


        console.error(error);

    }

});