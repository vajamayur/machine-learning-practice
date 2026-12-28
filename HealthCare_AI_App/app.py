
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "knn_heart_model.pkl"

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>
    .main {
        background-color: #f5f7fb;
    }

    .main-title {
        font-size: 36px;
        font-weight: 800;
        color: #17365d;
    }

    .subtitle {
        color: #64748b;
        font-size: 16px;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #e5e7eb;
    }

    div.stButton > button {
        width: 100%;
        background-color: #2563eb;
        color: white;
        border-radius: 8px;
        height: 48px;
        font-weight: bold;
    }

    .footer {
        text-align: center;
        color: #64748b;
        padding: 20px;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


artifact = load_model()

# ==========================================
# 4. SIDEBAR
# ==========================================

st.sidebar.title("❤️ HeartCare AI")

st.sidebar.caption("Machine Learning Prediction Dashboard")

st.sidebar.divider()

st.sidebar.subheader("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Prediction",
        "About Model",
        "Project Information"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Educational project only. "
    "Not intended for medical diagnosis."
)

# ==========================================
# 5. MODEL VALIDATION
# ==========================================

if artifact is None:
    st.error("Trained model not found.")

    st.code("python train_model.py", language="bash")

    st.stop()

model = artifact["model"]
features = artifact["features"]
classes = artifact["classes"]

# ==========================================
# 6. PAGE: PREDICTION
# ==========================================

if page == "Prediction":

    st.markdown(
        '<div class="main-title">Heart Disease Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Machine Learning powered health data classification'
        '</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.warning(
        "This tool is for educational demonstration only. "
        "It cannot diagnose or rule out heart disease."
    )

    # Dashboard metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Algorithm", "KNN")

    with col2:
        st.metric("Input Features", len(features))

    with col3:
        st.metric("Classes", len(classes))

    st.divider()

    st.subheader("Patient Information")

    st.write(
        "Enter values corresponding to your training dataset."
    )

    # Common Cleveland dataset defaults.
    DEFAULTS = {
        "age": 50,
        "sex": 1,
        "cp": 0,
        "trestbps": 120,
        "chol": 200,
        "fbs": 0,
        "restecg": 0,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 1.0,
        "slope": 1,
        "ca": 0,
        "thal": 2
    }

    LABELS = {
        "age": "Age",
        "sex": "Sex (dataset code)",
        "cp": "Chest Pain Type",
        "trestbps": "Resting Blood Pressure",
        "chol": "Cholesterol",
        "fbs": "Fasting Blood Sugar (dataset code)",
        "restecg": "Resting ECG (dataset code)",
        "thalach": "Maximum Heart Rate",
        "exang": "Exercise Angina (dataset code)",
        "oldpeak": "Oldpeak",
        "slope": "Slope (dataset code)",
        "ca": "Major Vessels",
        "thal": "Thal (dataset code)"
    }

    input_values = {}

    with st.form("heart_prediction_form"):

        st.markdown("### Health Parameters")

        columns = st.columns(3)

        for index, feature in enumerate(features):

            default = DEFAULTS.get(feature, 0)

            with columns[index % 3]:

                label = LABELS.get(feature, feature)

                if feature == "oldpeak":

                    value = st.number_input(
                        label,
                        value=float(default),
                        step=0.1,
                        key=feature
                    )

                elif feature in [
                    "age",
                    "trestbps",
                    "chol",
                    "thalach",
                    "ca"
                ]:

                    value = st.number_input(
                        label,
                        min_value=0,
                        value=int(default),
                        step=1,
                        key=feature
                    )

                else:

                    value = st.number_input(
                        label,
                        min_value=0,
                        value=int(default),
                        step=1,
                        key=feature
                    )

                input_values[feature] = value

        st.write("")

        submitted = st.form_submit_button(
            "Predict Heart Disease",
            use_container_width=True
        )

    # ======================================
    # 7. PREDICTION RESULT
    # ======================================

    if submitted:

        input_df = pd.DataFrame(
            [input_values],
            columns=features
        )

        try:

            prediction = model.predict(input_df)[0]

            st.divider()

            st.subheader("Prediction Result")

            if prediction == 1:

                st.error(
                    "Positive class predicted by the model."
                )

            elif prediction == 0:

                st.success(
                    "Negative class predicted by the model."
                )

            else:

                st.info(
                    f"Model predicted class: {prediction}"
                )

            # Probability
            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(input_df)[0]

                st.subheader("Model Class Probabilities")

                for class_label, probability in zip(
                    classes,
                    probabilities
                ):

                    st.write(
                        f"Class {class_label}: "
                        f"{probability:.2%}"
                    )

                    st.progress(float(probability))

            with st.expander("View Submitted Patient Data"):

                st.dataframe(
                    input_df,
                    use_container_width=True
                )

            st.caption(
                "Model predictions and probabilities are not "
                "medical diagnoses or calibrated clinical risk "
                "estimates. Consult a qualified healthcare professional."
            )

        except Exception as error:

            st.error(f"Prediction error: {error}")


# ==========================================
# 8. PAGE: ABOUT MODEL
# ==========================================

elif page == "About Model":

    st.title("About Machine Learning Model")

    st.write(
        "This application uses the K-Nearest Neighbors "
        "classification algorithm."
    )

    st.subheader("Algorithm")

    st.info("K-Nearest Neighbors (KNN)")

    st.subheader("How KNN Works")

    st.write("""
    1. The model receives patient feature values.
    2. StandardScaler normalizes the input values.
    3. KNN finds the nearest training examples.
    4. The model predicts the majority class.
    """)

    st.subheader("Model Features")

    st.write(features)

    st.subheader("Prediction Classes")

    st.write(classes)

    st.subheader("Model Pipeline")

    st.code(
        "Input Data → StandardScaler → KNN → Prediction",
        language="text"
    )


# ==========================================
# 9. PAGE: PROJECT INFORMATION
# ==========================================

elif page == "Project Information":

    st.title("Project Information")

    st.markdown("""
    ### Heart Disease Prediction System

    **Project Type:** Machine Learning Classification

    **Algorithm:** K-Nearest Neighbors (KNN)

    **Technology Stack:**
    - Python
    - Streamlit
    - NumPy
    - Pandas
    - Scikit-learn
    - Joblib

    **Main Features:**
    - Patient data input
    - Data preprocessing
    - Machine learning prediction
    - Class probability display
    - Interactive dashboard
    """)

    st.info(
        "Developed as an educational AI/ML project."
    )


# ==========================================
# 10. FOOTER
# ==========================================

st.markdown(
    """
    <div class="footer">
        HeartCare AI | Machine Learning Project |
        Educational Use Only
    </div>
    """,
    unsafe_allow_html=True
)
