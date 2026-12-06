
import streamlit as st
import numpy as np
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Fashion Vision AI",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #111B2E;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

.hero {
    background: linear-gradient(120deg, #172554, #312E81, #4C1D95);
    padding: 35px;
    border-radius: 18px;
    border: 1px solid #5145A5;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #D8D9F8;
    font-size: 15px;
    margin-bottom: 0;
}

.metric-card {
    background: #162238;
    border: 1px solid #293A56;
    padding: 22px;
    border-radius: 14px;
    min-height: 120px;
}

.metric-label {
    color: #9CAEC7;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #F8FAFC;
    font-size: 25px;
    font-weight: 800;
    margin-top: 10px;
}

.section-title {
    color: #F1F5F9;
    font-size: 23px;
    font-weight: 750;
    margin-top: 25px;
    margin-bottom: 15px;
}

div.stButton > button {
    background: linear-gradient(90deg, #6366F1, #8B5CF6);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 22px;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #4F46E5, #7C3AED);
    color: white;
    border: none;
}

hr {
    border-color: #293A56;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. PROJECT CONFIGURATION
# ==================================================

class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

OUTPUT_DIR = Path("outputs")
LOG_FILE = OUTPUT_DIR / "prediction_logs.csv"

OUTPUT_DIR.mkdir(exist_ok=True)


# ==================================================
# 4. LOAD MODEL AND DATASET
# ==================================================

@st.cache_resource
def load_model():
    return joblib.load("models/image_classifier.joblib")


@st.cache_data
def load_data():
    data = np.load("dataset/fashion_mnist.npz")

    return data["x_test"], data["y_test"]


try:
    model = load_model()
    x_test, y_test = load_data()

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()


# ==================================================
# 5. HELPER FUNCTION FOR PREDICTIONS
# ==================================================

def predict_image(image):

    processed_image = (
        image.astype("float32") / 255.0
    ).reshape(1, -1)

    prediction = int(model.predict(processed_image)[0])

    probabilities = model.predict_proba(processed_image)[0]

    confidence = float(probabilities[prediction] * 100)

    return prediction, confidence


# ==================================================
# 6. SIDEBAR NAVIGATION
# ==================================================

with st.sidebar:

    st.markdown("## 👗 FASHION VISION")

    st.caption("AI IMAGE CLASSIFICATION PLATFORM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Predictions",
            "Model Insights",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("### MODEL INFORMATION")

    st.write("**Algorithm**")
    st.write("Multi-Layer Perceptron")

    st.write("**Dataset**")
    st.write("Fashion-MNIST")

    st.write("**Image Size**")
    st.write("28 × 28 pixels")

    st.write("**Categories**")
    st.write("10 clothing classes")

    st.divider()

    st.caption("CODENOVA • COMPUTER VISION PROJECT")


# ==================================================
# 7. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>Fashion Vision AI 👗</h1>
        <p>
        Intelligent clothing image classification powered by
        Machine Learning and Neural Networks.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Read test accuracy
    accuracy_file = OUTPUT_DIR / "model_accuracy.txt"

    if accuracy_file.exists():
        accuracy_text = accuracy_file.read_text().strip()
        accuracy_text = accuracy_text.replace("Test Accuracy:", "").strip()
    else:
        accuracy_text = "Not available"

    # Metric cards
    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        (c1, "TRAINING IMAGES", "60,000"),
        (c2, "TEST IMAGES", "10,000"),
        (c3, "IMAGE CATEGORIES", "10"),
        (c4, "TEST ACCURACY", accuracy_text)
    ]

    for col, label, value in metrics:

        with col:

            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Explore the Dataset</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Fashion-MNIST contains grayscale clothing images "
        "grouped into ten different categories."
    )

    # Display all categories
    cols = st.columns(5)

    for i, col in enumerate(cols):

        with col:

            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">CLASS {i + 1}</div>
                <div class="metric-value" style="font-size:15px">
                    {class_names[i]}
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Sample Dataset Images</div>',
        unsafe_allow_html=True
    )

    sample_cols = st.columns(5)

    for i, col in enumerate(sample_cols):

        with col:

            st.image(
                x_test[i],
                use_container_width=True,
                clamp=True
            )

            st.caption(class_names[int(y_test[i])])


# ==================================================
# 8. PREDICTIONS
# ==================================================

elif page == "Predictions":

    st.markdown("""
    <div class="hero">
        <h1>Image Prediction Studio</h1>
        <p>Explore model predictions on unseen test images.</p>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1, 2])

    with left:

        st.markdown("### Prediction Settings")

        selected_class = st.selectbox(
            "Choose clothing category",
            ["All Categories"] + class_names
        )

        num_images = st.slider(
            "Number of images",
            min_value=1,
            max_value=9,
            value=6
        )

        generate = st.button(
            "✨ Generate Predictions",
            use_container_width=True
        )

    with right:

        st.info(
            "Choose a clothing category and number of images. "
            "The model will display predicted labels, actual "
            "labels and confidence scores."
        )

    # Generate predictions and save logs
    if generate:

        if selected_class == "All Categories":

            available = np.arange(len(x_test))

        else:

            class_id = class_names.index(selected_class)

            available = np.where(y_test == class_id)[0]

        indices = np.random.choice(
            available,
            size=min(num_images, len(available)),
            replace=False
        )

        records = []

        for idx in indices:

            prediction, confidence = predict_image(x_test[idx])

            actual = int(y_test[idx])

            records.append({
                "Timestamp": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "Image Index": int(idx),
                "Predicted Label": class_names[prediction],
                "Actual Label": class_names[actual],
                "Confidence (%)": round(confidence, 2),
                "Correct": prediction == actual
            })

        # Save prediction logs
        new_logs = pd.DataFrame(records)

        if LOG_FILE.exists():

            old_logs = pd.read_csv(LOG_FILE)

            all_logs = pd.concat(
                [old_logs, new_logs],
                ignore_index=True
            )

        else:

            all_logs = new_logs

        all_logs.to_csv(LOG_FILE, index=False)

        st.session_state["prediction_indices"] = indices

        st.success(
            "Predictions generated and logs saved successfully!"
        )

    # Display predictions
    if "prediction_indices" in st.session_state:

        indices = st.session_state["prediction_indices"]

        st.divider()

        correct = 0

        st.markdown("### Classification Results")

        result_cols = st.columns(3)

        for i, idx in enumerate(indices):

            image = x_test[idx]

            prediction, confidence = predict_image(image)

            actual = int(y_test[idx])

            is_correct = prediction == actual

            if is_correct:
                correct += 1

            with result_cols[i % 3]:

                with st.container(border=True):

                    st.image(
                        image,
                        caption=f"Test sample #{idx}",
                        use_container_width=True
                    )

                    st.markdown(
                        f"**Predicted:** {class_names[prediction]}"
                    )

                    st.markdown(
                        f"**Actual:** {class_names[actual]}"
                    )

                    st.progress(
                        min(confidence / 100, 1.0),
                        text=f"Confidence: {confidence:.2f}%"
                    )

                    if is_correct:

                        st.success("✓ Correct prediction")

                    else:

                        st.error("✗ Incorrect prediction")

        total = len(indices)

        sample_accuracy = (correct / total) * 100

        st.divider()

        a, b, c = st.columns(3)

        a.metric("Total Images", total)

        b.metric("Correct Predictions", correct)

        c.metric("Sample Accuracy", f"{sample_accuracy:.2f}%")

        st.caption(
            "Sample accuracy is based only on the images displayed."
        )


# ==================================================
# 9. MODEL INSIGHTS
# ==================================================

elif page == "Model Insights":

    st.markdown("""
    <div class="hero">
        <h1>Model Performance Insights</h1>
        <p>Training progress and evaluation visualizations.</p>
    </div>
    """, unsafe_allow_html=True)

    curve_file = OUTPUT_DIR / "training_curves.png"

    matrix_file = OUTPUT_DIR / "confusion_matrix.png"

    report_file = OUTPUT_DIR / "classification_report.csv"

    history_file = OUTPUT_DIR / "training_history.csv"

    # Training curves
    if curve_file.exists():

        st.markdown("### Training Performance")

        st.image(
            str(curve_file),
            use_container_width=True
        )

    # Confusion matrix
    if matrix_file.exists():

        st.markdown("### Confusion Matrix")

        st.image(
            str(matrix_file),
            use_container_width=True
        )

    # Classification report
    if report_file.exists():

        st.markdown("### Classification Report")

        report = pd.read_csv(
            report_file,
            index_col=0
        )

        st.dataframe(
            report,
            use_container_width=True
        )

    # Training history
    if history_file.exists():

        st.markdown("### Training History")

        history = pd.read_csv(history_file)

        st.dataframe(
            history,
            use_container_width=True
        )

    # Prediction logs
    st.divider()

    st.markdown("### Prediction Logs")

    if LOG_FILE.exists():

        logs = pd.read_csv(LOG_FILE)

        st.dataframe(
            logs,
            use_container_width=True
        )

        st.download_button(
            label="📥 Download Prediction Logs",
            data=logs.to_csv(index=False),
            file_name="prediction_logs.csv",
            mime="text/csv"
        )

        st.metric(
            "Total Logged Predictions",
            len(logs)
        )

    else:

        st.info(
            "No prediction logs available yet. "
            "Generate predictions to create logs."
        )


# ==================================================
# 10. ABOUT PROJECT
# ==================================================

elif page == "About Project":

    st.markdown("""
    <div class="hero">
        <h1>About Fashion Vision AI</h1>
        <p>Computer Vision and Machine Learning Project.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project Overview")

    st.write(
        "Fashion Vision AI is an image classification application "
        "that identifies clothing items using a Multi-Layer "
        "Perceptron neural network."
    )

    st.markdown("### Technologies Used")

    st.write("""
    - Python
    - Scikit-learn
    - TensorFlow / Keras
    - NumPy
    - Pandas
    - Matplotlib
    - Seaborn
    - Streamlit
    """)

    st.markdown("### Model Architecture")

    st.write("""
    - Input: 784 pixel features
    - Hidden Layer 1: 128 neurons
    - Hidden Layer 2: 64 neurons
    - Activation Function: ReLU
    - Optimizer: Adam
    - Learning Rate: 0.001
    - Batch Size: 256
    - Epochs: 10
    - Output: 10 clothing categories
    """)

    st.markdown("### Dataset Information")

    st.write("""
    Fashion-MNIST is a benchmark dataset containing
    70,000 grayscale clothing images.

    - 60,000 training images
    - 10,000 testing images
    - 10 clothing categories
    - Image resolution: 28 × 28 pixels
    """)

    st.markdown("### Project Features")

    st.write("""
    - Image preprocessing and normalization
    - Neural network model training
    - Model evaluation and confusion matrix
    - Image prediction with confidence scores
    - Prediction history and CSV export
    - Interactive Streamlit dashboard
    """)
