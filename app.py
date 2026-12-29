
import streamlit as st
from ultralytics import YOLO
from pathlib import Path
from PIL import Image
import pandas as pd
import plotly.express as px
import io
import time

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Wildlife AI | Animal Detection",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #101827;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #172337;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #F8FAFC;
}

.subtitle {
    color: #94A3B8;
    font-size: 16px;
}

.section-title {
    color: #34D399;
    font-size: 23px;
    font-weight: 700;
}

.metric-card {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
}

.metric-value {
    color: #34D399;
    font-size: 30px;
    font-weight: 800;
}

.metric-label {
    color: #CBD5E1;
    font-size: 14px;
}

div.stButton > button {
    background-color: #059669;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: 600;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #047857;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

MODEL_PATH = Path(__file__).parent / "best_clean.pt"


@st.cache_resource
def load_model(model_path):
    return YOLO(str(model_path))


# ==========================================
# 4. CHECK MODEL
# ==========================================

if not MODEL_PATH.exists():
    st.error(
        f"Model not found: {MODEL_PATH}\n\n"
        "Please copy your cleaned best.pt into the project "
        "folder and rename it best_clean.pt."
    )
    st.stop()

model = load_model(MODEL_PATH)

CLASS_NAMES = model.names


# ==========================================
# 5. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 🐾 Wildlife AI")

    st.caption("ANIMAL DETECTION SYSTEM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Animal Detection",
            "Results & Analytics",
            "Model Information",
            "About"
        ]
    )

    st.divider()

    st.markdown("### Model Status")

    st.success("YOLO11n Loaded")

    st.caption("Model: YOLO11n")
    st.caption("Classes: 4")
    st.caption("Task: Object Detection")

    st.divider()

    st.caption("AI PROJECT · 2026")


# ==========================================
# 6. HOME PAGE
# ==========================================

if page == "Home":

    st.markdown(
        '<div class="main-title">Wildlife AI 🐾</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Intelligent Animal Detection Powered by YOLO11n'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("## Welcome to Animal Detection")

    st.write(
        """
        Wildlife AI is an AI-powered computer vision application
        designed to detect and identify animals in images.

        Upload an image and let the trained YOLO11n model
        identify animals, locate their positions, and display
        prediction confidence.
        """
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            '<div class="metric-card">'
            '<div class="metric-value">4</div>'
            '<div class="metric-label">Animal Classes</div>'
            '</div>',
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            '<div class="metric-card">'
            '<div class="metric-value">YOLO11n</div>'
            '<div class="metric-label">Detection Model</div>'
            '</div>',
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            '<div class="metric-card">'
            '<div class="metric-value">AI</div>'
            '<div class="metric-label">Computer Vision</div>'
            '</div>',
            unsafe_allow_html=True
        )

    st.divider()

    st.markdown("### Supported Animal Classes")

    cols = st.columns(4)

    animal_info = [
        ("🐕", "Dogs"),
        ("🦒", "Giraffe"),
        ("🦓", "Zebra"),
        ("🦁", "Lion")
    ]

    for col, (emoji, name) in zip(cols, animal_info):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div style="font-size:35px">{emoji}</div>
                    <b>{name}</b>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.info(
        "Go to Animal Detection in the sidebar to test your model."
    )


# ==========================================
# 7. ANIMAL DETECTION PAGE
# ==========================================

elif page == "Animal Detection":

    st.markdown("## 🔍 Animal Detection")

    st.write(
        "Upload an image to identify animals using your trained model."
    )

    uploaded_file = st.file_uploader(
        "Upload an animal image",
        type=["jpg", "jpeg", "png", "webp"]
    )

    col1, col2 = st.columns(2)

    with col1:
        confidence = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05
        )

    with col2:
        image_size = st.selectbox(
            "Image Size",
            [320, 480, 640, 800],
            index=2
        )

    st.caption(
        "Higher confidence thresholds filter out more uncertain detections."
    )

    if uploaded_file is not None:

        original_image = Image.open(uploaded_file).convert("RGB")

        st.divider()

        st.markdown("### Image Preview")

        st.image(
            original_image,
            caption="Uploaded Image",
            width="stretch"
        )

        if st.button("🚀 Detect Animals", type="primary"):

            with st.spinner("AI model is analyzing your image..."):

                start_time = time.perf_counter()

                prediction = model.predict(
                    source=original_image,
                    conf=confidence,
                    imgsz=image_size,
                    verbose=False
                )

                processing_time = (
                    time.perf_counter() - start_time
                )

                result = prediction[0]

                annotated_array = result.plot()[:, :, ::-1]

                annotated_image = Image.fromarray(
                    annotated_array
                )

                st.session_state["annotated_image"] = annotated_image
                st.session_state["original_image"] = original_image
                st.session_state["prediction_data"] = [
                    {
                        "Animal": CLASS_NAMES[int(box.cls[0])],
                        "Confidence": float(box.conf[0]),
                        "X1": float(box.xyxy[0][0]),
                        "Y1": float(box.xyxy[0][1]),
                        "X2": float(box.xyxy[0][2]),
                        "Y2": float(box.xyxy[0][3])
                    }
                    for box in result.boxes
                ]

                st.session_state["processing_time"] = processing_time

        # Display stored results
        if "annotated_image" in st.session_state:

            st.divider()

            st.markdown("## Detection Results")

            left, right = st.columns(2)

            with left:
                st.markdown("### Original Image")

                st.image(
                    st.session_state["original_image"],
                    width="stretch"
                )

            with right:
                st.markdown("### AI Detection")

                st.image(
                    st.session_state["annotated_image"],
                    width="stretch"
                )

            detections = st.session_state["prediction_data"]

            total = len(detections)

            avg_conf = (
                sum(d["Confidence"] for d in detections) / total
                if total > 0 else 0
            )

            unique_classes = len(
                set(d["Animal"] for d in detections)
            )

            st.divider()

            st.markdown("### Detection Summary")

            m1, m2, m3 = st.columns(3)

            m1.metric("Total Detections", total)

            m2.metric(
                "Average Confidence",
                f"{avg_conf:.2%}"
            )

            m3.metric(
                "Unique Animal Classes",
                unique_classes
            )

            st.metric(
                "Processing Time",
                f"{st.session_state['processing_time']:.3f} seconds"
            )

            if total > 0:

                st.markdown("### Detected Animals")

                df = pd.DataFrame(detections)

                display_df = df[
                    ["Animal", "Confidence"]
                ].copy()

                display_df["Confidence"] = (
                    display_df["Confidence"].map(
                        lambda x: f"{x:.2%}"
                    )
                )

                st.dataframe(
                    display_df,
                    width="stretch",
                    hide_index=True
                )

                st.markdown("### Animal Distribution")

                class_counts = (
                    df["Animal"]
                    .value_counts()
                    .reset_index()
                )

                class_counts.columns = [
                    "Animal", "Count"
                ]

                fig = px.pie(
                    class_counts,
                    names="Animal",
                    values="Count",
                    hole=0.45,
                    title="Distribution of Detected Animals"
                )

                st.plotly_chart(
                    fig,
                    width="stretch"
                )

                # Download annotated image
                image_buffer = io.BytesIO()

                st.session_state["annotated_image"].save(
                    image_buffer,
                    format="PNG"
                )

                st.download_button(
                    "⬇️ Download Detection Image",
                    data=image_buffer.getvalue(),
                    file_name="animal_detection_result.png",
                    mime="image/png"
                )

                csv_data = df.to_csv(index=False)

                st.download_button(
                    "⬇️ Download Detection Report (CSV)",
                    data=csv_data,
                    file_name="animal_detection_report.csv",
                    mime="text/csv"
                )

            else:

                st.warning(
                    "No animals detected. Try lowering the "
                    "confidence threshold or using another image."
                )

    else:

        st.info(
            "Please upload an image to start animal detection."
        )


# ==========================================
# 8. RESULTS & ANALYTICS PAGE
# ==========================================

elif page == "Results & Analytics":

    st.markdown("## 📊 Results & Analytics")

    st.write(
        "Analyze the predictions from your most recent detection."
    )

    if "prediction_data" not in st.session_state:

        st.info(
            "No prediction results available. "
            "Please detect an image first."
        )

    else:

        df = pd.DataFrame(
            st.session_state["prediction_data"]
        )

        st.metric(
            "Total Detected Objects",
            len(df)
        )

        if not df.empty:

            st.dataframe(
                df,
                width="stretch",
                hide_index=True
            )

            fig = px.bar(
                df["Animal"].value_counts().reset_index(),
                x="Animal",
                y="count",
                title="Number of Detections by Animal",
                text="count"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

            confidence_fig = px.histogram(
                df,
                x="Confidence",
                nbins=10,
                title="Prediction Confidence Distribution"
            )

            st.plotly_chart(
                confidence_fig,
                width="stretch"
            )

        else:

            st.warning("No detected animals to analyze.")


# ==========================================
# 9. MODEL INFORMATION PAGE
# ==========================================

elif page == "Model Information":

    st.markdown("## 🧠 Model Information")

    st.write(
        """
        This application uses YOLO11n, a lightweight object
        detection model from Ultralytics.

        The model was trained using a custom animal detection
        dataset and fine-tuned to identify four animal classes.
        """
    )

    st.markdown("### Model Specifications")

    model_info = pd.DataFrame({
        "Property": [
            "Architecture",
            "Model Variant",
            "Task",
            "Number of Classes",
            "Input Image Size",
            "Inference Device"
        ],
        "Value": [
            "YOLO11",
            "YOLO11n",
            "Object Detection",
            "4",
            "640 × 640 (default)",
            "CPU"
        ]
    })

    st.table(model_info)

    st.markdown("### Supported Classes")

    for class_id, class_name in CLASS_NAMES.items():

        st.write(
            f"**Class {class_id}:** {class_name}"
        )

    st.divider()

    st.markdown("### How the System Works")

    st.markdown("""
    1. **Input:** Upload an image.
    2. **Preprocessing:** The image is prepared for the model.
    3. **Detection:** YOLO11n identifies possible animals.
    4. **Localization:** Bounding boxes locate the detected objects.
    5. **Classification:** Each object receives an animal class.
    6. **Confidence:** The model assigns a confidence score.
    7. **Output:** The application displays and saves predictions.
    """)

    st.info(
        "Confidence scores represent model prediction confidence, "
        "not guaranteed probabilities of correctness."
    )


# ==========================================
# 10. ABOUT PAGE
# ==========================================

elif page == "About":

    st.markdown("## About This Project")

    st.write(
        """
        Wildlife AI is an academic Artificial Intelligence project
        demonstrating object detection using deep learning.

        The project applies YOLO11n to recognize and localize
        four animal categories in images.
        """
    )

    st.markdown("### Project Objectives")

    st.markdown("""
    - Apply computer vision techniques.
    - Train a custom YOLO11n object detection model.
    - Identify and localize animal objects.
    - Evaluate model predictions.
    - Develop an interactive AI application.
    """)

    st.divider()

    st.markdown("### Technology Stack")

    technologies = [
        "Python",
        "YOLO11n",
        "Ultralytics",
        "Streamlit",
        "OpenCV",
        "Pandas",
        "Plotly"
    ]

    st.write(" · ".join(technologies))

    st.divider()

    st.markdown("### Developer Credit")

    st.markdown(
        """
        <div style="
            background-color:#1E293B;
            border:1px solid #334155;
            border-radius:15px;
            padding:28px;
            text-align:center;
        ">
            <div style="font-size:35px">🐾</div>
            <h2 style="color:#34D399">
                HAY Pechmanea
            </h2>
            <p style="color:#CBD5E1">
                Developer · Animal Detection Project
            </p>
            <p style="color:#94A3B8">
                Artificial Intelligence | YOLO11n
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#94A3B8;
        padding:15px;
    ">
        <b>Wildlife AI | Animal Detection System</b><br>
        Developed by HAY Pechmanea<br>
        Powered by YOLO11n and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
