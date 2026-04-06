import streamlit as st
import tempfile
import infer_obj1
import infer_obj2
import infer_obj3

# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(
    page_title="AI Smart Surveillance System",
    layout="wide"
)

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
st.sidebar.title("🎯 Smart Surveillance")
menu = st.sidebar.radio(
    "Select Objective",
    [
        "Objective 1 – CNN + LSTM",
        "Objective 2 – 3D CNN",
        "Objective 3 – EfficientNet",
        "Comparison"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(
    """
    **Violence Detection System**
    
    - Obj-1: Temporal learning  
    - Obj-2: Spatio-temporal CNN  
    - Obj-3: Spatial CNN  
    """
)

# --------------------------------------------------
# Common uploader
# --------------------------------------------------
uploaded = st.file_uploader(
    "📤 Upload CCTV / Real-Life Video",
    type=["mp4", "avi"]
)

def run_inference(predict_fn, label):
    with tempfile.NamedTemporaryFile(delete=False) as temp:
        temp.write(uploaded.read())
        score = predict_fn(temp.name)

    st.metric("Confidence Score", f"{score:.2f}")

    if score > 0.35:
        st.error("🚨 ALERT: Violence Detected")
        st.toast(f"🚨 Violence Detected ({label})", icon="🚨")
    else:
        st.success("✅ Normal Activity")
        st.toast("✅ No Threat Detected", icon="✅")

# --------------------------------------------------
# Objective 1
# --------------------------------------------------
if menu == "Objective 1 – CNN + LSTM":
    st.title("🔐 Objective 1: CNN + LSTM")
    st.caption("Temporal sequence-based violence detection")

    if uploaded:
        st.video(uploaded)
        run_inference(infer_obj1.predict, "Obj-1")

# --------------------------------------------------
# Objective 2
# --------------------------------------------------
elif menu == "Objective 2 – 3D CNN":
    st.title("🔐 Objective 2: 3D CNN")
    st.caption("Spatio-temporal feature learning")

    if uploaded:
        st.video(uploaded)
        run_inference(infer_obj2.predict, "Obj-2")

# --------------------------------------------------
# Objective 3
# --------------------------------------------------
elif menu == "Objective 3 – EfficientNet":
    st.title("🔐 Objective 3: EfficientNet")
    st.caption("Frame-level spatial classification")

    if uploaded:
        st.video(uploaded)
        run_inference(infer_obj3.predict, "Obj-3")

# --------------------------------------------------
# Comparison View
# --------------------------------------------------
else:
    st.title("📊 Model Comparison")
    st.caption("Comparing all objectives on the same video")

    if uploaded:
        st.video(uploaded)

        with tempfile.NamedTemporaryFile(delete=False) as temp:
            temp.write(uploaded.read())

            s1 = infer_obj1.predict(temp.name)
            s2 = infer_obj2.predict(temp.name)
            s3 = infer_obj3.predict(temp.name)

        col1, col2, col3 = st.columns(3)

        col1.metric("Obj-1 (CNN + LSTM)", f"{s1:.2f}")
        col2.metric("Obj-2 (3D CNN)", f"{s2:.2f}")
        col3.metric("Obj-3 (EfficientNet)", f"{s3:.2f}")

        st.markdown("### 🧠 Interpretation")
        st.write(
            """
            - **Obj-1** focuses on motion patterns across frames  
            - **Obj-2** learns spatial + temporal features jointly  
            - **Obj-3** is faster and relies on appearance cues  
            """
        )

        st.success("✅ Comparison completed successfully")
