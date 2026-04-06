import streamlit as st
import tempfile
import infer_obj3

st.set_page_config(page_title="Objective 3 - MobileNetV2", layout="wide")

st.title("🔐 Objective 3: Violence Detection (MobileNetV2)")

uploaded = st.file_uploader(
    "Upload CCTV / Real-Life Video",
    type=["mp4", "avi"]
)

if uploaded:
    st.video(uploaded)

    with tempfile.NamedTemporaryFile(delete=False) as temp:
        temp.write(uploaded.read())
        score = infer_obj3.predict(temp.name)

    st.metric("Confidence Score", f"{score:.2f}")

    if score > 0.35:
        st.error("🚨 ALERT: Violence Detected")
        st.toast("🚨 Violence Detected!", icon="🚨")
    else:
        st.success("✅ Normal Activity")
        st.toast("✅ No Threat Detected", icon="✅")
