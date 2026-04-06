import infer_obj1, infer_obj2
import streamlit as st
import tempfile
import infer_obj3

st.sidebar.title("🎯 Objectives")
choice = st.sidebar.radio("Select Model", ["Objective 1", "Objective 2", "Objective 3"])

uploaded = st.file_uploader("Upload CCTV Video", type=["mp4","avi"])

if uploaded:
    st.video(uploaded)
    with tempfile.NamedTemporaryFile(delete=False) as temp:
        temp.write(uploaded.read())

        if choice == "Objective 1":
            score = infer_obj1.predict(temp.name)
        elif choice == "Objective 2":
            score = infer_obj2.predict(temp.name)
        else:
            score = infer_obj3.predict(temp.name)

        st.metric("Confidence Score", f"{score:.2f}")

        if score > 0.35:
            st.error("🚨 Violence Detected")
            st.toast("🚨 ALERT: Violence Detected")
        else:
            st.success("✅ Normal Activity")
