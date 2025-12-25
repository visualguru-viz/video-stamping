import streamlit as st
import requests
import pandas as pd

API_URL = "http://localhost:8000/analyze"

st.set_page_config(layout="wide")
st.title("🎥 Video Phrase Timestamp Finder")

video = st.file_uploader("Upload video", type=["mp4", "mkv", "mov"])
phrases = st.text_area("Enter phrases (one per line)", height=150)

if st.button("Analyze") and video and phrases:
    with st.spinner("Processing..."):
        response = requests.post(
            API_URL,
            files={"video": video},
            data={"phrases": phrases}
        )

    if response.status_code == 200:
        df = pd.DataFrame(response.json())
        st.dataframe(df, use_container_width=True)
    else:
        st.error("Backend error")
