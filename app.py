import streamlit as st
import ffmpeg
import whisperx
import torch
import pandas as pd
from rapidfuzz import fuzz
from pathlib import Path
import threading


# import torch.utils._pytree as pytree

# if not hasattr(pytree, "register_pytree_node"):
#     pytree.register_pytree_node = pytree._register_pytree_node

# ---------------------------
# CONFIG
# ---------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LANGUAGE = "en"
MATCH_THRESHOLD = 85

TEMP_DIR = Path("temp")
TEMP_DIR.mkdir(exist_ok=True)

# ---------------------------
# FUNCTIONS
# ---------------------------
def extract_audio(video_path, audio_path):
    video_path = str(video_path)
    audio_path = str(audio_path)

    if not Path(video_path).exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    (
        
        ffmpeg
        .input(video_path)
        .output(
            audio_path,
            ac=1,
            ar=16000,
            format="wav"
        )
        .overwrite_output()
        .run(capture_stdout=True, capture_stderr=True)
    )

@st.cache_resource
def load_whisper_model():
    model = whisperx.load_model(
        "large-v2",
        device=DEVICE,
        compute_type="float16" if DEVICE == "cuda" else "int8"
    )
    align_model, metadata = whisperx.load_align_model(
        language_code=LANGUAGE,
        device=DEVICE
    )
    return model, align_model, metadata

def transcribe_audio(audio_path):
    model, align_model, metadata = load_whisper_model()
    audio = whisperx.load_audio(audio_path)
    result = model.transcribe(audio, language=LANGUAGE)

    aligned = whisperx.align(
        result["segments"],
        align_model,
        metadata,
        audio,
        DEVICE
    )
    return aligned["segments"]

def flatten_words(segments):
    words = []
    for seg in segments:
        for w in seg.get("words", []):
            if "start" in w and "end" in w:
                words.append(w)
    return words

def find_phrase_timestamps(words, phrases):
    results = []
    word_texts = [w["word"].lower() for w in words]

    for phrase in phrases:
        phrase_words = phrase.lower().split()
        phrase_len = len(phrase_words)

        best_score = 0
        best_match = None

        for i in range(len(word_texts) - phrase_len + 1):
            candidate = " ".join(word_texts[i:i + phrase_len])
            score = fuzz.ratio(candidate, phrase.lower())

            if score >= MATCH_THRESHOLD and score > best_score:
                best_score = score
                best_match = (i, i + phrase_len - 1)

        if best_match:
            start = round(words[best_match[0]]["start"], 2)
            end = round(words[best_match[1]]["end"], 2)
        else:
            start, end = None, None

        results.append({
            "Phrase": phrase,
            "Start Time (sec)": start,
            "End Time (sec)": end,
            "Confidence (%)": best_score
        })

    return pd.DataFrame(results)

# ---------------------------
# STREAMLIT UI
# ---------------------------
st.set_page_config(
    page_title="Video Phrase Timestamp Finder",
    layout="wide"
)

st.title("🎥 Video Phrase Timestamp Finder")
st.caption("Detect when specific phrases occur in video audio")

uploaded_video = st.file_uploader(
    "Upload a video file",
    type=["mp4", "mkv", "mov"]
)

phrases_input = st.text_area(
    "Enter phrases (one per line)",
    height=150,
    placeholder="welcome to the meeting\ntoday we will discuss\nthank you for watching"
)

if uploaded_video and phrases_input.strip():
    if st.button("🚀 Analyze Video"):
        with st.spinner("Processing video... This may take a few minutes ⏳"):
            video_path = TEMP_DIR / "input_video.mp4"
            audio_path = TEMP_DIR / "audio.wav"

            with open(video_path, "wb") as f:
                f.write(uploaded_video.read())

            extract_audio(video_path, audio_path)
            segments = transcribe_audio(audio_path)
            words = flatten_words(segments)

            phrases = [p.strip() for p in phrases_input.splitlines() if p.strip()]
            df = find_phrase_timestamps(words, phrases)

        st.success("Analysis completed!")

        st.subheader("📊 Phrase Timestamps")
        st.dataframe(df, use_container_width=True)

        st.download_button(
            "⬇ Download Results (JSON)",
            df.to_json(orient="records", indent=2),
            file_name="phrase_timestamps.json",
            mime="application/json"
        )

else:
    st.info("Upload a video and enter phrases to begin.")
