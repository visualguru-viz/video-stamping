import ffmpeg
import whisperx
import torch
from rapidfuzz import fuzz
from pathlib import Path

import importlib.util

if importlib.util.find_spec("ffmpeg") is None:
    raise RuntimeError("ffmpeg-python not installed in this environment")


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LANGUAGE = "en"
MATCH_THRESHOLD = 85

model = whisperx.load_model(
    "large-v2",
    device=DEVICE,
    compute_type="float16" if DEVICE == "cuda" else "int8"
)

align_model, metadata = whisperx.load_align_model(
    language_code=LANGUAGE,
    device=DEVICE
)

def extract_audio(video_path, audio_path):
    (
        ffmpeg
        .input(str(video_path))
        .output(str(audio_path), ac=1, ar=16000)
        .overwrite_output()
        .run(quiet=True)
    )

def transcribe(video_path, phrases):
    audio_path = video_path.with_suffix(".wav")
    extract_audio(video_path, audio_path)

    audio = whisperx.load_audio(audio_path)
    result = model.transcribe(audio, language=LANGUAGE)

    aligned = whisperx.align(
        result["segments"],
        align_model,
        metadata,
        audio,
        DEVICE
    )

    words = [
        w for seg in aligned["segments"]
        for w in seg.get("words", [])
        if "start" in w
    ]

    word_texts = [w["word"].lower() for w in words]
    results = []

    for phrase in phrases:
        phrase_words = phrase.lower().split()
        best = None
        score_best = 0

        for i in range(len(word_texts) - len(phrase_words) + 1):
            candidate = " ".join(word_texts[i:i+len(phrase_words)])
            score = fuzz.ratio(candidate, phrase.lower())
            if score > score_best and score >= MATCH_THRESHOLD:
                score_best = score
                best = (i, i+len(phrase_words)-1)

        if best:
            results.append({
                "phrase": phrase,
                "start": round(words[best[0]]["start"], 2),
                "end": round(words[best[1]]["end"], 2),
                "confidence": score_best
            })
        else:
            results.append({
                "phrase": phrase,
                "start": None,
                "end": None,
                "confidence": 0
            })

    return results
