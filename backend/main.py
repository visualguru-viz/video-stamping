import sys
print("PYTHON EXECUTABLE:", sys.executable)
print("PYTHON PATH:", sys.path)

from fastapi import FastAPI, UploadFile
from pathlib import Path
from asr import transcribe
import shutil
import uuid

app = FastAPI()

TEMP = Path("temp")
TEMP.mkdir(exist_ok=True)

@app.post("/analyze")
async def analyze(video: UploadFile, phrases: str):
    video_path = TEMP / f"{uuid.uuid4()}.mp4"

    with open(video_path, "wb") as f:
        shutil.copyfileobj(video.file, f)

    phrase_list = [p.strip() for p in phrases.splitlines() if p.strip()]
    result = transcribe(video_path, phrase_list)

    return result
