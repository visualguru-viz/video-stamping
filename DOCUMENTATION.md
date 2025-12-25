# Video Phrase Timestamping Application

## Overview
This project is a **video audio phrase timestamping system** built with a **Streamlit frontend** and a **FastAPI backend** powered by **WhisperX**. It allows users to upload a video and a list of phrases, then automatically detects **where (timestamps)** those phrases occur in the video’s audio track.

The architecture is designed to be **stable on macOS**, avoids PyTorch multiprocessing pitfalls, and cleanly separates UI from heavy ML inference.

---

## Key Features

- 🎥 Video upload (any FFmpeg-supported format)
- 🗣️ Automatic speech recognition using WhisperX
- ⏱️ Accurate word-level timestamps
- 🔍 Phrase matching with fuzzy matching (RapidFuzz)
- 🌐 Streamlit-based UI
- ⚙️ FastAPI backend for inference
- 🧠 Single-process, macOS-safe PyTorch execution

---

## Architecture

```
video_stamping/
│
├── backend/
│   ├── main.py          # FastAPI app
│   ├── asr.py           # Audio extraction + transcription
│   ├── phrase_match.py  # Phrase-to-timestamp logic
│   ├── requirements.txt
│   └── .venv/
│
├── frontend/
│   ├── app.py           # Streamlit UI
│   ├── requirements.txt
│   └── .venv/
│
└── README / Documentation.md
```

---

## Technology Stack

### Backend
- Python 3.10.x
- FastAPI
- WhisperX
- PyTorch (CPU)
- FFmpeg
- RapidFuzz
- Pandas

### Frontend
- Streamlit
- Requests

---

## Supported Environment

- **OS**: macOS (Intel / Apple Silicon)
- **Python**: 3.10.x (recommended)
- **Execution mode**: Single process only (no reload, no multiprocessing)

> ⚠️ Python 3.12+ and 3.13 are **not supported** due to PyTorch and WhisperX limitations.

---

## Installation

### 1. Install System Dependencies

```bash
brew install ffmpeg
```

Verify:
```bash
ffmpeg -version
```

---

### 2. Backend Setup

```bash
cd backend
python3.10 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

#### Backend `requirements.txt` (Pinned)

```txt
numpy==1.26.4

torch==2.1.2
torchvision==0.16.2
torchaudio==2.1.2

transformers==4.35.2
whisperx==3.1.1

pyannote-core==5.0.0
pyannote-metrics==3.2.1

fastapi
uvicorn
ffmpeg-python
rapidfuzz
pandas
```

---

### 3. Frontend Setup

```bash
cd frontend
python3.10 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Frontend `requirements.txt`:

```txt
streamlit
requests
pandas
```

---

## Running the Application

### 1️⃣ Start Backend (IMPORTANT)

Set environment variables (macOS stability):

```bash
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

Run backend **without reload or multiprocessing**:

```bash
cd backend
source .venv/bin/activate
python main.py
```

Verify backend:

```bash
curl http://127.0.0.1:8000/health
```

Expected:
```json
{"status": "ok"}
```

---

### 2️⃣ Start Frontend

```bash
cd frontend
source .venv/bin/activate
streamlit run app.py
```

Open browser at:
```
http://localhost:8501
```

---

## Workflow

1. User uploads a video file
2. User enters phrases (one per line)
3. Frontend sends request to backend `/analyze`
4. Backend:
   - Extracts audio using FFmpeg
   - Transcribes audio with WhisperX
   - Matches phrases using RapidFuzz
   - Computes start/end timestamps
5. Results returned as JSON
6. Streamlit displays timestamps in a table

---

## API Endpoints

### `GET /health`
Health check endpoint.

**Response**:
```json
{"status": "ok"}
```

---

### `POST /analyze`
Analyze video and extract phrase timestamps.

**Request**:
- Multipart form
- `video`: video file
- `phrases`: list of phrases

**Response**:
```json
[
  {
    "phrase": "hello world",
    "start": 12.34,
    "end": 14.02,
    "confidence": 0.91
  }
]
```

---

## Important Stability Rules (DO NOT IGNORE)

- ❌ Do NOT use `uvicorn --reload`
- ❌ Do NOT use multiple workers
- ❌ Do NOT load WhisperX at import time
- ✅ Load models inside FastAPI startup event
- ✅ Use CPU inference on macOS

Violating these will cause **segmentation faults**.

---

## Common Issues & Fixes

### `segmentation fault`
Cause: PyTorch fork or reload

Fix:
- Run single-process
- Disable reload
- Limit threads

---

### `Connection refused`
Cause: Backend crashed or not started

Fix:
- Start backend first
- Check `/health`

---

### `_register_pytree_node` error
Cause: Torch / Transformers mismatch

Fix:
- Use pinned versions only

---

## Performance Notes

- WhisperX model load: ~30–90 seconds (first run)
- First transcription slower due to model warm-up
- CPU inference recommended for stability

---

## Security Notes

- No authentication enabled (local use)
- Do not expose backend directly to internet
- Use reverse proxy + auth for production

---

## Future Enhancements

- Job queue (Celery / RQ)
- Progress updates via WebSocket
- Video preview with seek
- GPU acceleration (Linux)
- Docker Compose deployment

---

## Conclusion

This project demonstrates a **production-grade AI video processing pipeline** with proper dependency pinning, process isolation, and frontend/backend separation. It is designed for **stability first**, especially on macOS environments.

---

**Author**: Mahendra Varma Chinnakurusamy

