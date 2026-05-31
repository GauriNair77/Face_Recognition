# Face Recognition System

A production-ready, modular real-time face recognition system built with
Python 3.10+ (including 3.14), OpenCV, and **InsightFace** (ArcFace via ONNX Runtime).

> **No TensorFlow required.** InsightFace uses ONNX Runtime for ArcFace and
> RetinaFace, making it compatible with Python 3.10–3.14 on any platform.

---

## ⚠️ Ethical & Privacy Notice

> This project is intended **for educational and research purposes only**.
>
> Face recognition technology processes **biometric data** — one of the most
> sensitive categories of personal information.  Before deploying this system,
> you must:
>
> 1. Obtain **explicit, informed consent** from every individual whose face
>    is captured or stored.
> 2. Comply with all applicable laws (GDPR, CCPA, PDPB, etc.).
> 3. Never use this system for covert surveillance, mass tracking, or any
>    context that violates individuals' rights to privacy and dignity.
> 4. Treat the `embeddings.db` file as sensitive data — restrict file-system
>    permissions and never expose it publicly.

---

## Project Structure

```
face_recognition_system/
│
├── main.py                  # Real-time webcam recognition loop
├── register.py              # Face registration (webcam + batch)
├── recognize.py             # Core recognition engine
├── add_celebrity.py         # Add ANY celebrity in one command ⭐
├── build_famous_db.py       # Register celebrities from famous_database/
├── fetch_famous_images.py   # Wikimedia public image downloader
├── api.py                   # FastAPI REST endpoints
├── config.py                # Centralised configuration & logging
│
├── utils/
│   ├── __init__.py
│   ├── face_utils.py        # Embedding extraction, similarity, drawing
│   └── db_utils.py          # SQLite persistence & in-memory cache
│
├── database/
│   ├── users/               # Per-user image snapshots (optional)
│   ├── famous/              # Famous-person metadata (optional)
│   └── embeddings.db        # SQLite database (auto-created)
│
├── famous_database/
│   └── <celebrity_name>/    # Auto-created when you add a celebrity
│                            # (any celebrity — no hardcoded list)
│
├── logs/
│   └── face_recognition.log # Rotating log file (auto-created)
│
└── requirements.txt
```

---

## Setup Instructions

### 1. Prerequisites

| Requirement | Version |
|-------------|---------|
| Python      | 3.10+ (including 3.14) |
| pip         | 23+     |
| Webcam      | Any USB/built-in |
| RAM         | ≥ 4 GB (8 GB recommended) |
| Disk        | ≥ 1 GB for InsightFace model weights (~500 MB, auto-downloaded) |
| TensorFlow  | **Not required** |

### 2. Create a virtual environment

```bash
cd face_recognition_system
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** InsightFace model weights (~500 MB for `buffalo_l`) are downloaded
> automatically to `~/.insightface/models/` on the first run.
> Ensure you have an internet connection for the first run.

### 4. (Optional) GPU acceleration

If you have an NVIDIA GPU with CUDA 11.x+:

```bash
pip uninstall onnxruntime
pip install onnxruntime-gpu
# Then set: ONNX_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider
```

---

## How to Run

### Real-time webcam recognition

```bash
python main.py
```

**Keyboard controls while running:**

| Key | Action |
|-----|--------|
| `q` / `ESC` | Quit |
| `r` | Reset recognition cache |
| `s` | Print database statistics |
| `+` | Increase similarity threshold by 0.05 |
| `-` | Decrease similarity threshold by 0.05 |
| `p` | Pause / resume frame processing |

**Optional arguments:**

```bash
python main.py --camera 1          # Use camera index 1
python main.py --threshold 0.65    # Start with threshold 0.65
python main.py --skip 3            # Process every 3rd frame
```

---

## Registering People

### Register via webcam (interactive)

```bash
python register.py --name "Alice"
```

- A window opens showing the live camera feed.
- Position your face clearly in the frame.
- Press **SPACE** to capture each sample (default: 5 captures).
- Press **q** to abort.

```bash
# More captures for better accuracy
python register.py --name "Alice" --captures 10

# Overwrite an existing record
python register.py --name "Alice" --overwrite
```

### Register from a folder of images (batch / headless)

```bash
python register.py --name "Alice" --image-folder /path/to/alice_photos/
```

### Register a famous person

```bash
# Place images in famous_database/person_name/
python register.py --name "Elon Musk" --famous \
    --image-folder famous_database/elon_musk/
```

Or use the dedicated bulk script (see below).

---

## Famous Persons Database

The system can recognise **any celebrity** — there is no hardcoded list.
Use `add_celebrity.py` to add anyone with a Wikipedia article.

### Add any celebrity (recommended one-command workflow)

```bash
# Just provide the celebrity's real name — images are auto-downloaded
python add_celebrity.py "Taylor Swift"
python add_celebrity.py "Cristiano Ronaldo"
python add_celebrity.py "Barack Obama"
python add_celebrity.py "Scarlett Johansson"
python add_celebrity.py "Elon Musk"
python add_celebrity.py "Sundar Pichai"
python add_celebrity.py "Narendra Modi"
# ... any celebrity with a Wikipedia page works
```

This will:
1. Search Wikimedia Commons for publicly licensed photos of that person
2. Download up to 10 images automatically (free, no API key needed)
3. Generate ArcFace face embeddings from each image
4. Store the averaged embedding in the SQLite database
5. The person will now be recognised in real-time by `main.py`

### Download more images for better accuracy

```bash
python add_celebrity.py "Lionel Messi" --count 20
```

### List all celebrities currently in the database

```bash
python add_celebrity.py --list
```

### Remove a celebrity from the database

```bash
python add_celebrity.py --remove "Taylor Swift"
```

### Re-register with fresh images

```bash
python add_celebrity.py "Elon Musk" --overwrite
```

### Register from your own images (folder)

```bash
# Place images in famous_database/<folder_name>/ then:
python build_famous_db.py --name "Your Celebrity Name" --no-download
```

### Download images only (without registering)

```bash
python fetch_famous_images.py --name "Taylor Swift"
```

---

## How to Add More Celebrities

Use any of these approaches depending on your situation:

### Approach 1: Auto-download from Wikimedia (easiest)

```bash
# Works for anyone with a Wikipedia article
python add_celebrity.py "Name Here"
```

### Approach 2: Provide your own images

1. Create a folder and add images:
   ```bash
   mkdir famous_database/taylor_swift
   # copy .jpg / .png face photos into the folder
   ```

2. Register the folder:
   ```bash
   python build_famous_db.py --name "Taylor Swift" --no-download
   ```

### Image quality guidelines
- Minimum 160×160 px resolution
- Clear, unobstructed frontal face
- Varied lighting conditions
- No sunglasses or heavy accessories
- More images (10–20+) = better accuracy

---

## FastAPI REST Service

### Start the API server

```bash
python api.py
# or
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

Interactive docs: http://localhost:8000/docs

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness probe |
| GET | `/stats` | Database statistics |
| GET | `/persons` | List registered users |
| GET | `/famous` | List famous persons |
| POST | `/register` | Register via base64 image |
| POST | `/register/folder` | Register from server-side folder |
| POST | `/recognize` | Recognise faces in base64 image |
| DELETE | `/persons/{name}` | Delete a user |
| DELETE | `/famous/{name}` | Delete a famous person |

### Example: Register via API

```bash
# Convert image to base64
B64=$(base64 -w 0 alice.jpg)

curl -X POST http://localhost:8000/register \
  -H "Content-Type: application/json" \
  -d "{\"name\": \"Alice\", \"image_base64\": \"$B64\"}"
```

### Example: Recognise via API

```bash
B64=$(base64 -w 0 test_face.jpg)

curl -X POST http://localhost:8000/recognize \
  -H "Content-Type: application/json" \
  -d "{\"image_base64\": \"$B64\", \"threshold\": 0.60}"
```

**JSON Response:**

```json
{
  "total_faces": 1,
  "results": [
    {
      "name": "Elon Musk",
      "display_name": "Famous: Elon Musk",
      "similarity": 0.7823,
      "face_type": "famous",
      "facial_area": {"x": 112, "y": 85, "w": 160, "h": 160},
      "is_identified": true
    }
  ],
  "threshold_used": 0.6
}
```

---

## Configuration

All settings in `config.py` can be overridden via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `CAMERA_INDEX` | `0` | Webcam device index |
| `FRAME_WIDTH` | `640` | Frame width (pixels) |
| `FRAME_HEIGHT` | `480` | Frame height (pixels) |
| `SIMILARITY_THRESHOLD` | `0.60` | Cosine similarity threshold |
| `INSIGHTFACE_MODEL` | `buffalo_l` | InsightFace model pack |
| `ONNX_PROVIDERS` | `CPUExecutionProvider` | ONNX provider(s), comma-separated |
| `DET_WIDTH` / `DET_HEIGHT` | `320` / `320` | Detection input size |
| `PROCESS_EVERY_N_FRAMES` | `2` | Skip-frame interval |
| `RECOGNITION_COOLDOWN_SECONDS` | `3.0` | Anti-spam log cooldown |
| `API_HOST` | `0.0.0.0` | API bind address |
| `API_PORT` | `8000` | API port |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

Example:

```bash
SIMILARITY_THRESHOLD=0.70 INSIGHTFACE_MODEL=buffalo_l python main.py

# Use GPU (requires onnxruntime-gpu)
ONNX_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider python main.py
```

---

## Performance Tuning

| Scenario | Recommended settings |
|----------|----------------------|
| Fast laptop, single face | `--skip 2`, default settings |
| Multi-face, high accuracy | `DET_WIDTH=1280 DET_HEIGHT=720`, `--skip 3` |
| GPU available | `ONNX_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider` |
| Raspberry Pi / edge | `INSIGHTFACE_MODEL=buffalo_s`, `--skip 5` |

---

## Troubleshooting

### Camera not opening
```
RuntimeError: Cannot open camera at index 0
```
- Check that no other app is using the camera.
- Try `--camera 1` or `--camera 2`.
- On Linux: `ls /dev/video*` to list available devices.

### No face detected
- Ensure adequate lighting (avoid strong back-lighting).
- Move closer to the camera (optimal distance: 0.5–1 m).
- Increase detection resolution: `DET_WIDTH=640 DET_HEIGHT=480 python main.py`

### Always "Unknown" (low similarity scores)
- Lower the threshold: `python main.py --threshold 0.50`
- Re-register with more captures: `--captures 10`
- Ensure registration images are similar in lighting/angle to test conditions.

### InsightFace model download fails
- Check internet connectivity (required on first run, ~500 MB).
- Models are cached in `~/.insightface/models/buffalo_l/`.
- Manual download: https://github.com/deepinsight/insightface/releases
- Extract into `~/.insightface/models/buffalo_l/`.

### High CPU usage / low FPS
- Increase skip interval: `python main.py --skip 4`
- Switch to a lighter model: `INSIGHTFACE_MODEL=buffalo_s python main.py`
- Reduce frame resolution: `FRAME_WIDTH=320 FRAME_HEIGHT=240 python main.py`

### SQLite "database is locked" error
- Ensure only one process writes to `embeddings.db` at a time.
- For concurrent API deployments, migrate to PostgreSQL with pgvector.

---

## Architecture Overview

```
Webcam
  │
  ▼
main.py (FaceRecognitionApp)
  │  read frame → resize
  │  └─ display thread (runs at camera FPS)
  │
  ▼  [background thread]
recognize.py (Recognizer)
  │  InsightFace inference → DB lookup → update cached results
  │
  ├─► utils/face_utils.py (FaceUtils)
  │     InsightFace FaceAnalysis.get()  →  512-D ArcFace embedding
  │     cosine_similarity()
  │     draw_face_box()
  │
  └─► utils/db_utils.py (DatabaseManager)
        in-memory cache lookup
        SQLite read/write
        find_best_match()
              │
              ├── users table    (custom registrations)
              └── famous table   (celebrity database)
```

---

## License

This project is released for **educational purposes**.  See the ethics notice
at the top of each source file and at the top of this README before any
deployment.
