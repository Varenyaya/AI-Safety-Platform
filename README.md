# AI-Safety-Platform
Here’s a README you can copy and paste directly into GitHub:

---

# AI Safety Platform: YOLOv8 Annotation & Detection Suite

## Overview

This project is a full-featured web platform for image/video annotation, custom YOLOv8 model training, and real-time object detection. Built for speed, usability, and extensibility, it supports manual and automated annotation workflows, batch operations, and project management.

---

## Features

- **Manual Annotation:** Draw and label bounding boxes on images and video frames.
- **Auto-Annotation:** Use YOLOv8 (pretrained or custom) for fast annotation.
- **Batch Operations:** Apply labels and auto-annotate all frames at once.
- **Custom Model Training:** Train YOLOv8 models on your own annotated data.
- **Real-Time Detection:** Stream frames to the backend and get instant results.
- **Project Management:** Organize data, models, and annotations by project.
- **Grid View:** Visual overview of all annotated frames.
- **Export:** Download annotations in JSON or YOLO format.

---

## Technologies Used

**Backend:**
- Python 3.12
- FastAPI
- Uvicorn
- Ultralytics YOLOv8
- OpenCV
- NumPy
- PyTorch (GPU support)
- Jinja2

**Frontend:**
- HTML5, CSS3
- JavaScript (ES6)
- Bootstrap

**Other:**
- Git & GitHub
- VS Code
- Windows 10/11

---

## Folder Structure

```
Final Project/
  backend/
    main.py
    projects_data/
      <project_name>/
        frames/
        uploads/
        models/
        autolabel_runs/
        exp/
          weights/
            best.pt
    templates/
    static/
  requirements.txt
  data/
  models/
```

---

## Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Varenyaya/AI-Safety-Platform.git
   cd AI-Safety-Platform
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/Scripts/activate  # Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the backend:**
   ```bash
   uvicorn backend.main:app --reload
   ```

5. **Open the web app:**
   - Go to `http://127.0.0.1:8000` in your browser.

---

## Usage

- **Upload images/videos** to create a new project.
- **Annotate frames** manually or use auto-annotation.
- **Train a custom YOLOv8 model** on your annotations.
- **Run real-time detection** using your webcam or uploaded images.
- **Export annotations** for use in other ML workflows.

---

## Notes

- **Do NOT commit your venv folder or large model/data files to GitHub.**  
  Use .gitignore to exclude them.
- For files >100MB, use [Git LFS](https://git-lfs.github.com/) if needed.
- If you see errors about large files, remove them from the repo and add to .gitignore.

---

## Real-time Safety Detection

Use the backend `backend/main.py` endpoints for detection, WebSocket streaming, and MJPEG streaming. Configure with env vars or query params.

Run backend:
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Environment variables (optional):
- `GAS_MODEL`: absolute path to your trained YOLOv8 gas monitor `.pt` (required)
- `PERSON_MODEL`: path to YOLOv8 person model (default `yolov8n.pt`)
- `DEVICE`: `cpu` or `cuda:0`
- `CONF_PERSON` / `CONF_GAS`: detection thresholds (defaults 0.5 / 0.35)
- `ENABLE_ENV`: `1` to classify environment via Places365 (default 1)
- `ALARM`: `1` to enable audible alarm, `ALARM_COOLDOWN` seconds (default 5)
- `OLLAMA`: `1` to enable Ollama notices, `OLLAMA_MODEL` (default `llama3.1`), `NOTICE_COOLDOWN` (default 20)
- `MQTT_BROKER`, `MQTT_PORT` (1883), `MQTT_TOPIC` (safety/alerts)

HTTP detect on a single frame (returns JSON or JPEG if annotate=true):
```bash
curl -X POST "http://localhost:8000/api/detect/frame?annotate=true" \
  -F "file=@/absolute/path/to/frame.jpg"
```

WebSocket detection (send binary JPEG/PNG frames, receive JSON):
- URL: `ws://localhost:8000/ws/detect?annotate=true&person_conf=0.5&gas_conf=0.35`
- Client sends raw image bytes per message; server responds with JSON per frame.

MJPEG streaming from a video source:
```bash
curl -v "http://localhost:8000/api/stream?source=0&person_conf=0.5&gas_conf=0.35" --output stream.mjpeg
```

Notes:
- When unsafe persons are detected: green/red boxes overlay, optional alarm, optional MQTT publish, and optional Ollama notice with cooldown.
- For MJPEG, the overlay image is included in the stream with annotated boxes and `env:` label.
