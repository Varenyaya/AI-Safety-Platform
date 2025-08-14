from fastapi import WebSocket, WebSocketDisconnect
import asyncio

# Keep a single model loaded for live detection
LIVE_MODEL = None
LIVE_MODEL_CLASSNAMES = None

def get_live_model(project_name=None):
    global LIVE_MODEL, LIVE_MODEL_CLASSNAMES
    key = "pretrained" if not project_name else project_name
    if LIVE_MODEL is None:
        LIVE_MODEL = get_model(key)
        if key == "pretrained":
            LIVE_MODEL_CLASSNAMES = LIVE_MODEL.names
        else:
            classes_map_path = os.path.join(PROJECTS_DIR, key, "classes_map.json")
            if os.path.exists(classes_map_path):
                with open(classes_map_path, "r") as f:
                    LIVE_MODEL_CLASSNAMES = json.load(f)
            else:
                LIVE_MODEL_CLASSNAMES = LIVE_MODEL.names
    return LIVE_MODEL, LIVE_MODEL_CLASSNAMES

# --- Real-time YOLO detection via WebSocket ---
# Move this block to after app = FastAPI() and all app.mount/app.include_router lines

# Place after all app setup:

def add_websocket_endpoint(app):
    from fastapi import WebSocket, WebSocketDisconnect
    import asyncio

    global LIVE_MODEL, LIVE_MODEL_CLASSNAMES

    def get_live_model(project_name=None):
        global LIVE_MODEL, LIVE_MODEL_CLASSNAMES
        key = "pretrained" if not project_name else project_name
        if LIVE_MODEL is None:
            LIVE_MODEL = get_model(key)
            if key == "pretrained":
                LIVE_MODEL_CLASSNAMES = LIVE_MODEL.names
            else:
                classes_map_path = os.path.join(PROJECTS_DIR, key, "classes_map.json")
                if os.path.exists(classes_map_path):
                    with open(classes_map_path, "r") as f:
                        LIVE_MODEL_CLASSNAMES = json.load(f)
                else:
                    LIVE_MODEL_CLASSNAMES = LIVE_MODEL.names
        return LIVE_MODEL, LIVE_MODEL_CLASSNAMES

    @app.websocket("/ws/detect")
    async def websocket_detect(websocket: WebSocket):
        await websocket.accept()
        try:
            while True:
                msg = await websocket.receive_text()
                try:
                    data = json.loads(msg)
                    image_bytes = bytes(data["image"])
                    model_key = data.get("model", "pretrained")
                except Exception:
                    await websocket.send_json({"error": "Invalid message format"})
                    continue
                nparr = np.frombuffer(image_bytes, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if img is None:
                    await websocket.send_json({"error": "Failed to decode image"})
                    continue
                img = cv2.resize(img, (224, 224))
                # Use correct model
                try:
                    model = get_model(model_key)
                    if model_key == "pretrained":
                        class_names = model.names
                    else:
                        classes_map_path = os.path.join(PROJECTS_DIR, model_key, "classes_map.json")
                        if os.path.exists(classes_map_path):
                            with open(classes_map_path, "r") as f:
                                class_names = json.load(f)
                        else:
                            class_names = model.names
                except Exception as e:
                    await websocket.send_json({"error": f"Model load error: {str(e)}"})
                    continue
                import time
                start_time = time.time()
                results = model(img)
                detection_time = time.time() - start_time
                detections = []
                for r in results:
                    for box in r.boxes:
                        try:
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                        except Exception:
                            coords = list(map(float, box.xyxy))
                            x1, y1, x2, y2 = coords
                        conf = float(box.conf[0]) if hasattr(box, "conf") else float(box.conf)
                        cls = int(box.cls[0]) if hasattr(box.cls, "__getitem__") else int(box.cls)
                        label = class_names[cls] if class_names and cls < len(class_names) else str(cls)
                        w = x2 - x1
                        h = y2 - y1
                        if conf < 0.3:
                            continue
                        detections.append({
                            "x": float(x1),
                            "y": float(y1),
                            "width": float(w),
                            "height": float(h),
                            "label": label,
                            "confidence": float(conf)
                        })
                await websocket.send_json({
                    "detections": detections,
                    "detection_time": detection_time
                })
        except WebSocketDisconnect:
            pass

# backend/main.py
from fastapi import FastAPI, Request, Form, UploadFile, File, Body, Query, BackgroundTasks, APIRouter
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.templating import Jinja2Templates
import asyncio

import os
import re
import shutil
import cv2
import json
import subprocess
import threading
import time
from glob import glob
from pathlib import Path
from typing import List, Dict, Any

from ultralytics import YOLO
import base64
import numpy as np
import torch
from pathlib import Path

router = APIRouter()
templates = Jinja2Templates(directory="backend/templates")

# Simple in-memory log store for demo
training_logs = []
training_logs_lock = threading.Lock()

# ------------------------
# Configuration / Globals
# ------------------------
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
PROJECTS_DIR = BASE_DIR / "projects_data"
os.makedirs(PROJECTS_DIR, exist_ok=True)

# Path to base YOLO weights for transfer/training start
PRETRAINED_WEIGHTS = ROOT_DIR / "yolov8n.pt"
BASE_WEIGHTS = str(PRETRAINED_WEIGHTS)

# Pick device once
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# Cache for loaded models
MODEL_CACHE = {}

def get_model(key: str):
    """
    key: 'pretrained' OR exact project folder name (e.g., 'Test yayy')
    Returns a cached YOLO model instance.
    """
    if key in MODEL_CACHE:
        return MODEL_CACHE[key]
    if key == "pretrained":
        weights = PRETRAINED_WEIGHTS
    else:
        weights = PROJECTS_DIR / key / "models" / "autolabel_runs" / "exp" / "weights" / "best.pt"
    if not weights.exists():
        raise FileNotFoundError(f"Model weights not found: {weights}")
    model = YOLO(str(weights))
    try:
        model.to(DEVICE)
    except Exception:
        pass
    MODEL_CACHE[key] = model
    return model

def run_yolo(model, img, conf_thresh=0.35):
    results = model(img, verbose=False, device=DEVICE, conf=conf_thresh)
    dets = []
    names = getattr(model, "names", {}) or {}
    for r in results:
        for box in r.boxes:
            try:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
            except Exception:
                x1, y1, x2, y2 = map(float, box.xyxy)
            w = x2 - x1
            h = y2 - y1
            conf = float(box.conf[0]) if hasattr(box, "conf") and hasattr(box.conf, "__getitem__") else float(box.conf)
            if conf < conf_thresh:
                continue
            cls = int(box.cls[0]) if hasattr(box, "cls") and hasattr(box.cls, "__getitem__") else int(box.cls)
            label = names.get(cls, str(cls))
            dets.append({
                "x": int(x1), "y": int(y1), "width": int(w), "height": int(h),
                "label": label, "confidence": conf
            })
    return dets

# Training background state
_training_status: Dict[str, str] = {}
_training_lock = threading.Lock()


app = FastAPI()
app.mount("/static", StaticFiles(directory="backend/static"), name="static")
app.mount("/projects_data", StaticFiles(directory=PROJECTS_DIR), name="projects_data")
app.include_router(router)
add_websocket_endpoint(app)

# ------------------------
# Utility helpers
# ------------------------
def list_projects() -> List[str]:
    return [
        name for name in os.listdir(PROJECTS_DIR)
        if os.path.isdir(os.path.join(PROJECTS_DIR, name))
    ]

def safe_makedirs(path: str):
    os.makedirs(path, exist_ok=True)

def save_json(path: str, data: Any):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

def read_json(path: str):
    with open(path, "r") as f:
        return json.load(f)

def get_frames_dir(project_name: str):
    return os.path.join(PROJECTS_DIR, project_name, "frames")

def get_labels_dir(project_name: str):
    return os.path.join(PROJECTS_DIR, project_name, "labels")

def list_frame_files(project_name: str) -> List[str]:
    fd = get_frames_dir(project_name)
    if not os.path.exists(fd):
        return []
    # return sorted by filename
    return sorted([f for f in os.listdir(fd) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

# ------------------------
# ROUTES: project management
# ------------------------
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("home.html", {"request": request})

@app.get("/projects", response_class=HTMLResponse)
async def list_projects_route(request: Request):
    projects = list_projects()
    return templates.TemplateResponse("projects/index.html", {"request": request, "projects": projects})

@app.post("/projects/create")
async def create_project(request: Request, project_name: str = Form(...)):
    if not re.match(r"^[\w\s-]+$", project_name):
        project_name = project_name.strip()
        return RedirectResponse("/projects", status_code=303)

    project_path = os.path.join(PROJECTS_DIR, project_name)
    safe_makedirs(project_path)
    return RedirectResponse("/projects", status_code=303)

@app.post("/projects/{project_name}/delete")
async def delete_project(project_name: str):
    project_path = os.path.join(PROJECTS_DIR, project_name)
    if os.path.exists(project_path) and os.path.isdir(project_path):
        try:
            shutil.rmtree(project_path)
        except Exception as e:
            print(f"Error deleting project folder: {e}")
    return RedirectResponse("/projects", status_code=303)

@app.get("/projects/{project_name}", response_class=HTMLResponse)
async def project_dashboard(request: Request, project_name: str):
    return templates.TemplateResponse("projects/project_dashboard.html", {
        "request": request,
        "project_name": project_name
    })

# ------------------------
# ROUTES: uploads / frames
# ------------------------
@app.post("/projects/{project_name}/upload")
async def handle_upload(
    request: Request,
    project_name: str,
    file: UploadFile = File(...),
    fps: str = Form(...)
):
    project_path = os.path.join(PROJECTS_DIR, project_name)
    uploads_dir = os.path.join(project_path, "uploads")
    frames_dir = os.path.join(project_path, "frames")

    safe_makedirs(uploads_dir)
    file_location = os.path.join(uploads_dir, file.filename)

    # Save uploaded file
    with open(file_location, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # If video, extract frames
    video_extensions = [".mp4", ".avi", ".mov", ".mkv"]
    ext = os.path.splitext(file.filename)[1].lower()

    if ext in video_extensions:
        safe_makedirs(frames_dir)

        # Clear old frames
        for old_frame in os.listdir(frames_dir):
            os.remove(os.path.join(frames_dir, old_frame))

        cap = cv2.VideoCapture(file_location)
        if not cap.isOpened():
            print("Error: Cannot open video file for frame extraction!")
        else:
            video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            frame_count = 0
            saved_count = 0
            success, image = cap.read()

            if fps.lower() == "all":
                interval = 1
            else:
                try:
                    target_fps = float(fps)
                    interval = max(int(video_fps / target_fps), 1) if target_fps > 0 else 1
                except Exception:
                    interval = 1

            while success:
                if frame_count % interval == 0:
                    frame_filename = os.path.join(frames_dir, f"frame_{saved_count:05d}.jpg")
                    cv2.imwrite(frame_filename, image)
                    saved_count += 1
                frame_count += 1
                success, image = cap.read()
            cap.release()

    return RedirectResponse(f"/projects/{project_name}/upload", status_code=303)

@app.get("/projects/{project_name}/upload", response_class=HTMLResponse)
async def upload(request: Request, project_name: str):
    uploads_dir = os.path.join(PROJECTS_DIR, project_name, "uploads")
    frames_dir = os.path.join(PROJECTS_DIR, project_name, "frames")

    safe_makedirs(uploads_dir)

    uploaded_files = []
    if os.path.exists(uploads_dir):
        uploaded_files = os.listdir(uploads_dir)

    frame_files = []
    if os.path.exists(frames_dir):
        frame_files = list_frame_files(project_name)

    return templates.TemplateResponse("projects/upload.html", {
        "request": request,
        "project_name": project_name,
        "uploaded_files": uploaded_files,
        "frame_files": frame_files,
    })

# ------------------------
# ROUTES: annotate page loader / save / load
# ------------------------
@app.get("/projects/{project_name}/annotate", response_class=HTMLResponse)
async def annotate(request: Request, project_name: str):
    frames_dir = os.path.join(PROJECTS_DIR, project_name, "frames")
    frame_files = []
    if os.path.exists(frames_dir):
        frame_files = sorted(os.listdir(frames_dir))
    return templates.TemplateResponse("projects/annotate.html", {
        "request": request,
        "project_name": project_name,
        "frame_files": frame_files,
    })

@app.get("/projects/{project_name}/annotate/load/{frame_file}")
async def load_annotation(project_name: str, frame_file: str):
    labels_dir = get_labels_dir(project_name)
    safe_makedirs(labels_dir)

    json_path = os.path.join(labels_dir, os.path.splitext(frame_file)[0] + ".json")
    txt_path = os.path.join(labels_dir, os.path.splitext(frame_file)[0] + ".txt")

    if os.path.exists(json_path):
        try:
            return read_json(json_path)
        except Exception:
            return JSONResponse(status_code=500, content={"error": "Failed to read JSON annotation."})

    if os.path.exists(txt_path):
        # convert YOLO .txt to pixel boxes + labels (best-effort)
        frame_path = os.path.join(get_frames_dir(project_name), frame_file)
        img = cv2.imread(frame_path)
        if img is None:
            return JSONResponse(status_code=500, content={"error": "Failed to load frame image"})

        img_h, img_w = img.shape[:2]
        boxes = []
        # If we have a trained model names file (data.yaml), try to load classes list
        classes = None
        data_yaml = os.path.join(PROJECTS_DIR, project_name, "data.yaml")
        if os.path.exists(data_yaml):
            try:
                with open(data_yaml, "r") as f:
                    dd = f.read()
                # crude parse of classes line if present (we'll try JSON load style)
                # fallback: leave class ids as strings
            except Exception:
                pass

        with open(txt_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                class_id = int(float(parts[0]))
                x_center = float(parts[1])
                y_center = float(parts[2])
                w = float(parts[3])
                h = float(parts[4])

                label = str(class_id)
                # If we have a mapping in data.yaml, try to map (best-effort)
                # We'll keep label as numeric id if not available.

                x = (x_center - w/2) * img_w
                y = (y_center - h/2) * img_h
                width = w * img_w
                height = h * img_h

                boxes.append({
                    "x": x,
                    "y": y,
                    "width": width,
                    "height": height,
                    "label": label
                })
        return {"frame": frame_file, "boxes": boxes}

    # No annotation found
    return {"frame": frame_file, "boxes": []}

@app.post("/projects/{project_name}/annotate/save")

async def save_annotation(
    project_name: str,
    annotation: dict = Body(...)
):
    frame_file = annotation.get("frame")
    fmt = annotation.get("format")
    boxes = annotation.get("boxes")

    # Default to 'json' if format is missing or invalid
    if not fmt or fmt not in ["json", "yolov8"]:
        fmt = "json"

    if not frame_file or boxes is None:
        return JSONResponse(status_code=400, content={"error": "Invalid annotation data"})

    project_path = os.path.join(PROJECTS_DIR, project_name)
    frames_dir = os.path.join(project_path, "frames")
    labels_dir = os.path.join(project_path, "labels")
    safe_makedirs(labels_dir)

    frame_path = os.path.join(frames_dir, frame_file)
    if not os.path.exists(frame_path):
        return JSONResponse(status_code=404, content={"error": "Frame file not found"})

    img = cv2.imread(frame_path)
    if img is None:
        return JSONResponse(status_code=500, content={"error": "Failed to load frame image"})

    img_h, img_w = img.shape[:2]

    label_filename = os.path.splitext(frame_file)[0] + ".txt"
    label_path = os.path.join(labels_dir, label_filename)

    try:
        # Save JSON always if chosen or by default
        if fmt == "json":
            json_path = os.path.splitext(label_path)[0] + ".json"
            save_json(json_path, {"frame": frame_file, "boxes": boxes})

        # YOLOv8 format: class_id x_center y_center w h (relative)
        if fmt == "yolov8":
            classes_map_path = os.path.join(project_path, "classes_map.json")
            if os.path.exists(classes_map_path):
                with open(classes_map_path, "r") as f:
                    classes_list = json.load(f)
            else:
                classes_set = set()
                for other in os.listdir(labels_dir):
                    if other.endswith(".json"):
                        try:
                            data = read_json(os.path.join(labels_dir, other))
                            for b in data.get("boxes", []):
                                classes_set.add(b.get("label", ""))
                        except Exception:
                            pass
                for b in boxes:
                    classes_set.add(b.get("label", ""))
                classes_list = [c for c in sorted(classes_set) if c]
                with open(classes_map_path, "w") as f:
                    json.dump(classes_list, f, indent=2)

            label_to_id = {label: idx for idx, label in enumerate(classes_list)}

            lines = []
            for box in boxes:
                label = box.get("label", "")
                class_id = label_to_id.get(label, 0)
                x = box["x"]
                y = box["y"]
                w = box["width"]
                h = box["height"]

                x_center = (x + w / 2) / img_w
                y_center = (y + h / 2) / img_h
                norm_w = w / img_w
                norm_h = h / img_h

                lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")

            with open(label_path, "w") as f:
                f.write("\n".join(lines))

        # Also store a JSON for easier reload/editing
        json_path = os.path.splitext(label_path)[0] + ".json"
        save_json(json_path, {"frame": frame_file, "boxes": boxes})

        return {"message": f"Annotation saved in {fmt.upper()} format for {frame_file}"}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

# ------------------------
# ROUTES: auto-label (pretrained detector)
# ------------------------
@app.get("/projects/{project_name}/annotate/auto_label/{frame_file}")
async def auto_label(project_name: str, frame_file: str, allowed_labels: str = Query(None)):
    frame_path = os.path.join(PROJECTS_DIR, project_name, "frames", frame_file)
    if not os.path.exists(frame_path):
        return JSONResponse(status_code=404, content={"error": "Frame not found"})

    img = cv2.imread(frame_path)
    if img is None:
        return JSONResponse(status_code=500, content={"error": "Failed to read frame"})

    allowed = set()
    if allowed_labels:
        allowed = set(label.strip() for label in allowed_labels.split(','))

    model = get_model("pretrained")
    results = model(img)

    detections = []
    for r in results:
        for box in r.boxes:
            try:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
            except Exception:
                coords = list(map(float, box.xyxy))
                x1, y1, x2, y2 = coords
            conf = float(box.conf[0]) if hasattr(box, "conf") else float(box.conf)
            cls = int(box.cls[0]) if hasattr(box.cls, "cls") else int(box.cls)
            label = model.names.get(cls, str(cls))
            w = x2 - x1
            h = y2 - y1

            if conf < 0.3:
                continue

            if allowed and label not in allowed:
                continue

            detections.append({
                "x": x1,
                "y": y1,
                "width": w,
                "height": h,
                "label": label,
                "confidence": conf
            })

    return {"frame": frame_file, "detections": detections}

# ------------------------
# ROUTES: batch detector (pretrained) - optional
# ------------------------
@app.post("/projects/{project_name}/annotate/auto_label_batch")
async def auto_label_batch(project_name: str):
    frames_dir = get_frames_dir(project_name)
    if not os.path.exists(frames_dir):
        return JSONResponse(status_code=404, content={"error": "Frames directory not found"})

    frame_files = sorted(list_frame_files(project_name))
    all_detections = {}

    model = get_model("pretrained")
    for frame_file in frame_files:
        frame_path = os.path.join(frames_dir, frame_file)
        img = cv2.imread(frame_path)
        if img is None:
            continue

        results = model(img)
        detections = []
        for r in results:
            for box in r.boxes:
                try:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                except Exception:
                    coords = list(map(float, box.xyxy))
                    x1, y1, x2, y2 = coords
                conf = float(box.conf[0]) if hasattr(box, "conf") else float(box.conf)
                cls = int(box.cls[0]) if hasattr(box.cls, "cls") else int(box.cls)
                label = model.names.get(cls, str(cls))
                w = x2 - x1
                h = y2 - y1
                if conf < 0.3:
                    continue
                detections.append({
                    "x": x1,
                    "y": y1,
                    "width": w,
                    "height": h,
                    "label": label,
                    "confidence": conf
                })
        all_detections[frame_file] = detections

    return {"project": project_name, "all_detections": all_detections}

# ------------------------
# TRAIN FROM MANUAL LABELS -> produce model -> run inference on unlabeled frames
# ------------------------
def _prepare_dataset_for_training(project_name: str, output_dataset_dir: str, val_split: float = 0.2):
    """
    Copy images and YOLO-format labels for frames that already have .txt or .json annotations.
    Produces dataset structure:
      output_dataset_dir/
        images/train, images/val
        labels/train, labels/val
      and a data.yaml describing the dataset and classes
    Returns list of classes used.
    """
    frames_dir = get_frames_dir(project_name)
    labels_dir = get_labels_dir(project_name)

    safe_makedirs(output_dataset_dir)
    images_train = os.path.join(output_dataset_dir, "images", "train")
    images_val = os.path.join(output_dataset_dir, "images", "val")
    labels_train = os.path.join(output_dataset_dir, "labels", "train")
    labels_val = os.path.join(output_dataset_dir, "labels", "val")

    for d in (images_train, images_val, labels_train, labels_val):
        safe_makedirs(d)

    # Gather frames that have annotations (json or txt)
    labeled_frames = []
    for filename in sorted(os.listdir(frames_dir) if os.path.exists(frames_dir) else []):
        base, ext = os.path.splitext(filename)
        json_path = os.path.join(labels_dir, base + ".json")
        txt_path = os.path.join(labels_dir, base + ".txt")
        if os.path.exists(json_path) or os.path.exists(txt_path):
            labeled_frames.append(filename)

    # if no labeled frames, return empty
    if not labeled_frames:
        return [], []

    # Build classes set by reading all label jsons if present, otherwise attempt to parse txt -> numeric ids
    classes_set = []
    classes_order = []

    # First try to find a saved classes_map in project root (classes_map.json)
    classes_map_path = os.path.join(PROJECTS_DIR, project_name, "classes_map.json")
    if os.path.exists(classes_map_path):
        try:
            with open(classes_map_path, "r") as f:
                classes_order = json.load(f)
        except Exception:
            classes_order = []

    # If still empty, collect labels from json files
    if not classes_order:
        classes = set()
        for f in labeled_frames:
            base = os.path.splitext(f)[0]
            json_p = os.path.join(labels_dir, base + ".json")
            if os.path.exists(json_p):
                try:
                    data = read_json(json_p)
                    for b in data.get("boxes", []):
                        label = b.get("label", "")
                        if label:
                            classes.add(label)
                except Exception:
                    pass
        classes_order = sorted(list(classes))

    # If classes_order still empty, we will treat classes as numeric ids encountered in txt
    if not classes_order:
        # naive: scan txt files for unique class ids
        ids = set()
        for f in labeled_frames:
            base = os.path.splitext(f)[0]
            txt_p = os.path.join(labels_dir, base + ".txt")
            if os.path.exists(txt_p):
                try:
                    with open(txt_p, "r") as fh:
                        for line in fh:
                            parts = line.strip().split()
                            if parts:
                                ids.add(int(float(parts[0])))
                except Exception:
                    pass
        classes_order = [str(i) for i in sorted(ids)]

    # Now split labeled_frames into train/val
    split_at = int(len(labeled_frames) * (1 - val_split))
    train_frames = labeled_frames[:split_at]
    val_frames = labeled_frames[split_at:] if split_at < len(labeled_frames) else []

    # Copy images and create corresponding labels in YOLO format under new dataset structure.
    for target_list, images_dest, labels_dest in [(train_frames, images_train, labels_train), (val_frames, images_val, labels_val)]:
        for fname in target_list:
            src_img = os.path.join(frames_dir, fname)
            dst_img = os.path.join(images_dest, fname)
            shutil.copy2(src_img, dst_img)

            # Copy txt if exists, otherwise try to convert from json
            base = os.path.splitext(fname)[0]
            src_txt = os.path.join(labels_dir, base + ".txt")
            src_json = os.path.join(labels_dir, base + ".json")
            dst_txt = os.path.join(labels_dest, base + ".txt")

            if os.path.exists(src_txt):
                shutil.copy2(src_txt, dst_txt)
            elif os.path.exists(src_json):
                # convert JSON boxes (pixel coords) to YOLO relative
                try:
                    data = read_json(src_json)
                    img = cv2.imread(src_img)
                    ih, iw = img.shape[:2]
                    lines = []
                    for b in data.get("boxes", []):
                        lbl = b.get("label", "")
                        # determine class id
                        if lbl in classes_order:
                            class_id = classes_order.index(lbl)
                        else:
                            # if label unknown, add to classes_order
                            classes_order.append(lbl)
                            class_id = classes_order.index(lbl)
                        x = b["x"]
                        y = b["y"]
                        w = b["width"]
                        h = b["height"]
                        x_center = (x + w/2) / iw
                        y_center = (y + h/2) / ih
                        lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w/iw:.6f} {h/ih:.6f}")
                    with open(dst_txt, "w") as f:
                        f.write("\n".join(lines))
                except Exception:
                    pass
            else:
                # no annotation source found; skip
                pass

    # write data.yaml
    data_yaml = os.path.join(output_dataset_dir, "data.yaml")
    dataset_info = {
        "train": os.path.join(output_dataset_dir, "images", "train"),
        "val": os.path.join(output_dataset_dir, "images", "val"),
        "nc": len(classes_order),
        "names": classes_order
    }
    # Save YAML - since we don't import yaml library, write simple yaml manually
    with open(data_yaml, "w") as f:
        f.write(f"train: {dataset_info['train']}\n")
        f.write(f"val: {dataset_info['val']}\n")
        f.write(f"nc: {dataset_info['nc']}\n")
        f.write("names: [")
        f.write(", ".join([f"'{n}'" for n in dataset_info['names']]))
        f.write("]\n")

    # Also save classes_map at project root for future reference
    classes_map_path = os.path.join(PROJECTS_DIR, project_name, "classes_map.json")
    with open(classes_map_path, "w") as f:
        json.dump(classes_order, f, indent=2)

    return data_yaml, classes_order

def _background_train(project_name: str, epochs: int = 20, imgsz:int=640):
    """
    Prepares a dataset from manual annotations and trains a YOLO model in background.
    Saves the best weights to project/models/auto_model.pt
    """
    project_path = os.path.join(PROJECTS_DIR, project_name)
    dataset_dir = os.path.join(project_path, "yolo_dataset")
    models_dir = os.path.join(project_path, "models")
    safe_makedirs(models_dir)

    with _training_lock:
        _training_status[project_name] = "Preparing dataset..."

    data_yaml, classes = _prepare_dataset_for_training(project_name, dataset_dir, val_split=0.2)
    if not os.path.exists(data_yaml):
        with _training_lock:
            _training_status[project_name] = "Dataset preparation failed or no labeled images."
        return

    with _training_lock:
        _training_status[project_name] = f"Starting training on {len(classes)} classes..."

    try:
        # instantiate a fresh model from base weights for training
        train_model = YOLO(BASE_WEIGHTS)

        # set up save path
        save_dir = os.path.join(models_dir, "autolabel_runs")
        safe_makedirs(save_dir)

        # call train - use small epoch count by default; user can change later
        # this uses ultralytics YOLO.train API - may need adapting for your ultralytics version
        train_model.train(data=data_yaml, epochs=epochs, imgsz=imgsz, project=save_dir, name="exp", exist_ok=True)

        # Save the last/best weights path - ultralytics will place weights under save_dir/exp/weights/best.pt
        candidate_best = os.path.join(save_dir, "exp", "weights", "best.pt")
        candidate_last = os.path.join(save_dir, "exp", "weights", "last.pt")
        out_weights = os.path.join(models_dir, "auto_model.pt")
        if os.path.exists(candidate_best):
            shutil.copy2(candidate_best, out_weights)
        elif os.path.exists(candidate_last):
            shutil.copy2(candidate_last, out_weights)

        with _training_lock:
            _training_status[project_name] = "Training finished. Model saved to models/auto_model.pt"
    except Exception as e:
        with _training_lock:
            _training_status[project_name] = f"Training failed: {str(e)}"

@app.post("/projects/{project_name}/autolabel/train")
async def autolabel_train(project_name: str, background_tasks: BackgroundTasks, epochs: int = 20, imgsz:int=640):
    """
    Start training a small model from manual labels. Runs in background.
    Requires at least some manually labeled frames.
    """
    # Check there are enough manual labels (default threshold 5)
    labels_dir = get_labels_dir(project_name)
    count = 0
    if os.path.exists(labels_dir):
        for f in os.listdir(labels_dir):
            if f.endswith(".json") or f.endswith(".txt"):
                count += 1
    if count < 1:
        return JSONResponse(status_code=400, content={"error": "No manual labels found. Label some frames before training."})

    with _training_lock:
        _training_status[project_name] = "Queued for training..."

    background_tasks.add_task(_background_train, project_name, epochs, imgsz)
    return {"message": "Training started in background", "status_endpoint": f"/projects/{project_name}/train/status"}

@app.get("/projects/{project_name}/train/status")
async def training_status(project_name: str):
    with _training_lock:
        status = _training_status.get(project_name, "No training activity.")
    return {"project": project_name, "status": status}

# ------------------------
# ROUTE: run inference using trained model (and save results)
# ------------------------
@app.post("/projects/{project_name}/autolabel/predict_and_save")
async def autolabel_predict_and_save(project_name: str, conf_thres: float = 0.1, force_overwrite: bool = False):
    """
    Uses models/auto_model.pt if present, otherwise error.
    Runs inference on all frames and saves YOLO txt and json annotations for frames that don't already have labels
    (or overwrite if force_overwrite=True).
    """
    models_dir = os.path.join(PROJECTS_DIR, project_name, "models")
    trained_weights = os.path.join(models_dir, "auto_model.pt")
    if not os.path.exists(trained_weights):
        return JSONResponse(status_code=404, content={"error": "Trained model not found. Train first or set force True."})

    # load class names from classes_map.json
    classes_map_path = os.path.join(PROJECTS_DIR, project_name, "classes_map.json")
    classes_list = []
    if os.path.exists(classes_map_path):
        with open(classes_map_path, "r") as f:
            classes_list = json.load(f)

    model_t = YOLO(trained_weights)

    frames = list_frame_files(project_name)
    labels_dir = get_labels_dir(project_name)
    saved = 0

    import logging
    logger = logging.getLogger("autolabel")
    for f in frames:
        base = os.path.splitext(f)[0]
        json_path = os.path.join(labels_dir, base + ".json")
        txt_path = os.path.join(labels_dir, base + ".txt")

        if (os.path.exists(txt_path) or os.path.exists(json_path)) and not force_overwrite:
            logger.info(f"Skipping {f}: already labeled.")
            continue

        frame_path = os.path.join(get_frames_dir(project_name), f)
        img = cv2.imread(frame_path)
        if img is None:
            logger.warning(f"Could not read image {frame_path}")
            continue

        results = model_t.predict(img, conf=conf_thres, imgsz=640, verbose=False)

        detections = []
        for r in results:
            for box in r.boxes:
                try:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                except Exception:
                    coords = list(map(float, box.xyxy))
                    x1, y1, x2, y2 = coords
                conf = float(box.conf[0]) if hasattr(box, "conf") else float(box.conf)
                cls = int(box.cls[0]) if hasattr(box.cls, "cls") else int(box.cls)
                label = classes_list[cls] if classes_list and cls < len(classes_list) else (str(cls) if not model_t.names else model_t.names.get(cls, str(cls)))
                w = x2 - x1
                h = y2 - y1
                if conf < conf_thres:
                    continue
                detections.append({
                    "x": float(x1),
                    "y": float(y1),
                    "width": float(w),
                    "height": float(h),
                    "label": label,
                    "confidence": float(conf)
                })
        logger.info(f"Frame {f}: {len(detections)} detections.")
        safe_makedirs(labels_dir)
        save_json(json_path, {"frame": f, "boxes": detections})
        lines = []
        for d in detections:
            lab = d["label"]
            if classes_list and lab in classes_list:
                cid = classes_list.index(lab)
            else:
                cid = 0
            x = d["x"]
            y = d["y"]
            w = d["width"]
            h = d["height"]
            ih, iw = img.shape[:2]
            x_center = (x + w/2) / iw
            y_center = (y + h/2) / ih
            lines.append(f"{cid} {x_center:.6f} {y_center:.6f} {w/iw:.6f} {h/ih:.6f}")
        with open(txt_path, "w") as fh:
            fh.write("\n".join(lines))
        saved += 1

    return {"project": project_name, "saved_labels": saved}

# ------------------------
# Combined: train from manual labels if enough, then auto-predict and save
# ------------------------
@app.post("/projects/{project_name}/autolabel/fit_and_predict")
async def fit_and_predict(project_name: str, background_tasks: BackgroundTasks, min_manual: int = 5, epochs: int = 20):
    """
    Workflow:
      1. Check how many frames have manual annotations (JSON or TXT).
      2. If < min_manual return message requiring manual labeling.
      3. Start training in background (non-blocking). After training completes, inference must be triggered separately
         OR the frontend can poll training status and then call /autolabel/predict_and_save.
    Note: training runs asynchronously; if you want training + predict in one request, you'd need blocking call.
    """
    labels_dir = get_labels_dir(project_name)
    count = 0
    if os.path.exists(labels_dir):
        for f in os.listdir(labels_dir):
            if f.endswith(".json") or f.endswith(".txt"):
                count += 1

    if count < min_manual:
        return JSONResponse(status_code=400, content={"error": f"Please manually label at least {min_manual} frames first. Currently labeled: {count}"})

    # enqueue background training
    with _training_lock:
        _training_status[project_name] = "Queued training (fit_and_predict)"

    background_tasks.add_task(_background_train, project_name, epochs)
    return {"message": "Training started in background. After training completes, call /autolabel/predict_and_save or the frontend can auto-call it when training status shows finished."}

# ------------------------
# TRAIN START (generic) and TRAIN STATUS route already created earlier for compatibility
# ------------------------


@app.get("/projects/{project_name}/train", response_class=HTMLResponse)
async def train_page(request: Request, project_name: str):
    return templates.TemplateResponse("projects/train.html", {"request": request, "project_name": project_name})

# Change run_real_training_task to a regular function (not async)
def run_real_training_task(project_name: str, epochs: int = 20):
    try:
        with training_logs_lock:
            training_logs.clear()
            training_logs.append("Preparing dataset...")
        dataset_dir = os.path.join(PROJECTS_DIR, project_name, "yolo_dataset")
        models_dir = os.path.join(PROJECTS_DIR, project_name, "models")
        os.makedirs(models_dir, exist_ok=True)
        data_yaml, classes = _prepare_dataset_for_training(project_name, dataset_dir, val_split=0.2)
        if not os.path.exists(data_yaml):
            with training_logs_lock:
                training_logs.append("Dataset preparation failed or no labeled images.")
            return
        with training_logs_lock:
            training_logs.append(f"Starting training on {len(classes)} classes...")
        save_dir = os.path.join(models_dir, "autolabel_runs")
        os.makedirs(save_dir, exist_ok=True)
        command = [
            "yolo", "train",
            f"data={data_yaml}",
            f"model={BASE_WEIGHTS}",
            f"epochs={epochs}",
            f"imgsz=640",
            f"project={save_dir}",
            "name=exp",
            "exist_ok=True"
        ]
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            with training_logs_lock:
                training_logs.append(line.strip())
        process.wait()
        candidate_best = os.path.join(save_dir, "exp", "weights", "best.pt")
        candidate_last = os.path.join(save_dir, "exp", "weights", "last.pt")
        out_weights = os.path.join(models_dir, "auto_model.pt")
        if os.path.exists(candidate_best):
            shutil.copy2(candidate_best, out_weights)
        elif os.path.exists(candidate_last):
            shutil.copy2(candidate_last, out_weights)
        with training_logs_lock:
            training_logs.append("Training complete!")
    except Exception as e:
        with training_logs_lock:
            training_logs.append(f"Training failed: {str(e)}")

@app.get("/projects/{project_name}/train/logs")
async def get_training_logs(project_name: str):
    with training_logs_lock:
        return JSONResponse({"logs": training_logs})

@app.get("/detect", response_class=HTMLResponse)
async def detect(request: Request):
    return templates.TemplateResponse("detect.html", {"request": request})

def iou(a, b):
    xA = max(a['x'], b['x'])
    yA = max(a['y'], b['y'])
    xB = min(a['x'] + a['width'], b['x'] + b['width'])
    yB = min(a['y'] + a['height'], b['y'] + b['height'])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = a['width'] * a['height']
    areaB = b['width'] * b['height']
    denom = areaA + areaB - inter
    return (inter / denom) if denom > 0 else 0.0

@app.post("/detect/frame")
async def detect_frame(data: dict = Body(...)):
    image_data = data.get("image")
    if not image_data or not image_data.startswith("data:image"):
        return JSONResponse({"error": "Invalid image data"}, status_code=400)
    header, encoded = image_data.split(',', 1)
    try:
        img_bytes = base64.b64decode(encoded)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except Exception:
        return JSONResponse({"error": "Failed to decode image"}, status_code=400)
    if img is None:
        return JSONResponse({"error": "Failed to decode image"}, status_code=400)

    use_pretrained = bool(data.get("use_pretrained", False))
    user_models = data.get("user_models", [])
    priority_model = data.get("priority_model")

    requested = []
    if use_pretrained:
        requested.append("pretrained")
    requested.extend([m for m in user_models if m and isinstance(m, str)])
    if priority_model in requested:
        requested.remove(priority_model)
        requested.insert(0, priority_model)

    results_by_model = {}
    for key in requested:
        try:
            model = get_model(key)
            results_by_model[key] = run_yolo(model, img, conf_thresh=0.35)
        except FileNotFoundError:
            results_by_model[key] = []
        except Exception:
            results_by_model[key] = []

    if priority_model in results_by_model:
        order = [priority_model] + [k for k in requested if k != priority_model]
    else:
        order = requested

    merged = []
    used = []
    for key in order:
        for det in results_by_model.get(key, []):
            if all(iou(det, u) < 0.5 for u in used):
                det["model"] = key
                merged.append(det)
                used.append(det)

    return {"detections": merged}

@app.get("/api/projects")
async def api_projects():
    items = []
    for p in PROJECTS_DIR.iterdir():
        if p.is_dir():
            items.append(p.name)
    return {"projects": items}

@app.post("/projects/{project_name}/annotate/auto_annotate")
async def auto_annotate_frame(project_name: str, frame_file: str = Body(...), model_type: str = Body("pretrained")):
    """
    Auto-annotate a single frame using either pretrained or user-trained model.
    """
    frame_path = os.path.join(PROJECTS_DIR, project_name, "frames", frame_file)
    if not os.path.exists(frame_path):
        return JSONResponse(status_code=404, content={"error": "Frame not found"})

    img = cv2.imread(frame_path)
    if img is None:
        return JSONResponse(status_code=500, content={"error": "Failed to read frame"})

    # Resize image for faster inference
    img = cv2.resize(img, (640, 640))

    import time
    start_time = time.time()
    # Always use get_model for both model types
    key = "pretrained" if model_type == "pretrained" else project_name
    model = get_model(key)
    # Load class names
    if key == "pretrained":
        class_names = model.names
    else:
        classes_map_path = os.path.join(PROJECTS_DIR, project_name, "classes_map.json")
        if os.path.exists(classes_map_path):
            with open(classes_map_path, "r") as f:
                class_names = json.load(f)
        else:
            class_names = model.names

    results = model(img)
    detection_time = time.time() - start_time
    print(f"Detection time for frame {frame_file} using model_type '{model_type}': {detection_time:.3f} seconds")
    detections = []
    for r in results:
        for box in r.boxes:
            try:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
            except Exception:
                coords = list(map(float, box.xyxy))
                x1, y1, x2, y2 = coords
            conf = float(box.conf[0]) if hasattr(box, "conf") else float(box.conf)
            cls = int(box.cls[0]) if hasattr(box.cls, "__getitem__") else int(box.cls)
            label = class_names[cls] if class_names and cls < len(class_names) else str(cls)
            w = x2 - x1
            h = y2 - y1
            if conf < 0.3:
                continue
            detections.append({
                "x": float(x1),
                "y": float(y1),
                "width": float(w),
                "height": float(h),
                "label": label,
                "confidence": float(conf)
            })

    # Save annotation as JSON and YOLO txt
    labels_dir = get_labels_dir(project_name)
    safe_makedirs(labels_dir)
    base = os.path.splitext(frame_file)[0]
    json_path = os.path.join(labels_dir, base + ".json")
    txt_path = os.path.join(labels_dir, base + ".txt")
    save_json(json_path, {"frame": frame_file, "boxes": detections})
    # YOLO txt
    img_h, img_w = 640, 640  # resized
    lines = []
    for d in detections:
        lab = d["label"]
        if class_names and lab in class_names:
            cid = class_names.index(lab)
        else:
            cid = 0
        x = d["x"]
        y = d["y"]
        w = d["width"]
        h = d["height"]
        x_center = (x + w/2) / img_w
        y_center = (y + h/2) / img_h
        lines.append(f"{cid} {x_center:.6f} {y_center:.6f} {w/img_w:.6f} {h/img_h:.6f}")
    with open(txt_path, "w") as fh:
        fh.write("\n".join(lines))

    return {"frame": frame_file, "detections": detections}

# Bulk auto-annotate endpoint
@app.post("/projects/{project_name}/annotate/bulk_auto_annotate")
async def bulk_auto_annotate(project_name: str, model_type: str = Body("pretrained"), overwrite: bool = Body(False)):
    """
    Auto-annotate all frames in a project using selected model. Optionally overwrite existing labels.
    """
    frames_dir = get_frames_dir(project_name)
    if not os.path.exists(frames_dir):
        return JSONResponse(status_code=404, content={"error": "Frames directory not found"})
    frame_files = sorted(list_frame_files(project_name))
    labels_dir = get_labels_dir(project_name)
    safe_makedirs(labels_dir)

    # Always use get_model for both model types
    key = "pretrained" if model_type == "pretrained" else project_name
    model = get_model(key)
    if key == "pretrained":
        class_names = model.names
    else:
        classes_map_path = os.path.join(PROJECTS_DIR, project_name, "classes_map.json")
        if os.path.exists(classes_map_path):
            with open(classes_map_path, "r") as f:
                class_names = json.load(f)
        else:
            class_names = model.names

    bulk_results = {}
    import time
    for frame_file in frame_files:
        base = os.path.splitext(frame_file)[0]
        json_path = os.path.join(labels_dir, base + ".json")
        txt_path = os.path.join(labels_dir, base + ".txt")
        if (os.path.exists(json_path) or os.path.exists(txt_path)) and not overwrite:
            continue
        frame_path = os.path.join(frames_dir, frame_file)
        img = cv2.imread(frame_path)
        if img is None:
            continue
        # Resize image for faster inference
        img = cv2.resize(img, (640, 640))
        start_time = time.time()
        results = model(img)
        detection_time = time.time() - start_time
        print(f"Detection time for frame {frame_file} in bulk: {detection_time:.3f} seconds")
        detections = []
        for r in results:
            for box in r.boxes:
                try:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                except Exception:
                    coords = list(map(float, box.xyxy))
                    x1, y1, x2, y2 = coords
                conf = float(box.conf[0]) if hasattr(box, "conf") else float(box.conf)
                cls = int(box.cls[0]) if hasattr(box.cls, "__getitem__") else int(box.cls)
                label = class_names[cls] if class_names and cls < len(class_names) else str(cls)
                w = x2 - x1
                h = y2 - y1
                if conf < 0.3:
                    continue
                detections.append({
                    "x": float(x1),
                    "y": float(y1),
                    "width": float(w),
                    "height": float(h),
                    "label": label,
                    "confidence": float(conf)
                })
        # Save annotation as JSON and YOLO txt
        save_json(json_path, {"frame": frame_file, "boxes": detections})
        img_h, img_w = 640, 640  # resized
        lines = []
        for d in detections:
            lab = d["label"]
            if class_names and lab in class_names:
                cid = class_names.index(lab)
            else:
                cid = 0
            x = d["x"]
            y = d["y"]
            w = d["width"]
            h = d["height"]
            x_center = (x + w/2) / img_w
            y_center = (y + h/2) / img_h
            lines.append(f"{cid} {x_center:.6f} {y_center:.6f} {w/img_w:.6f} {h/img_h:.6f}")
        with open(txt_path, "w") as fh:
            fh.write("\n".join(lines))
        bulk_results[frame_file] = detections

    return {"project": project_name, "bulk_results": bulk_results}

# Define guided_auto_annotate before registering route

def guided_auto_annotate(project_name: str, frame_file: str = Body(...), iou_thresh: float = Body(0.5)):
    """
    Guided auto-annotation: use YOLOv8n pretrained detections, match to manual labels by IOU,
    keep only matching boxes and assign user label.
    """
    try:
        labels_dir = get_labels_dir(project_name)
        manual_boxes = []
        for fname in os.listdir(labels_dir):
            if fname.endswith('.json'):
                data = read_json(os.path.join(labels_dir, fname))
                for b in data.get('boxes', []):
                    manual_boxes.append({
                        'width': b['width'], 'height': b['height'], 'x': b['x'], 'y': b['y'], 'label': b['label']
                    })
        if not manual_boxes:
            return JSONResponse(status_code=400, content={"error": "No manual labels found. Please annotate some frames manually first."})
        frame_path = os.path.join(get_frames_dir(project_name), frame_file)
        img = cv2.imread(frame_path)
        if img is None:
            return JSONResponse(status_code=404, content={"error": "Frame not found or unreadable."})
        # Use cached pretrained model
        model = get_model("pretrained")
        results = model(img)
        detections = []
        def iou(boxA, boxB):
            xA = max(boxA['x'], boxB['x'])
            yA = max(boxA['y'], boxB['y'])
            xB = min(boxA['x']+boxA['width'], boxB['x']+boxB['width'])
            yB = min(boxA['y']+boxA['height'], b['y']+b['height'])
            interArea = max(0, xB - xA) * max(0, yB - yA)
            boxAArea = boxA['width'] * boxA['height']
            boxBArea = boxB['width'] * boxB['height']
            return interArea / float(boxAArea + boxBArea - interArea) if (boxAArea + boxBArea - interArea) > 0 else 0
        best_detection = None
        for r in results:
            for box in r.boxes:
                try:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                except Exception:
                    coords = list(map(float, box.xyxy))
                    x1, y1, x2, y2 = coords
                conf = float(box.conf[0]) if hasattr(box, "conf") else float(box.conf)
                w = x2 - x1
                h = y2 - y1
                candidate = {'x': x1, 'y': y1, 'width': w, 'height': h}
                best_iou = 0
                best_label = None
                for mbox in manual_boxes:
                    iou_val = iou(candidate, mbox)
                    if iou_val > best_iou:
                        best_iou = iou_val
                        best_label = mbox['label']
                if best_iou >= iou_thresh and best_label:
                    if best_detection is None or conf > best_detection['confidence']:
                        best_detection = {
                            'x': float(x1), 'y': float(y1), 'width': float(w), 'height': float(h), 'label': best_label, 'confidence': float(conf)
                        }
        detections = [best_detection] if best_detection else []
        labels_dir = get_labels_dir(project_name)
        safe_makedirs(labels_dir)
        base = os.path.splitext(frame_file)[0]
        json_path = os.path.join(labels_dir, base + ".json")
        txt_path = os.path.join(labels_dir, base + ".txt")
        save_json(json_path, {"frame": frame_file, "boxes": detections})
        img_h, img_w = img.shape[:2]
        lines = []
        for d in detections:
            lab = d["label"]
            label_set = list({mb['label'] for mb in manual_boxes})
            cid = label_set.index(lab) if lab in label_set else 0
            x = d["x"]
            y = d["y"]
            w = d["width"]
            h = d["height"]
            x_center = (x + w/2) / img_w
            y_center = (y + h/2) / img_h
            lines.append(f"{cid} {x_center:.6f} {y_center:.6f} {w/img_w:.6f} {h/img_h:.6f}")
        with open(txt_path, "w") as fh:
            fh.write("\n".join(lines))
        return {"frame": frame_file, "detections": detections}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

# Register guided auto-annotate route with app
app.add_api_route(
    "/projects/{project_name}/annotate/guided_auto_annotate",
    guided_auto_annotate,
    methods=["POST"],
)

# Add endpoint to serve a grid of annotated frames for review/approval
from fastapi.responses import HTMLResponse

@app.get("/projects/{project_name}/annotate/review_grid", response_class=HTMLResponse)
def review_grid(project_name: str, page: int = 1, page_size: int = 25):
    labels_dir = get_labels_dir(project_name)
    frames_dir = get_frames_dir(project_name)
    annotated = [f for f in os.listdir(labels_dir) if f.endswith('.json')]
    annotated.sort()
    start = (page-1)*page_size
    end = start+page_size
    grid_files = annotated[start:end]
    html = "<h2>Review Annotated Frames</h2><div style='display:flex;flex-wrap:wrap;'>"
    for fname in grid_files:
        base = os.path.splitext(fname)[0]
        img_path = os.path.join(frames_dir, base+".jpg")
        json_path = os.path.join(labels_dir, fname)
        boxes = read_json(json_path).get('boxes', [])
        img_url = f"/static/projects/{project_name}/frames/{base}.jpg"
        html += f"<div style='margin:8px;border:1px solid #ccc;padding:4px;'><img src='{img_url}' width='200'><br>"
        for b in boxes:
            html += f"<span style='color:blue;'>{b['label']}</span> "
        html += "</div>"
    html += "</div>"
    # Add pagination controls
    total = len(annotated)
    if end < total:
        html += f"<a href='/projects/{project_name}/annotate/review_grid?page={page+1}&page_size={page_size}'>Next</a> "
    if start > 0:
        html += f"<a href='/projects/{project_name}/annotate/review_grid?page={page-1}&page_size={page_size}'>Previous</a> "
    return html

# Add endpoint to stream training logs to frontend
from fastapi.responses import StreamingResponse
import subprocess

@app.post("/projects/{project_name}/annotate/start_training")
def start_training(project_name: str):
    # Build the training command (customize as needed)
    train_cmd = [
        "yolo", "task=detect", "mode=train",
        f"model=../yolov8n.pt",
        f"data=backend/projects_data/{project_name}/yolo_dataset/data.yaml",
        f"project=backend/projects_data/{project_name}/models/autolabel_runs",
        "epochs=20"
    ]
    def log_stream():
        proc = subprocess.Popen(train_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=".")
        for line in iter(proc.stdout.readline, ''):
            yield line.replace("\r", "<br>").replace("\n", "<br>")
        proc.stdout.close()
        proc.wait()
    return StreamingResponse(log_stream(), media_type="text/html")

# Fix: Register /projects/{project_name}/train/start as an app route for FastAPI
@app.post("/projects/{project_name}/train/start")
def start_training(project_name: str, epochs: int = 20):
    # Start training in background
    import threading
    t = threading.Thread(target=run_real_training_task, args=(project_name, epochs))
    t.start()
    with training_logs_lock:
        training_logs.clear()
        training_logs.append("Starting training...\n")
    return JSONResponse({"message": f"Training started for project {project_name} with {epochs} epochs"})
