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

Let me know if you want to add screenshots, usage examples, or more details!
