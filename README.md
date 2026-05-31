# 🚜 Tractor Detection & Water Filling Station Monitor

A robust, real-time computer vision system that connects to an RTSP stream (or local video), uses a custom-trained YOLO model to track vehicle presence with a consecutive-frame state machine, overlays a beautifully styled live HUD, logs events to an Excel-friendly local CSV, and syncs data to Supabase Database & Storage.

---

## Key Features

* **Real-time YOLO Tracking**: Incorporates consecutive-frame hysteresis (configurable arrival/departure thresholds) to confirm vehicle arrival and filling durations.
* **Supabase Database & Storage Integration**: 
  - Logs session details (date, duration, actual start time, and image URL) to `tractor_data` SQL table.
  - Automatically uploads a lossless/high-quality visual confirmation photo to `tractorimgs` storage bucket.
* **Premium WebP Image Compression**: Automatically downscales captured high-resolution frames to 1280px width and compresses them as `.webp` at 90% quality. Reduces cloud storage consumption by **99% (down to ~40KB per image)**, completely bypassing the `"413 Payload Too Large"` upload limits.
* **Headless Server Optimizations (`SHOW_LIVE_WINDOW=False`)**: Bypasses all GUI frame copying, drawing, and window rendering. Drastically reduces CPU and memory overhead on servers.
* **3-Month Housekeeping Archiver (`db_archiver.py`)**:
  - Standalone utility that calculates a 90-day (3-month) cutoff, downloads old database rows/images locally, packs them into a compressed `.zip` file, and purges the matching remote cloud database and storage bucket entries.
  - Includes a `--dry-run` flag to test cleanup safely.
  - Includes a Windows batch script wrapper (`run_housekeeping.bat`) for easy quarterly Windows Task Scheduler registration.
* **Git Version Controlled**: Fully tracked, clean code workspace.

---

## Centralized Configuration Layout (`.env`)

Create a `.env` file in the root directory:
```env
# RTSP camera feed / video source
RTSP_URL=your_rtsp_camera_url_or_video.mp4

# YOLO custom weights path
MODEL_PATH=best.pt

# Supabase Credentials
SUPABASE_URL=https://your_project.supabase.co
SUPABASE_KEY=your_publishable_api_key

# UI Display Toggle (Set to False on headless servers)
SHOW_LIVE_WINDOW=True

# Capture Hyperparameters
NTH_DETECTION_TO_CAPTURE=5
ARRIVE_CONSECUTIVE_FRAMES=3
DEPART_CONSECUTIVE_FRAMES=8
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install ultralytics opencv-python python-dotenv requests
```

### 2. Run the Real-Time Monitor
```bash
python rtsp_detector.py
```

### 3. Run the Simulation Runner (Offline Test)
```bash
python verify_detector.py
```

### 4. Trigger Housekeeping Archive manually
```bash
python db_archiver.py --days 90
```

---

## License
MIT License
