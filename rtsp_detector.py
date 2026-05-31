#!/usr/bin/env python3
"""
RTSP YOLO Tractor Detector with Stable Event Tracking and CSV Data Logging
-------------------------------------------------------------------------
A highly robust computer vision script that connects to an RTSP stream,
runs object detection using YOLO, tracks vehicle presence with a consecutive-frame 
state machine, draws a premium visual HUD, and logs event durations to an Excel-friendly CSV.

Features:
- Threaded, lag-free RTSP frame reader with automatic reconnection.
- Knob-based frame sampling configuration.
- Hysteresis state machine: 3 detections to start, 3 misses to stop.
- Automatically saves a high-quality "full photo" of the tractor on the 5th detection.
- Generates a beautifully styled overlay HUD onto the saved images.
- Appends logs directly to detected/filling_logs.csv.
"""

import os
# Force YOLO and Ultralytics into offline mode to prevent network hangs on startup
os.environ["YOLO_OFFLINE"] = "True"
os.environ["ULTRALYTICS_OFFLINE"] = "True"

import cv2
import time
import csv
import threading
from datetime import datetime
from dotenv import load_dotenv

# Load configurations from .env
load_dotenv()

from db_manager import SupabaseManager


# ------------------------------------------------------------------------------
# Configuration Defaults
# ------------------------------------------------------------------------------
RTSP_URL = os.getenv("RTSP_URL", "0")
# Convert to integer if it's a digit (for webcam device ID)
if RTSP_URL.isdigit():
    RTSP_URL = int(RTSP_URL)

MODEL_PATH = os.getenv("MODEL_PATH", "yolov8n.pt")
SAMPLING_FRAMES = int(os.getenv("SAMPLING_FRAMES", "1"))
SAMPLING_SECONDS = float(os.getenv("SAMPLING_SECONDS", "2.0"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.30"))

# Parse TARGET_CLASSES (e.g. "tractor,truck,car,bus" -> ['tractor', 'truck', 'car', 'bus'])
target_classes_str = os.getenv("TARGET_CLASSES", "tractor,truck,car,bus").strip().lower()
if target_classes_str == "all" or not target_classes_str:
    TARGET_CLASSES = []
else:
    TARGET_CLASSES = [c.strip() for c in target_classes_str.split(",") if c.strip()]

# Calculated scanning delay
DETECTION_INTERVAL = SAMPLING_SECONDS / SAMPLING_FRAMES

# HUD Toggles
SHOW_LIVE_HUD = os.getenv("SHOW_LIVE_HUD", "False").strip().lower() == "true"
SHOW_SAVED_HUD = os.getenv("SHOW_SAVED_HUD", "True").strip().lower() == "true"

# Server UI & Image Compression Toggles
SHOW_LIVE_WINDOW = os.getenv("SHOW_LIVE_WINDOW", "True").strip().lower() == "true"
IMAGE_FORMAT = os.getenv("IMAGE_FORMAT", "PNG").strip().upper()
NTH_DETECTION_TO_CAPTURE = int(os.getenv("NTH_DETECTION_TO_CAPTURE", "5"))
ARRIVE_CONSECUTIVE_FRAMES = int(os.getenv("ARRIVE_CONSECUTIVE_FRAMES", "3"))
DEPART_CONSECUTIVE_FRAMES = int(os.getenv("DEPART_CONSECUTIVE_FRAMES", "8"))




# Outputs Folder
OUTPUT_DIR = "detected"
CSV_FILE = os.path.join(OUTPUT_DIR, "filling_logs.csv")

# Create outputs folder if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------------------------
# Robust Threaded RTSP Grabber
# ------------------------------------------------------------------------------
class RTSPStreamGrabber:
    """
    Reads frames continuously in a background thread to prevent OpenCV buffer build-up.
    For live streams, it runs at camera speed. For local video files, it throttles itself
    to match the video's native FPS and automatically loops back to the start.
    """
    def __init__(self, stream_source):
        self.stream_source = stream_source
        self.cap = cv2.VideoCapture(self.stream_source)
        
        # Check if source is a local video file
        self.is_file = isinstance(stream_source, str) and os.path.exists(stream_source)
        
        # Get frame rate for throttling if it's a file
        self.fps = 30.0
        if self.is_file and self.cap.isOpened():
            val = self.cap.get(cv2.CAP_PROP_FPS)
            if 0 < val < 120:
                self.fps = val
                
        self.grabbed, self.frame = self.cap.read()
        self.started = False
        self.stopped = False
        self.lock = threading.Lock()
        self.thread = None
        
        if not self.cap.isOpened():
            print(f"[WARNING] Could not open video source: {stream_source}. Will attempt automatic reconnection.")

    def start(self):
        if self.started:
            return self
        self.started = True
        self.stopped = False
        # Only launch background thread for live streams.
        # Synchronous reads for local files guarantee perfect frame rate sync and zero jitters!
        if not self.is_file:
            self.thread = threading.Thread(target=self.update, args=(), daemon=True)
            self.thread.start()
        return self

    def update(self):
        consecutive_failures = 0
        while not self.stopped:
            grabbed, frame = self.cap.read()
            
            if not grabbed:
                consecutive_failures += 1
                time.sleep(0.1)
                
                # If the stream drops, try to reconnect every 3 seconds
                if consecutive_failures > 30:
                    print(f"[CONNECTION ERROR] RTSP stream disconnected. Reconnecting...")
                    with self.lock:
                        self.cap.release()
                        self.cap = cv2.VideoCapture(self.stream_source)
                    consecutive_failures = 0
                    time.sleep(3.0)
                continue
            
            consecutive_failures = 0
            with self.lock:
                self.grabbed = grabbed
                self.frame = frame
                
            # Tiny sleep to prevent 100% CPU thread spin if live capture doesn't block
            time.sleep(0.001)

    def read(self):
        if self.is_file:
            # Synchronous read directly from VideoCapture for perfect 100% frame sync!
            grabbed, frame = self.cap.read()
            if not grabbed:
                # Seamlessly loop local files back to the beginning
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                grabbed, frame = self.cap.read()
            return grabbed, frame
        else:
            # For live RTSP streams, read the background thread's latest frame cache
            with self.lock:
                grabbed = self.grabbed
                frame = self.frame.copy() if (grabbed and self.frame is not None) else None
            return grabbed, frame

    def stop(self):
        self.stopped = True
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        with self.lock:
            self.cap.release()
        print("[INFO] Camera stream stopped.")


# ------------------------------------------------------------------------------
# Beautiful HUD & Drawing Utilities
# ------------------------------------------------------------------------------
def generate_class_colors(class_names):
    """Generates unique, premium HSL-like colors for standard object classes."""
    import random
    random.seed(42) # Consistent colors
    colors = {}
    for name in class_names:
        # Avoid boring standard primaries. Generate bright, modern neon colors.
        h = random.randint(0, 360)
        # Convert simple HSL to BGR
        # Neon green, neon blue, cyan, hot orange
        colors[name] = (
            int(random.choice([0, 50, 150, 255])),
            int(random.choice([150, 200, 255])),
            int(random.choice([0, 100, 255]))
        )
    # Default overlays
    colors["tractor"] = (0, 165, 255) # Hot orange
    colors["truck"] = (255, 128, 0)   # Vivid blue
    colors["car"] = (0, 220, 220)     # Neon yellow
    colors["bus"] = (220, 0, 220)     # Purple-pink
    colors["person"] = (100, 255, 100) # Bright green
    return colors

CLASS_COLORS = generate_class_colors(["tractor", "truck", "car", "bus", "person"])

def get_color_for_class(class_name):
    class_name = class_name.lower()
    if class_name not in CLASS_COLORS:
        # Dynamically add custom classes
        h = hash(class_name) % 255
        CLASS_COLORS[class_name] = (h, int((h * 1.5) % 255), 255 - h)
    return CLASS_COLORS[class_name]

def draw_premium_box(img, x1, y1, x2, y2, label, conf, color):
    """Draws a beautiful bounding box with corner highlights and a clean label badge."""
    # Draw main boundary (semi-thin)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
    
    # Draw corner highlights (thick ticks) to make it look advanced
    tick_len = min(20, int((x2 - x1) * 0.15), int((y2 - y1) * 0.15))
    tick_thickness = 3
    
    # Top-Left corner
    cv2.line(img, (x1, y1), (x1 + tick_len, y1), color, tick_thickness)
    cv2.line(img, (x1, y1), (x1, y1 + tick_len), color, tick_thickness)
    # Top-Right corner
    cv2.line(img, (x2, y1), (x2 - tick_len, y1), color, tick_thickness)
    cv2.line(img, (x2, y1), (x2, y1 + tick_len), color, tick_thickness)
    # Bottom-Left corner
    cv2.line(img, (x1, y2), (x1 + tick_len, y2), color, tick_thickness)
    cv2.line(img, (x1, y2), (x1, y2 - tick_len), color, tick_thickness)
    # Bottom-Right corner
    cv2.line(img, (x2, y2), (x2 - tick_len, y2), color, tick_thickness)
    cv2.line(img, (x2, y2), (x2, y2 - tick_len), color, tick_thickness)

    # Semi-transparent text badge background
    badge_text = f"{label.upper()} {conf:.2f}"
    font = cv2.FONT_HERSHEY_DUPLEX
    scale = 0.5
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(badge_text, font, scale, thickness)
    
    # Badge rectangle coordinates
    badge_y1 = max(0, y1 - text_h - 10)
    badge_y2 = y1
    badge_x1 = x1
    badge_x2 = x1 + text_w + 14
    
    # Draw solid badge background matching the class color
    cv2.rectangle(img, (badge_x1, badge_y1), (badge_x2, badge_y2), color, cv2.FILLED)
    # Draw high-contrast text inside badge
    cv2.putText(img, badge_text, (badge_x1 + 7, badge_y2 - 5), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

def draw_hud_overlay(img, date_str, start_time_str, duration_str, is_present, photo_saved_flag):
    """Draws a premium semi-transparent overlay HUD showing current system status."""
    h, w, _ = img.shape
    
    # HUD Panel size: 320x150, positioned in the top-left corner
    hud_w, hud_h = 340, 140
    hud_x1, hud_y1 = 15, 15
    hud_x2, hud_y2 = hud_x1 + hud_w, hud_y1 + hud_h
    
    # Create semi-transparent overlay
    overlay = img.copy()
    
    # Outer elegant borders and plate
    cv2.rectangle(overlay, (hud_x1, hud_y1), (hud_x2, hud_y2), (25, 20, 20), cv2.FILLED)
    alpha = 0.78  # Blend factor
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    
    # Draw sharp outer border accent lines
    accent_color = (0, 165, 255) if is_present else (100, 255, 100) # Orange if filling, Green if idle
    cv2.rectangle(img, (hud_x1, hud_y1), (hud_x2, hud_y2), accent_color, 1)
    
    # HUD Title Bar
    cv2.rectangle(img, (hud_x1 + 1, hud_y1 + 1), (hud_x2 - 1, hud_y1 + 25), (40, 35, 35), cv2.FILLED)
    cv2.putText(img, "TRACTOR WATER FILLING STATION HUD", (hud_x1 + 10, hud_y1 + 17), 
                cv2.FONT_HERSHEY_DUPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

    # Status indicator dot
    dot_color = (0, 0, 255) if is_present else (0, 255, 0)
    status_text = "FILLING WATER" if is_present else "STATION IDLE"
    cv2.circle(img, (hud_x1 + 20, hud_y1 + 47), 5, dot_color, cv2.FILLED)
    cv2.putText(img, f"STATUS: {status_text}", (hud_x1 + 35, hud_y1 + 52), 
                cv2.FONT_HERSHEY_DUPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # Info rows
    y_offset = hud_y1 + 75
    text_color = (200, 200, 200)
    
    cv2.putText(img, f"Date:  {date_str}", (hud_x1 + 20, y_offset), 
                cv2.FONT_HERSHEY_DUPLEX, 0.4, text_color, 1, cv2.LINE_AA)
    
    cv2.putText(img, f"Arrival Time:  {start_time_str if start_time_str else 'N/A'}", (hud_x1 + 20, y_offset + 18), 
                cv2.FONT_HERSHEY_DUPLEX, 0.4, text_color, 1, cv2.LINE_AA)
    
    cv2.putText(img, f"Duration:      {duration_str if duration_str else '0m 0s'}", (hud_x1 + 20, y_offset + 36), 
                cv2.FONT_HERSHEY_DUPLEX, 0.4, text_color, 1, cv2.LINE_AA)

    # Photo saved indicator
    if photo_saved_flag:
        cv2.rectangle(img, (hud_x1 + 200, hud_y1 + 95), (hud_x2 - 15, hud_y1 + 120), (0, 100, 0), cv2.FILLED)
        cv2.putText(img, "PHOTO CAPTURED", (hud_x1 + 207, hud_y1 + 112), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)


# ------------------------------------------------------------------------------
# Excel-Compatible CSV Logging Utility
# ------------------------------------------------------------------------------
def log_event_to_csv(date_str, start_time_str, duration_str, image_path):
    """Appends an event session to the Excel-friendly CSV log file."""
    file_exists = os.path.exists(CSV_FILE)
    
    try:
        with open(CSV_FILE, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            # Write header if new file
            if not file_exists:
                writer.writerow(["Date", "Start Time", "Duration", "Image Path"])
            
            writer.writerow([date_str, start_time_str, duration_str, image_path])
        print(f"[SUCCESS] Event logged successfully to {CSV_FILE}")
    except Exception as e:
        print(f"[ERROR] Failed to write event to CSV file: {e}")


# ------------------------------------------------------------------------------
# Main Processing Loop
# ------------------------------------------------------------------------------
def main():
    # Initialize Supabase Client
    db = SupabaseManager()
    db.test_connection()

    print("=" * 80)
    print("               YOLO TRACTOR DETECTION & WATER FILLING STATION                  ")
    print("=" * 80)
    print(f"[INFO] RTSP Stream URL:      {RTSP_URL}")
    print(f"[INFO] Model Path:            {MODEL_PATH}")
    print(f"[INFO] Sampling Knob:         {SAMPLING_FRAMES} frames per {SAMPLING_SECONDS} sec(s)")
    print(f"[INFO] Calculated Interval:   {DETECTION_INTERVAL:.2f} seconds between checks")
    print(f"[INFO] Confidence Threshold:  {CONFIDENCE_THRESHOLD:.2f}")
    print(f"[INFO] Targeted Classes:      {TARGET_CLASSES if TARGET_CLASSES else 'ALL'}")
    print(f"[INFO] Outputs Directory:     {os.path.abspath(OUTPUT_DIR)}")
    print("-" * 80)

    # 1. Load YOLO Model
    print("[INFO] Initializing YOLO model...")
    try:
        from ultralytics import YOLO
        model = YOLO(MODEL_PATH)
        print(f"[INFO] Successfully loaded YOLO model: {MODEL_PATH}")
    except ModuleNotFoundError:
        print("[FATAL ERROR] 'ultralytics' module not found. Please install dependencies:")
        print("    pip install ultralytics opencv-python python-dotenv")
        return
    except Exception as e:
        print(f"[WARNING] Could not load model from '{MODEL_PATH}': {e}")
        fallback_model = "yolov8n.pt"
        print(f"[INFO] Attempting fallback to standard '{fallback_model}'...")
        try:
            from ultralytics import YOLO
            model = YOLO(fallback_model)
            print(f"[INFO] Loaded standard '{fallback_model}' fallback model successfully.")
        except Exception as err:
            print(f"[FATAL ERROR] Failed to load any YOLO model: {err}")
            return

    # Get class names from model metadata to map string tags
    model_classes = model.names
    print(f"[INFO] Model contains {len(model_classes)} classes.")

    # 2. Start Threaded Video Grabber
    print("[INFO] Initializing threaded stream grabber...")
    grabber = RTSPStreamGrabber(RTSP_URL)
    grabber.start()
    
    # Wait briefly for grabber to cache the first frame
    time.sleep(1.0)
    
    # Check if we successfully grabbed a frame
    success, initial_frame = grabber.read()
    if not success or initial_frame is None:
        print("[WARNING] No frame grabbed yet. Camera may be offline or initializing. Starting anyway...")

    # 3. State Machine Variables
    consecutive_detections = 0
    consecutive_misses = 0
    is_present = False
    photo_captured = False
    
    # Session data
    timer_started_at = None
    last_seen_timestamp = None
    start_date_str = ""
    start_time_str = ""
    saved_image_path = ""
    session_detections_count = 0  # Tracks total detections in the current session
    
    # Initialize resizable OpenCV window to prevent oversized / zoomed display (only if UI is enabled)
    window_name = "Tractor Water Filling Station Monitor"
    if SHOW_LIVE_WINDOW:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1024, 576)

    
    # Decoupling timing control
    last_detection_timestamp = 0.0
    detected_objects_metadata = []
    
    print("[INFO] Processing loop running. Press Ctrl+C to terminate...")
    print("-" * 80)
    
    try:
        while True:
            loop_start = time.time()
            
            # Read latest frame from grabber
            grabbed, frame = grabber.read()
            if not grabbed or frame is None:
                # Sleep briefly and wait for grabber
                time.sleep(0.01)
                continue
            
            current_timestamp = time.time()
            current_date_obj = datetime.now()
            
            # Check if it's time to run YOLO inference (sampling knob)
            if current_timestamp - last_detection_timestamp >= DETECTION_INTERVAL:
                last_detection_timestamp = current_timestamp
                
                # 4. YOLO Object Detection Inference
                # We run at a low base confidence (0.10) so we can see and print everything in the logs
                results = model(frame, conf=0.10, verbose=False)[0]
                
                # Live debug print of raw detections seen at > 10% confidence
                if len(results.boxes) > 0:
                    det_list = [f"{model_classes[int(b.cls[0].item())]} ({float(b.conf[0].item()):.2f})" for b in results.boxes]
                    print(f"[RAW SEEN] {', '.join(det_list)}")
                else:
                    print("[RAW SEEN] nothing")
                
                # Check if any target class was detected in this frame (filtered by your threshold)
                detector_hit = False
                detected_objects_metadata = [] # List of tuples: (x1, y1, x2, y2, label_string, conf_score)
                
                for box in results.boxes:
                    class_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())
                    class_name = model_classes[class_id]
                    
                    # Apply your user-defined confidence threshold filter
                    if confidence < CONFIDENCE_THRESHOLD:
                        continue
                    
                    # Check class filter
                    is_target = False
                    if not TARGET_CLASSES:
                        is_target = True  # If empty target classes, detect anything
                    else:
                        is_target = any(tc in class_name.lower() for tc in TARGET_CLASSES)
                    
                    if is_target:
                        detector_hit = True
                        xyxy = box.xyxy[0].tolist()
                        x1, y1, x2, y2 = map(int, xyxy)
                        detected_objects_metadata.append((x1, y1, x2, y2, class_name, confidence))

                # 5. Execute Hysteresis State Machine
                if detector_hit:
                    consecutive_misses = 0
                    
                    if not is_present:
                        consecutive_detections += 1
                        print(f"[DETECTION] Candidate tractor detected. Consecutive count: {consecutive_detections}/{ARRIVE_CONSECUTIVE_FRAMES}")
                        
                        if consecutive_detections == ARRIVE_CONSECUTIVE_FRAMES:
                            is_present = True
                            timer_started_at = current_timestamp
                            last_seen_timestamp = current_timestamp
                            start_date_str = current_date_obj.strftime("%Y-%m-%d")
                            start_time_str = current_date_obj.strftime("%H:%M:%S")
                            photo_captured = False
                            saved_image_path = f"Pending (requires {NTH_DETECTION_TO_CAPTURE} total frames)"
                            session_detections_count = 3  # Starts with the 3 entry frames
                            
                            print("=" * 60)
                            print(f"[EVENT] TRACTOR ARRIVAL CONFIRMED!")
                            print(f"        Date: {start_date_str}")
                            print(f"        Start Time: {start_time_str}")
                            print("=" * 60)
                    
                    else:
                        consecutive_detections += 1
                        last_seen_timestamp = current_timestamp
                        session_detections_count += 1
                        
                        # Save photo on the Nth TOTAL detection of the active session
                        if session_detections_count >= NTH_DETECTION_TO_CAPTURE and not photo_captured:
                            photo_captured = True
                            
                            # Prepare visual frame to save
                            annotated_frame = frame.copy()
                            for obj in detected_objects_metadata:
                                x1, y1, x2, y2, label, conf = obj
                                box_color = get_color_for_class(label)
                                draw_premium_box(annotated_frame, x1, y1, x2, y2, label, conf, box_color)
                            
                            elapsed = int(current_timestamp - timer_started_at)
                            m, s = divmod(elapsed, 60)
                            duration_text = f"{m} mins {s} secs" if m > 0 else f"{s} secs"
                            
                            if SHOW_SAVED_HUD:
                                draw_hud_overlay(
                                    annotated_frame, 
                                    start_date_str, 
                                    start_time_str, 
                                    duration_text, 
                                    is_present=True, 
                                    photo_saved_flag=True
                                )
                            
                            # Check if the image needs downscaling to prevent Supabase "413 Payload Too Large" error
                            h, w = annotated_frame.shape[:2]
                            if w > 1280:
                                scale = 1280.0 / w
                                new_dim = (1280, int(h * scale))
                                annotated_frame = cv2.resize(annotated_frame, new_dim, interpolation=cv2.INTER_AREA)
                                print(f"[IMAGE COMPRESSION] Downscaled visual frame from {w}x{h} to 1280x{new_dim[1]} for database upload.")
                                
                            ext_map = {"WEBP": ".webp", "PNG": ".png", "JPG": ".jpg", "JPEG": ".jpg"}
                            ext = ext_map.get(IMAGE_FORMAT, ".webp")
                            filename = f"tractor_{current_date_obj.strftime('%Y%m%d_%H%M%S')}{ext}"
                            saved_image_path = os.path.join(OUTPUT_DIR, filename)
                            
                            # Save with appropriate compression
                            if IMAGE_FORMAT == "PNG":
                                # Save with maximum lossless PNG compression (Level 9: smallest size, zero quality loss)
                                cv2.imwrite(saved_image_path, annotated_frame, [int(cv2.IMWRITE_PNG_COMPRESSION), 9])
                            elif IMAGE_FORMAT == "WEBP":
                                # Save with high quality WebP compression (Quality 90: extreme compression with 90% quality retention)
                                cv2.imwrite(saved_image_path, annotated_frame, [int(cv2.IMWRITE_WEBP_QUALITY), 90])
                            else:
                                # Save with high quality JPEG compression (Quality 95)
                                cv2.imwrite(saved_image_path, annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                                
                            print(f"[IMAGE SAVED] Full tractor photo captured & saved: {saved_image_path}")


                else:
                    if is_present:
                        consecutive_misses += 1
                        print(f"[MISS] Tractor missing. Miss consecutive count: {consecutive_misses}/{DEPART_CONSECUTIVE_FRAMES}")
                        
                        # Make misses threshold dynamic based on configuration
                        if consecutive_misses == DEPART_CONSECUTIVE_FRAMES:
                            is_present = False
                            
                            # Calculate duration using the exact last seen timestamp
                            duration_secs = int(last_seen_timestamp - timer_started_at)
                            duration_secs = max(0, duration_secs)
                            
                            m, s = divmod(duration_secs, 60)
                            duration_formatted = f"{m} mins {s} secs" if m > 0 else f"{s} secs"
                            
                            print("=" * 60)
                            print(f"[EVENT] TRACTOR DEPARTED!")
                            print(f"        Duration: {duration_formatted} ({duration_secs} seconds)")
                            print(f"        Log Saved: {saved_image_path}")
                            print("=" * 60)
                            
                            # 1. Log locally to CSV fallback
                            log_event_to_csv(start_date_str, start_time_str, duration_formatted, saved_image_path)
                            
                            # 2. Log asynchronously to Supabase (Image Upload + Table Insert)
                            db.log_event_async(saved_image_path, start_date_str, duration_secs, duration_formatted)
                            
                            # Reset session variables
                            consecutive_detections = 0
                            consecutive_misses = 0
                            photo_captured = False
                            saved_image_path = ""
                            timer_started_at = None
                            last_seen_timestamp = None
                            session_detections_count = 0
                    else:
                        consecutive_detections = 0

            # 6. User Display Feedback (Live rendering only if live window is enabled)
            if SHOW_LIVE_WINDOW:
                preview_frame = frame.copy()
                
                # Live duration calculation
                if is_present:
                    elapsed = int(time.time() - timer_started_at)
                    m, s = divmod(elapsed, 60)
                    live_duration = f"{m}m {s}s"
                else:
                    live_duration = "N/A"
                
                # Draw standard/detected boxes in preview window (from the latest checked frame)
                for obj in detected_objects_metadata:
                    x1, y1, x2, y2, label, conf = obj
                    box_color = get_color_for_class(label)
                    draw_premium_box(preview_frame, x1, y1, x2, y2, label, conf, box_color)
                    
                if SHOW_LIVE_HUD:
                    draw_hud_overlay(
                        preview_frame, 
                        start_date_str if is_present else current_date_obj.strftime("%Y-%m-%d"),
                        start_time_str if is_present else "",
                        live_duration if is_present else "",
                        is_present,
                        photo_captured
                    )
                
                # Show live window in resizable and scaled display
                cv2.imshow(window_name, preview_frame)
                
                # Exit key handle (ESC or 'q' key in window)
                key = cv2.waitKey(1) & 0xFF
                if key == 27 or key == ord('q'):
                    break


            # 7. Rendering Frame Throttler (Match native FPS speed for ultra-smooth fluid playback)
            elapsed_loop = time.time() - loop_start
            sleep_needed = max(0.001, (1.0 / grabber.fps) - elapsed_loop)
            time.sleep(sleep_needed)

    except KeyboardInterrupt:
        print("\n[INFO] Script terminated by keyboard interrupt.")
    finally:
        # Cleanup
        if SHOW_LIVE_WINDOW:
            cv2.destroyAllWindows()
        grabber.stop()
        print("[INFO] Cleanup complete. Shutdown successful.")

if __name__ == "__main__":
    main()
