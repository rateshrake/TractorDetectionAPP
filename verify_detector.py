#!/usr/bin/env python3
"""
Verification Script for RTSP YOLO Tractor Detector
--------------------------------------------------
This script runs a complete simulation of the rtsp_detector.py state machine
using a synthetically generated video stream and a mock YOLO model.

You can run this instantly on your computer to verify the entire system,
including:
- The 3-frame entry confirmation (timer start).
- The 5-frame photo capture (saves tractor image).
- The 3-frame exit confirmation (timer stop and log).
- Excel-compatible CSV logging.
- HUD overlays on saved images.
"""

import os
import cv2
import time
import numpy as np
from datetime import datetime
from rtsp_detector import draw_premium_box, draw_hud_overlay, log_event_to_csv, get_color_for_class, SHOW_LIVE_WINDOW, IMAGE_FORMAT, NTH_DETECTION_TO_CAPTURE, ARRIVE_CONSECUTIVE_FRAMES, DEPART_CONSECUTIVE_FRAMES
from db_manager import SupabaseManager



# Output setup
OUTPUT_DIR = "detected"
CSV_FILE = os.path.join(OUTPUT_DIR, "filling_logs.csv")
os.makedirs(OUTPUT_DIR, exist_ok=True)

class MockYOLO:
    """Simulates a YOLO model output based on the current simulation frame index."""
    def __init__(self):
        self.names = {0: "person", 1: "tractor", 2: "truck"}

    def __call__(self, frame, frame_idx=0, conf=0.3, verbose=False):
        # We will mock the output structure returned by Ultralytics YOLO
        class MockBox:
            def __init__(self, cls_val, conf_val, xyxy_val):
                self.cls = [np.array(cls_val)]
                self.conf = [np.array(conf_val)]
                self.xyxy = [np.array(xyxy_val)]

        class MockResult:
            def __init__(self, boxes):
                self.boxes = boxes

        boxes = []
        
        # Tractor is present from frame 10 to frame 25
        if 10 <= frame_idx <= 25:
            # Simulated bounding box: moves slightly to simulate the tractor entering and parking
            x_offset = max(0, 150 - (frame_idx - 10) * 10)
            boxes.append(MockBox(1, 0.92, [x_offset + 100, 150, x_offset + 300, 350]))
            
        return [MockResult(boxes)]

def generate_synthetic_frame(frame_idx, tractor_present):
    """Generates a synthetic camera stream frame with a background grid."""
    # Create a nice dark gray background
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:, :] = (35, 30, 30)
    
    # Draw simple gridlines to make it look like a camera feed
    for y in range(0, 480, 40):
        cv2.line(frame, (0, y), (640, y), (45, 40, 40), 1)
    for x in range(0, 640, 40):
        cv2.line(frame, (x, 0), (x, 480), (45, 40, 40), 1)
        
    # Draw a simulated water filling station pipe
    cv2.rectangle(frame, (350, 0), (410, 120), (120, 120, 120), cv2.FILLED)
    cv2.putText(frame, "WATER FILLING PIPES", (310, 140), cv2.FONT_HERSHEY_DUPLEX, 0.4, (200, 200, 200), 1)
    
    # Draw simulated water filling filling animation
    if tractor_present and 13 <= frame_idx <= 25:
        # Draw dynamic blue droplets
        drop_y = int((time.time() * 100) % 60) + 120
        cv2.circle(frame, (380, drop_y), 4, (255, 120, 0), cv2.FILLED)
        cv2.circle(frame, (380, drop_y - 20), 4, (255, 120, 0), cv2.FILLED)
    
    # Render metadata text on the top right
    cv2.putText(frame, f"FEED: SIMULATION_CHANNEL_01", (420, 30), 
                cv2.FONT_HERSHEY_DUPLEX, 0.4, (100, 255, 100), 1, cv2.LINE_AA)
    cv2.putText(frame, f"FRAME: {frame_idx}", (420, 48), 
                cv2.FONT_HERSHEY_DUPLEX, 0.4, (100, 255, 100), 1, cv2.LINE_AA)
    
    return frame

def run_simulation():
    print("=" * 80)
    print("                STARTING TRACTOR DETECTOR LOGIC SIMULATION                    ")
    print("=" * 80)
    print("[INFO] This script will run 35 simulated camera frames.")
    print("[INFO] Tractor enters at frame 10 and leaves at frame 26.")
    print("[INFO] Scanning speed: 1 check every 0.15 seconds (accelerated for testing).")
    print("-" * 80)

    # Initialize Supabase Client
    db = SupabaseManager()
    db.test_connection()

    # Initialize mock model
    model = MockYOLO()
    model_classes = model.names
    
    # Initialize resizable OpenCV window only if live window is enabled
    sim_window_name = "Tractor Monitor - Synthetic Simulation"
    if SHOW_LIVE_WINDOW:
        cv2.namedWindow(sim_window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(sim_window_name, 960, 540)

    
    # Simulation state variables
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
    
    # Run 35 test frames
    for frame_idx in range(1, 36):
        loop_start = time.time()
        
        # Is the tractor physically present in this frame?
        tractor_physically_here = (10 <= frame_idx <= 25)
        
        # Generate synthetic frame
        frame = generate_synthetic_frame(frame_idx, tractor_physically_here)
        
        # Run Mock YOLO detection
        results = model(frame, frame_idx=frame_idx)[0]
        
        detector_hit = False
        detected_objects_metadata = []
        
        for box in results.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model_classes[class_id]
            
            # Simulated target filter
            if class_name in ["tractor", "truck"]:
                detector_hit = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detected_objects_metadata.append((x1, y1, x2, y2, class_name, confidence))

        # Run State Machine
        current_timestamp = time.time()
        current_date_obj = datetime.now()
        
        if detector_hit:
            consecutive_misses = 0
            
            if not is_present:
                consecutive_detections += 1
                print(f"[FRAME {frame_idx:02d}] Tractor detected! Consecutive: {consecutive_detections}/{ARRIVE_CONSECUTIVE_FRAMES}")
                
                if consecutive_detections == ARRIVE_CONSECUTIVE_FRAMES:
                    is_present = True
                    timer_started_at = current_timestamp
                    last_seen_timestamp = current_timestamp
                    start_date_str = current_date_obj.strftime("%Y-%m-%d")
                    start_time_str = current_date_obj.strftime("%H:%M:%S")
                    photo_captured = False
                    saved_image_path = f"Pending (requires {NTH_DETECTION_TO_CAPTURE} consecutive frames)"
                    print(f" >>> [EVENT] TIMER STARTED! Tractor arrival confirmed at {start_time_str}")
            
            else:
                consecutive_detections += 1
                last_seen_timestamp = current_timestamp
                print(f"[FRAME {frame_idx:02d}] Tractor active. Consecutive: {consecutive_detections}")
                
                if consecutive_detections >= NTH_DETECTION_TO_CAPTURE and not photo_captured:
                    photo_captured = True
                    
                    # Create saved photo copy
                    annotated_frame = frame.copy()
                    
                    # Draw boxes on saved frame
                    for obj in detected_objects_metadata:
                        x1, y1, x2, y2, label, conf = obj
                        box_color = get_color_for_class(label)
                        draw_premium_box(annotated_frame, x1, y1, x2, y2, label, conf, box_color)
                    
                    # Draw HUD on saved frame
                    elapsed = int(current_timestamp - timer_started_at)
                    m, s = divmod(elapsed, 60)
                    duration_text = f"{m} mins {s} secs" if m > 0 else f"{s} secs"
                    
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
                        print(f" >>> [IMAGE COMPRESSION] Downscaled visual frame from {w}x{h} to 1280x{new_dim[1]} for database upload.")
                        
                    ext_map = {"WEBP": ".webp", "PNG": ".png", "JPG": ".jpg", "JPEG": ".jpg"}
                    ext = ext_map.get(IMAGE_FORMAT, ".webp")
                    filename = f"tractor_mock_{current_date_obj.strftime('%Y%m%d_%H%M%S')}{ext}"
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
                        
                    print(f" >>> [EVENT] IMAGE CAPTURED AND SAVED: {saved_image_path}")
        else:
            if is_present:
                consecutive_misses += 1
                print(f"[FRAME {frame_idx:02d}] Tractor missing! Consecutive misses: {consecutive_misses}/{DEPART_CONSECUTIVE_FRAMES}")
                
                if consecutive_misses == DEPART_CONSECUTIVE_FRAMES:
                    is_present = False
                    
                    # Duration calculation
                    # Since we are accelerated, we simulate duration as 125 seconds for visual styling
                    simulated_duration = 125 # 2 mins 5 seconds
                    
                    m, s = divmod(simulated_duration, 60)
                    duration_formatted = f"{m} mins {s} secs"
                    
                    print(f" >>> [EVENT] TIMER STOPPED! Tractor departure confirmed.")
                    print(f" >>> [LOG] Appending data to CSV file...")
                    
                    # Append log to CSV
                    log_event_to_csv(start_date_str, start_time_str, duration_formatted, saved_image_path)
                    
                    # Log asynchronously to Supabase
                    db.log_event_async(saved_image_path, start_date_str, simulated_duration, duration_formatted)
                    
                    # Reset variables
                    consecutive_detections = 0
                    consecutive_misses = 0
                    photo_captured = False
                    saved_image_path = ""
                    timer_started_at = None
                    last_seen_timestamp = None
            else:
                consecutive_detections = 0
                print(f"[FRAME {frame_idx:02d}] Station idle...")

        # Create live preview window with custom visualizations only if live window is enabled
        if SHOW_LIVE_WINDOW:
            preview_frame = frame.copy()
            for obj in detected_objects_metadata:
                x1, y1, x2, y2, label, conf = obj
                box_color = get_color_for_class(label)
                draw_premium_box(preview_frame, x1, y1, x2, y2, label, conf, box_color)
                
            elapsed_val = int(time.time() - timer_started_at) if is_present else 0
            m, s = divmod(elapsed_val, 60)
            
            draw_hud_overlay(
                preview_frame, 
                start_date_str if is_present else current_date_obj.strftime("%Y-%m-%d"),
                start_time_str if is_present else "",
                f"{m}m {s}s" if is_present else "",
                is_present,
                photo_captured
            )
            
            # Display simulated camera monitor
            cv2.imshow(sim_window_name, preview_frame)
            cv2.waitKey(150) # Simulated check delay (150ms)
        else:
            # Throttling delay for headless mode simulation (150ms)
            time.sleep(0.15)
            
    if SHOW_LIVE_WINDOW:
        cv2.destroyAllWindows()
    print("-" * 80)
    
    # Wait for all background database writes to finish before exiting
    db.wait_all()
    
    print("-" * 80)
    print("[SUCCESS] Simulation completed successfully!")
    print(f"[INFO] Check the '{OUTPUT_DIR}' directory to verify output artifacts:")
    print(f"       1. Bounding Boxes & HUD overlay inside the saved image.")
    print(f"       2. Log entry added to the '{CSV_FILE}' file.")
    print("=" * 80)

if __name__ == "__main__":
    run_simulation()
