#!/usr/bin/env python3
"""
Supabase Database and Storage Manager
-------------------------------------
Handles uploading tractor photos to Supabase Storage and logging session events
to the Supabase PostgreSQL database. Operations are modularized and support
background thread execution to ensure the real-time YOLO detector never lags.
"""

import os
import uuid
import datetime
import threading
import requests
from dotenv import load_dotenv

# Ensure environment variables are loaded
load_dotenv()

class SupabaseManager:
    """
    Manages connections and transactions with Supabase Database and Storage.
    Uses lightweight 'requests' calls matching Supabase's REST endpoints.
    """
    def __init__(self):
        self.url = os.getenv("SUPABASE_URL", "").rstrip("/")
        self.key = os.getenv("SUPABASE_KEY", "")
        self.bucket = os.getenv("SUPABASE_BUCKET", "tractorimgs")
        self.table = os.getenv("SUPABASE_TABLE", "tractor_data")
        
        # Validate critical credentials
        if not self.url or not self.key:
            print("[DB WARNING] Supabase URL or Key is missing from .env. Database operations will fail.")
            
        # Common headers
        self.headers = {
            "apikey": self.key,
            "Authorization": f"Bearer {self.key}"
        }
        
        # Track active background threads
        self.active_threads = []

    def test_connection(self) -> bool:
        """Tests connection to the Supabase database by performing a lightweight query."""
        if not self.url or not self.key:
            return False
        try:
            # Query the table with limit 1 to verify database connectivity
            test_url = f"{self.url}/rest/v1/{self.table}?limit=1"
            response = requests.get(test_url, headers=self.headers, timeout=5)
            if response.status_code == 200:
                print(f"[DB INFO] Connection to table '{self.table}' verified successfully!")
                return True
            else:
                print(f"[DB ERROR] Connection failed. Status: {response.status_code}, Msg: {response.text}")
                return False
        except Exception as e:
            print(f"[DB ERROR] Exception during connection test: {e}")
            return False

    def upload_image(self, local_path: str) -> str:
        """
        Uploads a local image to the Supabase Storage bucket and returns its public URL.
        
        Args:
            local_path: Absolute or relative path to the image file.
            
        Returns:
            The public URL of the uploaded image if successful; otherwise, an empty string.
        """
        if not os.path.exists(local_path):
            print(f"[DB ERROR] Local image file does not exist: {local_path}")
            return ""
            
        # Extract extension and generate a secure unique filename (UUID)
        _, ext = os.path.splitext(local_path)
        ext = ext.lower()
        if not ext:
            ext = ".png"
            
        unique_name = f"{uuid.uuid4()}{ext}"
        upload_url = f"{self.url}/storage/v1/object/{self.bucket}/{unique_name}"
        
        # Determine appropriate Content-Type header
        content_type = "image/png" if ext == ".png" else "image/jpeg"
        upload_headers = {
            **self.headers,
            "Content-Type": content_type
        }
        
        try:
            print(f"[DB STORAGE] Uploading '{local_path}' to bucket '{self.bucket}' as '{unique_name}'...")
            with open(local_path, "rb") as f:
                binary_data = f.read()
                
            response = requests.post(upload_url, headers=upload_headers, data=binary_data, timeout=15)
            
            if response.status_code in [200, 201]:
                public_url = f"{self.url}/storage/v1/object/public/{self.bucket}/{unique_name}"
                print(f"[DB STORAGE] Image uploaded successfully. Public URL: {public_url}")
                return public_url
            else:
                print(f"[DB STORAGE ERROR] Upload failed. Status: {response.status_code}, Response: {response.text}")
                return ""
        except Exception as e:
            print(f"[DB STORAGE ERROR] Exception while uploading image: {e}")
            return ""

    def insert_detection(self, image_url: str, date_str: str, duration_secs: int, start_time_str: str) -> bool:
        """
        Inserts a single detection record into the tractor_data table.
        
        Args:
            image_url: Public link of the uploaded photo.
            date_str: Date of the event (format: YYYY-MM-DD).
            duration_secs: Filling duration in seconds.
            start_time_str: Human-readable duration string matching standard (e.g. "0min 15sec").
            
        Returns:
            True if insertion succeeded, False otherwise.
        """
        insert_url = f"{self.url}/rest/v1/{self.table}"
        insert_headers = {
            **self.headers,
            "Content-Type": "application/json"
        }
        
        payload = {
            "image_url": image_url if image_url else None,
            "date": date_str,
            "duration": duration_secs,
            "start_time": start_time_str
        }
        
        try:
            print(f"[DB INSERT] Inserting record to table '{self.table}'...")
            response = requests.post(insert_url, headers=insert_headers, json=payload, timeout=10)
            
            if response.status_code in [200, 201]:
                print(f"[DB INSERT] Record inserted successfully!")
                return True
            else:
                print(f"[DB INSERT ERROR] Failed. Status: {response.status_code}, Response: {response.text}")
                return False
        except Exception as e:
            print(f"[DB INSERT ERROR] Exception while inserting record: {e}")
            return False

    def _async_worker(self, local_image_path: str, date_str: str, duration_secs: int, start_time_str: str):
        """Worker function executed in the background thread."""
        try:
            public_url = ""
            if local_image_path and os.path.exists(local_image_path):
                # 1. Upload photo to get public URL
                public_url = self.upload_image(local_image_path)
                if not public_url:
                    print("[DB WARNING] Image upload failed, proceeding to save database record without image_url.")
            else:
                print("[DB WARNING] No local image path specified or file not found. Logging record with null image_url.")

            # 2. Insert record to database table
            success = self.insert_detection(
                image_url=public_url,
                date_str=date_str,
                duration_secs=duration_secs,
                start_time_str=start_time_str
            )
            if success:
                print("[DB ASYNC SUCCESS] Background database logging completed successfully!")
            else:
                print("[DB ASYNC ERROR] Background database record insertion failed.")
        except Exception as e:
            print(f"[DB ASYNC FATAL] Unhandled exception in database worker thread: {e}")

    def log_event_async(self, local_image_path: str, date_str: str, duration_secs: int, start_time_str: str):
        """
        Asynchronously uploads the captured photo and inserts a new event record.
        Spawns a background thread immediately so that main execution does not block.
        """
        print(f"[DB ASYNC] Dispatching database task to background thread...")
        t = threading.Thread(
            target=self._async_worker,
            args=(local_image_path, date_str, duration_secs, start_time_str),
            daemon=True
        )
        t.start()
        self.active_threads.append(t)

    def wait_all(self, timeout_per_thread: float = 15.0):
        """
        Waits for all active background threads to finish their operations.
        Ensures script termination doesn't cancel ongoing database writes.
        """
        if not self.active_threads:
            return
            
        print(f"[DB ASYNC] Waiting for {len(self.active_threads)} background database task(s) to complete...")
        for t in self.active_threads:
            if t.is_alive():
                t.join(timeout=timeout_per_thread)
        print("[DB ASYNC] All background operations finished (or timed out).")



# Self-test block to verify connectivity
if __name__ == "__main__":
    print("=" * 60)
    print("           Supabase Database Manager Connection Tester          ")
    print("=" * 60)
    manager = SupabaseManager()
    
    print(f"URL:    {manager.url}")
    print(f"Bucket: {manager.bucket}")
    print(f"Table:  {manager.table}")
    print("-" * 60)
    
    connected = manager.test_connection()
    if connected:
        print("[SUCCESS] Test succeeded! Database is reachable and key is valid.")
    else:
        print("[FAILURE] Could not verify database connection. Check credentials in .env.")
    print("=" * 60)
