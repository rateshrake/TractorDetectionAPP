#!/usr/bin/env python3
"""
Supabase Housekeeping and Data Archiver
---------------------------------------
Automates cleaning old data (older than 3 months / 90 days) from the Supabase cloud
by zipping records and images locally, and then purging them from Supabase Database and Storage.
Supports a risk-free --dry-run option.
"""

import os
import sys
import shutil
import zipfile
import argparse
import datetime
import requests
from dotenv import load_dotenv

# Load credentials from .env
load_dotenv()

class DatabaseArchiver:
    """Manages the backup, zipping, and purging of old Tractor Station logs."""
    def __init__(self, days=90, dry_run=False):
        self.days = days
        self.dry_run = dry_run
        
        # Load credentials
        self.url = os.getenv("SUPABASE_URL", "").rstrip("/")
        self.key = os.getenv("SUPABASE_KEY", "")
        self.bucket = os.getenv("SUPABASE_BUCKET", "tractorimgs")
        self.table = os.getenv("SUPABASE_TABLE", "tractor_data")
        
        # Validate credentials
        if not self.url or not self.key:
            print("[ARCHIVER ERROR] Supabase URL or Key is missing from .env. Exiting.")
            sys.exit(1)
            
        self.headers = {
            "apikey": self.key,
            "Authorization": f"Bearer {self.key}"
        }
        
        # Archive output directory setup
        self.archive_dir = "archives"
        os.makedirs(self.archive_dir, exist_ok=True)

    def run_archiver(self):
        print("=" * 80)
        print("                SUPABASE HOUSEKEEPING & ARCHIVING UTILITY                    ")
        print("=" * 80)
        print(f"[INFO] Time Window:      Older than {self.days} days")
        print(f"[INFO] Dry Run Mode:     {self.dry_run}")
        print(f"[INFO] Target Table:     {self.table}")
        print(f"[INFO] Target Bucket:    {self.bucket}")
        print("-" * 80)

        # 1. Calculate the cutoff date (exactly 90 days / 3 months ago)
        cutoff_date = (datetime.date.today() - datetime.timedelta(days=self.days)).strftime("%Y-%m-%d")
        print(f"[1/7] Cutoff date calculated: <= {cutoff_date} (relative to today)")

        # 2. Query matching rows from database
        query_url = f"{self.url}/rest/v1/{self.table}?date=lte.{cutoff_date}"
        try:
            r = requests.get(query_url, headers=self.headers, timeout=10)
            if r.status_code != 200:
                print(f"[ERROR] Failed to query database. Status: {r.status_code}, Response: {r.text}")
                return False
                
            records = r.json()
            total_records = len(records)
            print(f"[2/7] Successfully retrieved {total_records} record(s) older than {self.days} days.")
            
            if total_records == 0:
                print("[INFO] Housekeeping complete. No old records require cleaning.")
                print("=" * 80)
                return True
                
        except Exception as e:
            print(f"[ERROR] Exception during query: {e}")
            return False

        # 3. Create a local temporary directory structure for this archive batch
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        temp_archive_name = f"archive_temp_{timestamp}"
        temp_dir = os.path.join(self.archive_dir, temp_archive_name)
        temp_images_dir = os.path.join(temp_dir, "images")
        
        os.makedirs(temp_images_dir, exist_ok=True)
        print(f"[3/7] Created temporary directory structure: {temp_dir}")

        # 4. Save metadata records to JSON file
        import json
        records_json_file = os.path.join(temp_dir, "tractor_records.json")
        try:
            with open(records_json_file, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=4, default=str)
            print(f"      - Saved database rows to {records_json_file}")
        except Exception as e:
            print(f"[ERROR] Failed to write local JSON records file: {e}")
            self._cleanup_local_temp(temp_dir)
            return False

        # 5. Download matching images from Supabase Storage
        print(f"[4/7] Downloading {total_records} images from Supabase Storage bucket...")
        download_success = True
        downloaded_count = 0
        
        for row in records:
            image_url = row.get("image_url")
            if not image_url:
                continue
                
            # Extract filename from URL (e.g. uuid.webp)
            filename = image_url.split("/")[-1]
            local_image_path = os.path.join(temp_images_dir, filename)
            
            try:
                img_r = requests.get(image_url, timeout=15)
                if img_r.status_code == 200:
                    with open(local_image_path, "wb") as img_f:
                        img_f.write(img_r.content)
                    downloaded_count += 1
                else:
                    print(f"      [WARNING] Could not download image {filename}. Status: {img_r.status_code}")
            except Exception as img_err:
                print(f"      [WARNING] Exception downloading image {filename}: {img_err}")
                download_success = False
                
        print(f"      - Downloaded {downloaded_count}/{total_records} images successfully.")

        # 6. Compress temporary folder into a standard ZIP archive
        zip_filename = f"archive_{timestamp}.zip"
        zip_filepath = os.path.join(self.archive_dir, zip_filename)
        
        print(f"[5/7] Compressing files into zip archive: {zip_filepath}...")
        try:
            with zipfile.ZipFile(zip_filepath, 'w', zipfile.ZIP_DEFLATED) as zipf:
                # Add metadata JSON
                zipf.write(records_json_file, arcname="tractor_records.json")
                # Add downloaded images
                for img_file in os.listdir(temp_images_dir):
                    img_path = os.path.join(temp_images_dir, img_file)
                    zipf.write(img_path, arcname=f"images/{img_file}")
                    
            print(f"[SUCCESS] Zip archive generated successfully on disk: {zip_filepath}")
        except Exception as zip_err:
            print(f"[ERROR] Failed to create zip archive: {zip_err}")
            self._cleanup_local_temp(temp_dir)
            return False
            
        # Cleanup temporary uncompressed files
        self._cleanup_local_temp(temp_dir)

        # If it is a dry run, we exit here without deleting anything!
        if self.dry_run:
            print("-" * 80)
            print("[DRY RUN EXITED] Dry run completed safely.")
            print(f"                 - Staged Local Archive: {zip_filepath}")
            print("                 - No cloud database deletions were executed.")
            print("=" * 80)
            return True

        # 7. Cloud Purging Block: Delete items from Supabase Storage and database table
        print(f"[6/7] Purging {downloaded_count} images from Supabase Storage bucket...")
        purge_storage_success = True
        
        for row in records:
            image_url = row.get("image_url")
            if not image_url:
                continue
                
            filename = image_url.split("/")[-1]
            delete_storage_url = f"{self.url}/storage/v1/object/{self.bucket}/{filename}"
            
            try:
                del_r = requests.delete(delete_storage_url, headers=self.headers, timeout=10)
                if del_r.status_code not in [200, 201]:
                    print(f"      [WARNING] Failed to purge storage object '{filename}'. Status: {del_r.status_code}")
                    # Capture permission warnings
                    if del_r.status_code in [401, 403]:
                        print("      [ADVISORY] Deletion unauthorized. Please ensure your Supabase dashboard allows DELETE RLS permissions.")
                        purge_storage_success = False
            except Exception as del_err:
                print(f"      [WARNING] Exception purging storage object '{filename}': {del_err}")
                purge_storage_success = False
                
        if purge_storage_success:
            print("      - Remote storage bucket purged successfully.")
        else:
            print("      [WARNING] Storage purging completed with errors. Halting database deletion to prevent mismatch.")
            print("                Please verify RLS Delete permissions in your Supabase console.")
            return False

        # 8. Delete rows from Supabase SQL table
        print(f"[7/7] Purging SQL records older than 3 months from database...")
        delete_db_url = f"{self.url}/rest/v1/{self.table}?date=lte.{cutoff_date}"
        
        try:
            del_db_r = requests.delete(delete_db_url, headers=self.headers, timeout=10)
            if del_db_r.status_code in [200, 204]:
                print(f"[SUCCESS] Remote database cleared successfully! Housekeeping completed!")
                print(f"          - Staged Archive File: {os.path.abspath(zip_filepath)}")
                print("=" * 80)
                return True
            else:
                print(f"[DB PURGE ERROR] Deletion failed. Status: {del_db_r.status_code}, Response: {del_db_r.text}")
                print("[ADVISORY] Please ensure your PostgREST/RLS policies permit 'DELETE' operations on public/anon keys.")
                return False
        except Exception as e:
            print(f"[DB PURGE ERROR] Exception deleting database records: {e}")
            return False

    def _cleanup_local_temp(self, temp_path):
        """Removes the local temporary directory."""
        if os.path.exists(temp_path):
            try:
                shutil.rmtree(temp_path)
            except Exception as e:
                print(f"[WARNING] Failed to clean up temp dir {temp_path}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Supabase Housekeeping and Data Archiver Utility")
    parser.add_argument(
        "--days", 
        type=int, 
        default=90, 
        help="Archive and purge records older than this many days (default: 90 / 3 months)"
    )
    parser.add_argument(
        "--dry-run", 
        action="store_true", 
        help="Downloads and zips data locally but does NOT perform any deletions in the cloud"
    )
    
    args = parser.parse_args()
    
    archiver = DatabaseArchiver(days=args.days, dry_run=args.dry_run)
    archiver.run_archiver()
