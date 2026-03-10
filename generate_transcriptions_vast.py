import argparse
import gc
import time
import json
import os
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
import requests
from typing import Dict, List, Union
from enum import Enum
import traceback
from pydantic_settings import BaseSettings
import logging
from pathlib import Path
import torchaudio
from torchaudio.transforms import Resample
from urllib.parse import urlparse
from transformers import WhisperFeatureExtractor, WhisperTokenizer, WhisperForConditionalGeneration
import torch
from types import SimpleNamespace
import threading
from utils.logger import get_logger
from services.db_service import get_incomplete_jobs, update_job_status, fetch_and_sync_shiurim_from_api
from services.api_service import complete_shiur_with_transcription_json, update_shiur_api_status
from services.transcription_service import TranscriptionEngine
from utils.audio_processing import download_audio_file
from core.config import settings
from manager.shiur_api_manager import TranscriptionState

logger = get_logger(__name__, log_file="stt_whisper_timestamps.log")


# Initialize the transcription engine globally
# It will load the model once when the script starts
try:
    engine = TranscriptionEngine()
except Exception as e:
    logger.error(f"Failed to initialize Transcription Engine: {e}")
    raise

def process_single_job(job_data):
    """Process a single audio job: download, transcribe, and update status"""
    job_id, audio_id, file_url = job_data
    
    logger.info(f"{audio_id}: Starting processing")
    start_time = time.time()
    
    update_job_status(job_id, None, started_at=datetime.now(timezone.utc))
    
    try:
        # Download audio file
        try:
            audio_path = download_audio_file(file_url, audio_id, settings.INPUT_DIR)
            # Update DB and ShiurAPI status to downloaded
            if job_id is not None:
                update_job_status(job_id, 'downloaded')
            update_shiur_api_status(audio_id, TranscriptionState.FILE_DOWNLOADED)
        except Exception as e:
            error_msg = f"Failed to download audio: {str(e)}"
            error_type = type(e).__name__
            if job_id is not None:
                update_job_status(job_id, 'download_failed', error_message=error_msg, error_type=error_type)
            update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_ERROR)
            logger.error(f"{audio_id}: {error_msg}")
            return (audio_id, 0, False, error_msg, 'download_failed')
        
        if job_id is not None:
            update_job_status(job_id, 'transcribing')
        update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_STARTED)
        
        try:
            # Use the global engine instance
            transcriptions, duration_seconds = engine.transcribe_audio_in_chunks(audio_path)

            # Remove downloaded audio file after transcription
            try:
                if os.path.isfile(audio_path):
                    os.remove(audio_path)
            except OSError as e:
                logger.warning(f"{audio_id}: Could not remove audio file {audio_path}: {e}")

            # Save transcription to JSON only when enabled via env
            if settings.SAVE_TRANSCRIPTION_JSON:
                output_file = os.path.join(settings.OUTPUT_DIR, f"{audio_id}_finetuned.json")
                os.makedirs(settings.OUTPUT_DIR, exist_ok=True)
                with open(output_file, "w", encoding="utf-8") as f:
                    json.dump(transcriptions, f, ensure_ascii=False, indent=2)
                logger.info(f"{audio_id}: Transcription saved to {output_file}")

            # Send transcription to complete_shiur API
            if transcriptions:  
                complete_shiur_with_transcription_json(audio_id, transcriptions)
                if job_id is not None:
                    update_job_status(job_id, 'completed', completed_at=datetime.now(timezone.utc), audio_duration_seconds=duration_seconds)
                update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_COMPLETED)
            else:
                logger.warning(f"{audio_id}: Transcription is empty. Shiur not marked as completed.")

            del transcriptions
            end_time = time.time()
            elapsed = end_time - start_time
            return (audio_id, elapsed, True, None, None)
            
        except Exception as e:
            error_msg = f"Transcription failed: {str(e)}"
            error_type = type(e).__name__
            if job_id is not None:
                update_job_status(job_id, 'transcription_failed', error_message=error_msg, error_type=error_type)
            update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_ERROR)
            logger.error(f"{audio_id}: {error_msg}")
            return (audio_id, 0, False, error_msg, 'transcription_failed')
    
    except Exception as e:
        error_msg = f"Unexpected error: {str(e)}"
        error_type = type(e).__name__
        if job_id is not None:
            update_job_status(job_id, 'crashed', error_message=error_msg, error_type=error_type)
        update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_ERROR)
        logger.error(f"{audio_id}: {error_msg}")
        return (audio_id, 0, False, error_msg, 'crashed')

def process_jobs_queue(input_dir, output_dir, max_workers=4, shiur_api_count=10):
    """
    Process audio jobs from database and ShiurAPI using parallel processing.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    db_jobs = get_incomplete_jobs()
    logger.info(f"Found {len(db_jobs)} incomplete jobs in database")
    api_jobs = fetch_and_sync_shiurim_from_api(count=shiur_api_count)
    logger.info(f"Found {len(api_jobs)} incomplete jobs in API")
    
    all_jobs_dict = {}
    for job in db_jobs:
        all_jobs_dict[job.audio_id] = (job.id, job.audio_id, job.file_url)
    for job in api_jobs:
        audio_id = job.get('audio_id')
        if audio_id:
            all_jobs_dict[audio_id] = (job.get('job_id'), audio_id, job.get('file_url'))
    
    all_jobs = list(all_jobs_dict.values())
    logger.info(f"Found {len(all_jobs)} total jobs")
    if not all_jobs:
        return 0
    
    # Create queue and add all jobs (only pass job_id, audio_id, file_url)
    job_queue = Queue()
    for job_id, audio_id, file_url in all_jobs:
        job_queue.put((job_id, audio_id, file_url))
    
    elapsed_times = []
    errors = []
    total_start_time = time.time()
    
    # Use ThreadPoolExecutor with queue-based task submission
    def process_from_queue():
        """Worker function that processes items from queue"""
        while True:
            try:
                # Get next item (blocks until available)
                item = job_queue.get()
                if item is None:  # Sentinel value to stop worker
                    job_queue.task_done()
                    break
                
                result = process_single_job(item)
                audio_id, elapsed, success, error_msg, error_type = result
                if success:
                    elapsed_times.append((audio_id, elapsed))
                else:
                    errors.append((audio_id, error_msg, error_type))
                
                job_queue.task_done()
            except Exception as e:
                logger.error(f"Worker error: {e}")
                try:
                    job_queue.task_done()
                except ValueError:
                    pass
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        
        futures = [
            executor.submit(process_from_queue)
            for _ in range(max_workers)
        ]
        
        job_queue.join()
        
        for _ in range(max_workers):
            job_queue.put(None)
        
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                logger.error(f"Worker thread error: {e}")

    total_elapsed = time.time() - total_start_time

    # Log summary of the run
    logger.info(
        f"Processed: {len(elapsed_times)} success, "
        f"failed {len(errors)} in {total_elapsed:.2f}s"
    )

    return len(all_jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Audio transcription service')
    parser.add_argument('--max-workers', type=int, default=6, help='Number of parallel workers')
    parser.add_argument('--shiur-api-count', type=int, default=60, help='Number of pending shiurim to fetch from API')
    args = parser.parse_args()
    
    MAX_WORKERS = args.max_workers
    SHIUR_API_COUNT = args.shiur_api_count
    
    logger.info(f"Starting service: {MAX_WORKERS} workers, check every {settings.CHECK_INTERVAL_SECONDS}s")
    
    try:
        while True:
            try:
                jobs_processed = process_jobs_queue(
                    settings.INPUT_DIR, 
                    settings.OUTPUT_DIR, 
                    max_workers=MAX_WORKERS,
                    shiur_api_count=SHIUR_API_COUNT
                )
                    
            except KeyboardInterrupt:
                logger.info("Shutting down...")
                break
            except Exception as e:
                logger.error(f"Error: {e}")
                time.sleep(settings.CHECK_INTERVAL_SECONDS)
            finally:
                gc.collect()
                torch.cuda.empty_cache()
                
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        time.sleep(settings.CHECK_INTERVAL_SECONDS)
