import argparse
import gc
import json
import os
import time
import threading
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
from typing import Dict, List

import torch
import requests
from urllib.parse import urlparse

from utils.logger import get_logger
from core.config import Settings
from manager.shiur_api_manager import ShiurAPI
from services.db_service import get_incomplete_jobs, update_job_status, fetch_and_sync_shiurim_from_api
from services.api_service import complete_shiur_with_transcription_json, update_shiur_api_status
from services.summary_service import GeminiSummaryGenerator
from manager.shiur_api_manager import TranscriptionState
from faster_whisper import WhisperModel

logger = get_logger(__name__)

settings = Settings()

# Initialize summary generator
_gemini_api_key = settings.GEMINI_API_KEY
try:
    summary_generator = GeminiSummaryGenerator(_gemini_api_key) if _gemini_api_key else None
    if summary_generator:
        logger.info(f"Summary generator initialized (model: {summary_generator.model})")
    else:
        logger.warning("GEMINI_API_KEY not set — summary generation disabled")
except Exception as e:
    logger.warning(f"Summary generator init failed: {e}. Summaries will be skipped.")
    summary_generator = None

# ----------------- Word-level transcription engine -----------------
# MODEL_DIR = "/home/nofal/v10_word_level/whisper-large-turbo-finetuned-ct2"
MODEL_DIR = "/app/whisper-large-turbo-finetuned-ct2"
logger.info(f"Loading faster-whisper word-level model from {MODEL_DIR}...")
word_model = WhisperModel(MODEL_DIR, device="cuda", compute_type="float16",local_files_only=True)
logger.info("Model loaded successfully")

# ----------------- Audio download -----------------
def download_audio_file(audio_url: str, audio_id: str, input_dir: str) -> str:
    os.makedirs(input_dir, exist_ok=True)
    filename = os.path.basename(urlparse(audio_url).path) or f"audio_{audio_id}.mp3"
    file_path = os.path.join(input_dir, filename)
    if os.path.exists(file_path):
        return file_path

    logger.info(f"{audio_id}: Downloading audio from {audio_url}")
    response = requests.get(audio_url, stream=True, timeout=300)
    try:
        response.raise_for_status()
        with open(file_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
    finally:
        response.close()

    return file_path

# ----------------- Word-level transcription -----------------
def transcribe_with_word_timestamps(mp3_path: str) -> Dict:
    """Return word-level transcription and audio duration"""
    if not os.path.exists(mp3_path):
        raise FileNotFoundError(f"{mp3_path} does not exist")

    logger.info(f"Transcribing (word-level): {mp3_path}...")
    segments, info = word_model.transcribe(mp3_path, word_timestamps=True, beam_size=5)

    output_data = {
        "language": info.language,
        "language_probability": info.language_probability,
        "words": [],
    }

    for segment in segments:
        if segment.words:
            for word in segment.words:
                output_data["words"].append({
                    "word": word.word.strip(),
                    "start": round(word.start, 3),
                    "end": round(word.end, 3),
                    "probability": round(word.probability, 3),
                })

    duration_seconds = getattr(info, "duration", None)
    if not duration_seconds and output_data["words"]:
        duration_seconds = output_data["words"][-1]["end"]

    return output_data, float(duration_seconds or 0.0)

# ----------------- Single job processing -----------------
def process_single_job(job_data):
    job_id, audio_id, file_url = job_data
    logger.info(f"{audio_id}: Starting processing")
    start_time = time.time()

    update_job_status(job_id, None, started_at=datetime.now(timezone.utc))

    try:
        # Download
        try:
            audio_path = download_audio_file(file_url, audio_id, settings.INPUT_DIR)
            update_job_status(job_id, 'downloaded')
            update_shiur_api_status(audio_id, TranscriptionState.FILE_DOWNLOADED)
        except Exception as e:
            error_msg = f"Download failed: {e}"
            update_job_status(job_id, 'download_failed', error_message=error_msg)
            update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_ERROR)
            logger.error(f"{audio_id}: {error_msg}")
            return (audio_id, 0, False, error_msg, 'download_failed')

        # Transcription
        update_job_status(job_id, 'transcribing')
        update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_STARTED)

        try:
            transcriptions, duration_seconds = transcribe_with_word_timestamps(audio_path)

            # Remove audio after transcription
            try:
                if os.path.isfile(audio_path):
                    os.remove(audio_path)
            except Exception as e:
                logger.warning(f"{audio_id}: Could not remove audio file: {e}")

            # Save JSON
            os.makedirs(settings.OUTPUT_DIR, exist_ok=True)
            output_file = os.path.join(settings.OUTPUT_DIR, f"{audio_id}_transcript.json")
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(transcriptions, f, ensure_ascii=False, indent=2)
            logger.info(f"{audio_id}: Transcription saved to {output_file}")

            def generate_summary_and_complete():
                # Generate summary from word-level transcription
                summary = None
                if summary_generator:
                    try:
                        logger.info(f"{audio_id}: Starting async summary generation...")
                        words = transcriptions.get("words", []) if isinstance(transcriptions, dict) else transcriptions
                        summary = summary_generator.generate(words, audio_id)
                    except Exception as e:
                        logger.warning(f"{audio_id}: Summary generation failed (non-fatal): {e}")

                # Send transcription (and optional summary) to API
                try:
                    complete_shiur_with_transcription_json(audio_id, transcriptions, summary=summary)
                    update_job_status(job_id, 'completed', completed_at=datetime.now(timezone.utc), audio_duration_seconds=duration_seconds)
                    update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_COMPLETED)
                    logger.info(f"{audio_id}: Async API completion finished successfully.")
                except Exception as e:
                    error_msg = f"Async completion failed: {e}"
                    logger.error(f"{audio_id}: {error_msg}")
                    update_job_status(job_id, 'transcription_failed', error_message=error_msg)
                    update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_ERROR)

            # Do summary and completion asynchronously to free up transcription thread
            threading.Thread(target=generate_summary_and_complete, daemon=True, name=f"summary_{audio_id}").start()

            elapsed = time.time() - start_time
            return (audio_id, elapsed, True, None, None)

        except Exception as e:
            error_msg = f"Transcription failed: {e}"
            update_job_status(job_id, 'transcription_failed', error_message=error_msg)
            update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_ERROR)
            logger.error(f"{audio_id}: {error_msg}")
            return (audio_id, 0, False, error_msg, 'transcription_failed')

    except Exception as e:
        error_msg = f"Unexpected error: {e}"
        update_job_status(job_id, 'crashed', error_message=error_msg)
        update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_ERROR)
        logger.error(f"{audio_id}: {error_msg}")
        return (audio_id, 0, False, error_msg, 'crashed')

# ----------------- Queue processing -----------------
def process_jobs_queue(input_dir, output_dir, max_workers=4, shiur_api_count=10):
    os.makedirs(output_dir, exist_ok=True)

    db_jobs = get_incomplete_jobs()
    api_jobs = fetch_and_sync_shiurim_from_api(count=shiur_api_count)

    all_jobs_dict = {}
    for job in db_jobs:
        all_jobs_dict[job.audio_id] = (job.id, job.audio_id, job.file_url)
    for job in api_jobs:
        audio_id = job.get('audio_id')
        if audio_id:
            all_jobs_dict[audio_id] = (job.get('job_id'), audio_id, job.get('file_url'))

    all_jobs = list(all_jobs_dict.values())
    logger.info(f"Total jobs to process: {len(all_jobs)}")
    if not all_jobs:
        return 0

    job_queue = Queue()
    for job in all_jobs:
        job_queue.put(job)

    elapsed_times = []
    errors = []
    total_start_time = time.time()

    def worker():
        while True:
            try:
                item = job_queue.get_nowait()
            except Exception:
                break
            try:
                result = process_single_job(item)
                audio_id, elapsed, success, error_msg, error_type = result
                if success:
                    elapsed_times.append((audio_id, elapsed))
                else:
                    errors.append((audio_id, error_msg, error_type))
            finally:
                job_queue.task_done()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(worker) for _ in range(max_workers)]
        job_queue.join()
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                logger.error(f"Worker thread error: {e}")

    total_elapsed = time.time() - total_start_time
    logger.info(f"Processed: {len(elapsed_times)} success, failed {len(errors)} in {total_elapsed:.2f}s")
    return len(all_jobs)

# ----------------- Main loop -----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Word-level transcription service")
    parser.add_argument('--max-workers', type=int, default=4)
    parser.add_argument('--shiur-api-count', type=int, default=10)
    args = parser.parse_args()

    while True:
        try:
            jobs_processed = process_jobs_queue(
                settings.INPUT_DIR,
                settings.OUTPUT_DIR,
                max_workers=args.max_workers,
                shiur_api_count=args.shiur_api_count
            )
        except KeyboardInterrupt:
            logger.info("Shutting down...")
            break
        except Exception as e:
            logger.error(f"Fatal error: {e}")
            time.sleep(settings.CHECK_INTERVAL_SECONDS)
        finally:
            gc.collect()
            torch.cuda.empty_cache()