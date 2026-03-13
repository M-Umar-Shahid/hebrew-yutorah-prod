import argparse
import json
import logging
import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
from typing import Dict, List
from urllib.parse import urlparse

import requests
from pydantic_settings import BaseSettings

from faster_whisper import WhisperModel


# update this path according to virtual environment path
os.environ["LD_LIBRARY_PATH"] = (
    "/home/nofal/v10_word_level/venv/lib/python3.12/site-packages/nvidia/cudnn/lib:"
    + os.environ.get("LD_LIBRARY_PATH", "")
)


def get_logger(name: str = __name__, log_file: str = "word_level_transcriptions.log") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    return logger


logger = get_logger()
perf_tracker_log = get_logger("performance_tracker", log_file="word_level_performance.log")

# --- Global Session Performance Tracking ---
_perf_lock = threading.Lock()
_session_start_time = time.time()
_total_audio_s_transcribed = 0.0

def track_performance(duration_s, audio_id):
    """Accumulate audio duration and log session-wide performance after every file."""
    global _total_audio_s_transcribed
    with _perf_lock:
        _total_audio_s_transcribed += duration_s
        now = time.time()
        elapsed_session = now - _session_start_time
        
        perf_tracker_log.info(
            f"✅ Finished: {audio_id} | "
            f"This File: {duration_s:.2f}s | "
            f"Cumulative Audio: {_total_audio_s_transcribed/3600:.3f} hrs | "
            f"Session Elapsed: {elapsed_session/60:.2f} min"
        )


class Settings(BaseSettings):
    # API Configuration
    X_AUTH_TOKEN: str
    BASE_API_URL: str = "https://transcription.yutorah.org"

    # IO
    INPUT_DIR: str = "audios"
    OUTPUT_DIR: str = "word_transcriptions"

    # How many of API `count` to take from new vs old shiurim
    NEW_SHIURIM_PERCENTAGE: float = 0.3

    class Config:
        env_file = ".env"


settings = Settings()





def fetch_local_jobs(input_dir: str) -> List[Dict[str, str]]:
    """List audio files in the input directory and return as jobs."""
    extensions = (".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus")
    if not os.path.exists(input_dir):
        logger.warning(f"Input directory {input_dir} does not exist.")
        return []

    files = [f for f in os.listdir(input_dir) if f.lower().endswith(extensions)]
    jobs = []
    for f in files:
        audio_id = os.path.splitext(f)[0]
        jobs.append({
            "audio_id": audio_id,
            "file_path": os.path.join(input_dir, f)
        })
    return jobs


# ----------------- Word-level transcription core -----------------

MODEL_DIR = "/home/nofal/v10_word_level/whisper-large-turbo-finetuned-ct2"
logger.info(f"Loading faster-whisper model from {MODEL_DIR}...")
word_model = WhisperModel(MODEL_DIR, device="cuda", compute_type="float16")
_MODEL_LOCK = threading.Lock()
logger.info("Model loaded successfully")


def transcribe_with_word_timestamps(mp3_path: str) -> float:
    """
    Transcribe a single local file with word timestamps.

    Returns:
        duration_seconds (float): Approximate duration of audio for logging.
    """
    if not os.path.exists(mp3_path):
        logger.error(f"Error: File {mp3_path} not found.")
        return 0.0

    logger.info(f"Transcribing (word-level): {mp3_path}...")
    with _MODEL_LOCK:
        segments, info = word_model.transcribe(mp3_path, word_timestamps=True, beam_size=5)

    output_data = {
        "language": info.language,
        "language_probability": info.language_probability,
        "words": [],
    }

    for segment in segments:
        if segment.words:
            for word in segment.words:
                output_data["words"].append(
                    {
                        "word": word.word.strip(),
                        "start": round(word.start, 3),
                        "end": round(word.end, 3),
                        "probability": round(word.probability, 3),
                    }
                )

    output_filename = os.path.join(settings.OUTPUT_DIR, f"{os.path.basename(os.path.splitext(mp3_path)[0])}_transcript.json")
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=4, ensure_ascii=False)

    logger.info(f"Done! Transcription saved to: {output_filename}")
    logger.info(f"Total words transcribed: {len(output_data['words'])}")

    # Prefer model-reported duration; fall back to last word end
    duration_seconds = getattr(info, "duration", None)
    if not duration_seconds and output_data["words"]:
        duration_seconds = output_data["words"][-1]["end"]
    return float(duration_seconds or 0.0)


# ----------------- Parallel workers over Shiur API -----------------

def  process_single_job(job: Dict[str, str]) -> Dict[str, object]:
    """
    Process a single local audio file:
      - transcribe it
      - save output JSON to settings.OUTPUT_DIR
    """
    audio_id = job["audio_id"]
    audio_path = job["file_path"]

    logger.info(f"{audio_id}: Starting processing local file {audio_path}")
    start_time = time.time()
    duration_seconds = 0.0

    try:
        # Transcribe and measure audio duration
        duration_seconds = transcribe_with_word_timestamps(audio_path)

        # Track session performance
        track_performance(duration_seconds, audio_id)

        elapsed = time.time() - start_time
        logger.info(
            f"{audio_id}: Completed in {elapsed:.2f}s (audio duration ≈ {duration_seconds:.2f}s)"
        )
        return {
            "audio_id": audio_id,
            "elapsed": elapsed,
            "duration": duration_seconds,
            "success": True,
            "error": None,
        }
    except Exception as e:
        elapsed = time.time() - start_time
        logger.error(f"{audio_id}: Failed after {elapsed:.2f}s: {e}")
        return {
            "audio_id": audio_id,
            "elapsed": elapsed,
            "duration": duration_seconds,
            "success": False,
            "error": str(e),
        }


def process_jobs_queue(max_workers: int = 4) -> int:
    """
    Process local audios and process them in parallel worker threads.

    After each batch, logs:
      - total audio duration of all processed shiurim
      - total wall-clock time spent transcribing them
    """
    os.makedirs(settings.OUTPUT_DIR, exist_ok=True)

    jobs = fetch_local_jobs(settings.INPUT_DIR)
    logger.info(f"Found {len(jobs)} local audio files in {settings.INPUT_DIR}")
    if not jobs:
        return 0

    job_queue: "Queue[Dict[str, str]]" = Queue()
    for job in jobs:
        job_queue.put(job)

    results: List[Dict[str, object]] = []
    total_start_time = time.time()

    def worker():
        while True:
            try:
                job = job_queue.get_nowait()
            except Exception:
                break
            try:
                result = process_single_job(job)
                results.append(result)
            finally:
                job_queue.task_done()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(worker) for _ in range(max_workers)]
        job_queue.join()
        for future in as_completed(futures):
            # Just ensure all worker exceptions are surfaced and logged
            try:
                future.result()
            except Exception as e:
                logger.error(f"Worker thread error: {e}")

    total_wall_time = time.time() - total_start_time
    total_audio_duration = sum(float(r.get("duration") or 0.0) for r in results if r.get("success"))
    total_transcribe_time = sum(float(r.get("elapsed") or 0.0) for r in results if r.get("success"))
    success_count = sum(1 for r in results if r.get("success"))
    failure_count = len(results) - success_count

    logger.info(
        f"Batch summary: {success_count} success, {failure_count} failed, "
        f"total audio duration ≈ {total_audio_duration:.2f}s, "
        f"total transcription CPU time ≈ {total_transcribe_time:.2f}s, "
        f"wall-clock batch time ≈ {total_wall_time:.2f}s"
    )

    return len(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Word-level transcription service (Local directory mode)")
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Number of parallel workers",
    )
    args = parser.parse_args()
    process_jobs_queue(max_workers=args.max_workers)
    logger.info("All jobs processed successfully")