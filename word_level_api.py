import argparse
import gc
import json
import os
import subprocess
import time
import threading
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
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
from manager.shiur_api_manager import TranscriptionState
from faster_whisper import WhisperModel
import shutil

logger = get_logger(__name__)

settings = Settings()

# ----------------- Word-level transcription engine -----------------
# MODEL_DIR = "/home/nofal/v10_word_level/whisper-large-turbo-finetuned-ct2"
MODEL_DIR = "/app/whisper-large-turbo-finetuned-ct2"
logger.info(f"Loading faster-whisper word-level model from {MODEL_DIR}...")
word_model = WhisperModel(MODEL_DIR, device="cuda", compute_type="float16",local_files_only=True)
logger.info("Model loaded successfully")

GAP_THRESHOLD_SECONDS = 5.0


# ----------------- Gap detection & re-transcription -----------------
def _extract_audio_slice(src: str, start: float, end: float, dst: str) -> None:
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", src, "-ss", str(start), "-to", str(end),
         "-c:a", "libmp3lame", "-q:a", "2", dst],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg slice failed: {result.stderr[-300:]}")


def _transcribe_slice_words(slice_path: str, time_offset: float) -> List[Dict]:
    segments, _ = word_model.transcribe(
        slice_path,
        word_timestamps=True,
        beam_size=5,
        no_speech_threshold=0.85,
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        condition_on_previous_text=False,
        vad_filter=False,
        temperature=0,
    )
    words = []
    for segment in segments:
        if segment.words:
            for word in segment.words:
                words.append({
                    "word": word.word.strip(),
                    "start": round(word.start + time_offset, 3),
                    "end": round(word.end + time_offset, 3),
                    "probability": round(word.probability, 3),
                })
    return words


def _fill_timestamp_gaps(words: List[Dict], audio_path: str) -> List[Dict]:
    if len(words) < 2:
        return words

    result = []
    gap_count = 0
    for i, word in enumerate(words):
        result.append(word)
        if i < len(words) - 1:
            gap = words[i + 1]["start"] - word["end"]
            if gap > GAP_THRESHOLD_SECONDS:
                gap_count += 1
                slice_path = audio_path + f".gap_{gap_count}.mp3"
                try:
                    _extract_audio_slice(audio_path, word["end"], words[i + 1]["start"], slice_path)
                    slice_words = _transcribe_slice_words(slice_path, word["end"])
                    if slice_words:
                        logger.info(f"Gap {word['end']:.1f}s → {words[i+1]['start']:.1f}s: filled with {len(slice_words)} words")
                        result.extend(slice_words)
                    else:
                        logger.info(f"Gap {word['end']:.1f}s → {words[i+1]['start']:.1f}s: genuine silence, kept")
                except Exception as e:
                    logger.warning(f"Could not fill gap at {word['end']:.1f}s: {e}")
                finally:
                    if os.path.exists(slice_path):
                        os.remove(slice_path)

    if gap_count:
        logger.info(f"Processed {gap_count} gaps > {GAP_THRESHOLD_SECONDS}s in {os.path.basename(audio_path)}")
    return result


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

# ----------------- Video → audio extraction -----------------
def extract_audio_from_video(video_path: str, audio_id: str) -> str:
    """Extract MP3 audio track from an MP4 file using ffmpeg. Returns the MP3 path."""
    audio_path = str(Path(video_path).with_suffix(".mp3"))
    if os.path.exists(audio_path):
        logger.info(f"{audio_id}: Audio already extracted: {audio_path}")
        return audio_path
    logger.info(f"{audio_id}: Extracting audio from video {video_path} …")
    result = subprocess.run(
        [
            "ffmpeg", "-y", "-i", video_path,
            "-vn",
            "-acodec", "libmp3lame",
            "-q:a", "2",
            audio_path,
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg audio extraction failed for {video_path}:\n{result.stderr[-500:]}"
        )
    logger.info(f"{audio_id}: Extracted audio → {audio_path}")
    return audio_path


# ----------------- Word-level transcription -----------------
def transcribe_with_word_timestamps(mp3_path: str) -> Dict:
    """Return word-level transcription and audio duration.

    Pass 1: full-audio transcription with deterministic decoding.
    Pass 2: re-transcribe any gap > GAP_THRESHOLD_SECONDS between words.
    """
    if not os.path.exists(mp3_path):
        raise FileNotFoundError(f"{mp3_path} does not exist")

    logger.info(f"[Pass 1] Starting full-audio transcription: {os.path.basename(mp3_path)}")
    t0 = time.time()

    segments, info = word_model.transcribe(
        mp3_path,
        word_timestamps=True,
        beam_size=5,
        no_speech_threshold=0.85,
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        condition_on_previous_text=False,
        vad_filter=False,
        temperature=0,
    )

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

    pass1_elapsed = time.time() - t0
    logger.info(f"[Pass 1] Done — {len(output_data['words'])} words in {pass1_elapsed:.1f}s")

    logger.info(f"[Pass 2] Scanning for gaps > {GAP_THRESHOLD_SECONDS}s ...")
    t1 = time.time()
    words_before = len(output_data["words"])
    output_data["words"] = _fill_timestamp_gaps(output_data["words"], mp3_path)
    words_added = len(output_data["words"]) - words_before
    pass2_elapsed = time.time() - t1
    logger.info(f"[Pass 2] Done — {words_added} words added from gap fills in {pass2_elapsed:.1f}s")

    duration_seconds = getattr(info, "duration", None)
    if not duration_seconds and output_data["words"]:
        duration_seconds = output_data["words"][-1]["end"]

    logger.info(f"Total: {len(output_data['words'])} words | Duration: {float(duration_seconds or 0.0):.1f}s | Elapsed: {pass1_elapsed + pass2_elapsed:.1f}s")
    return output_data, float(duration_seconds or 0.0)

# ----------------- Helpers -----------------
def _try_update_api_status(audio_id, state):
    """Best-effort API status update — logs a warning on failure but never raises."""
    try:
        update_shiur_api_status(audio_id, state)
    except Exception as e:
        logger.warning(f"[{audio_id}] Could not set API state to {state.name}: {e}")


# ----------------- Single job processing -----------------
def process_single_job(job_data):
    job_id, audio_id, file_url = job_data
    logger.info(f"[{audio_id}] Starting processing")
    start_time = time.time()

    update_job_status(job_id, None, started_at=datetime.now(timezone.utc))


        # Download + extract audio
    try:
        url_suffix = Path(urlparse(file_url).path).suffix.lower()
        if url_suffix == ".mp4":
            video_path = download_audio_file(file_url, audio_id, settings.INPUT_DIR)
            audio_path = extract_audio_from_video(video_path, audio_id)
        else:
            audio_path = download_audio_file(file_url, audio_id, settings.INPUT_DIR)
            video_path = None
        update_job_status(job_id, 'downloaded')
        update_shiur_api_status(audio_id, TranscriptionState.FILE_DOWNLOADED)
    except Exception as e:
        error_msg = f"Download failed: {e}"
        update_job_status(job_id, 'download_failed', error_message=error_msg)
        update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_ERROR)
        logger.error(f"{audio_id}: {error_msg}")
        return (audio_id, 0, False, error_msg, 'download_failed')

    # Transcription
    _try_update_api_status(audio_id, TranscriptionState.PROCESSING_STARTED)
    update_job_status(job_id, 'transcribing')

    try:
        transcriptions, duration_seconds = transcribe_with_word_timestamps(audio_path)

        try:
            transcriptions, duration_seconds = transcribe_with_word_timestamps(audio_path)

            # Remove audio (and original video if extracted) after transcription
            try:
                if os.path.isfile(audio_path):
                    os.remove(audio_path)
                if video_path and os.path.isfile(video_path):
                    os.remove(video_path)
            except Exception as e:
                logger.warning(f"{audio_id}: Could not remove audio file: {e}")

            # Send transcription to API
            complete_shiur_with_transcription_json(audio_id, transcriptions)
            update_job_status(job_id, 'completed', completed_at=datetime.now(timezone.utc), audio_duration_seconds=duration_seconds)
            update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_COMPLETED)

            elapsed = time.time() - start_time
            return (audio_id, elapsed, True, None, None)

        except Exception as e:
            logger.warning(f"[{audio_id}] Could not remove audio file: {e}")

        complete_shiur_with_transcription_json(audio_id, transcriptions)
        _try_update_api_status(audio_id, TranscriptionState.PROCESSING_COMPLETED)
        update_job_status(job_id, 'completed', completed_at=datetime.now(timezone.utc), audio_duration_seconds=duration_seconds)

        elapsed = time.time() - start_time
        return (audio_id, elapsed, True, None, None)

    except Exception as e:
        error_msg = f"Transcription failed: {e}"
        logger.exception(f"[{audio_id}] Transcription failed")
        _try_update_api_status(audio_id, TranscriptionState.PROCESSING_ERROR)
        update_job_status(job_id, 'transcription_failed', error_message=error_msg)
        return (audio_id, 0, False, error_msg, 'transcription_failed')

# ----------------- Queue processing -----------------
def process_jobs_queue(input_dir, output_dir, max_workers=4, shiur_api_count=10):
    shutil.rmtree(input_dir, ignore_errors=True)
    os.makedirs(input_dir, exist_ok=True)
    logger.info(f"Cleared inbox folder: {input_dir}")
    os.makedirs(output_dir, exist_ok=True)

    db_jobs = get_incomplete_jobs()
    logger.info(f"db_jobs : {len(db_jobs)}")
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
            except Exception as e:
                logger.exception(f"Unhandled error in worker for job {item}")
                try:
                    errors.append((item[1], str(e), 'worker_exception'))
                except Exception:
                    pass
            finally:
                job_queue.task_done()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(worker) for _ in range(max_workers)]
        job_queue.join()
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                logger.exception("Worker thread error")

    total_elapsed = time.time() - total_start_time
    logger.info(f"Processed: {len(elapsed_times)} success, failed {len(errors)} in {total_elapsed:.2f}s")
    return len(all_jobs)

# ----------------- Main loop -----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Word-level transcription service")
    parser.add_argument('--max_workers', type=int, default=4)
    parser.add_argument('--shiur_api_count', type=int, default=20)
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
