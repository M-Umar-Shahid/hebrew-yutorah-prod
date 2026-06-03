import os
import subprocess
import requests
import torch
import torchaudio
from pathlib import Path
from torchaudio.transforms import Resample
from urllib.parse import urlparse
from utils.logger import get_logger
from core.config import settings

logger = get_logger(__name__, log_file="stt_whisper_timestamps.log")

GEMINI_MAX_FILE_SIZE = 400 * 1024 * 1024  # 400MB (safe margin below 500MB limit)


def load_audio(path, target_sr=settings.TARGET_SAMPLE_RATE):
    speech_array, sr = torchaudio.load(path)
    if speech_array.shape[0] > 1:
        speech_array = speech_array.mean(dim=0, keepdim=True)
    if sr != target_sr:
        resampler = Resample(orig_freq=sr, new_freq=target_sr)
        speech_array = resampler(speech_array)
    return speech_array.squeeze(0), target_sr


def chunk_audio(audio_tensor, chunk_size=settings.CHUNK_DURATION_SECONDS * settings.TARGET_SAMPLE_RATE):
    chunks = []
    for i in range(0, len(audio_tensor), chunk_size):
        chunks.append(audio_tensor[i:i+chunk_size])
    return chunks


def download_audio_file(audio_url, audio_id, input_dir):
    """Download audio file from URL to local directory"""
    os.makedirs(input_dir, exist_ok=True)
    filename = os.path.basename(urlparse(audio_url).path) or f"audio_{audio_id}.mp3"
    file_path = os.path.join(input_dir, filename)

    # Check if file already exists
    if os.path.exists(file_path):
        return file_path

    response = requests.get(audio_url, stream=True, timeout=300)
    try:
        response.raise_for_status()
        with open(file_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
    finally:
        response.close()
    return file_path


def extract_audio_from_mp4(video_path: str, audio_id: str) -> str:
    """Extract MP3 audio from MP4 video file using ffmpeg.

    Args:
        video_path: Path to the MP4 video file
        audio_id: Identifier for logging

    Returns:
        Path to the extracted MP3 file

    Raises:
        RuntimeError: If ffmpeg extraction fails
    """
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


def check_file_size(file_path: str, audio_id: str, max_size: int = GEMINI_MAX_FILE_SIZE) -> None:
    """Check if file exceeds maximum size for Gemini API.

    Args:
        file_path: Path to the file to check
        audio_id: Identifier for logging
        max_size: Maximum allowed file size in bytes (default: 400MB)

    Raises:
        RuntimeError: If file exceeds maximum size
    """
    file_size = os.path.getsize(file_path)
    size_mb = file_size / 1024 / 1024
    if file_size > max_size:
        raise RuntimeError(
            f"{audio_id}: Audio file too large ({size_mb:.1f} MB). "
            f"Maximum allowed size is {max_size / 1024 / 1024:.0f} MB for Gemini API."
        )
    logger.info(f"{audio_id}: File size check passed ({size_mb:.1f} MB)")


def cleanup_extracted_audio(audio_path: str, audio_id: str, is_extracted: bool = True) -> None:
    """Clean up extracted audio file to save disk space.

    Args:
        audio_path: Path to the extracted audio file
        audio_id: Identifier for logging
        is_extracted: Whether this was an extracted file (vs. original download)
    """
    if not is_extracted or not os.path.exists(audio_path):
        return

    try:
        size_mb = os.path.getsize(audio_path) / 1024 / 1024
        os.remove(audio_path)
        logger.info(f"{audio_id}: Cleaned up extracted audio file ({size_mb:.1f} MB): {audio_path}")
    except Exception as e:
        logger.warning(f"{audio_id}: Failed to clean up {audio_path}: {e}")


def extract_audio_slice(src: str, start: float, end: float, dst: str) -> None:
    """Extract a slice of audio from source to destination using ffmpeg.

    Args:
        src: Source audio file path
        start: Start time in seconds
        end: End time in seconds
        dst: Destination audio file path

    Raises:
        RuntimeError: If ffmpeg extraction fails
    """
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", src, "-ss", str(start), "-to", str(end),
         "-c:a", "libmp3lame", "-q:a", "2", dst],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg slice failed: {result.stderr[-300:]}")
