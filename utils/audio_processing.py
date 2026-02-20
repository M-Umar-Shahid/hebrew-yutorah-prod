import os
import requests
import torch
import torchaudio
from torchaudio.transforms import Resample
from urllib.parse import urlparse
from utils.logger import get_logger
from core.config import settings

logger = get_logger(__name__, log_file="stt_whisper_timestamps.log")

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
