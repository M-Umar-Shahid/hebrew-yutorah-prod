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
from transformers import WhisperFeatureExtractor, WhisperTokenizer, WhisperForConditionalGeneration, AutomaticSpeechRecognitionPipeline
import torch
from types import SimpleNamespace
import threading
from silero_vad import load_silero_vad, get_speech_timestamps
from typing import Optional
from sqlalchemy import Column, BigInteger, String, Text, DateTime, Float, Index, create_engine, func, text
from sqlalchemy.exc import OperationalError as SAOperationalError
from sqlalchemy.ext.declarative import declarative_base

def get_logger(name: str = __name__, log_file: str = "lc_compliance.log") -> logging.Logger:
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    return logger


logger = get_logger(__name__, log_file="stt_whisper_timestamps.log")
perf_tracker_log = get_logger("performance_tracker", log_file="transcription_performance.log")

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
        
        # Real-time factor (RTF) for the whole session
        rtf = _total_audio_s_transcribed / elapsed_session if elapsed_session > 0 else 0
        
        perf_tracker_log.info(
            f"✅ Finished: {audio_id} | "
            f"This File: {duration_s:.2f}s | "
            f"Cumulative Audio: {_total_audio_s_transcribed/3600:.3f} hrs | "
            f"Session Elapsed: {elapsed_session/60:.2f} min | "
        )

Base = declarative_base()

class AudioProcessingJob(Base):
    """Model for audio processing jobs table"""
    __tablename__ = 'audio_processing_jobs'
    
    # Primary identification (BIGSERIAL)
    id = Column(BigInteger, primary_key=True, autoincrement=True)
    audio_id = Column(String(255), nullable=False, unique=True)
    
    # File info
    file_url = Column(Text, nullable=False)
    
    # Status (using enum or check constraint)
    status = Column(String(50), nullable=False, server_default='pending')
    # Possible values: pending, downloaded, download_failed, 
    #                  transcribing, transcribed, transcription_failed,
    #                  completed, crashed
    
    # Timestamps
    created_at = Column(DateTime, server_default=func.current_timestamp(), nullable=False)
    updated_at = Column(DateTime, server_default=func.current_timestamp(), onupdate=datetime.utcnow, nullable=False)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    
    # Error info
    error_message = Column(Text, nullable=True)
    error_type = Column(Text, nullable=True)

    # Audio duration in seconds (set when completed)
    audio_duration_seconds = Column(Float, nullable=True)

    # Indexes
    __table_args__ = (
        Index('idx_status', 'status'),
        Index('idx_audio_id', 'audio_id'),
    )
    
    def __repr__(self):
        return f"<AudioProcessingJob(id={self.id}, audio_id='{self.audio_id}', status='{self.status}')>"
    
    def to_dict(self):
        """Convert model instance to dictionary"""
        return {
            'id': self.id,
            'audio_id': self.audio_id,
            'file_url': self.file_url,
            'status': self.status,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
            'started_at': self.started_at.isoformat() if self.started_at else None,
            'completed_at': self.completed_at.isoformat() if self.completed_at else None,
            'error_message': self.error_message,
            'error_type': self.error_type,
            'audio_duration_seconds': self.audio_duration_seconds
        }

def get_session():
    """Create database session. Retries once on transient disconnect (e.g. server closed connection)."""
    global _ENGINE, _SessionLocal
    last_err = None
    for attempt in range(2):
        session = None
        try:
            engine = get_engine()
            if _SessionLocal is None:
                _SessionLocal = sessionmaker(bind=engine)
            session = _SessionLocal()
            session.execute(text("SELECT 1"))
            return session
        except Exception as e:
            last_err = e
            if session:
                try:
                    session.close()
                except Exception:
                    pass
            if attempt == 0 and (isinstance(e, SAOperationalError) or _is_transient_db_disconnect(e)):
                dispose_engine()
                time.sleep(0.25)
                continue
            raise
    if last_err is not None:
        raise last_err


class Settings(BaseSettings):
    APP_NAME: str = "Yutorah Transcription Service"
    APP_DESCRIPTION: str = "Audio transcription service using Whisper"

    # Database Configuration
    DATABASE_URL: str

    # API Configuration
    X_AUTH_TOKEN: str
    BASE_API_URL: str = "https://transcription.yutorah.org"

    # Whisper Model Configuration
    WHISPER_MODEL: str = 'openai/whisper-large-v3-turbo'
    WHISPER_FINETUNED_MODEL_PATH: str = './whisper-large-turbo-finetuned'

    # Audio Processing
    INPUT_DIR: str = "audios"
    OUTPUT_DIR: str = "sentence_transcriptions"
    TARGET_SAMPLE_RATE: int = 16000
    CHUNK_DURATION_SECONDS: int = 30
    
    # Service Configuration
    CHECK_INTERVAL_SECONDS: int = 30
    # Save transcription to a local JSON file (default: no)
    SAVE_TRANSCRIPTION_JSON: bool = False
    NEW_SHIURIM_PERCENTAGE: float = 0.3
    # Sentence splitting: segments with more than this many words are split by sentence
    MAX_SEGMENT_WORDS: int = 15
    gemini_api_key: str
    old_shiur_model: str
    new_shiur_model: str
    enviornment: str
    
    class Config:
        env_file = ".env"

settings = Settings()



class TranscriptionEngine:
    def __init__(self, model_name=settings.WHISPER_MODEL, finetuned_path=settings.WHISPER_FINETUNED_MODEL_PATH):
        self._lock = threading.Lock()
        cuda_available = torch.cuda.is_available()
        self.device = "cuda" if cuda_available else "cpu"

        if torch.cuda.is_available():
            print("GPU name:", torch.cuda.get_device_name(0))
        
        if self.device != "cuda":
            msg = "Transcription requires a GPU (CUDA). No GPU detected. Aborting."
            logger.error(msg)
            raise RuntimeError(msg)
        
        logger.info(f"Loading model on {self.device}...")
        
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(model_name)
        self.tokenizer = WhisperTokenizer.from_pretrained(model_name, task="transcribe")
        self.processor = SimpleNamespace(feature_extractor=self.feature_extractor, tokenizer=self.tokenizer)
        
        checkpoint_path = f"{finetuned_path}/checkpoint-1000"
        try:
            self.model = WhisperForConditionalGeneration.from_pretrained(checkpoint_path)
            logger.info(f"Loaded finetuned model from {checkpoint_path}")
        except Exception as e:
            logger.warning(f"Could not load finetuned model from {checkpoint_path}, falling back to base model: {e}")
            self.model = WhisperForConditionalGeneration.from_pretrained(model_name)
        
        self.model.config.forced_decoder_ids = None
        self.model.generation_config.forced_decoder_ids = None
        self.model.eval()
        self.model.to(self.device)

        # Build the HuggingFace ASR pipeline once so it can be reused across calls.
        # max_new_tokens caps per-window token generation, preventing very long
        # chunks when VAD segments still contain several sentences.
        self.pipe = AutomaticSpeechRecognitionPipeline(
            model=self.model,
            tokenizer=self.tokenizer,
            feature_extractor=self.feature_extractor,
            device=self.device,
            max_new_tokens=128,
            batch_size=16, # Enable batching for high throughput
        )

        # Silero-VAD is used to pre-segment audio. To allow parallelism on the CPU
        # without state corruption, we will load this model per-thread inside
        # the transcribing method.
        self._vad_model_local = threading.local()

        # Word-level timestamps require alignment_heads in generation_config.
        # Official openai/whisper-large-v3-turbo has them; fine-tuned checkpoints
        # may or may not inherit them — we detect and fall back gracefully.
        self._word_timestamps_available = bool(
            getattr(self.model.generation_config, "alignment_heads", None)
        )
        if self._word_timestamps_available:
            logger.info("alignment_heads found — word-level timestamps enabled")
        else:
            logger.warning(
                "alignment_heads not set in generation_config; "
                "word-level timestamps unavailable. "
                "Falling back to segment-level timestamps + sentence post-processing."
            )

            # raise RuntimeError(msg)

        logger.info("Model loaded successfully")

    def _get_vad_model(self):
        """Get or initialize a VAD model for the current thread."""
        if not hasattr(self._vad_model_local, 'model'):
            # VAD is CPU-bound and small, so creating one per worker is safe
            # and prevents the 'index out of range' state errors.
            model = load_silero_vad(onnx=False)
            model.to("cpu")
            self._vad_model_local.model = model
        return self._vad_model_local.model

    def _vad_segment_audio(
        self,
        audio_np,
        sr,
        max_segment_s: float = 15.0,
        min_silence_ms: int = 300,
        pad_ms: int = 200,
    ):
        """
        Use Silero-VAD to detect speech boundaries. Runs on CPU.
        """
        wav = torch.from_numpy(audio_np)
        vad_model = self._get_vad_model()
        
        timestamps = get_speech_timestamps(
            wav,
            vad_model,
            sampling_rate=sr,
            max_speech_duration_s=max_segment_s,
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=pad_ms,
            return_seconds=False,
        )

        if not timestamps:
            # No speech detected — fall back to treating the whole file as one segment
            logger.warning("Silero-VAD found no speech segments; treating full audio as one segment")
            duration_s = len(audio_np) / sr
            return [(0.0, duration_s, audio_np)]

        segments = []
        for ts in timestamps:
            start_sample = ts["start"]
            end_sample   = ts["end"]
            start_sec    = start_sample / sr
            end_sec      = end_sample   / sr
            chunk_np     = audio_np[start_sample:end_sample]
            segments.append((start_sec, end_sec, chunk_np))

        logger.info(f"VAD segmented audio into {len(segments)} speech region(s)")
        return segments

    def transcribe_audio_in_chunks(self, audio_path):
        """
        Parallelized entry point. VAD runs in parallel on CPU, 
        Whisper runs sequentially on GPU.
        """
        waveform, sr = load_audio(audio_path)
        num_samples = waveform.numel() if waveform.dim() >= 1 else len(waveform)
        duration_seconds = float(num_samples) / sr
        audio_np = waveform.numpy()
        del waveform

        # 1. PARALLEL PART: Run VAD on CPU (No lock needed)
        # ------------------------------------------------
        vad_segments = self._vad_segment_audio(audio_np, sr)
        
        transcriptions = []
        t_start = time.time()

        # 2. SEQUENTIAL PART: Run Whisper on GPU (Lock required for stability)
        # -----------------------------------------------------
        with self._lock:
            try:
                # Prepare all segments for a single batched pipeline call
                # This is much faster than processing one segment at a time.
                audio_inputs = [
                    {"raw": seg_audio, "sampling_rate": sr} 
                    for (_, _, seg_audio) in vad_segments
                ]
                
                if not audio_inputs:
                    return [], duration_seconds

                logger.info(f"Batched transcription starting for {len(audio_inputs)} segments...")
                
                # Execute batched inference
                with torch.no_grad():
                    # The pipeline handles batching and iterator management internally
                    results = self.pipe(
                        audio_inputs,
                        generate_kwargs={"task": "transcribe"}
                    )
                
                # Map results back to timestamps and post-process
                for (seg_start, seg_end, _), result in zip(vad_segments, results):
                    text = (result.get("text") or "").strip()
                    if text:
                        seg_transcriptions = [{
                            "text": text,
                            "timestamp": get_formatted_timestamp(0, (seg_start, seg_end)),
                        }]
                        # Split any unusually long segment by sentence punctuation
                        transcriptions.extend(
                            post_process_transcriptions(seg_transcriptions, settings.MAX_SEGMENT_WORDS)
                        )
                
                # Periodic maintenance
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                gc.collect()

            except Exception as e:
                logger.error(f"Error during GPU batch processing: {e}")
                logger.error(traceback.format_exc())
            finally:
                # Cleanup
                vad_segments.clear()
                del audio_np
                gc.collect()

        t_end = time.time()
        elapsed_t = t_end - t_start
        speed_ratio = duration_seconds / elapsed_t if elapsed_t > 0 else 0
        logger.info(
            f"Transcribed {duration_seconds:.2f}s of audio. "
            f"Total Process Time: {elapsed_t:.2f}s (Speed: {speed_ratio:.2f}x)"
        )

        return transcriptions, duration_seconds


def combine_text_segments(transcription_data):
    """Extract all text segments and combine into a single string"""
    text_segments = [segment.get('text', '') for segment in transcription_data]
    full_text = ' '.join(text_segments)
    return full_text

def get_formatted_timestamp(chunk_start_time, timestamp):
    def format_time_hhmmssms(seconds: float):
        total_ms = int(round(seconds * 1000))
        hours, remainder = divmod(total_ms, 3600000)
        minutes, remainder = divmod(remainder, 60000)
        secs, millis = divmod(remainder, 1000)
        return f"{hours}:{minutes:02}:{secs}:{millis}"

    start_offset, end_offset = timestamp
    start = format_time_hhmmssms(chunk_start_time + start_offset)
    end = format_time_hhmmssms(chunk_start_time + end_offset)
    return f'{start} , {end}'

def parse_timestamp_to_seconds(ts_str: str):
    """
    Parse a single timestamp token in 'H:MM:SS:MS' format back to a float in seconds.
    Returns a (start_sec, end_sec) tuple when given 'start , end'.
    """
    def _parse_one(token: str) -> float:
        parts = token.strip().split(":")
        hours   = int(parts[0])
        minutes = int(parts[1])
        secs    = int(parts[2])
        millis  = int(parts[3])
        return hours * 3600 + minutes * 60 + secs + millis / 1000.0

    start_token, end_token = ts_str.split(",", 1)
    return _parse_one(start_token), _parse_one(end_token)


def _format_time_hhmmssms(seconds: float) -> str:
    """Convert a float in seconds to 'H:MM:SS:MS' string."""
    total_ms = int(round(seconds * 1000))
    hours, remainder = divmod(total_ms, 3600000)
    minutes, remainder = divmod(remainder, 60000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours}:{minutes:02}:{secs}:{millis}"


def split_segment_by_sentences(segment: dict, max_words: int = 15) -> list:
    """
    Split a long transcription segment into sentence-level sub-segments.

    Timestamps for sub-segments are linearly interpolated based on each
    sub-sentence's character-offset ratio within the full segment text.

    If no sentence-ending punctuation is found the text is split into
    fixed max_words windows as a fallback.
    """
    import re

    text = (segment.get("text") or "").strip()
    ts_str = segment.get("timestamp", "")

    if len(text.split()) <= max_words:
        return [segment]

    try:
        seg_start, seg_end = parse_timestamp_to_seconds(ts_str)
    except Exception:
        return [segment]

    duration = seg_end - seg_start

    # --- split on sentence-ending punctuation ---
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    # If splitting produced only one piece (no punctuation found), fall back
    # to splitting by max_words word-count windows.
    if len(sentences) <= 1:
        words = text.split()
        sentences = [
            " ".join(words[i:i + max_words])
            for i in range(0, len(words), max_words)
        ]

    if not sentences:
        return [segment]

    total_chars = len(text)
    results = []
    char_cursor = 0

    for i, sentence in enumerate(sentences):
        char_start = text.find(sentence, char_cursor)
        if char_start == -1:
            char_start = char_cursor
        char_end = char_start + len(sentence)
        char_cursor = char_end

        sub_start = seg_start + (char_start / total_chars) * duration
        sub_end   = seg_start + (char_end   / total_chars) * duration

        # Clamp to parent segment bounds
        sub_start = max(seg_start, min(sub_start, seg_end))
        sub_end   = max(seg_start, min(sub_end,   seg_end))

        results.append({
            "text": sentence,
            "timestamp": f"{_format_time_hhmmssms(sub_start)} , {_format_time_hhmmssms(sub_end)}",
        })

    return results


def group_word_chunks_into_sentences(chunks: list, max_words: int = 20) -> list:
    """
    Convert a flat list of word-level pipeline chunks into sentence-level segments.

    Each chunk is expected to have the shape:
        {"text": " word", "timestamp": (start_sec, end_sec)}

    Words are accumulated until (a) a sentence-ending punctuation (. ! ?) is found,
    or (b) max_words is reached. This avoids very long segments when the speaker
    says many sentences without pauses and Whisper outputs little punctuation.
    """
    import re

    sentences = []
    current_words: list = []
    current_start: float | None = None
    current_end: float | None = None

    def flush():
        nonlocal current_words, current_start, current_end
        text = "".join(current_words).strip()
        if text and current_start is not None:
            end = current_end if current_end is not None else current_start
            sentences.append({
                "text": text,
                "timestamp": get_formatted_timestamp(0, (current_start, end)),
            })
        current_words = []
        current_start = None
        current_end = None

    for chunk in chunks:
        word = chunk.get("text") or ""
        ts   = chunk.get("timestamp") or (None, None)
        start_t, end_t = ts

        if not word.strip():
            continue

        if current_start is None and start_t is not None:
            current_start = start_t
        if end_t is not None:
            current_end = end_t

        current_words.append(word)

        ends_sentence = bool(re.search(r'[.!?]\s*$', word.rstrip()))
        if ends_sentence or len(current_words) >= max_words:
            flush()

    flush()
    return sentences


def post_process_transcriptions(transcriptions: list, max_words: int = 15) -> list:
    """Apply sentence-level splitting to every segment and return flattened list."""
    result = []
    for segment in transcriptions:
        result.extend(split_segment_by_sentences(segment, max_words))
    return result


def update_shiur_api_status(audio_id, state):
    """Update ShiurAPI status"""
    try:
        api = ShiurAPI()
        api.update_shiur(audio_id, state)
    except requests.RequestException as e:
        error_details = str(e)
        if hasattr(e, 'response') and e.response is not None:
            try:
                status_code = e.response.status_code
                response_text = e.response.text[:500] if e.response.text else "No response body"
                error_details = f"HTTP {status_code} - Response: {response_text} - Original: {str(e)}"
            except Exception as parse_error:
                error_details = f"Status: {getattr(e.response, 'status_code', 'N/A')}, Parse error: {parse_error}, Original: {str(e)}"
        logger.error(f"Error updating ShiurAPI status for {audio_id} (state: {state.name}): {error_details}")
    except Exception as e:
        logger.error(f"Error updating ShiurAPI status for {audio_id} (state: {state.name}): {str(e)}")
        logger.error(traceback.format_exc())

def complete_shiur_with_transcription(audio_id, transcription_data):
    """Send transcription to complete_shiur API (plain text body)"""
    try:
        api = ShiurAPI()
        # Extract all text segments and concatenate into a single string
        full_text = combine_text_segments(transcription_data)
        logger.info(f"{audio_id}: Sending text payload to complete API (length: {len(full_text)} chars)")
        api.complete_shiur(audio_id, full_text)
    except requests.RequestException as e:
        error_details = str(e)
        if hasattr(e, 'response') and e.response is not None:
            try:
                status_code = e.response.status_code
                response_text = e.response.text[:500] if e.response.text else "No response body"
                error_details = f"HTTP {status_code} - Response: {response_text} - Original: {str(e)}"
            except Exception as parse_error:
                error_details = f"Status: {getattr(e.response, 'status_code', 'N/A')}, Parse error: {parse_error}, Original: {str(e)}"
        logger.error(f"Error completing shiur for {audio_id}: {error_details}")
    except Exception as e:
        logger.error(f"Error completing shiur for {audio_id}: {str(e)}")
        logger.error(traceback.format_exc())

def complete_shiur_with_transcription_json(audio_id, transcription_data):
    """Send transcription to complete_json_shiur API (JSON array of {text, timestamp})"""
    try:
        api = ShiurAPI()
        segments = [{"text": s.get("text", ""), "timestamp": s.get("timestamp", "")} for s in transcription_data]
        api.complete_json_shiur(audio_id, segments)
    except requests.RequestException as e:
        error_details = str(e)
        if hasattr(e, 'response') and e.response is not None:
            try:
                status_code = e.response.status_code
                response_text = e.response.text[:500] if e.response.text else "No response body"
                error_details = f"HTTP {status_code} - Response: {response_text} - Original: {str(e)}"
            except Exception as parse_error:
                error_details = f"Status: {getattr(e.response, 'status_code', 'N/A')}, Parse error: {parse_error}, Original: {str(e)}"
        logger.error(f"Error completing shiur (JSON) for {audio_id}: {error_details}")
    except Exception as e:
        logger.error(f"Error completing shiur (JSON) for {audio_id}: {str(e)}")
        logger.error(traceback.format_exc())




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

class TranscriptionState(Enum):
    """Enum for transcription states"""
    UNPROCESSED = 0
    FILE_DOWNLOADED = 1
    FILE_NOT_FOUND = 2
    PROCESSING_STARTED = 3
    PROCESSING_COMPLETED = 4
    PROCESSING_ERROR = 5


class ShiurAPI:
    """Class for handling shiur transcription API operations"""
    
    def __init__(self, base_url: str = "https://transcription.yutorah.org"):
        """
        Initialize the ShiurAPI class
        
        Args:
            base_url (str): Base URL for the API
        """
        self.base_url = base_url.rstrip('/')
        self.auth_token = settings.X_AUTH_TOKEN
        
        if not self.auth_token:
            raise ValueError("X_AUTH_TOKEN environment variable is required")
        
        self.headers = {
            'X-Auth-Token': self.auth_token,
            'Content-Type': 'application/json',
            'Accept': 'application/json',
            'User-Agent': 'YutorahTranscription/1.0 (Python); PostmanRuntime/7.32.3',
        }
    
    def get_pending_shiur(self, count: int = 1, dateFilter: int = 0) -> List[Dict]:
        """
        Get pending shiur transcriptions
        
        Args:
            count (int): Number of pending transcriptions to retrieve
            dateFilter (int): Filter by new (2) or old (1) shiurim (dateFilter API param)
            
        Returns:
            List[Dict]: List of pending shiur objects
            
        Raises:
            requests.RequestException: If the API request fails
        """

        if dateFilter not in (0, 1, 2):
            raise ValueError(
                f"Invalid dateFilter value: {dateFilter}. Allowed values are 0, 1, 2."
            )
        
        url = f"{self.base_url}/shiur/pending-transcriptions"
        params = {'count': count,'dateFilter': dateFilter}
        
        try:
            response = requests.get(url, headers=self.headers, params=params)
            response.raise_for_status()
            response = response.json()
            return response
        except requests.RequestException as e:
            raise requests.RequestException(f"Failed to get pending shiur: {str(e)}")

    def update_shiur(self, shiur_id: Union[str, int], new_state: TranscriptionState) -> Dict:
        """
        Update the status of a shiur transcription
        
        Args:
            shiur_id (Union[str, int]): The ID of the shiur to update
            new_state (TranscriptionState): The new state to set
            
        Returns:
            Dict: Response from the API
            
        Raises:
            requests.RequestException: If the API request fails
        """
        url = f"{self.base_url}/shiur/transcription-progress/{shiur_id}"
        params = {'newState': f"{new_state.value}"}
        
        try:
            response = requests.patch(url, headers=self.headers, params=params)
            response.raise_for_status()
        except requests.RequestException as e:
            error_msg = str(e)
            if hasattr(e, 'response') and e.response is not None:
                error_msg = f"Status: {e.response.status_code}, Response: {e.response.text[:500]}, Error: {str(e)}"
            raise requests.RequestException(f"Failed to update shiur status: {error_msg}")
    
    def complete_shiur(self, shiur_id, data) -> Dict:
        """
        Mark a shiur transcription as complete
        
        Args:
            shiur_id (Union[str, int]): The ID of the shiur to mark as complete
            data (Union[str, Dict, List]): JSON string or dict/list containing transcription data
            
        Returns:
            Dict: Response from the API
            
        Raises:
            requests.RequestException: If the API request fails
        """
        url = f"{self.base_url}/shiur/transcription-complete/{shiur_id}"
        
        try:
            # API expects body as a JSON-encoded string (like Postman raw JSON)
            # Even if data is already a string, we need to JSON-encode it (wrap in quotes)
            if isinstance(data, str):
                # JSON-encode the string (wraps it in quotes like Postman does)
                json_data = json.dumps(data, ensure_ascii=False)
                response = requests.post(url, headers=self.headers, data=json_data)
            else:
                # Convert dict/list to JSON string
                json_data = json.dumps(data, ensure_ascii=False)
                response = requests.post(url, headers=self.headers, data=json_data)
            
            response.raise_for_status()
        except requests.RequestException as e:
            raise requests.RequestException(f"Failed to complete shiur: {str(e)}")

    def complete_json_shiur(self, shiur_id: Union[str, int], segments: List[Dict]) -> Dict:
        """
        Mark a shiur transcription as complete by sending JSON array of segments.

        Endpoint: POST {base_url}/shiur/transcription-complete-json/{shiur_id}
        Body: [{"text": "...", "timestamp": "start , end"}, ...]

        Args:
            shiur_id (Union[str, int]): The ID of the shiur to mark as complete
            segments (List[Dict]): List of dicts with "text" and "timestamp" keys

        Returns:
            Dict: Response from the API

        Raises:
            requests.RequestException: If the API request fails
        """
        url = f"{self.base_url}/shiur/transcription-complete-json/{shiur_id}"
        try:
            json_data = json.dumps(segments, ensure_ascii=False)
            response = requests.post(url, headers=self.headers, data=json_data)
            response.raise_for_status()
            return response.json() if response.text else {}
        except requests.RequestException as e:
            raise requests.RequestException(f"Failed to complete shiur (JSON): {str(e)}")



from datetime import datetime, timezone

# Statuses that mean the job should not be retried when fetching pending
FAILED_JOB_STATUSES = ('download_failed', 'transcription_failed', 'crashed')

def get_incomplete_jobs():
    """Fetch audio processing jobs that are not completed and not failed (so they can be processed)"""
    session = None
    try:
        session = get_session()
        jobs = session.query(AudioProcessingJob).filter(
            AudioProcessingJob.status != 'completed',
            ~AudioProcessingJob.status.in_(FAILED_JOB_STATUSES)
        ).all()
        return jobs
    except Exception as e:
        logger.error(f"Error fetching incomplete jobs from database: {e}")
        return []
    finally:
        if session:
            session.close()

def get_or_create_job_from_shiur(shiur_data):
    """Get existing job from DB or create new one from shiur API data"""
    session = None
    try:
        shiur_id = str(shiur_data.get('id', ''))
        file_url = shiur_data.get('url', '') or ''
        
        if not file_url:
            logger.warning(f"Shiur {shiur_id} has no URL, marking as failed in DB and Shiur API")
            session = get_session()
            job = session.query(AudioProcessingJob).filter(AudioProcessingJob.audio_id == shiur_id).first()
            if not job:
                new_job = AudioProcessingJob(
                    audio_id=shiur_id,
                    file_url='',
                    status='download_failed',
                    error_message='no url found'
                )
                session.add(new_job)
                session.commit()
            update_shiur_api_status(shiur_id, TranscriptionState.PROCESSING_ERROR)
            return None
        
        session = get_session()
        
        # Check if job already exists
        job = session.query(AudioProcessingJob).filter(
            AudioProcessingJob.audio_id == shiur_id
        ).first()
        
        if job:
            logger.info(f"Job already exists for audio_id: {shiur_id} (status: {job.status})")
            return job
        
        # Create new job
        new_job = AudioProcessingJob(
            audio_id=shiur_id,
            file_url=file_url,
            status='pending'
        )
        session.add(new_job)
        session.commit()
        logger.info(f"Created new job for audio_id: {shiur_id}")
        return new_job
        
    except Exception as e:
        logger.error(f"Error getting/creating job from shiur data: {e}")
        if session:
            session.rollback()
        return None
    finally:
        if session:
            session.close()

def _sync_single_shiur_to_db(shiur: Dict) -> Union[Dict, None]:
    """
    Process one shiur: create/update DB record and optionally mark API failed.
    Uses its own session (thread-safe). Returns job dict for queue or None if skipped/failed.
    """
    session = None
    try:
        audio_id = str(shiur.get('id', ''))
        file_url = shiur.get('url', '') or ''

        if not file_url:
            session = get_session()
            job = session.query(AudioProcessingJob).filter(AudioProcessingJob.audio_id == audio_id).first()
            if not job:
                new_job = AudioProcessingJob(
                    audio_id=audio_id,
                    file_url='',
                    status='download_failed',
                    error_message='no url found'
                )
                session.add(new_job)
                session.commit()
            if session:
                session.close()
                session = None
            update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_ERROR)
            return None

        session = get_session()
        job = session.query(AudioProcessingJob).filter(AudioProcessingJob.audio_id == audio_id).first()

        if job:
            if session:
                session.close()
                session = None
            if job.status in FAILED_JOB_STATUSES:
                return None
            return {'job_id': job.id, 'audio_id': audio_id, 'file_url': file_url}

        new_job = AudioProcessingJob(
            audio_id=audio_id,
            file_url=file_url,
            status='pending'
        )
        session.add(new_job)
        session.commit()
        job_id = new_job.id
        if session:
            session.close()
            session = None
        return {'job_id': job_id, 'audio_id': audio_id, 'file_url': file_url}
    except Exception as e:
        logger.error(f"Error syncing shiur to DB: {e}")
        if session:
            try:
                session.rollback()
            except Exception:
                pass
            try:
                session.close()
            except Exception:
                pass
        return None
    finally:
        if session:
            try:
                session.close()
            except Exception:
                pass


def fetch_and_sync_shiurim_from_api(count=10):
    """Fetch pending shiurim from API, check/create in DB in parallel, and return with job_id"""
    try:
        api = ShiurAPI()
        new_count = int(count * settings.NEW_SHIURIM_PERCENTAGE)
        old_count = count - new_count

        new_shiurim = []
        old_shiurim = []

        new_shiurim = api.get_pending_shiur(count=new_count,dateFilter=1)
        old_shiurim = api.get_pending_shiur(count=old_count,dateFilter=2)
        pending_shiurim = new_shiurim + old_shiurim

        if not pending_shiurim:
            return []

        # Run DB sync for all shiurim in parallel (like Promise.all)
        converted_jobs = []
        with ThreadPoolExecutor(max_workers=min(count, 32)) as executor:
            futures = [executor.submit(_sync_single_shiur_to_db, shiur) for shiur in pending_shiurim]
            for future in as_completed(futures):
                try:
                    result = future.result()
                    if result is not None:
                        converted_jobs.append(result)
                except Exception as e:
                    logger.error(f"Worker error in fetch_and_sync_shiurim_from_api: {e}")

        return converted_jobs
    except Exception as e:
        logger.error(f"Error fetching from API: {e}")
        return []

def update_job_status(job_id, status=None, error_message=None, error_type=None, started_at=None, completed_at=None, audio_duration_seconds=None):
    """Update job status in database"""
    session = None
    try:
        session = get_session()
        job = session.query(AudioProcessingJob).filter(AudioProcessingJob.id == job_id).first()
        if job:
            if status is not None:
                job.status = status
            if error_message is not None:
                job.error_message = error_message
            if error_type is not None:
                job.error_type = error_type
            if started_at is not None:
                job.started_at = started_at
            if completed_at is not None:
                job.completed_at = completed_at
            if audio_duration_seconds is not None:
                job.audio_duration_seconds = audio_duration_seconds
            job.updated_at = datetime.now(timezone.utc)
            session.commit()
    except Exception as e:
        logger.error(f"Error updating job status: {e}")
        if session:
            session.rollback()
    finally:
        if session:
            session.close()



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
            # if job_id is not None:
            #     update_job_status(job_id, 'downloaded')
            # update_shiur_api_status(audio_id, TranscriptionState.FILE_DOWNLOADED)
        except Exception as e:
            error_msg = f"Failed to download audio: {str(e)}"
            error_type = type(e).__name__
            # if job_id is not None:
            #     update_job_status(job_id, 'download_failed', error_message=error_msg, error_type=error_type)
            # update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_ERROR)
            logger.error(f"{audio_id}: {error_msg}")
            return (audio_id, 0, False, error_msg, 'download_failed')
        
        # if job_id is not None:
        #     update_job_status(job_id, 'transcribing')
        # update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_STARTED)
        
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
            # complete_shiur_with_transcription_json(audio_id, transcriptions)
            del transcriptions
            end_time = time.time()
            elapsed = end_time - start_time
            
            # Track hourly performance
            track_performance(duration_seconds)

            # if job_id is not None:
            #     update_job_status(job_id, 'completed', completed_at=datetime.now(timezone.utc), audio_duration_seconds=duration_seconds)
            # update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_COMPLETED)
            return (audio_id, elapsed, True, None, None)
            
        except Exception as e:
            error_msg = f"Transcription failed: {str(e)}"
            error_type = type(e).__name__
            # if job_id is not None:
            #     update_job_status(job_id, 'transcription_failed', error_message=error_msg, error_type=error_type)
            # update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_ERROR)
            logger.error(f"{audio_id}: {error_msg}")
            return (audio_id, 0, False, error_msg, 'transcription_failed')
    
    except Exception as e:
        error_msg = f"Unexpected error: {str(e)}"
        error_type = type(e).__name__
        # if job_id is not None:
        #     update_job_status(job_id, 'crashed', error_message=error_msg, error_type=error_type)
        # update_shiur_api_status(audio_id, TranscriptionState.PROCESSING_ERROR)
        logger.error(f"{audio_id}: {error_msg}")
        return (audio_id, 0, False, error_msg, 'crashed')

AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus")


def _process_inbox_file(filename, inbox_dir, output_dir):
    """Worker function to process a single file from the inbox"""
    audio_path = os.path.join(inbox_dir, filename)
    audio_id = Path(filename).stem
    try:
        logger.info(f"{audio_id}: Transcribing {filename}")
        transcriptions, duration_seconds = engine.transcribe_audio_in_chunks(audio_path)
        
        # Log session performance
        track_performance(duration_seconds, audio_id)

        out_file = os.path.join(output_dir, f"{audio_id}_transcription.json")
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(transcriptions, f, ensure_ascii=False, indent=2)
        logger.info(f"{audio_id}: Saved to {out_file}")
        return True
    except Exception as e:
        logger.error(f"{audio_id}: Transcription failed: {e}")
        logger.error(traceback.format_exc())
        return False

def process_inbox_audios(inbox_dir: str, output_dir: str, max_workers: int = 1) -> int:
    """
    List audio files in the inbox folder and transcribe them in parallel.
    """
    os.makedirs(inbox_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    files = [
        f for f in os.listdir(inbox_dir)
        if f.lower().endswith(AUDIO_EXTENSIONS)
    ]

    if not files:
        logger.info(f"No audio files found in {inbox_dir}")
        return 0

    logger.info(f"Found {len(files)} audio file(s) in {inbox_dir}. Using {max_workers} worker(s).")
    
    success_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_process_inbox_file, f, inbox_dir, output_dir): f for f in files}
        for future in as_completed(futures):
            if future.result():
                success_count += 1

    return success_count


def process_jobs_queue(input_dir, output_dir, max_workers=4, shiur_api_count=10):
    """
    Process audio jobs from database and ShiurAPI using parallel processing.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    db_jobs = []
    # get_incomplete_jobs()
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
    parser.add_argument('--shiur-api-count', type=int, default=1, help='Number of pending shiurim to fetch from API')
    args = parser.parse_args()
    
    MAX_WORKERS = args.max_workers
    SHIUR_API_COUNT = args.shiur_api_count
    
    logger.info(f"Starting service: {MAX_WORKERS} workers, check every {settings.CHECK_INTERVAL_SECONDS}s")
    
    try:
        while True:
            try:
                jobs_processed = process_inbox_audios(
                    settings.INPUT_DIR,
                    settings.OUTPUT_DIR,
                    max_workers=MAX_WORKERS,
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
                break
                
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        time.sleep(settings.CHECK_INTERVAL_SECONDS)
