import requests
from manager.shiur_api_manager import ShiurAPI
from utils.logger import get_logger
from utils.text_processing import combine_text_segments
import dotenv
dotenv.load_dotenv()

logger = get_logger(__name__, log_file="stt_whisper_timestamps.log")


def update_shiur_api_status(audio_id, state):
    ShiurAPI().update_shiur(audio_id, state)


def complete_shiur_with_transcription(audio_id, transcription_data):
    full_text = combine_text_segments(transcription_data)
    logger.info(f"[{audio_id}] Sending {len(full_text)} chars to complete API")
    ShiurAPI().complete_shiur(audio_id, full_text)


def upload_shiur_audio_file(audio_id, file_path):
    logger.info(f"[{audio_id}] Uploading extracted audio to Transcoder service")
    ShiurAPI().upload_shiur_file(audio_id, file_path)
    logger.info(f"[{audio_id}] Audio file uploaded successfully")


def complete_shiur_with_transcription_json(audio_id, transcription_data):
    payload = transcription_data.get('words', []) if isinstance(transcription_data, dict) else transcription_data
    if not isinstance(payload, list):
        logger.error(f"[{audio_id}] Payload is not a list (got {type(payload).__name__})")
        return
    logger.info(f"[{audio_id}] Sending {len(payload)} segments to complete JSON API")
    ShiurAPI().complete_json_shiur(audio_id, payload)
