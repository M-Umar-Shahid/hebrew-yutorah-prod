import requests
import traceback
from manager.shiur_api_manager import ShiurAPI
from utils.logger import get_logger
from utils.text_processing import combine_text_segments
import os
import dotenv
dotenv.load_dotenv()

logger = get_logger(__name__, log_file="stt_whisper_timestamps.log")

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

def complete_shiur_with_transcription_json(audio_id, transcription_data, summary: str = None):
    """
    Send transcription to complete_json_shiur API.
    Dumps the word-level JSON as-is without timestamp conversion.
    Optionally includes a generated summary.
    """
    try:
        api = ShiurAPI()
        
        # If it's the full dict object, extract the 'words' list
        if isinstance(transcription_data, dict):
            payload = transcription_data.get('words', [])
        else:
            payload = transcription_data

        if not isinstance(payload, list):
            logger.error(f"{audio_id}: payload is not a list (type: {type(payload)})")
            return
        logger.info(f"{audio_id}: Sending {len(payload)} word/segment records to API")
        if summary:
            logger.info(f"{audio_id}: Attaching summary ({len(summary)} chars)")
        api.complete_json_shiur(audio_id, payload, summary=summary)
        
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