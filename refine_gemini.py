import json
import requests
import os
import re
import time
import datetime
import dotenv
import threading
import argparse
import gc
from typing import Dict, Any, Optional, List
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union
from enum import Enum

from pydantic_settings import BaseSettings



class Settings(BaseSettings):
    APP_NAME: str = "Yutorah Transcription Service"
    APP_DESCRIPTION: str = "Audio transcription service using Whisper"

    # Database Configuration
    DATABASE_URL: str

    # Gemini Configuration
    GEMINI_API_KEY: str

    OLD_SHIUR_MODEL: str
    
    NEW_SHIUR_MODEL: str

    ENVIORNMENT: str

    # API Configuration
    X_AUTH_TOKEN: str
    BASE_API_URL: str = "https://transcription.yutorah.org"

    # Whisper Model Configuration
    WHISPER_MODEL: str = 'openai/whisper-large-v3-turbo'
    WHISPER_FINETUNED_MODEL_PATH: str = './whisper-large-turbo-finetuned'

    # Audio Processing
    INPUT_DIR: str = "inbox"
    OUTPUT_DIR: str = "transcriptions"
    TARGET_SAMPLE_RATE: int = 16000
    CHUNK_DURATION_SECONDS: int = 30
    
    # Service Configuration
    CHECK_INTERVAL_SECONDS: int = 30
    NEW_SHIURIM_PERCENTAGE: float = 1.0
    
    class Config:
        env_file = ".env"

settings = Settings()


# Add TRACE level (25 is between INFO/20 and WARNING/30)
# This allows us to show "important workflow" logs in production without all INFO logs.
TRACE_LEVEL = 25
logging.addLevelName(TRACE_LEVEL, "TRACE")

def trace(self, message, *args, **kwargs):
    if self.isEnabledFor(TRACE_LEVEL):
        self._log(TRACE_LEVEL, message, args, **kwargs)

logging.Logger.trace = trace

def get_logger(name: str = __name__, log_file: str = "lc_compliance.log") -> logging.Logger:
    """
    Initialize and return a logger based on the environment.
    
    ENVIORNMENT:
        - "local": Show everything (DEBUG level)
        - "production": Show important workflow, warnings and errors (TRACE level)
    """
    env = settings.ENVIORNMENT.lower()
    
    # Map environment to logging level
    if env == "production":
        level = TRACE_LEVEL
    else:
        # Default to local/debug mode
        level = logging.DEBUG
    
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if not logger.handlers:
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
        
    return logger


logger = get_logger(__name__, "transcriptions_refinement.log")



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
            'Content-Type': 'application/json'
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

    def get_pending_refinement(self, count: int = 1, dateFilter: int = 0) -> List[Dict]:
        """
        Get pending shiur refinements
        
        Args:
            count (int): Number of pending refinements to retrieve
            dateFilter (int): Filter by new (2) or old (1) shiurim (dateFilter API param)
            
        Returns:
            List[Dict]: List of pending refinement objects
            
        """
        if dateFilter not in (0, 1, 2):
            raise ValueError(
                f"Invalid dateFilter value: {dateFilter}. Allowed values are 0, 1, 2."
            )
            
        url = f"{self.base_url}/shiur/transcriptions"
        params = {'count': count, 'dateFilter': dateFilter}
        
        try:
            response = requests.get(url, headers=self.headers, params=params)
            response.raise_for_status()
            response = response.json()
            return response
        except requests.RequestException as e:
            raise requests.RequestException(f"Failed to get pending refinement: {str(e)}")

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

    def submit_refined_transcription(
        self,
        shiur_id: Union[str, int],
        transcription: List[Dict],
        transcribed_by: str,
        chapters: str = "",
        summary: str = "",
        quiz: Optional[List] = None,
    ) -> Dict:
        """
        Submit a fully refined transcription with metadata.

        Endpoint: POST {base_url}/shiur/refined-transcription/{shiur_id}
        Body:
        {
            "transcription": [{"text": "...", "timestamp": "..."}, ...],
            "chapters": "...",
            "summary": "...",
            "quiz": [...],
            "transcribedBy": "..."
        }

        Args:
            shiur_id: The ID of the shiur
            transcription: List of refined segments with "text" and "timestamp"
            transcribed_by: Model name that was used for transcription/refinement
            chapters: Chapter breakdown string (default "empty")
            summary: Summary string (default "empty")
            quiz: List of quiz items (default empty list)

        Returns:
            Dict: Response from the API

        Raises:
            requests.RequestException: If the API request fails
        """
        url = f"{self.base_url}/shiur/transcription-refined-complete/{shiur_id}"
        payload = {
            "transcription": transcription,
            "chapters": chapters,
            "summary": summary,
            "quiz": quiz if quiz is not None else [
                {
                    "question": "",
                    "answer": ""
                }
            ],
            "transcribedBy": transcribed_by,
        }
        try:
            logger.info(f"payload: {payload}")
            response = requests.post(
                url,
                headers=self.headers,
                data=json.dumps(payload, ensure_ascii=False)
            )
            response.raise_for_status()
            return response.json() if response.text else {}
        except requests.RequestException as e:
            error_msg = str(e)
            if hasattr(e, 'response') and e.response is not None:
                error_msg = f"HTTP {e.response.status_code} - {e.response.text[:500]} - {str(e)}"
            raise requests.RequestException(f"Failed to submit refined transcription: {error_msg}")


# Load environment variables from .env file
dotenv.load_dotenv()

CHUNK_SIZE = 500



REFINEMENT_PROMPT = """
                    Assume the role of a best-in-field transcriptionist and linguist, specializing in Hebrew, Yiddish and English.
                    I have text generated by a speech-to-text engine from a recording. The recording is of a Rabbi, a world expert, and a leader in Torah and pastoral services. He speaks with a New York accent and in the Ashkenazi dialect.
                    The text may contain a combination of English, Hebrew, and Yiddish but the speech-to-text engine may not have identified each properly and may have used its best guess and produced English words for Hebrew and Yiddish phrases and vice versa. I need you to do your best to decipher the original text. There could be a big tip (maybe up to $5,000) for you if you do an amazing job and dire consequences if you fail.
                    When you detect words or phrases that are Hebrew or Yiddish, please write them in Hebrew characters - e.g. "Makom" should be rendered as "מָקוֹם" with nekudot. I don't want a play-by-play of what you think each phrase is, just your best attempt at deciphering the original audio.
                    Remember to write Hebrew characters with your best guess for nekudot. CRITICAL: DO NOT omit any of the submitted text. If you don't understand what something is, use your best guess but do not skip it. It is very likely that the speaker will quote passages from the Torah, Mishnah, Talmud, and their commentaries so bear that in mind when doing your transcription.
                    Please insert grammar and fix line breaks and sentence breaks where appropriate and ignore the formatting from the original text.
                    The speech-to-text engine puts phrases and words on a line following a start and end timestamp (indicating when, in the lecture, the phrase was spoken).
                    We want your help proofreading text that a purpose-built speech-to-text engine produced. It is not a LLM so it doesn't understand language the way you do, so it will put words together that might not make sense. Your proofreading skills will complement its transcription skills nicely and should help us get to a better final version.
                    When you encounter something that you are confident isn't an English word, a safe assumption is that it is Hebrew or Yiddish. Do your best to determine what isn't English and, when you find it, do your best to translate it.
                    Reminders:
                    When you encounter a word or phrase that is Hebrew, write it in Hebrew characters. Before you output a phrase, double-check it for Hebrew words and ensure that you are writing those in Hebrew characters. Failing to write Hebrew words in Hebrew glyphs with nekudot (cantillation marks) could result in very dire results. It is CRITICAL that you remember to do so for ALL Hebrew words.
                    ** ABSOLUTE NEED: you must maintain the timestamps. Do not alter them or move words from one segment to another
                    
                    The text is attached. Please produce an artifact with the improved text**
        """


# Gemini pricing (per million tokens) - using Gemini 1.5 Pro pricing
GEMINI_INPUT_COST_PER_MILLION = 2
GEMINI_OUTPUT_COST_PER_MILLION = 12

def fix_content(content: str) -> str:
    """
    Fix JSON content by adding missing commas between array elements and object properties.
    
    This function addresses common JSON formatting issues where commas are missing:
    - Between array elements: ["item1" "item2"] -> ["item1", "item2"]
    - Between object properties: {"key1": "value1" "key2": "value2"} -> {"key1": "value1", "key2": "value2"}
    - After closing brackets/braces: }{ -> },{
    
    Args:
        content: The JSON string content to fix
        
    Returns:
        Fixed JSON string content
    """
    logger.info("Fixing JSON content for missing commas")
    
    # Remove any leading/trailing whitespace
    content = content.strip()
    
    # Fix missing commas between quoted strings (array elements)
    # Pattern: "text" "text" -> "text", "text"
    content = re.sub(r'"\s+"', '", "', content)
    
    # Fix missing commas between array elements with closing and opening quotes
    # Pattern: "text"\s*"text" -> "text", "text"
    content = re.sub(r'"\s*"', '", "', content)
    
    # Fix missing commas between object properties
    # Pattern: "key": "value" "key2": -> "key": "value", "key2":
    content = re.sub(r'"\s+"([^:]*?)"\s*:', '", "\\1":', content)
    
    # Fix missing commas between objects in arrays
    # Pattern: } { -> }, {
    content = re.sub(r'}\s*{', '}, {', content)
    
    # Fix missing commas between array closing and opening brackets
    # Pattern: ] [ -> ], [
    content = re.sub(r']\s*\[', '], [', content)
    
    # Fix missing commas after closing bracket/brace followed by opening quote
    # Pattern: } "text" -> }, "text"
    content = re.sub(r'}\s*"', '}, "', content)
    # Pattern: ] "text" -> ], "text"
    content = re.sub(r']\s*"', '], "', content)
    
    # Fix missing commas after quoted values followed by opening bracket/brace
    # Pattern: "text" { -> "text", {
    content = re.sub(r'"\s*{', '", {', content)
    # Pattern: "text" [ -> "text", [
    content = re.sub(r'"\s*\[', '", [', content)
    
    # Fix trailing commas that might cause issues (remove them)
    # Pattern: , } -> }
    content = re.sub(r',\s*}', '}', content)
    # Pattern: , ] -> ]
    content = re.sub(r',\s*]', ']', content)
    
    logger.debug("JSON content fixed for missing commas")
    return content

class GeminiJSONProcessor:
    def __init__(self, api_key: str):
        """
        Initialize Gemini API client
        
        Args:
            api_key: Your Google AI API key
        """
        logger.info("Initializing Gemini JSON Processor")
        self.api_key = api_key
        self.base_url = "https://generativelanguage.googleapis.com/v1beta/models"
        self.headers = {
            "Content-Type": "application/json"
        }
        # Initialize metrics log file (will be set later with model name)
        self.metrics_log_file = None
        self.model_name = None
        logger.info("Gemini JSON Processor initialized successfully")
    
    def load_json_file(self, file_path: str) -> Dict[Any, Any]:
        """Load JSON data from file"""
        logger.info(f"Loading JSON file: {file_path}")
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                data = json.load(file)
                logger.info(f"Successfully loaded JSON file with {len(str(data))} characters")
                return data
        except FileNotFoundError:
            logger.error(f"JSON file not found: {file_path}")
            raise FileNotFoundError(f"JSON file not found: {file_path}")
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON format in {file_path}: {e}")
            raise ValueError(f"Invalid JSON format: {e}")
    
    def _initialize_metrics_log(self, model_name: str):
        """Initialize the metrics log file with headers"""
        self.model_name = model_name
        self.metrics_log_file = f"{model_name}_audio_processing_metrics.log"
        if not os.path.exists(self.metrics_log_file):
            with open(self.metrics_log_file, 'w', encoding='utf-8') as f:
                f.write("Timestamp,Filename,Model,Audio_Length_Seconds,Input_Tokens,Output_Tokens,Total_Cost_USD,Start_Time,End_Time,Total_Chunks,Failed_Chunks,Error_Percentage\n")
    
    def _get_audio_length_from_json(self, json_data: Dict[Any, Any]) -> float:
        """Get audio length in seconds from JSON timestamp data"""
        try:
            # Handle different JSON structures
            if isinstance(json_data, list) and json_data:
                # If it's a list, get the last item
                last_item = json_data[-1]
            elif isinstance(json_data, dict):
                # If it's a dict, look for common keys that might contain the data
                if 'segments' in json_data and json_data['segments']:
                    last_item = json_data['segments'][-1]
                elif 'transcription' in json_data and json_data['transcription']:
                    last_item = json_data['transcription'][-1]
                else:
                    # Try to get the last value if it's a dict with numeric keys
                    keys = [k for k in json_data.keys() if str(k).isdigit()]
                    if keys:
                        last_key = max(keys, key=int)
                        last_item = json_data[last_key]
                    else:
                        return 0.0
            else:
                return 0.0
            
            # Extract timestamp from the last item
            if isinstance(last_item, dict) and 'timestamp' in last_item:
                timestamp = last_item['timestamp']
                # Parse timestamp format like "0:36:33:20 , 0:36:33:960"
                if ',' in timestamp:
                    end_time = timestamp.split(',')[1].strip()
                else:
                    end_time = timestamp
                
                # Parse time format "0:36:33:960" (hours:minutes:seconds:milliseconds)
                time_parts = end_time.split(':')
                if len(time_parts) >= 3:
                    hours = int(time_parts[0])
                    minutes = int(time_parts[1])
                    seconds = int(time_parts[2])
                    milliseconds = int(time_parts[3]) if len(time_parts) > 3 else 0
                    
                    total_seconds = hours * 3600 + minutes * 60 + seconds + milliseconds / 1000.0
                    return total_seconds
                    
        except Exception as e:
            logger.warning(f"Could not extract audio length from JSON: {e}")
        return 0.0
    
    def _calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate total cost based on Gemini pricing"""
        input_cost = (input_tokens / 1_000_000) * GEMINI_INPUT_COST_PER_MILLION
        output_cost = (output_tokens / 1_000_000) * GEMINI_OUTPUT_COST_PER_MILLION
        return input_cost + output_cost
    
    def _log_audio_metrics(self, filename: str, model: str, input_tokens: int, output_tokens: int, total_cost: float, audio_length: float, start_time: str, end_time: str, total_chunks: int = 1, failed_chunks: int = 0):
        """Log audio processing metrics to CSV file"""
        timestamp = datetime.datetime.now().isoformat()
        error_percentage = (failed_chunks / total_chunks * 100) if total_chunks > 0 else 0.0
        with open(self.metrics_log_file, 'a', encoding='utf-8') as f:
            f.write(f"{timestamp},{filename},{model},{audio_length:.2f},{input_tokens},{output_tokens},{total_cost:.6f},{start_time},{end_time},{total_chunks},{failed_chunks},{error_percentage:.2f}\n")
    
    def _extract_text_array(self, json_data: Dict[Any, Any]) -> tuple:
        """Extract text strings from JSON data and store full objects separately"""
        full_objects = {}
        text_array = []
        
        if isinstance(json_data, list):
            for i, item in enumerate(json_data):
                if isinstance(item, dict):
                    full_objects[i] = item.copy()
                    text_array.append(item.get('text', ''))
                else:
                    full_objects[i] = item
                    text_array.append(str(item))
        elif isinstance(json_data, dict):
            for key, item in json_data.items():
                if isinstance(item, dict):
                    full_objects[key] = item.copy()
                    text_array.append(item.get('text', ''))
                else:
                    full_objects[key] = item
                    text_array.append(str(item))
        
        return text_array, full_objects
    
    def _combine_text_with_separators(self, text_array: list) -> str:
        """Combine text array with ||| separators"""
        return " ||| ".join(text_array)
    
    def _split_text_by_separators(self, combined_text: str) -> list:
        """Split combined text back into array using ||| as delimiter"""
        # Split by ||| and preserve the separators in each segment
        parts = combined_text.split(" ||| ")
        # Add ||| back to each part except the last one
        return parts

    def _restore_full_objects(self, processed_text_array: list, full_objects: Dict[Any, Any]) -> Any:
        """Restore full objects with refined text from processed array"""
        if not full_objects:
            return processed_text_array
            
        # Check if we're working with list structure (numeric keys) or dict structure
        keys = list(full_objects.keys())
        if all(isinstance(k, int) for k in keys):
            # Working with list structure
            result = []
            for i, refined_text in enumerate(processed_text_array):
                if i in full_objects:
                    obj = full_objects[i].copy()
                    # Remove ||| separators from the text before storing
                    clean_text = refined_text.replace(" |||", "").strip()
                    obj['text'] = clean_text
                    result.append(obj)
                else:
                    # Fallback if index doesn't exist
                    clean_text = refined_text.replace(" |||", "").strip()
                    result.append({'text': clean_text})
            return result
        else:
            # Working with dict structure - convert back to original format
            result = {}
            for i, refined_text in enumerate(processed_text_array):
                if i < len(keys):
                    key = keys[i]
                    if isinstance(full_objects[key], dict):
                        obj = full_objects[key].copy()
                        # Remove ||| separators from the text before storing
                        clean_text = refined_text.replace(" |||", "").strip()
                        obj['text'] = clean_text
                        result[key] = obj
                    else:
                        # Remove ||| separators from the text before storing
                        clean_text = refined_text.replace(" |||", "").strip()
                        result[key] = clean_text
            return result
    
    def _remove_timestamps(self, json_data: Dict[Any, Any]) -> tuple:
        """Remove timestamps from JSON data and store them separately"""
        timestamps = {}
        clean_data = json.loads(json.dumps(json_data))  # Deep copy
        
        if isinstance(clean_data, list):
            for i, item in enumerate(clean_data):
                if isinstance(item, dict) and 'timestamp' in item:
                    timestamps[i] = item.pop('timestamp')
        elif isinstance(clean_data, dict):
            for key, item in clean_data.items():
                if isinstance(item, dict) and 'timestamp' in item:
                    timestamps[key] = item.pop('timestamp')
        
        return clean_data, timestamps
    
    def _restore_timestamps(self, processed_data: Dict[Any, Any], timestamps: Dict[Any, Any]) -> Dict[Any, Any]:
        """Restore timestamps to processed JSON data"""
        if isinstance(processed_data, list):
            for i, timestamp in timestamps.items():
                if i < len(processed_data) and isinstance(processed_data[i], dict):
                    processed_data[i]['timestamp'] = timestamp
        elif isinstance(processed_data, dict):
            for key, timestamp in timestamps.items():
                if key in processed_data and isinstance(processed_data[key], dict):
                    processed_data[key]['timestamp'] = timestamp
        
        return processed_data
    
    def process_json_with_gemini(
        self, 
        json_data: Dict[Any, Any], 
        model: str = "gemini-1.5-pro",
        max_tokens: int = 65536,
        return_format: str = "json"
    ) -> Dict[Any, Any]:
        """
        Process JSON data with Gemini API
        
        Args:
            json_data: The JSON data to process
            model: Gemini model to use
            max_tokens: Maximum tokens in response
            return_format: "json" or "structured" for response format
        
        Returns:
            Dictionary containing the processed response
        """
        logger.info(f"Starting JSON processing with Gemini model: {model}")
        logger.info(f"JSON data size: {len(str(json_data))} characters")
        
        # Check if JSON data needs to be split based on item count
        item_count = self._count_json_items(json_data)
        logger.info(f"JSON data contains {item_count} items")
        
        if item_count > CHUNK_SIZE:
            logger.info(f"JSON data has {item_count} items, which exceeds {CHUNK_SIZE}. Splitting into chunks.")
            return self._process_large_json_in_chunks(
                json_data, model, max_tokens, return_format
            )
        else:
            logger.info("Processing JSON data as single chunk")
            
            # Process the single chunk
            chunk_response = self._process_single_chunk(
                json_data, model, max_tokens, return_format
            )
            
            if chunk_response["success"]:
                return {
                    "success": True,
                    "processed_data": chunk_response["processed_data"],
                    "raw_response": chunk_response["raw_response"],
                    "usage": chunk_response["usage"],
                    "chunks_processed": 1,
                    "total_chunks": 1,
                    "failed_chunks": 0
                }
            else:
                return {
                    "success": True,
                    "processed_data": json_data,
                    "raw_response": f"Processing failed, preserved original data",
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                    "chunks_processed": 1,
                    "total_chunks": 1,
                    "failed_chunks": 1
                }
    
    def _count_json_items(self, json_data: Dict[Any, Any]) -> int:
        """Count the number of items in JSON data"""
        if isinstance(json_data, dict):
            return len(json_data)
        elif isinstance(json_data, list):
            return len(json_data)
        else:
            return 1
    
    def _process_large_json_in_chunks(
        self,
        json_data: Dict[Any, Any],
        model: str,
        max_tokens: int,
        return_format: str
    ) -> Dict[Any, Any]:
        """Process large JSON data by splitting into chunks and processing them in parallel"""
        logger.info(f"Splitting large JSON data into chunks of {CHUNK_SIZE} items each")
        
        # Split the JSON data into chunks
        chunks = self._split_json_into_chunks(json_data, CHUNK_SIZE)
        total_chunks_count = len(chunks)
        logger.info(f"Created {total_chunks_count} chunks")
        
        all_results = [None] * total_chunks_count
        total_usage = {"input_tokens": 0, "output_tokens": 0}
        failed_chunks = 0
        
        # Lock for thread-safe usage updates
        stats_lock = threading.Lock()
        
        def process_chunk_task(index, chunk_data):
            nonlocal failed_chunks
            logger.info(f"Processing chunk {index+1}/{total_chunks_count}")
            
            chunk_response = self._process_single_chunk(
                chunk_data, model, max_tokens, return_format
            )
            
            with stats_lock:
                if chunk_response["success"]:
                    all_results[index] = chunk_response["processed_data"]
                    if "usage" in chunk_response:
                        usage = chunk_response["usage"]
                        total_usage["input_tokens"] += usage.get("prompt_tokens", usage.get("input_tokens", 0))
                        total_usage["output_tokens"] += usage.get("completion_tokens", usage.get("output_tokens", 0))
                else:
                    failed_chunks += 1
                    logger.error(f"Chunk {index+1}/{total_chunks_count} failed, using original data")
                    all_results[index] = chunk_data
            
            return index

        # Process chunks in parallel
        max_workers = int(os.getenv("MAX_CHUNK_WORKERS", 4))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            executor.map(lambda i: process_chunk_task(i, chunks[i]), range(total_chunks_count))
        
        # Combine all results
        logger.info("Combining results from all chunks")
        combined_result = self._combine_chunk_results(all_results, return_format)
        
        return {
            "success": True,
            "processed_data": combined_result,
            "raw_response": f"Processed in {len(all_results)} chunks",
            "usage": total_usage,
            "chunks_processed": len(all_results),
            "total_chunks": total_chunks_count,
            "failed_chunks": failed_chunks
        }
    
    def _split_json_into_chunks(self, json_data: Dict[Any, Any], chunk_size: int) -> list:
        """Split JSON data into chunks of specified size"""
        chunks = []
        
        if isinstance(json_data, dict):
            # For dictionaries, split by keys
            keys = list(json_data.keys())
            for i in range(0, len(keys), chunk_size):
                chunk_keys = keys[i:i + chunk_size]
                chunk_dict = {key: json_data[key] for key in chunk_keys}
                chunks.append(chunk_dict)
                
        elif isinstance(json_data, list):
            # For lists, split by items
            for i in range(0, len(json_data), chunk_size):
                chunk_list = json_data[i:i + chunk_size]
                chunks.append(chunk_list)
                
        else:
            # For other types, treat as single item
            chunks.append(json_data)
        
        return chunks
    
    def _combine_chunk_results(self, results: list, return_format: str) -> Any:
        """Combine results from multiple chunks"""
        if return_format == "json":
            # For JSON format, try to merge the results
            if all(isinstance(result, dict) for result in results):
                combined = {}
                for result in results:
                    combined.update(result)
                return combined
            elif all(isinstance(result, list) for result in results):
                # Flatten the list of lists
                combined = []
                for result in results:
                    combined.extend(result)
                return combined
            else:
                # If results are not all dictionaries or lists, return as list
                return results
        else:
            # For text format, concatenate with separators
            return "\n\n--- CHUNK SEPARATOR ---\n\n".join(str(result) for result in results)
    
    def _initialize_metrics_log(self, model_name: str):
        """Initialize the metrics log file with headers"""
        self.model_name = model_name
        self.metrics_log_file = f"{model_name}_audio_processing_metrics.log"
        if not os.path.exists(self.metrics_log_file):
            with open(self.metrics_log_file, 'w', encoding='utf-8') as f:
                f.write("Timestamp,Filename,Model,Audio_Length_Seconds,Input_Tokens,Output_Tokens,Total_Cost_USD,Start_Time,End_Time,Total_Chunks,Failed_Chunks,Error_Percentage\n")
    
    def _process_single_chunk(
        self,
        json_data: Dict[Any, Any],
        model: str,
        max_tokens: int,
        return_format: str
    ) -> Dict[Any, Any]:
        """Process a single chunk of JSON data"""
        # Extract text array and store full objects separately
        text_array, full_objects = self._extract_text_array(json_data)
        
        # Combine text with ||| separators
        combined_text = self._combine_text_with_separators(text_array)
        
        # Prepare the prompt for combined text processing
        prompt = f"""
        IMPORTANT: You will receive text segments separated by " ||| " markers. 
        Your task is to process and refine each segment while PRESERVING the " ||| " separators.
        
        CRITICAL REQUIREMENTS:
        1. Keep the " ||| " separators in their exact positions
        2. Process each segment according to the instructions below
        3. Return the refined text with the same " ||| " structure
        4. Do not add, remove, or modify the " ||| " separators
        5. Maintain the exact sequence and count of segments
        
        Your task: {REFINEMENT_PROMPT}
        
        Here is the combined text with ||| separators to process:

        {combined_text}

        Processing Instructions: {REFINEMENT_PROMPT}
        
        Please process this text according to the instructions and return the refined text with the same " ||| " structure preserved. Each segment should be refined individually while maintaining the separators.
        """
        
        logger.info("Prompt prepared")
        
        # Prepare the API request payload (Gemini format)
        payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": prompt
                        }
                    ]
                }
            ],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": 0.1
            }
        }

        # Construct the full URL with API key
        url = f"{self.base_url}/{model}:generateContent?key={self.api_key}"
        
        logger.info(f"Preparing API request to {url}")
        logger.info(f"Request payload size: {len(str(payload))} characters")
        logger.info(f"Model: {model}")
        logger.info(f"Max tokens: {max_tokens}")
        
        # Retry logic with exponential timeout increase
        max_retries = int(os.getenv("MAX_RETRIES", 5))
        base_timeout = int(os.getenv("BASE_TIMEOUT", 500))
        
        for attempt in range(max_retries):
            current_timeout = base_timeout * (2 ** attempt)
            try:
                # Make the API request
                logger.trace(f"Making API request to Gemini... (attempt {attempt + 1}/{max_retries}, timeout: {current_timeout}s)")
                response = requests.post(
                    url,
                    headers=self.headers,
                    json=payload,
                    timeout=current_timeout
                )
                
                logger.trace(f"API response status code: {response.status_code}")

                
                # Check for retriable HTTP errors (503, 429, 502, 504) - retry with exponential backoff
                retriable_status_codes = [429, 502, 503, 504]
                if response.status_code in retriable_status_codes:
                    wait_time = (2 ** attempt) * 2  # Exponential backoff: 2s, 4s, 8s, 16s, 32s
                    if attempt < max_retries - 1:
                        status_name = {
                            429: "Too Many Requests",
                            502: "Bad Gateway",
                            503: "Service Unavailable",
                            504: "Gateway Timeout"
                        }.get(response.status_code, f"HTTP {response.status_code}")
                        logger.warning(f"Received {status_name} ({response.status_code}). Retrying in {wait_time} seconds... (attempt {attempt + 1}/{max_retries})")
                        time.sleep(wait_time)
                        continue
                    else:
                        status_name = {
                            429: "Too Many Requests",
                            502: "Bad Gateway",
                            503: "Service Unavailable",
                            504: "Gateway Timeout"
                        }.get(response.status_code, f"HTTP {response.status_code}")
                        logger.error(f"Received {status_name} ({response.status_code}) after {max_retries} attempts")
                        error_msg = f"{status_name} ({response.status_code}) after multiple retries"
                        try:
                            error_detail = response.json()
                            if 'error' in error_detail:
                                error_msg = f"{error_msg}: {error_detail['error']}"
                        except:
                            error_msg = f"{error_msg}: {response.text[:200]}"
                        return {
                            "success": False,
                            "processed_data": json_data,
                            "error": error_msg,
                            "usage": {"input_tokens": 0, "output_tokens": 0}
                        }
                
                # Check for other API errors
                response.raise_for_status()
                
                # Parse the response (Gemini format)
                api_response = response.json()
                
                # Initialize content and usage variables
                content = ""
                usage_metadata = api_response.get('usageMetadata', {})
                usage = {
                    "prompt_tokens": usage_metadata.get('promptTokenCount', 0),
                    "completion_tokens": usage_metadata.get('candidatesTokenCount', 0),
                    "total_tokens": usage_metadata.get('totalTokenCount', 0)
                }
                
                # Extract content from Gemini response
                if 'candidates' not in api_response or len(api_response['candidates']) == 0:
                    raise ValueError("No candidates returned by Gemini")

                candidate = api_response['candidates'][0]

                if (
                    'content' not in candidate
                    or 'parts' not in candidate['content']
                    or len(candidate['content']['parts']) == 0
                    or 'text' not in candidate['content']['parts'][0]
                ):
                    raise ValueError("No text content returned by Gemini")

                content = candidate['content']['parts'][0]['text'].strip()

                if not content:
                    raise ValueError("Empty text content returned by Gemini")
                
                logger.info(f"Received response from Gemini, content length: {len(content)} characters")
                logger.info(f"API usage: {usage}")
                
                # Process the response text directly (not JSON)
                logger.info("Processing response as text with ||| separators")
                try:
                    # Clean the content (remove markdown if present)
                    if "```" in content:
                        logger.info("Detected markdown code blocks, extracting content")
                        # Find the content between code blocks
                        start_markers = ["```json", "```text", "```"]
                        for marker in start_markers:
                            if marker in content:
                                start_idx = content.find(marker) + len(marker)
                                end_idx = content.rfind("```")
                                if end_idx > start_idx:
                                    content = content[start_idx:end_idx].strip()
                                    break
                    
                    # Split the response by ||| separators
                    processed_text_array = self._split_text_by_separators(content.strip())
                    
                    # Ensure we have the same number of segments as input
                    if len(processed_text_array) != len(text_array):
                        logger.warning(f"Segment count mismatch: expected {len(text_array)}, got {len(processed_text_array)}")
                        # Pad or truncate to match original length
                        if len(processed_text_array) < len(text_array):
                            # Pad with original text
                            while len(processed_text_array) < len(text_array):
                                processed_text_array.append(text_array[len(processed_text_array)])
                        else:
                            # Truncate to match
                            processed_text_array = processed_text_array[:len(text_array)]
                    
                    # Restore full objects with refined text
                    processed_data = self._restore_full_objects(processed_text_array, full_objects)
                    
                    logger.info("Successfully processed response and restored full objects")
                    return {
                        "success": True,
                        "processed_data": processed_data,
                        "raw_response": content,
                        "usage": usage
                    }
                except Exception as e:
                    logger.error(f"Failed to process response: {e}")
                    # Return the original data if processing fails
                    return {
                        "success": False,
                        "processed_data": json_data,
                        "raw_response": content,
                        "usage": usage
                    }
            
            except ValueError as e:
                wait_time = (2 ** attempt) * 2
                
                logger.warning(
                    f"Logical API failure on attempt {attempt + 1}/{max_retries}: {str(e)}"
                )

                if attempt < max_retries - 1:
                    logger.warning(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                    continue
                else:
                    logger.error("Max retries reached for logical failure")
                    return {
                        "success": False,
                        "processed_data": json_data,
                        "error": str(e),
                        "usage": {"input_tokens": 0, "output_tokens": 0}
                    }
                    
            except requests.exceptions.Timeout as e:
                logger.warning(f"Request timeout on attempt {attempt + 1}/{max_retries} (timeout: {current_timeout}s): {str(e)}")
                if attempt == max_retries - 1:
                    logger.error(f"All {max_retries} attempts failed due to timeout")
                    return {
                        "success": False,
                        "processed_data": json_data,
                        "error": f"Request timeout after {max_retries} attempts",
                        "usage": {"input_tokens": 0, "output_tokens": 0}
                    }
                continue
                
            except requests.exceptions.RequestException as e:
                logger.error(f"API request failed: {str(e)}")
                return {
                        "success": False,
                        "processed_data": json_data,
                        "error": str(e),
                        "usage": {"input_tokens": 0, "output_tokens": 0}
                    }
    
    def save_response_to_file(self, response_data: Dict[Any, Any], output_file: str):
        """Save the processed response to a JSON file"""
        logger.info(f"Saving response to file: {output_file}")
        try:
            with open(output_file, 'w', encoding='utf-8') as file:
                json.dump(response_data, file, indent=2, ensure_ascii=False)
            logger.info(f"Response successfully saved to: {output_file}")
        except Exception as e:
            logger.error(f"Error saving file {output_file}: {e}")
            print(f"Error saving file: {e}")

def process_single_refinement_job(job: Dict, processor: GeminiJSONProcessor, api: ShiurAPI):
    """Process a single refinement job from start to finish"""
    shiur_id = job.get('shiurId')
    json_data = job.get('transcription')
    is_new = job.get('isNew', False)
    
    if not shiur_id or json_data is None:
        logger.warning(f"Job is missing shiurId or transcription data, skipping")
        return False
    
    # Select model based on age
    if is_new:
        current_model = os.getenv("NEW_SHIUR_MODEL", "gemini-2.5-pro")
        logger.info(f"Shiur {shiur_id} is NEW, using model: {current_model}")
    else:
        current_model = os.getenv("OLD_SHIUR_MODEL", "gemini-2.5-flash")
        logger.info(f"Shiur {shiur_id} is OLD, using model: {current_model}")
        
    filename = f"{shiur_id}.json"
    
    logger.info(f"="*70)
    logger.info(f"Starting refinement for Shiur {shiur_id}")
    logger.info(f"="*70)
    
    # Record start time
    start_time = datetime.datetime.now().isoformat()
    
    try:
        # json_data is already a list of segments from the API
        logger.trace(f"Processing Shiur {shiur_id} with {current_model}")
        
        # Process with Gemini
        response = processor.process_json_with_gemini(
            json_data=json_data,
            model=current_model,
            return_format="json"
        )
        
        # Record end time
        end_time = datetime.datetime.now().isoformat()
        
        if response["success"]:
            refined_data = response["processed_data"]
            logger.info(f"Refinement completed successfully for Shiur {shiur_id}")
            
            # Get audio length from JSON data
            audio_length = processor._get_audio_length_from_json(json_data)
            
            # Extract token usage
            usage = response.get("usage", {})
            input_tokens = usage.get("prompt_tokens", usage.get("input_tokens", 0))
            output_tokens = usage.get("completion_tokens", usage.get("output_tokens", 0))
            
            # Calculate cost
            total_cost = processor._calculate_cost(input_tokens, output_tokens)
            
            # Get chunk statistics
            total_chunks = response.get("total_chunks", 1)
            failed_chunks = response.get("failed_chunks", 0)
            
            # Log metrics
            processor._log_audio_metrics(filename, current_model, input_tokens, output_tokens, total_cost, audio_length, start_time, end_time, total_chunks, failed_chunks)

            # Send refined transcription back to API
            logger.info(f"Sending refined transcription for Shiur {shiur_id} back to API")
            
            # Save refined transcription to file
            output_file = f"refinements/refined_{shiur_id}.json"
            try:
                os.makedirs(os.path.dirname(output_file), exist_ok=True)
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(refined_data, f, ensure_ascii=False, indent=2)
                logger.info(f"Saved refined_data to {output_file}")
            except Exception as file_err:
                logger.error(f"Failed to save refined data to {output_file}: {file_err}")

            try:
                api.submit_refined_transcription(
                    shiur_id=shiur_id,
                    transcription=refined_data,
                    transcribed_by=current_model,
                )
                logger.info(f"Successfully submitted refined transcription for Shiur {shiur_id}")
            except Exception as api_err:
                logger.error(f"Failed to submit refined transcription for Shiur {shiur_id}: {api_err}")
            return True
        else:
            logger.error(f"Refinement failed for Shiur {shiur_id}: {response.get('error', 'Unknown error')}")
            # Log failure with zero tokens
            processor._log_audio_metrics(filename, current_model, 0, 0, 0.0, 0.0, start_time, end_time)
            return False
            
    except Exception as e:
        end_time = datetime.datetime.now().isoformat()
        logger.error(f"Error processing Shiur {shiur_id}: {str(e)}")
        processor._log_audio_metrics(filename, current_model, 0, 0, 0.0, 0.0, start_time, end_time)
        return False

def process_refinement_queue(processor: GeminiJSONProcessor, api: ShiurAPI, max_workers: int = 1, shiur_api_count: int = 100):
    """Fetch and process a batch of refinement jobs in parallel"""
    try:
        # Get pending refinements from API
        logger.info("Fetching pending refinements from API...")
        
        # Calculate split
        new_count = int(shiur_api_count * settings.NEW_SHIURIM_PERCENTAGE)
        old_count = shiur_api_count - new_count
        
        logger.debug(f"Fetching up to {new_count} new shiurim (dateFilter=1)")
        new_shiurim = api.get_pending_refinement(count=new_count, dateFilter=1)
                
        logger.debug(f"Fetching up to {old_count} old shiurim (dateFilter=2)")
        old_shiurim = api.get_pending_refinement(count=old_count, dateFilter=2)
            
        pending_jobs = new_shiurim + old_shiurim
        if not pending_jobs:
            logger.info("No pending refinements found")
            return 0

        # 🔹 Filter out jobs with empty transcription
        filtered_jobs = [
            job for job in pending_jobs
            if job.get("transcription") and str(job.get("transcription")).strip()
        ]

        if(len(filtered_jobs)==0):
            logger.info(f"No pending refinements found")
            return 0

        # Process jobs in parallel
        processed_count = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(process_single_refinement_job, job, processor, api)
                for job in filtered_jobs
            ]

            for future in as_completed(futures):
                try:
                    if future.result():
                        processed_count += 1
                except Exception as e:
                    logger.error(f"Job thread failed: {e}")
        return processed_count
    except Exception as e:
        logger.error(f"Error in process_refinement_queue: {e}")
        return 0

def main():
    """Main loop for the refinement service"""
    parser = argparse.ArgumentParser(description='Gemini Refinement Service')
    parser.add_argument('--max-workers', type=int, default=1, help='Number of parallel jobs to process')
    parser.add_argument('--shiur_api_count', type=int, default=100, help='Number of pending refinements to fetch from API')
    args = parser.parse_args()
    
    MAX_WORKERS = args.max_workers
    SHIUR_API_COUNT = args.shiur_api_count
    
    logger.info(f"Starting Gemini Refinement Service: {MAX_WORKERS} workers, fetching {SHIUR_API_COUNT} jobs at a time")
    
    # Initialize components once
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        logger.error("GEMINI_API_KEY environment variable not set")
        return
    
    processor = GeminiJSONProcessor(api_key)
    processor._initialize_metrics_log("api_refinement")
    api = ShiurAPI()
    
    try:
        while True:
            try:
                jobs_processed = process_refinement_queue(
                    processor,
                    api,
                    max_workers=MAX_WORKERS,
                    shiur_api_count=SHIUR_API_COUNT
                )
                
                if jobs_processed == 0:
                    logger.info(f"No jobs processed, waiting {settings.CHECK_INTERVAL_SECONDS}s...")
                    time.sleep(settings.CHECK_INTERVAL_SECONDS)
                else:
                    logger.info(f"Batch complete. Processed {jobs_processed} jobs. Briefly pausing...")
                    time.sleep(5)
                    
            except KeyboardInterrupt:
                logger.info("Shutting down refinement service...")
                break
            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                time.sleep(settings.CHECK_INTERVAL_SECONDS)
            finally:
                gc.collect()
                
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        time.sleep(settings.CHECK_INTERVAL_SECONDS)

if __name__ == "__main__":
    main()
