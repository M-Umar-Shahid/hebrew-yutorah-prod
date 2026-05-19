import io
import json
import os
import re
import time
import datetime
import dotenv
import argparse
from typing import Dict, Any, Optional, List, Union
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils.logger import get_logger
from manager.shiur_api_manager import ShiurAPI
from services.summary_service import GeminiSummaryGenerator
from prompts.refinement_promts import REFINEMENT_PROMPT, REFINEMENT_PROMPT_WITH_AUDIO
from services.db_service import (
    update_job_refinement_stats,
    update_job_summary_stats
)
from core.config import settings
from services.refinement_service import RefinementService, calculate_cost

dotenv.load_dotenv()

MAX_PARALLEL_JOBS = 3

def get_audio_duration(words: List[Dict]) -> float:
    """Calculate audio duration in seconds from word timestamps"""
    if not words or not isinstance(words, list):
        return 0.0
    try:
        first = words[0]
        last = words[-1]
        if not isinstance(first, dict) or not isinstance(last, dict):
            return 0.0
        start = first.get('start', 0)
        end = last.get('end', 0)
        return max(0.0, float(end) - float(start))
    except (ValueError, TypeError, IndexError, AttributeError):
        return 0.0


logger = get_logger(__name__, "word_level_refinement_service.log")

class GeminiWordRefiner:
    def __init__(self, api_key: str, max_workers: int = 4,
                 vertex_api_key: Optional[str] = None,
                 vertex_project_id: Optional[str] = None,
                 vertex_location: str = "global",
                 vertex_credentials_path: Optional[str] = None):
        if not api_key and not vertex_project_id:
            raise ValueError("Either Gemini API key or Vertex AI project ID is required")
        self.max_workers = max_workers
        self.client = RefinementService(
            api_key=api_key,
            vertex_project_id=vertex_project_id,
            vertex_credentials_path=vertex_credentials_path,
            vertex_location="global",
        )
        self.metrics_log_file = "refinements/word_refinement_performance_with_thought_tokens.csv"
        self._initialize_metrics_log()

    def _initialize_metrics_log(self):
        """Initialize the metrics log file with headers"""
        # Ensure path exists
        os.makedirs(os.path.dirname(self.metrics_log_file), exist_ok=True)
        
        if not os.path.exists(self.metrics_log_file):
            with open(self.metrics_log_file, 'w', encoding='utf-8') as f:
                f.write("Timestamp,ShiurID,Model,Words_Count,Input_Tokens,Output_Tokens,Thought_Tokens,Total_Tokens,Summary_Input_Tokens,Summary_Output_Tokens,Summary_Thought_Tokens,Summary_Total_Tokens,Refinement_Cost_USD,Refinement_Cost_With_Thought_USD,Summary_Cost_USD,Summary_Cost_With_Thought_USD,Total_Shiur_Cost_USD,Total_Shiur_Cost_With_Thought_USD,Audio_Duration_Sec,Processing_Time_Sec,Success\n")

    def _calculate_cost(self, input_tokens: int, output_tokens: int, model: str, thought_tokens: int = 0) -> float:
        """Delegate to the shared calculate_cost helper."""
        return calculate_cost(input_tokens, output_tokens, model, thought_tokens)

    def _log_metrics(self, shiur_id: str, model: str, word_count: int, input_tokens: int, output_tokens: int, thought_tokens: int, start_time: str, end_time: str, success: bool, duration_sec: float = 0, summary_cost: float = 0, summary_cost_with_thought: float = 0, summary_input_tokens: int = 0, summary_output_tokens: int = 0, summary_thought_tokens: int = 0):
        """Log refinement metrics including duration and cost benchmarks"""
        timestamp = datetime.datetime.now().isoformat()
        refinement_cost = self._calculate_cost(input_tokens, output_tokens, model, thought_tokens=0)
        refinement_cost_with_thought = self._calculate_cost(input_tokens, output_tokens, model, thought_tokens=thought_tokens)
        total_tokens = input_tokens + output_tokens + thought_tokens

        summary_total_tokens = summary_input_tokens + summary_output_tokens + summary_thought_tokens
        
        total_shiur_cost = refinement_cost + summary_cost
        total_shiur_cost_with_thought = refinement_cost_with_thought + summary_cost_with_thought
        
        # Calculate wall-clock time taken
        dt_start = datetime.datetime.fromisoformat(start_time)
        dt_end = datetime.datetime.fromisoformat(end_time)
        processing_time_sec = (dt_end - dt_start).total_seconds()
        
        # Log to CSV
        with open(self.metrics_log_file, 'a', encoding='utf-8') as f:
            f.write(f"{timestamp},{shiur_id},{model},{word_count},{input_tokens},{output_tokens},{thought_tokens},{total_tokens},{summary_input_tokens},{summary_output_tokens},{summary_thought_tokens},{summary_total_tokens},{refinement_cost:.6f},{refinement_cost_with_thought:.6f},{summary_cost:.6f},{summary_cost_with_thought:.6f},{total_shiur_cost:.6f},{total_shiur_cost_with_thought:.6f},{duration_sec:.2f},{processing_time_sec:.2f},{success}\n")

    def _call_gemini_api(self, prompt: str, model: str, max_tokens: int = 65536,
                         audio_bytes: Optional[bytes] = None, audio_mime_type: str = "audio/mpeg") -> Dict[str, Any]:
        """Delegate to the shared RefinementService (handles Vertex or REST automatically)."""
        return self.client.generate(prompt, model, max_tokens=max_tokens, temperature=0.1,
                                    audio_bytes=audio_bytes, audio_mime_type=audio_mime_type)

    def refine_chunk(self, chunk_data: List[Dict], model: str, depth: int = 0,
                     audio_bytes: Optional[bytes] = None, audio_mime_type: str = "audio/mpeg") -> Dict[str, Any]:
        """Refines a chunk of words"""
        if not chunk_data:
            return {"words": [], "input_tokens": 0, "output_tokens": 0, "thought_tokens": 0}

        # Build numbered input: "0: word0\n1: word1..."
        input_list = "\n".join([f"{i}: {w['word']}" for i, w in enumerate(chunk_data)])

        base_prompt = REFINEMENT_PROMPT_WITH_AUDIO if audio_bytes else REFINEMENT_PROMPT
        prompt = f"""
{base_prompt}

Total words in this block: {len(chunk_data)}. Indices 0 to {len(chunk_data)-1}.

DATA TO REFINE:
{input_list}
"""
        try:
            result = self._call_gemini_api(prompt, model, audio_bytes=audio_bytes, audio_mime_type=audio_mime_type)
            text = result['text']
            
            # Clean up potential markdown formatting
            if "```" in text:
                text = re.sub(r"```(?:\w+)?\n(.*?)\n```", r"\1", text, flags=re.DOTALL)
            
            # Extract Corrections: Regex for "index: corrected_word"
            corrections = {}
            lines = text.split('\n')
            for line in lines:
                match = re.search(r"^(\d+):?\s*(.*)", line.strip())
                if match:
                    idx = int(match.group(1))
                    corrected_val = match.group(2).strip()
                    if idx < len(chunk_data):
                        corrections[idx] = corrected_val

            # PATCH THE ORIGINAL DATA
            refined_words = []
            for i in range(len(chunk_data)):
                orig = chunk_data[i]
                word = corrections.get(i, orig['word'])
                
                refined_words.append({
                    "word": word,
                    "start": orig['start'],
                    "end": orig['end'],
                    "probability": orig.get('probability', 0)
                })

            logger.info(f"Chunk refined: Applied {len(corrections)} corrections within {len(chunk_data)} words.")

            return {
                "words": refined_words,
                "input_tokens": result["input_tokens"],
                "output_tokens": result["output_tokens"],
                "thought_tokens": result["thought_tokens"]
            }

        except Exception as e:
            logger.error(f"Refinement error: {e}")
            raise

    def refine_shiur_data(self, words: Union[List[Dict[str, Any]], Dict[str, Any]], shiur_id: str, model: str,
                          use_audio: bool = False) -> Dict[str, Any]:
        """Process complete shiur data (list of words or dict with words key)"""
        if isinstance(words, dict):
            words = words.get("words", [])

        if not words or (isinstance(words, list) and all(w.get('word') is None for w in words if isinstance(w, dict))):
            return {"data": {"words": []}, "input_tokens": 0, "output_tokens": 0, "thought_tokens": 0, "word_count": 0}

        # Download audio once; each chunk will receive only its own time slice
        local_audio_path = None
        if use_audio:
            try:
                api = ShiurAPI()
                details = api.get_shiur_details(shiur_id)
                audio_url = details.get("shiur_url", "")
                if audio_url:
                    local_audio_path = _download_audio(audio_url, str(shiur_id))
                    if local_audio_path and os.path.exists(local_audio_path):
                        size_mb = os.path.getsize(local_audio_path) / 1024 / 1024
                        logger.info(f"Shiur {shiur_id}: Audio ready for per-chunk slicing ({size_mb:.1f} MB)")
                    else:
                        logger.warning(f"Shiur {shiur_id}: Audio download failed, proceeding without audio.")
                        local_audio_path = None
                else:
                    logger.warning(f"Shiur {shiur_id}: No audio URL found, proceeding without audio.")
            except Exception as e:
                logger.warning(f"Shiur {shiur_id}: Could not load audio ({e}), proceeding without audio.")

        current_chunk_size = 4000

        total_words = len(words)
        chunks = [words[i:i + current_chunk_size] for i in range(0, total_words, current_chunk_size)]
        chunks_count = len(chunks)
        logger.info(f"Shiur {shiur_id}: Refining {total_words} words in {chunks_count} chunks using {model} (chunk_size: {current_chunk_size})")

        refined_all_chunks = [None] * len(chunks)
        total_input_tokens = 0
        total_output_tokens = 0
        total_thought_tokens = 0

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_index = {}
            for i, chunk in enumerate(chunks):
                chunk_audio = None
                if local_audio_path:
                    start_sec = chunk[0].get("start", 0.0)
                    end_sec   = chunk[-1].get("end", 0.0)
                    chunk_audio = _slice_audio(local_audio_path, start_sec, end_sec)
                    if chunk_audio:
                        logger.info(f"Shiur {shiur_id}: Chunk {i} audio slice {start_sec:.1f}s–{end_sec:.1f}s ({len(chunk_audio)/1024:.0f} KB)")
                future_to_index[executor.submit(self.refine_chunk, chunk, model, 0, chunk_audio, "audio/mpeg")] = i
            
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    res = future.result()
                    refined_all_chunks[index] = res["words"]
                    total_input_tokens += res["input_tokens"]
                    total_output_tokens += res["output_tokens"]
                    total_thought_tokens += res["thought_tokens"]
                    logger.info(f"Shiur {shiur_id}: Progress {((sum(1 for c in refined_all_chunks if c is not None)/len(chunks)*100)):.1f}%")
                except Exception as e:
                    logger.error(f"Shiur {shiur_id}: Chunk {index} failed: {e}")
                    # Attach context to exception
                    if not hasattr(e, 'chunk_index'):
                        e.chunk_index = index
                    if not hasattr(e, 'total_chunks'):
                        e.total_chunks = chunks_count
                    raise

        # Flatten list
        final_words = []
        for chunk in refined_all_chunks:
            if chunk:
                final_words.extend(chunk)
            
        json_data = {
            "words": final_words,
            "refined_at": datetime.datetime.now().isoformat(),
            "refining_model": model,
        }
        
        return {
            "data": json_data,
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "thought_tokens": total_thought_tokens,
            "word_count": total_words,
            "total_chunks": chunks_count
        }

def _download_audio(url: str, shiur_id: str) -> Optional[str]:
    """Download audio to inbox/ and return local path, or None on failure."""
    try:
        from urllib.parse import urlparse
        os.makedirs("inbox", exist_ok=True)
        filename = os.path.basename(urlparse(url).path) or f"audio_{shiur_id}.mp3"
        filepath = os.path.join("inbox", filename)
        if os.path.exists(filepath):
            return filepath
        resp = requests.get(url, stream=True, timeout=300)
        resp.raise_for_status()
        with open(filepath, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    fh.write(chunk)
        return filepath
    except Exception as e:
        logger.warning(f"Audio download failed for shiur {shiur_id}: {e}")
        return None


def _slice_audio(audio_path: str, start_sec: float, end_sec: float,
                 context_sec: float = 0.5) -> Optional[bytes]:
    """
    Extract the audio segment [start_sec, end_sec] (plus a small context
    buffer on each side) and return it as MP3 bytes.
    Returns None if pydub/ffmpeg is unavailable or slicing fails.
    """
    try:
        from pydub import AudioSegment
        AudioSegment.converter = "/usr/local/bin/ffmpeg"
        AudioSegment.ffprobe = "/usr/local/bin/ffprobe"
    except ImportError:
        logger.warning("pydub not installed — sending full audio instead of slice. Run: pip install pydub")
        return None
    try:
        audio    = AudioSegment.from_file(audio_path)
        start_ms = max(0, int((start_sec - context_sec) * 1000))
        end_ms   = min(len(audio), int((end_sec + context_sec) * 1000))
        sliced   = audio[start_ms:end_ms]
        buf      = io.BytesIO()
        sliced.export(buf, format="mp3")
        return buf.getvalue()
    except Exception as e:
        logger.warning(f"Audio slicing failed ({start_sec:.1f}s–{end_sec:.1f}s): {e}")
        return None


def process_single_refinement_job(job: Dict, refiner: GeminiWordRefiner, summary_gen: GeminiSummaryGenerator,
                                   api: ShiurAPI, use_audio: bool = False):
    """Process a single refinement job from start to finish"""
    shiur_id = job.get('id') or job.get('shiurId')
    json_data = job.get('transcription')
    is_new = job.get('isNew', False)

    if not shiur_id or json_data is None:
        logger.warning(f"Job is missing ID or transcription data, skipping")
        return False
    
    model = settings.NEW_SHIUR_MODEL
    if not is_new:
        model = settings.OLD_SHIUR_MODEL

    shiur_details = {}
    try:
        shiur_details = api.get_shiur_details(shiur_id)
        logger.info(
            f"Fetched shiur details for {shiur_id}: "
            f"title='{shiur_details.get('shiur_title', '')}', "
        )
    except Exception as e:
        logger.warning(f"Could not fetch shiur details for {shiur_id}: {e}. Proceeding without metadata.")

    logger.info(f"Starting word-level refinement for Shiur {shiur_id} using {model}")
    start_time_ts = datetime.datetime.now().isoformat()
    
    if isinstance(json_data, list) and len(json_data) > 0:
        if all(w.get('word') is None for w in json_data if isinstance(w, dict)):
            logger.warning(f"Shiur {shiur_id}: All words in transcription are null. Skipping processing and marking as refined with empty transcription.")
            try:
                api.submit_refined_transcription(
                    shiur_id=shiur_id,
                    transcription=[],
                    refined_by="",
                    summary="",
                    chapters=[]
                )
                # Update DB stats as skipped
                update_job_refinement_stats(
                    shiur_id,
                    status="empty_transcription",
                    model=model
                )
                
                refiner._log_metrics(
                    str(shiur_id), model, 0, 0, 0, 0, 
                    start_time_ts, datetime.datetime.now().isoformat(), True,
                    duration_sec=0
                )
                return True
            except Exception as api_err:
                logger.error(f"Failed to skip Shiur {shiur_id} with empty submission: {api_err}")
                return False

    try:
        # Calculate duration
        duration_sec = get_audio_duration(json_data)

        # Refine! (audio download handled inside refine_shiur_data when use_audio=True)
        result = refiner.refine_shiur_data(json_data, str(shiur_id), model, use_audio=use_audio)
        refined_data = result["data"]
        
        # Calculate Refinement cost
        ref_cost = refiner._calculate_cost(result["input_tokens"], result["output_tokens"], model, thought_tokens=0)
        ref_cost_with_thought = refiner._calculate_cost(result["input_tokens"], result["output_tokens"], model, thought_tokens=result["thought_tokens"])
        ref_total_tokens = result["input_tokens"] + result["output_tokens"] + result["thought_tokens"]
        
        # Update Refinement Stats in DB (Done)
        update_job_refinement_stats(
            shiur_id,
            input_tokens=result["input_tokens"],
            output_tokens=result["output_tokens"],
            thought_tokens=result["thought_tokens"],
            total_tokens=ref_total_tokens,
            cost=ref_cost,
            cost_with_thought=ref_cost_with_thought,
            model=model,
            status="done",
            total_chunks=result["total_chunks"]
        )
        
        logger.info(f"Generating summary, chapters, and quiz for Shiur {shiur_id}")
        summary_result = summary_gen.generate(refined_data["words"], str(shiur_id),shiur_details=shiur_details)
        summary_text = ""
        chapters_data = []
        quiz_data = None
        summary_cost = 0.0

        level_tag = None
        if summary_result:
            if isinstance(summary_result, dict) and "data" in summary_result:
                summary_text = summary_result["data"].get("summary", "")
                chapters_data = summary_result["data"].get("chapters", [])
                quiz_data = summary_result["data"].get("quiz")
                level_tag = summary_result["data"].get("level_tag")
            elif isinstance(summary_result, dict):
                summary_text = summary_result.get("text", "")
            else:
                summary_text = str(summary_result)

            refined_data["summary"] = summary_text
            refined_data["chapters"] = chapters_data
            
            summary_cost = refiner._calculate_cost(
                summary_result["input_tokens"],
                summary_result["output_tokens"],
                summary_gen.model,
                thought_tokens=0
            )
            summary_cost_with_thought = refiner._calculate_cost(
                summary_result["input_tokens"],
                summary_result["output_tokens"],
                summary_gen.model,
                thought_tokens=summary_result["thought_tokens"]
            )
            summary_total_tokens = summary_result["input_tokens"] + summary_result["output_tokens"] + summary_result["thought_tokens"]

            # Update Summary Stats in DB
            update_job_summary_stats(
                shiur_id,
                input_tokens=summary_result["input_tokens"],
                output_tokens=summary_result["output_tokens"],
                thought_tokens=summary_result["thought_tokens"],
                total_tokens=summary_total_tokens,
                cost=summary_cost,
                cost_with_thought=summary_cost_with_thought,
                model=summary_gen.model
            )
        else:
            logger.warning(f"Summary/Chapter generation failed for Shiur {shiur_id}, submitting empty summary.")

        # Sync back to API
        try:
            logger.info(f"Syncing refined transcription for Shiur {shiur_id} back to API")
            api.submit_refined_transcription(
                shiur_id=shiur_id,
                transcription=refined_data["words"],
                refined_by=f"{model}",
                summary=summary_text,
                chapters=chapters_data,
                quiz=quiz_data,
                level_tag=level_tag,
            )
        except Exception as api_err:
            logger.error(f"Failed to sync Shiur {shiur_id}: {api_err}")
            
        # Log metrics
        refiner._log_metrics(
            str(shiur_id), model, result["word_count"], 
            result["input_tokens"], result["output_tokens"], result["thought_tokens"],
            start_time_ts, datetime.datetime.now().isoformat(), True,
            duration_sec=duration_sec,
            summary_cost=summary_cost,
            summary_cost_with_thought=(summary_cost_with_thought if 'summary_cost_with_thought' in locals() else 0),
            summary_input_tokens=(summary_result.get("input_tokens", 0) if summary_result else 0),
            summary_output_tokens=(summary_result.get("output_tokens", 0) if summary_result else 0),
            summary_thought_tokens=(summary_result.get("thought_tokens", 0) if summary_result else 0)
        )
        return True
        
    except Exception as e:
        error_msg = str(e).upper()
        is_rate_limit = "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg
        
        logger.error(f"Error processing Shiur {shiur_id}: {str(e)}")
        
        # If it's a rate limit, don't submit an empty array so it can be retried later
        if is_rate_limit:
            logger.warning(f"Rate limit hit for Shiur {shiur_id}. Skipping fallback submission to allow retry.")
        else:
            # ⚠️ For other errors, submit an EMPTY ARRAY to the API so it's not left in 'processing'
            try:
                logger.info(f"Refinement failed for {shiur_id}, submitting empty array to API as fallback.")
                api.submit_refined_transcription(
                    shiur_id=shiur_id,
                    transcription=[],
                    refined_by= None,
                    summary=None,
                    chapters=[]
                )
            except Exception as fallback_err:
                logger.error(f"Fallback submission also failed for {shiur_id}: {fallback_err}")

        # Update Refinement Stats in DB (Error)
        error_info = str(e)
        status_code = ""
        if hasattr(e, 'response') and e.response is not None:
            status_code = f" (HTTP {e.response.status_code})"
        
        update_job_refinement_stats(
            shiur_id,
            status="error",
            error=f"{error_info}{status_code}",
            error_chunk=getattr(e, 'chunk_index', None),
            total_chunks=getattr(e, 'total_chunks', None)
        )
        
        dur = 0
        try: dur = get_audio_duration(json_data) if 'json_data' in locals() else 0
        except: pass
        refiner._log_metrics(str(shiur_id), model, 0, 0, 0, 0, start_time_ts, datetime.datetime.now().isoformat(), False, duration_sec=dur, summary_cost=0)
        return False

def process_refinement_queue(refiner: GeminiWordRefiner, summary_gen: GeminiSummaryGenerator, api: ShiurAPI,
                             parallel_jobs: int = 1, fetch_count: int = 100, use_audio: bool = False):
    """Fetch and process a batch of refinement jobs"""
    try:
        logger.info("Fetching pending word-level refinements from API...")
        new_count = int(fetch_count * settings.NEW_SHIURIM_PERCENTAGE)
        old_count = fetch_count - new_count
        
        new_shiurim = api.get_pending_refinement(count=new_count, dateFilter=1)
        old_shiurim = api.get_pending_refinement(count=old_count, dateFilter=2)
        logger.info(f"Found {len(new_shiurim)} new shiurim and {len(old_shiurim)} old shiurim")
        
        pending_jobs = new_shiurim + old_shiurim
        if not pending_jobs:
            return 0

        # Filter for word-level jobs
        word_level_jobs = []
        for job in pending_jobs:
            trans = job.get("transcription")
            if isinstance(trans, str):
                try: trans = json.loads(trans)
                except: continue
            if isinstance(trans, list) and any(isinstance(item, dict) and "word" in item for item in trans):
                word_level_jobs.append(job)
        
        if not word_level_jobs:
            return 0

        processed_count = 0
        with ThreadPoolExecutor(max_workers=parallel_jobs) as executor:
            futures = [executor.submit(process_single_refinement_job, job, refiner, summary_gen, api, use_audio) for job in word_level_jobs]
            for future in as_completed(futures):
                if future.result(): processed_count += 1
                    
        return processed_count
    except Exception as e:
        logger.error(f"Error in queue: {e}")
        return 0


def process_single_sofer_job(job: Dict, summary_gen: GeminiSummaryGenerator, api: ShiurAPI) -> bool:
    """
    Process one sofer transcription job.

    Sofer GET field mapping:
      job["shiurId"]              → YUTorah shiur ID
      job["refinedTranscription"] → word list [{word, start, end, ...}, ...]
      job["transcriptionSource"]  → source label (logged only)

    Skips word-level refinement — generates summary, chapters, quiz, and level_tag
    directly from the sofer transcription, then POSTs to the sofer endpoint.
    """
    shiur_id = job.get("shiurId")
    transcription = job.get("refinedTranscription")
    transcription_source = job.get("transcriptionSource", "sofer")

    if not shiur_id:
        logger.warning(f"Sofer job missing shiurId, skipping: {job}")
        return False
    if not transcription:
        logger.warning(f"Sofer shiur {shiur_id}: empty refinedTranscription, skipping")
        return False

    # Normalise to the {word, start, end} shape the summary generator expects.
    # hebrew_word_format is a language tag (e.g. ['he']), not the word text — ignore it.
    normalised = [
        {"word": w.get("word", ""), "start": w.get("start", 0), "end": w.get("end", 0)}
        for w in transcription
    ]

    shiur_details = {}
    try:
        shiur_details = api.get_shiur_details(shiur_id)
        logger.info(f"Sofer shiur {shiur_id}: fetched details — title='{shiur_details.get('shiur_title', '')}'")
    except Exception as e:
        logger.warning(f"Sofer shiur {shiur_id}: could not fetch details ({e}), proceeding without metadata")

    logger.info(f"Sofer shiur {shiur_id} (source={transcription_source}): generating summary/chapters/quiz")
    summary_result = summary_gen.generate(normalised, str(shiur_id), shiur_details=shiur_details)

    summary_text = ""
    chapters_data = []
    quiz_data = None
    level_tag = None

    if summary_result and isinstance(summary_result, dict) and "data" in summary_result:
        summary_text = summary_result["data"].get("summary", "")
        chapters_data = summary_result["data"].get("chapters", [])
        quiz_data = summary_result["data"].get("quiz")
        level_tag = summary_result["data"].get("level_tag")

        summary_total_tokens = (
            summary_result.get("input_tokens", 0)
            + summary_result.get("output_tokens", 0)
            + summary_result.get("thought_tokens", 0)
        )
        update_job_summary_stats(
            shiur_id,
            input_tokens=summary_result.get("input_tokens"),
            output_tokens=summary_result.get("output_tokens"),
            thought_tokens=summary_result.get("thought_tokens"),
            total_tokens=summary_total_tokens,
            model=summary_gen.model,
        )
    else:
        logger.warning(f"Sofer shiur {shiur_id}: summary generation failed, submitting empty summary")

    try:
        logger.info(f"Sofer shiur {shiur_id}: syncing to API")
        api.submit_sofer_result(
            shiur_id=shiur_id,
            chapters=chapters_data,
            summary=summary_text,
            quiz=quiz_data,
            level_tag=level_tag,
        )
        update_job_refinement_stats(shiur_id, status="done", model="sofer")
    except Exception as api_err:
        logger.error(f"Sofer shiur {shiur_id}: API sync failed — {api_err}")
        update_job_refinement_stats(shiur_id, status="error", error=str(api_err))
        return False

    return True


def process_sofer_queue(summary_gen: GeminiSummaryGenerator, api: ShiurAPI,
                        parallel_jobs: int = 1, fetch_count: int = 50) -> int:
    """Fetch pending sofer transcriptions and process them in parallel."""
    try:
        logger.info("Fetching pending sofer transcriptions...")
        jobs = api.get_pending_sofer_transcriptions(count=fetch_count)
        if not jobs:
            return 0

        logger.info(f"Sofer queue: {len(jobs)} job(s) fetched")
        processed = 0
        with ThreadPoolExecutor(max_workers=parallel_jobs) as executor:
            futures = [executor.submit(process_single_sofer_job, job, summary_gen, api) for job in jobs]
            for future in as_completed(futures):
                if future.result():
                    processed += 1

        return processed
    except Exception as e:
        logger.error(f"Sofer queue error: {e}")
        return 0


def main():
    parser = argparse.ArgumentParser(description="Refine word-level transcriptions")
    parser.add_argument("--max-workers", type=int, default=MAX_PARALLEL_JOBS)
    parser.add_argument("--shiur_api_count", type=int, default=50)
    parser.add_argument("--interval", type=int, default=settings.CHECK_INTERVAL_SECONDS)
    parser.add_argument("--dir", help="Process a directory of local files")
    parser.add_argument("--model", help="Model to use")
    parser.add_argument("--nosummary", action="store_true", help="Skip summary generation")
    parser.add_argument("--with-audio", action="store_true", help="Download audio and send it alongside the transcript to Gemini for grounded refinement")

    args = parser.parse_args()
    api_key = settings.GEMINI_API_KEY
    if not api_key:
        logger.error("GEMINI_API_KEY not found")
        return

    refiner = GeminiWordRefiner(
        api_key,
        max_workers=args.max_workers,
        vertex_api_key=settings.VERTEX_AI_API_KEY,
        vertex_project_id=settings.VERTEX_AI_PROJECT_ID,
        vertex_location=settings.VERTEX_AI_LOCATION,
        vertex_credentials_path=settings.VERTEX_AI_CREDENTIALS_PATH,
    )
    summary_gen = GeminiSummaryGenerator(
        api_key,
        vertex_project_id=settings.VERTEX_AI_PROJECT_ID,
        vertex_credentials_path=settings.VERTEX_AI_CREDENTIALS_PATH,
    )
    api = ShiurAPI()

    if args.dir:
        files_to_process = []
        if args.dir:
            if not os.path.exists(args.dir):
                logger.error(f"Directory {args.dir} does not exist")
                return
            files_to_process = [os.path.join(args.dir, f) for f in os.listdir(args.dir) if f.endswith(".json") and "_refined" not in f]
            logger.info(f"Found {len(files_to_process)} JSON files in {args.dir}")

        for file_path in files_to_process:
            try:
                logger.info(f"Processing local file: {file_path}")
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                # Use provided model, or fallback to environment variables
                model_to_use = args.model or settings.NEW_SHIUR_MODEL
                logger.info(f"Local refinement: Using model {model_to_use}")
                
                _basename = re.sub(r'^refined_', '', os.path.basename(file_path))
                _id_match = re.match(r'^(\d+)', _basename)
                local_shiur_id = _id_match.group(1) if _id_match else os.path.basename(file_path)
                result = refiner.refine_shiur_data(data, local_shiur_id, model_to_use, use_audio=args.with_audio)
                refined_data = result["data"]
                
                if not args.nosummary:
                    # Extract shiur ID from filename (e.g. "1170819_..." or "refined_1149224-...")
                    _basename = re.sub(r'^refined_', '', os.path.basename(file_path))
                    _id_match = re.match(r'^(\d+)', _basename)
                    local_shiur_id = _id_match.group(1) if _id_match else None

                    local_shiur_details = {}
                    if local_shiur_id:
                        try:
                            local_shiur_details = api.get_shiur_details(local_shiur_id)
                            logger.info(
                                f"Fetched shiur details for {local_shiur_id}: "
                                f"title='{local_shiur_details.get('shiur_title', '')}', "
                            )
                        except Exception as e:
                            logger.warning(f"Could not fetch shiur details for {local_shiur_id}: {e}.")

                    # 🔹 Generate Summary, Chapters, and Quiz for local file
                    logger.info(f"Generating summary/chapters/quiz for local file: {file_path}")
                    summary_result = summary_gen.generate(
                        refined_data["words"],
                        os.path.basename(file_path),
                        shiur_details=local_shiur_details,
                    )
                    
                    summary_cost = 0.0
                    summary_cost_with_thought = 0.0
                    if summary_result:
                        if isinstance(summary_result, dict) and "data" in summary_result:
                            refined_data["summary"] = summary_result["data"].get("summary", "")
                            refined_data["chapters"] = summary_result["data"].get("chapters", [])
                            refined_data["quiz"] = summary_result["data"].get("quiz", [])
                        elif isinstance(summary_result, dict):
                            refined_data["summary"] = summary_result.get("text", "")
                        else:
                            refined_data["summary"] = str(summary_result)
                        
                        summary_cost = refiner._calculate_cost(
                            summary_result["input_tokens"],
                            summary_result["output_tokens"],
                            summary_gen.model,
                            thought_tokens=0
                        )
                        summary_cost_with_thought = refiner._calculate_cost(
                            summary_result["input_tokens"],
                            summary_result["output_tokens"],
                            summary_gen.model,
                            thought_tokens=summary_result.get("thought_tokens", 0) if isinstance(summary_result, dict) else 0
                        )
                    
                    # Prepare words for duration calculation
                    words_for_duration = data.get("words", []) if isinstance(data, dict) else data
                    
                    # Log metrics for local file
                    refiner._log_metrics(
                        os.path.basename(file_path), model_to_use, result["word_count"],
                        result["input_tokens"], result["output_tokens"], result["thought_tokens"],
                        datetime.datetime.now().isoformat(), datetime.datetime.now().isoformat(), True,
                        duration_sec=get_audio_duration(words_for_duration),
                        summary_cost=summary_cost,
                        summary_cost_with_thought=summary_cost_with_thought,
                        summary_input_tokens=(summary_result.get("input_tokens", 0) if isinstance(summary_result, dict) else 0),
                        summary_output_tokens=(summary_result.get("output_tokens", 0) if isinstance(summary_result, dict) else 0),
                        summary_thought_tokens=(summary_result.get("thought_tokens", 0) if isinstance(summary_result, dict) else 0)
                    )

                # Clean model name for filename
                safe_model_name = model_to_use.replace(".", "_").replace("-", "_").replace(":", "_")
                output_file = f"{os.path.splitext(file_path)[0]}_{safe_model_name}_refined.json"
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(refined_data, f, indent=2, ensure_ascii=False)
                logger.info(f"Refined file saved to: {output_file}")
            except Exception as e:
                logger.error(f"Failed to process {file_path}: {e}")
        return


    if settings.ENABLE_SOFER_PIPELINE:
        logger.info("Sofer pipeline ENABLED (ENABLE_SOFER_PIPELINE=true)")

    logger.info(f"Refinement Service: {args.max_workers} workers")
    while True:
        try:
            with ThreadPoolExecutor(max_workers=2) as cycle_pool:
                # Whisper refinement jobs (source: refinement queue)
                ref_future = cycle_pool.submit(
                    process_refinement_queue, refiner, summary_gen, api,
                    args.max_workers, args.shiur_api_count, args.with_audio,
                )
                # Sofer jobs (source: sofer endpoint) — run concurrently
                sofer_future = (
                    cycle_pool.submit(
                        process_sofer_queue, summary_gen, api,
                        args.max_workers, args.shiur_api_count,
                    )
                    if settings.ENABLE_SOFER_PIPELINE else None
                )

                processed       = ref_future.result()
                sofer_processed = sofer_future.result() if sofer_future else 0

            if processed == 0 and sofer_processed == 0:
                time.sleep(args.interval)
            else:
                time.sleep(5)
        except KeyboardInterrupt:
            break
        except Exception as e:
            logger.error(f"Loop error: {e}")
            time.sleep(args.interval)

if __name__ == "__main__":
    main()
