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
from typing import Dict, Any, Optional, List, Union
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from utils.logger import get_logger
from manager.shiur_api_manager import ShiurAPI
from core.config import settings

dotenv.load_dotenv()

CHUNK_SIZE = 2000
MAX_PARALLEL_JOBS = 3

# Gemini pricing
GEMINI_INPUT_COST_PER_MILLION = 1.25
GEMINI_OUTPUT_COST_PER_MILLION = 10

REFINEMENT_PROMPT = """
Assume the role of a best-in-field transcriptionist and linguist, specializing in Hebrew, Yiddish and English.
The audio is of a Rabbi, a world expert and leader in Torah. He speaks in the Ashkenazi dialect.

YOUR TASK: Identify and correct ONLY the word segments that are wrong based on the context.
You will receive a list of numbered segments (e.g., '0: word').

CORRECTION CRITERIA:
1. Replace English or phonetic approximations for Hebrew/Yiddish words with the CORRECT Hebrew characters (with best-guess nekudot).
2. Correct spelling and grammar errors in English.
3. If a word is already correct, do NOT include it in your output.

OUTPUT FORMAT:
Return ONLY the indices and the corrected versions for the segments you changed. 
Format: 'INDEX: CORRECTED_WORD' (one per line).
Example output:
42: מָקוֹם
105: transcribing
500: תּוֹסָפוֹת

CRITICAL: 
- Return ONLY the segments that need correction. 
- If no correction is needed for a segment, stay silent about it.
- NEVER add comments, headers, or markdown blocks.
- Maximum accuracy for Torah, Talmud, and Halakha is required.
"""

logger = get_logger(__name__, "word_level_refinement_service.log")

class GeminiWordRefiner:
    def __init__(self, api_key: str, max_workers: int = 4):
        if not api_key:
            raise ValueError("Gemini API key is required")
        self.api_key = api_key
        self.max_workers = max_workers
        self.base_url = "https://generativelanguage.googleapis.com/v1beta/models"
        self.headers = {"Content-Type": "application/json"}
        self.metrics_log_file = "word_refinement_performance.log"
        self._initialize_metrics_log()

    def _initialize_metrics_log(self):
        """Initialize the metrics log file with headers"""
        if not os.path.exists(self.metrics_log_file):
            with open(self.metrics_log_file, 'w', encoding='utf-8') as f:
                f.write("Timestamp,ShiurID,Model,Words_Count,Input_Tokens,Output_Tokens,Total_Cost_USD,Start_Time,End_Time,Success\n")

    def _calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate total cost based on Gemini pricing"""
        input_cost = (input_tokens / 1_000_000) * GEMINI_INPUT_COST_PER_MILLION
        output_cost = (output_tokens / 1_000_000) * GEMINI_OUTPUT_COST_PER_MILLION
        return input_cost + output_cost

    def _log_metrics(self, shiur_id: str, model: str, word_count: int, input_tokens: int, output_tokens: int, start_time: str, end_time: str, success: bool):
        """Log refinement metrics"""
        timestamp = datetime.datetime.now().isoformat()
        total_cost = self._calculate_cost(input_tokens, output_tokens)
        with open(self.metrics_log_file, 'a', encoding='utf-8') as f:
            f.write(f"{timestamp},{shiur_id},{model},{word_count},{input_tokens},{output_tokens},{total_cost:.6f},{start_time},{end_time},{success}\n")

    def _call_gemini_api(self, prompt: str, model: str, max_tokens: int = 65536) -> Dict[str, Any]:
        """Call Gemini API with exponential timeout growth and full retry logic."""
        url = f"{self.base_url}/{model}:generateContent?key={self.api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": 0.1
            }
        }

        max_retries = int(os.getenv("MAX_RETRIES", 5))
        base_timeout = int(os.getenv("BASE_TIMEOUT", 500))
        retriable_status_codes = [429, 502, 503, 504]
        retriable_status_names = {
            429: "Too Many Requests",
            502: "Bad Gateway",
            503: "Service Unavailable",
            504: "Gateway Timeout"
        }

        for attempt in range(max_retries):
            current_timeout = base_timeout * (2 ** attempt)
            try:
                logger.trace(f"Calling Gemini API ({model}, attempt {attempt+1}/{max_retries}, timeout: {current_timeout}s)")
                response = requests.post(url, headers=self.headers, json=payload, timeout=current_timeout)
                logger.trace(f"API response status code: {response.status_code}")

                # Handle retriable HTTP errors with exponential backoff
                if response.status_code in retriable_status_codes:
                    wait_time = (2 ** attempt) * 2
                    status_name = retriable_status_names.get(response.status_code, f"HTTP {response.status_code}")
                    if attempt < max_retries - 1:
                        logger.warning(f"Received {status_name} ({response.status_code}). Retrying in {wait_time}s... (attempt {attempt+1}/{max_retries})")
                        time.sleep(wait_time)
                        continue
                    else:
                        error_msg = f"{status_name} ({response.status_code}) after {max_retries} attempts"
                        try:
                            error_detail = response.json()
                            if 'error' in error_detail:
                                error_msg = f"{error_msg}: {error_detail['error']}"
                        except Exception:
                            error_msg = f"{error_msg}: {response.text[:200]}"
                        logger.error(error_msg)
                        raise RuntimeError(error_msg)

                response.raise_for_status()
                api_response = response.json()

                if 'candidates' not in api_response or not api_response['candidates']:
                    raise ValueError("No candidates returned by Gemini")

                candidate = api_response['candidates'][0]
                finish_reason = candidate.get('finishReason', 'UNKNOWN')

                if 'content' not in candidate or 'parts' not in candidate['content']:
                    raise ValueError(f"Gemini response failed: {finish_reason}")

                text = candidate['content']['parts'][0]['text']
                usage = api_response.get('usageMetadata', {})

                return {
                    "text": text.strip(),
                    "input_tokens": usage.get('promptTokenCount', 0),
                    "output_tokens": usage.get('candidatesTokenCount', 0),
                    "finish_reason": finish_reason
                }

            except ValueError as e:
                wait_time = (2 ** attempt) * 2
                logger.warning(f"Logical API failure on attempt {attempt+1}/{max_retries}: {e}")
                if attempt < max_retries - 1:
                    logger.warning(f"Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                logger.error("Max retries reached for logical failure")
                raise

            except requests.exceptions.Timeout:
                logger.warning(f"Request timeout on attempt {attempt+1}/{max_retries} (timeout: {current_timeout}s)")
                if attempt == max_retries - 1:
                    logger.error(f"All {max_retries} attempts failed due to timeout")
                    raise
                continue

            except requests.exceptions.RequestException as e:
                logger.error(f"API request failed: {e}")
                raise

        raise RuntimeError(f"Gemini API call failed after {max_retries} attempts.")

    def refine_chunk(self, chunk_data: List[Dict], model: str, depth: int = 0) -> Dict[str, Any]:
        """Refines a chunk of words"""
        if not chunk_data:
            return {"words": [], "input_tokens": 0, "output_tokens": 0}

        # Build numbered input: "0: word0\n1: word1..."
        input_list = "\n".join([f"{i}: {w['word']}" for i, w in enumerate(chunk_data)])
        
        prompt = f"""
{REFINEMENT_PROMPT}

Total words in this block: {len(chunk_data)}. Indices 0 to {len(chunk_data)-1}.

DATA TO REFINE:
{input_list}
"""
        try:
            result = self._call_gemini_api(prompt, model)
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
                "output_tokens": result["output_tokens"]
            }

        except Exception as e:
            logger.error(f"Refinement error: {e}")
            raise

    def refine_shiur_data(self, words: List[Dict[str, Any]], shiur_id: str, model: str) -> Dict[str, Any]:
        """Process complete shiur data (list of words)"""
        if not words:
            return {"data": {"words": []}, "input_tokens": 0, "output_tokens": 0, "word_count": 0}

        total_words = len(words)
        chunks = [words[i:i + CHUNK_SIZE] for i in range(0, total_words, CHUNK_SIZE)]
        logger.info(f"Shiur {shiur_id}: Refining {total_words} words in {len(chunks)} chunks using {model}")

        refined_all_chunks = [None] * len(chunks)
        total_input_tokens = 0
        total_output_tokens = 0
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_index = {executor.submit(self.refine_chunk, chunks[i], model): i for i in range(len(chunks))}
            
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    res = future.result()
                    refined_all_chunks[index] = res["words"]
                    total_input_tokens += res["input_tokens"]
                    total_output_tokens += res["output_tokens"]
                    logger.info(f"Shiur {shiur_id}: Progress {((sum(1 for c in refined_all_chunks if c is not None)/len(chunks)*100)):.1f}%")
                except Exception as e:
                    logger.error(f"Shiur {shiur_id}: Chunk {index} failed: {e}")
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
            "word_count": total_words
        }

def process_single_refinement_job(job: Dict, refiner: GeminiWordRefiner, api: ShiurAPI):
    """Process a single refinement job from start to finish"""
    shiur_id = job.get('id') or job.get('shiurId')
    json_data = job.get('transcription')
    is_new = job.get('isNew', False)

    if not shiur_id or json_data is None:
        logger.warning(f"Job is missing ID or transcription data, skipping")
        return False
    
    model = os.getenv("NEW_SHIUR_MODEL", "gemini-2.0-flash")
    if not is_new:
        model = os.getenv("OLD_SHIUR_MODEL", "gemini-1.5-pro")
        
    logger.info(f"Starting word-level refinement for Shiur {shiur_id} using {model}")
    start_time_ts = datetime.datetime.now().isoformat()
    
    try:
        if isinstance(json_data, str):
            json_data = json.loads(json_data)

        # Refine!
        result = refiner.refine_shiur_data(json_data, str(shiur_id), model)
        refined_data = result["data"]
        
        # Save local backup
        output_file = f"refinements/refined_{shiur_id}.json"
        os.makedirs("output", exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(refined_data, f, ensure_ascii=False, indent=2)

        # Sync back to API
        try:
            logger.info(f"Syncing refined transcription for Shiur {shiur_id} back to API")
            api.submit_refined_transcription(
                shiur_id=shiur_id,
                transcription=refined_data["words"],
                transcribed_by=f"{model}",
            )
        except Exception as api_err:
            logger.error(f"Failed to sync Shiur {shiur_id}: {api_err}")
            
        # Log metrics
        refiner._log_metrics(
            str(shiur_id), model, result["word_count"], 
            result["input_tokens"], result["output_tokens"],
            start_time_ts, datetime.datetime.now().isoformat(), True
        )
        return True
        
    except Exception as e:
        logger.error(f"Error processing Shiur {shiur_id}: {str(e)}")
        refiner._log_metrics(str(shiur_id), model, 0, 0, 0, start_time_ts, datetime.datetime.now().isoformat(), False)
        return False

def process_refinement_queue(refiner: GeminiWordRefiner, api: ShiurAPI, parallel_jobs: int = 1, fetch_count: int = 100):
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
            futures = [executor.submit(process_single_refinement_job, job, refiner, api) for job in word_level_jobs]
            for future in as_completed(futures):
                if future.result(): processed_count += 1
                    
        return processed_count
    except Exception as e:
        logger.error(f"Error in queue: {e}")
        return 0

def main():
    parser = argparse.ArgumentParser(description="Refine word-level transcriptions")
    parser.add_argument("--max-workers", type=int, default=MAX_PARALLEL_JOBS)
    parser.add_argument("--shiur_api_count", type=int, default=50)
    parser.add_argument("--interval", type=int, default=settings.CHECK_INTERVAL_SECONDS)
    parser.add_argument("--local", help="Process a single local file")

    args = parser.parse_args()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        logger.error("GEMINI_API_KEY not found")
        return

    refiner = GeminiWordRefiner(api_key, max_workers=args.max_workers)
    api = ShiurAPI()

    if args.local:
        with open(args.local, 'r', encoding='utf-8') as f:
            data = json.load(f)
        result = refiner.refine_shiur_data(data, "local", os.getenv("NEW_SHIUR_MODEL", "gemini-2.0-flash"))
        output_file = f"{os.path.splitext(args.local)[0]}_refined.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result["data"], f, indent=2, ensure_ascii=False)
        return

    logger.info(f"Refinement Service: {args.max_workers} workers, chunk size {CHUNK_SIZE}")
    while True:
        try:
            processed = process_refinement_queue(refiner, api, parallel_jobs=args.max_workers, fetch_count=args.shiur_api_count)
            if processed == 0:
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
