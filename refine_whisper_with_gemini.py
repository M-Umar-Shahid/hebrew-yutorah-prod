"""
refine_whisper_with_gemini.py
-----------------------------
Automated Whisper+Gemini refinement service (mirrors refine_word_level.py).

Per pending job:
  1. GET pending refinement queue
  2. Gemini audio transcription (reference, in-memory)
  3. GET /shiur/transcriptions/{shiurId} for Whisper words
  4. LLM refinement (Whisper corrected against Gemini)
  5. Generate summary / chapters / quiz / levelTag
  6. POST /shiur/transcription-refined-complete/{shiurId}

Usage:
    python refine_whisper_with_gemini.py
    python refine_whisper_with_gemini.py --max-workers 2 --shiur_api_count 10
"""

import datetime
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Union

import dotenv

dotenv.load_dotenv()

from rapidfuzz import fuzz

from core.config import settings
from manager.shiur_api_manager import ShiurAPI
from prompts.refinement_promts import WHISPER_GEMINI_REFINEMENT_PROMPT
from services.db_service import update_job_refinement_stats, update_job_summary_stats
from services.refinement_service import RefinementService, calculate_cost
from services.summary_service import GeminiSummaryGenerator
from gemini_transcription import build_vertex_client, get_shiur_info, _run_transcription
from utils.logger import get_logger

MAX_PARALLEL_JOBS = 3
REFINEMENT_CHUNK_SIZE = 2000

GEMINI_TRANSCRIPTION_MODEL = "gemini-3-flash-preview"
GEMINI_REFINEMENT_MODEL = "gemini-3-flash-preview"

logger = get_logger(__name__, "whisper_gemini_refinement_service.log")


def get_audio_duration(words: List[Dict]) -> float:
    if not words or not isinstance(words, list):
        return 0.0
    try:
        first, last = words[0], words[-1]
        if not isinstance(first, dict) or not isinstance(last, dict):
            return 0.0
        return max(0.0, float(last.get("end", 0)) - float(first.get("start", 0)))
    except (ValueError, TypeError, IndexError, AttributeError):
        return 0.0


def extract_words(data: dict) -> list:
    if isinstance(data, list):
        return data
    return (
        data.get("words")
        or data.get("word_timestamps")
        or data.get("transcription")
        or []
    )


def whisper_data_from_api_response(api_data: dict) -> dict:
    words = api_data.get("transcription")
    if isinstance(words, str):
        try:
            words = json.loads(words)
        except json.JSONDecodeError:
            words = []
    if not isinstance(words, list):
        words = []
    return {
        "shiur_id": api_data.get("shiurId") or api_data.get("id"),
        "transcription_source": api_data.get("transcriptionSource"),
        "words": words,
    }



class WhisperGeminiRefiner:
    """Refine API Whisper words using Gemini reference transcript."""

    def __init__(
        self,
        api_key: str,
        max_workers: int = 4,
        vertex_project_id: Optional[str] = None,
        vertex_credentials_path: Optional[str] = None,
        vertex_location: str = "global",
    ):
        if not api_key and not vertex_project_id:
            raise ValueError("Either Gemini API key or Vertex AI project ID is required")
        self.max_workers = max_workers
        self.client = RefinementService(
            api_key=api_key,
            vertex_project_id=vertex_project_id,
            vertex_credentials_path=vertex_credentials_path,
            vertex_location=vertex_location,
        )
        self.metrics_log_file = (
            "refinements/whisper_gemini_refinement_performance.csv"
        )
        self._initialize_metrics_log()

    def _initialize_metrics_log(self) -> None:
        os.makedirs(os.path.dirname(self.metrics_log_file), exist_ok=True)
        if not os.path.exists(self.metrics_log_file):
            with open(self.metrics_log_file, "w", encoding="utf-8") as f:
                f.write(
                    "Timestamp,ShiurID,Model,Words_Count,Refinement_Input_Tokens,"
                    "Refinement_Output_Tokens,Refinement_Thought_Tokens,Refinement_Total_Tokens,"
                    "Gemini_Transcribe_Input_Tokens,Gemini_Transcribe_Output_Tokens,"
                    "Summary_Input_Tokens,Summary_Output_Tokens,Summary_Thought_Tokens,"
                    "Refinement_Cost_USD,Gemini_Transcribe_Cost_USD,Summary_Cost_USD,"
                    "Total_Shiur_Cost_USD,Audio_Duration_Sec,Processing_Time_Sec,Success\n"
                )

    def _calculate_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        model: str,
        thought_tokens: int = 0,
    ) -> float:
        return calculate_cost(input_tokens, output_tokens, model, thought_tokens)

    def _log_metrics(
        self,
        shiur_id: str,
        model: str,
        word_count: int,
        refinement: dict,
        gemini_transcribe: dict,
        summary: Optional[dict],
        start_time: str,
        end_time: str,
        success: bool,
        duration_sec: float = 0.0,
    ) -> None:
        timestamp = datetime.datetime.now().isoformat()
        ref_cost = refinement.get("cost", 0.0)
        gem_cost = gemini_transcribe.get("cost", {}).get("total", 0.0)
        summary_cost = 0.0
        s_in = s_out = s_thought = 0
        if summary:
            summary_cost = self._calculate_cost(
                summary.get("input_tokens", 0),
                summary.get("output_tokens", 0),
                settings.SUMMARY_MODEL,
                summary.get("thought_tokens", 0),
            )
            s_in = summary.get("input_tokens", 0)
            s_out = summary.get("output_tokens", 0)
            s_thought = summary.get("thought_tokens", 0)

        dt_start = datetime.datetime.fromisoformat(start_time)
        dt_end = datetime.datetime.fromisoformat(end_time)
        processing_time_sec = (dt_end - dt_start).total_seconds()
        g_usage = gemini_transcribe.get("usage", {})

        with open(self.metrics_log_file, "a", encoding="utf-8") as f:
            f.write(
                f"{timestamp},{shiur_id},{model},{word_count},"
                f"{refinement.get('input_tokens', 0)},{refinement.get('output_tokens', 0)},"
                f"{refinement.get('thought_tokens', 0)},"
                f"{refinement.get('input_tokens', 0) + refinement.get('output_tokens', 0) + refinement.get('thought_tokens', 0)},"
                f"{g_usage.get('input_tokens', 0)},{g_usage.get('output_tokens', 0)},"
                f"{s_in},{s_out},{s_thought},"
                f"{ref_cost:.6f},{gem_cost:.6f},{summary_cost:.6f},"
                f"{ref_cost + gem_cost + summary_cost:.6f},"
                f"{duration_sec:.2f},{processing_time_sec:.2f},{success}\n"
            )

    @staticmethod
    def _build_gemini_segments(gemini_data: dict) -> list:
        transcript = gemini_data.get("transcript", "")
        if not transcript:
            return []
        if isinstance(transcript, list):
            return [{"text": seg["text"]} for seg in transcript if seg.get("text")]
        paragraphs = [p.strip() for p in transcript.split("\n\n") if p.strip()]
        if not paragraphs:
            paragraphs = [ln.strip() for ln in transcript.splitlines() if ln.strip()]
        return [{"text": p} for p in paragraphs]

    @staticmethod
    def _gemini_reference_for_chunk(
        gemini_segs: list, chunk_words: list, min_seg_idx: int = 0, anchor_words: int = 25
    ) -> tuple:
        """Find Gemini segments matching this chunk.

        Returns:
            (reference_text, start_idx, end_idx) - text and segment range used
            This ensures proper tracking for non-overlapping sequential processing.
        """
        n = len(gemini_segs)
        if n == 0:
            return "", 0, 0
        if n == 1:
            return gemini_segs[0]["text"], 0, 0

        sample = min(anchor_words, len(chunk_words))
        first_q = " ".join(
            w["word"] for w in chunk_words[:sample] if w.get("word") is not None
        ).lower()
        last_q = " ".join(
            w["word"] for w in chunk_words[-sample:] if w.get("word") is not None
        ).lower()

        def best_idx(query: str, min_idx: int = 0) -> int:
            scores = [fuzz.token_set_ratio(query, s["text"].lower()) for s in gemini_segs]
            # Find best match that's >= min_idx to avoid overlapping chunks
            valid_scores = [(i, scores[i]) for i in range(min_idx, len(scores))]
            if not valid_scores:
                return min_idx
            return max(valid_scores, key=lambda x: x[1])[0]

        start = max(min_seg_idx, best_idx(first_q, min_seg_idx))
        end = max(best_idx(last_q, start), start)

        # Ensure we don't go out of bounds
        end = min(end + 1, n)

        reference = "\n".join(s["text"] for s in gemini_segs[start:end])
        return reference, start, end

    def _refine_chunk(
        self, chunk: List[Dict], gemini_reference: str, model: str
    ) -> Dict:
        if not chunk:
            return {
                "words": [],
                "input_tokens": 0,
                "output_tokens": 0,
                "thought_tokens": 0,
                "corrections": 0,
            }

        word_list = "\n".join(f"{i}: {w.get('word') or ''}" for i, w in enumerate(chunk))
        prompt = f"""{WHISPER_GEMINI_REFINEMENT_PROMPT}

GEMINI REFERENCE:
{gemini_reference}

Total words in this block: {len(chunk)}. Indices 0 to {len(chunk) - 1}.

WHISPER WORD-LIST:
{word_list}
"""
        result = self.client.generate(
            prompt, model, max_tokens=65536, temperature=0.1, thinking_budget=0
        )
        text = result["text"]
        if "```" in text:
            text = re.sub(r"```(?:\w+)?\n(.*?)\n```", r"\1", text, flags=re.DOTALL)

        corrections: Dict[int, str] = {}
        for line in text.splitlines():
            m = re.match(r"^(\d+):?\s*(.*)", line.strip())
            if m:
                idx = int(m.group(1))
                val = m.group(2).strip()
                if idx < len(chunk):
                    corrections[idx] = val

        patched = []
        for i, orig in enumerate(chunk):
            if i not in corrections:
                patched.append({
                    "word": orig["word"],
                    "start": orig["start"],
                    "end": orig["end"],
                    "probability": orig.get("probability", 0),
                })
                continue
            val = corrections[i]
            if not val or val == "[DELETE]":
                continue
            parts = val.split()
            if len(parts) > 1:
                duration = orig["end"] - orig["start"]
                part_dur = duration / len(parts)
                for j, part in enumerate(parts):
                    patched.append({
                        "word": part,
                        "start": round(orig["start"] + j * part_dur, 3),
                        "end": round(orig["start"] + (j + 1) * part_dur, 3),
                        "probability": orig.get("probability", 0),
                    })
            else:
                patched.append({
                    "word": val,
                    "start": orig["start"],
                    "end": orig["end"],
                    "probability": orig.get("probability", 0),
                })

        logger.info(
            f"Chunk refined: {len(corrections)} corrections in {len(chunk)} words"
        )
        return {
            "words": patched,
            "corrections": len(corrections),
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "thought_tokens": result["thought_tokens"],
        }

    def refine_shiur_data(
        self,
        gemini_data: dict,
        whisper_data: dict,
        shiur_id: str,
        model: str,
    ) -> Dict[str, Any]:
        words = extract_words(whisper_data)
        gemini_segs = self._build_gemini_segments(gemini_data)
        if not words:
            return {
                "words": [],
                "input_tokens": 0,
                "output_tokens": 0,
                "thought_tokens": 0,
                "corrections": 0,
                "total_chunks": 0,
                "cost": 0.0,
                "word_count": 0,
            }

        chunks = [
            words[i : i + REFINEMENT_CHUNK_SIZE]
            for i in range(0, len(words), REFINEMENT_CHUNK_SIZE)
        ]
        logger.info(
            f"Shiur {shiur_id}: Refining {len(words)} words in {len(chunks)} chunks "
            f"using {model}"
        )

        # Pre-assign Gemini segments sequentially to avoid overlapping chunks
        chunk_refs = []
        last_seg_end = 0
        for chunk in chunks:
            reference, seg_start, seg_end = self._gemini_reference_for_chunk(
                gemini_segs, chunk, min_seg_idx=last_seg_end
            )
            chunk_refs.append(reference)
            last_seg_end = seg_end

        results = [None] * len(chunks)
        total_input = total_output = total_thought = total_corrections = 0

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_map = {}
            for idx, (chunk, reference) in enumerate(zip(chunks, chunk_refs)):
                future_map[
                    executor.submit(self._refine_chunk, chunk, reference, model)
                ] = idx

            for future in as_completed(future_map):
                idx = future_map[future]
                res = future.result()
                results[idx] = res
                total_input += res["input_tokens"]
                total_output += res["output_tokens"]
                total_thought += res["thought_tokens"]
                total_corrections += res["corrections"]

        final_words = []
        for res in results:
            if res:
                final_words.extend(res["words"])

        cost = self._calculate_cost(total_input, total_output, model, total_thought)
        return {
            "words": final_words,
            "input_tokens": total_input,
            "output_tokens": total_output,
            "thought_tokens": total_thought,
            "corrections": total_corrections,
            "total_chunks": len(chunks),
            "cost": cost,
            "word_count": len(final_words),
        }


def shiur_id_from_job(job: Dict) -> Optional[int]:
    raw = job.get("id") or job.get("shiurId")
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def is_word_level_pending_job(job: Dict) -> bool:
    trans = job.get("transcription")
    if isinstance(trans, str):
        try:
            trans = json.loads(trans)
        except json.JSONDecodeError:
            return False
    return (
        isinstance(trans, list)
        and any(isinstance(item, dict) and "word" in item for item in trans)
    )


def fetch_pending_refinement_jobs(api: ShiurAPI, fetch_count: int) -> List[Dict]:
    new_count = int(fetch_count * settings.NEW_SHIURIM_PERCENTAGE)
    old_count = max(0, fetch_count - new_count)
    new_jobs = (
        api.get_pending_refinement(count=new_count, dateFilter=1) if new_count else []
    )
    old_jobs = (
        api.get_pending_refinement(count=old_count, dateFilter=2) if old_count else []
    )
    return new_jobs + old_jobs


def process_single_whisper_gemini_job(
    job: Dict,
    refiner: WhisperGeminiRefiner,
    summary_gen: GeminiSummaryGenerator,
    api: ShiurAPI,
) -> bool:
    shiur_id = job.get("id") or job.get("shiurId")

    if not shiur_id:
        logger.warning("Job missing shiur ID, skipping")
        return False

    model = settings.NEW_SHIUR_GEMINI_MODEL
    start_time_ts = datetime.datetime.now().isoformat()

    shiur_details = {}
    try:
        shiur_details = api.get_shiur_details(shiur_id)
        logger.info(
            f"Shiur {shiur_id}: title='{shiur_details.get('shiur_title', '')}'"
        )
    except Exception as e:
        logger.warning(f"Could not fetch details for {shiur_id}: {e}")

    logger.info(f"Starting Whisper+Gemini refinement for Shiur {shiur_id} using {model}")

    try:
        api_data = api.get_shiur_transcription(shiur_id)
        whisper_data = whisper_data_from_api_response(api_data)
        words = extract_words(whisper_data)
        if not words:
            raise ValueError("API returned no word-level transcription")

        logger.info(
            f"Shiur {shiur_id}: Whisper from API ({len(words)} words, "
            f"source={whisper_data.get('transcription_source')})"
        )

        vertex_client = build_vertex_client()
        logger.info(f"Shiur {shiur_id}: Gemini audio transcription ({model}) …")
        details = get_shiur_info(int(shiur_id))
        gemini_data, _, _ = _run_transcription(
            vertex_client,
            int(shiur_id),
            details,
            save_to_disk=False,
        )

        if not gemini_data.get("transcript"):
            logger.warning(
                f"Shiur {shiur_id}: Gemini returned empty transcript — skipping, will retry on next fetch"
            )
            return False

        duration_sec = get_audio_duration(words)
        result = refiner.refine_shiur_data(
            gemini_data, whisper_data, str(shiur_id), model
        )

        ref_cost = refiner._calculate_cost(
            result["input_tokens"],
            result["output_tokens"],
            model,
            thought_tokens=0,
        )
        ref_cost_with_thought = refiner._calculate_cost(
            result["input_tokens"],
            result["output_tokens"],
            model,
            thought_tokens=result["thought_tokens"],
        )
        ref_total_tokens = (
            result["input_tokens"]
            + result["output_tokens"]
            + result["thought_tokens"]
        )

        logger.info(f"Shiur {shiur_id}: generating summary/chapters/quiz")
        summary_result = summary_gen.generate(
            result["words"], str(shiur_id), shiur_details=shiur_details
        )

        summary_text = ""
        chapters_data = []
        quiz_data = None
        level_tag = None
        summary_cost = 0.0
        summary_cost_with_thought = 0.0
        summary_total_tokens = 0

        if summary_result and isinstance(summary_result, dict) and "data" in summary_result:
            summary_text = summary_result["data"].get("summary", "")
            chapters_data = summary_result["data"].get("chapters", [])
            quiz_data = summary_result["data"].get("quiz")
            level_tag = summary_result["data"].get("level_tag")

            summary_cost = refiner._calculate_cost(
                summary_result["input_tokens"],
                summary_result["output_tokens"],
                summary_gen.model,
                thought_tokens=0,
            )
            summary_cost_with_thought = refiner._calculate_cost(
                summary_result["input_tokens"],
                summary_result["output_tokens"],
                summary_gen.model,
                thought_tokens=summary_result.get("thought_tokens", 0),
            )
            summary_total_tokens = (
                summary_result["input_tokens"]
                + summary_result["output_tokens"]
                + summary_result.get("thought_tokens", 0)
            )
        else:
            logger.warning(
                f"Shiur {shiur_id}: summary generation failed, submitting without summary"
            )

        logger.info(f"Shiur {shiur_id}: submitting to API")
        api.submit_refined_transcription(
            shiur_id=shiur_id,
            transcription=result["words"],
            refined_by=model,
            summary=summary_text,
            chapters=chapters_data,
            quiz=quiz_data,
            level_tag=level_tag,
        )
        
        # Update DB only after successful API submit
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
            total_chunks=result["total_chunks"],
        )
        if summary_result and isinstance(summary_result, dict) and "data" in summary_result:
            update_job_summary_stats(
                shiur_id,
                input_tokens=summary_result["input_tokens"],
                output_tokens=summary_result["output_tokens"],
                thought_tokens=summary_result.get("thought_tokens", 0),
                total_tokens=summary_total_tokens,
                cost=summary_cost,
                cost_with_thought=summary_cost_with_thought,
                model=summary_gen.model,
            )

        refiner._log_metrics(
            str(shiur_id),
            model,
            result["word_count"],
            result,
            gemini_data,
            summary_result if isinstance(summary_result, dict) else None,
            start_time_ts,
            datetime.datetime.now().isoformat(),
            True,
            duration_sec=duration_sec,
        )
        logger.info(
            f"Shiur {shiur_id}: done — {result['word_count']} words, "
            f"{result['corrections']} corrections"
        )
        return True

    except Exception as e:
        logger.exception(f"Error processing Shiur {shiur_id}: {e}")
        update_job_refinement_stats(
            shiur_id,
            status="error",
            error=str(e),
            model=model,
        )
        try:
            refiner._log_metrics(
                str(shiur_id),
                model,
                0,
                {"cost": 0, "input_tokens": 0, "output_tokens": 0, "thought_tokens": 0},
                {"cost": {"total": 0}, "usage": {}},
                None,
                start_time_ts,
                datetime.datetime.now().isoformat(),
                False,
            )
        except Exception:
            pass
        return False


def process_refinement_queue(
    refiner: WhisperGeminiRefiner,
    summary_gen: GeminiSummaryGenerator,
    api: ShiurAPI,
    parallel_jobs: int = 1,
    fetch_count: int = 50,
) -> int:
    try:
        logger.info("Fetching pending word-level refinements from API …")
        pending = fetch_pending_refinement_jobs(api, fetch_count)
        if not pending:
            return 0

        word_level_jobs = [j for j in pending if is_word_level_pending_job(j)]
        if not word_level_jobs:
            logger.info(
                f"Fetched {len(pending)} job(s); none have word-level transcription"
            )
            return 0

        logger.info(f"Processing {len(word_level_jobs)} job(s) with {parallel_jobs} workers")
        processed_count = 0
        with ThreadPoolExecutor(max_workers=parallel_jobs) as executor:
            futures = [
                executor.submit(
                    process_single_whisper_gemini_job,
                    job,
                    refiner,
                    summary_gen,
                    api,
                )
                for job in word_level_jobs
            ]
            for future in as_completed(futures):
                if future.result():
                    processed_count += 1

        logger.info(f"Batch complete: {processed_count}/{len(word_level_jobs)} succeeded")
        return processed_count
    except Exception as e:
        logger.error(f"Error in refinement queue: {e}")
        return 0


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Whisper+Gemini refinement service (API queue)"
    )
    parser.add_argument("--max-workers", type=int, default=MAX_PARALLEL_JOBS)
    parser.add_argument("--shiur_api_count", type=int, default=50)
    parser.add_argument("--interval", type=int, default=settings.CHECK_INTERVAL_SECONDS)
    parser.add_argument("--shiur-id", type=int, help="Process a single shiur by ID")
    parser.add_argument("--shiur-ids", type=int, nargs="+", metavar="ID",
                        help="Process a list of shiur IDs (space-separated)")
    args = parser.parse_args()

    api_key = settings.GEMINI_API_KEY
    if not api_key and not settings.VERTEX_AI_PROJECT_ID:
        logger.error("GEMINI_API_KEY or VERTEX_AI_PROJECT_ID required")
        return

    refiner = WhisperGeminiRefiner(
        api_key,
        max_workers=args.max_workers,
        vertex_project_id=settings.VERTEX_AI_PROJECT_ID,
        vertex_credentials_path=settings.VERTEX_AI_CREDENTIALS_PATH,
        vertex_location=getattr(settings, "VERTEX_AI_LOCATION", "global"),
    )
    summary_gen = GeminiSummaryGenerator(
        api_key,
        vertex_project_id=settings.VERTEX_AI_PROJECT_ID,
        vertex_credentials_path=settings.VERTEX_AI_CREDENTIALS_PATH,
    )
    api = ShiurAPI()

    # --- Direct shiur ID mode ---
    target_ids = []
    if args.shiur_id:
        target_ids = [args.shiur_id]
    elif args.shiur_ids:
        target_ids = args.shiur_ids

    if target_ids:
        logger.info(f"Direct mode: processing {len(target_ids)} shiur(s): {target_ids}")
        for shiur_id in target_ids:
            job = {"id": shiur_id}
            process_single_whisper_gemini_job(job, refiner, summary_gen, api)
        return

    # --- Queue polling mode ---
    logger.info(
        f"Whisper+Gemini refinement service: {args.max_workers} workers, "
        f"fetch_count={args.shiur_api_count}"
    )

    while True:
        try:
            processed = process_refinement_queue(
                refiner,
                summary_gen,
                api,
                parallel_jobs=args.max_workers,
                fetch_count=args.shiur_api_count,
            )
            if processed == 0:
                time.sleep(args.interval)
            else:
                time.sleep(5)
        except KeyboardInterrupt:
            logger.info("Stopped by user")
            break
        except Exception as e:
            logger.error(f"Loop error: {e}")
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
