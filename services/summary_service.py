import bisect
import dotenv
from typing import Dict, List, Any, Optional
from rapidfuzz import fuzz
import re
from utils.logger import get_logger
from core.config import settings
from services.refinement_service import RefinementService
from prompts.refinement_promts import (
    SUMMARY_PROMPT,
    SUMMARY_ONLY_PROMPT,
    STRICT_JSON_PROMPT,
    LONG_SHIUR_SUMMARY_PROMPT,
    LONG_SHIUR_CHAPTERS_PROMPT
)
dotenv.load_dotenv()

logger = get_logger(__name__, "word_level_refinement_service.log")

MIN_CHAPTER_DURATION_SECONDS = 300
SPLIT_CALL_THRESHOLD_SECONDS = 8000

class GeminiSummaryGenerator:
    """Generates shiur summaries and chapters via Vertex AI or the Gemini REST API."""

    def __init__(
        self,
        api_key: str = "",
        vertex_project_id: Optional[str] = None,
        vertex_credentials_path: Optional[str] = None,
    ):
        self.model = settings.SUMMARY_MODEL
        self.client = RefinementService(
            api_key=api_key,
            vertex_project_id=vertex_project_id,
            vertex_credentials_path=vertex_credentials_path,
        )

    def _extract_text(self, words: List[Dict[str, Any]]) -> str:
        """Flatten word-level transcription data to plain text."""
        if not words:
            return ""
        
        parts = []
        for item in words:
            if isinstance(item, dict):
                text = item.get("word") or item.get("text") or ""
                if text:
                    parts.append(text.strip())
        return " ".join(parts)

    def _get_duration(self, words: List[Dict[str, Any]]) -> float:
        """Return total duration in seconds from the word list."""
        if not words:
            return 0.0
        try:
            return float(words[-1].get("end", words[-1].get("start", 0)))
        except (ValueError, TypeError):
            return 0.0

    def _call_gemini(self, prompt: str, max_tokens: int = 65536) -> Optional[Dict[str, Any]]:
        """Call the model (Vertex or REST) and return a parsed-JSON result dict.
        
        Returns either:
        - ``{"data": ..., "text": ..., "input_tokens": ..., ...}``  on success
        - ``{"_parse_failed": True, "text": ..., ...}``             on JSON parse failure
        - ``None``                                                   on hard failure
        """
        try:
            return self.client.generate(
                prompt,
                model=self.model,
                max_tokens=max_tokens,
                temperature=0.2,
                json_mode=False,
            )
        except Exception as e:
            logger.error(f"Summary: model call failed – {e}")
            return None

    def _resolve_chapters_timestamps(self, summary_data: Dict[str, Any], words: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Match each chapter's 'starting_sentence' back to the word-level transcription to
        determine the exact beginning/end of that chapter using fuzzy matching.

        Args:
            summary_data: The LLM-parsed dict containing a "chapters" list.
            words:        The original word-level list with "word", "start", "end" keys.

        Returns:
            summary_data with each chapter dict enriched with "start", "start_seconds", "end", and "end_seconds".
        """
        if not summary_data or "chapters" not in summary_data or not words:
            return summary_data

        def _normalize(text: str) -> str:
            """Strip punctuation, Hebrew Nikud, lowercase, collapse whitespace."""
            if not text:
                return ""
            # Strip Hebrew Nikud/Taamim if any (vowels/accents: \u0591-\u05C7)
            text = re.sub(r'[\u0591-\u05C7]', '', text)
            # To lowercase
            text = text.lower()
            # Replace non-alphanumeric (including Hebrew) with space, but keep letters/numbers
            text = re.sub(r'[^\w\s]', ' ', text)
            # Normalize whitespace
            return re.sub(r'\s+', ' ', text).strip()

        # ── Step 1: Build searchable text index ──────────────────────────────────────
        normalized_words = []
        positions = []  # List of (char_offset_in_full_text, original_word_index)
        current_offset = 0

        for i, w in enumerate(words):
            word_text = w.get("word") or w.get("text") or ""
            if word_text:
                clean_word = _normalize(word_text)
                if clean_word:
                    normalized_words.append(clean_word)
                    positions.append((current_offset, i))
                    current_offset += len(clean_word) + 1  # +1 for the space

        if not normalized_words:
            return summary_data

        full_text_norm = " ".join(normalized_words)
        chapters = summary_data["chapters"]

        # ── Step 2: Resolve starting word indices ────────────────────────────────────
        for chapter in chapters:
            sent = chapter.get("starting_sentence", "").strip()
            chapter["_word_idx"] = None # Temporary internal field
            if not sent:
                continue

            clean_sent = _normalize(sent)
            if not clean_sent:
                continue

            found_pos = -1
            # 1. Exact match
            found_pos = full_text_norm.find(clean_sent)
            
            # 2. Fuzzy alignment
            if found_pos == -1:
                alignment = fuzz.partial_ratio_alignment(clean_sent, full_text_norm)
                if alignment and alignment.score >= 80:
                    found_pos = alignment.dest_start
                
                # 3. Prefix fuzzy match
                if found_pos == -1:
                    first_words = clean_sent.split()[:5]
                    if len(first_words) >= 2:
                        prefix = " ".join(first_words)
                        alignment = fuzz.partial_ratio_alignment(prefix, full_text_norm)
                        if alignment and alignment.score >= 90:
                            found_pos = alignment.dest_start

            if found_pos != -1:
                idx_pos = bisect.bisect_right(positions, (found_pos, float('inf'))) - 1
                chapter["_word_idx"] = positions[idx_pos][1] if idx_pos >= 0 else 0

        # ── Step 2.5: Enforce chronological monotonicity ─────────────────────────────
        # If a later chapter matches an earlier word than a previous chapter, something is wrong.
        # We enforce that chapter[i]._word_idx >= chapter[i-1]._word_idx.
        last_found_idx = -1
        for chap in chapters:
            w_idx = chap.get("_word_idx")
            if w_idx is not None:
                if w_idx < last_found_idx:
                    logger.debug(f"Discarding backwards match for chapter '{chap.get('title')}'")
                    chap["_word_idx"] = None
                else:
                    last_found_idx = w_idx

        # ── Step 3: Interpolate indices for unmatched chapters ───────────────────────
        resolved_indices = [] # List of (chapter_index, word_index)
        for i, chap in enumerate(chapters):
            if chap.get("_word_idx") is not None:
                resolved_indices.append((i, chap["_word_idx"]))
        
        # Anchor boundaries
        if not resolved_indices:
            resolved_indices = [(0, 0)]
        
        if resolved_indices[0][0] != 0:
            resolved_indices.insert(0, (0, 0))
        if resolved_indices[-1][0] != len(chapters) - 1:
            resolved_indices.append((len(chapters) - 1, len(words) - 1))
        
        # Ensure boundary/anchor indices are applied to the chapter list
        for chap_idx, word_idx in resolved_indices:
            chapters[chap_idx]["_word_idx"] = word_idx

        for k in range(len(resolved_indices) - 1):
            c_start, w_start = resolved_indices[k]
            c_end, w_end = resolved_indices[k+1]
            num_chaps = c_end - c_start
            num_words = w_end - w_start
            
            for offset in range(1, num_chaps):
                target_chap_idx = c_start + offset
                interp_w_idx = w_start + int(offset * num_words / num_chaps)
                chapters[target_chap_idx]["_word_idx"] = interp_w_idx

        # ── Step 4: Calculate timestamps based on word indices ───────────────────────
        for chap in chapters:
            if chap.get("_word_idx") is None:
                chap["_word_idx"] = 0

        total_duration = self._get_duration(words)
        
        for i, chapter in enumerate(chapters):
            curr_w = chapter["_word_idx"]
            
            # Determine START
            if i == 0:
                chapter["start_seconds"] = 0.0
            else:
                chapter["start_seconds"] = float(words[curr_w].get("start", 0))

            # Determine END
            if i < len(chapters) - 1:
                next_w = chapters[i+1]["_word_idx"]
                if next_w > curr_w:
                    # End at the word BEFORE the next chapter starts
                    # This naturally allows gaps if the transcript has silence between words
                    target_end_word_idx = next_w - 1
                    chapter["end_seconds"] = float(
                        words[target_end_word_idx].get("end", words[target_end_word_idx].get("start", 0))
                    )
                else:
                    # Next chapter is on the same word (duration 0 for this one to prevent overlap)
                    chapter["end_seconds"] = chapter["start_seconds"]
            else:
                chapter["end_seconds"] = total_duration

            # Sanity check
            if chapter["end_seconds"] < chapter["start_seconds"]:
                chapter["end_seconds"] = chapter["start_seconds"]

            # Final Cleanup
            for field in ["starting_sentence", "start", "end", "_word_idx"]:
                if field in chapter:
                    del chapter[field]

        return summary_data

    def generate(self, transcription_data: Any, shiur_id: Any) -> Optional[Dict[str, Any]]:
        """
        Generate a summary and (optionally) chapters from transcription data.

        - Skips chapter extraction for shiurim shorter than MIN_CHAPTER_DURATION_SECONDS.
        - Retries with a stricter prompt if the first response fails JSON parsing.
        - Logs the raw LLM response for manual inspection if all retries fail parsing.
        - The LLM may legitimately return a single chapter when there are no meaningful topic shifts.

        Args:
            transcription_data: List of word/segment dicts, or plain text string
            shiur_id: Used for logging

        Returns:
            Dict with 'data' (parsed JSON), 'text', and token metadata; or None on failure.
        """
        if isinstance(transcription_data, list):
            transcript_text = self._extract_text(transcription_data)
            duration = self._get_duration(transcription_data)
        elif isinstance(transcription_data, str):
            transcript_text = transcription_data
            duration = None  # unknown
        else:
            logger.error(f"{shiur_id}: Unsupported transcription data type: {type(transcription_data)}")
            return None

        if not transcript_text.strip():
            logger.warning(f"{shiur_id}: Transcript is empty, skipping summary generation")
            return None

        short_shiur = duration is not None and duration < MIN_CHAPTER_DURATION_SECONDS
        long_shiur = duration is not None and duration > SPLIT_CALL_THRESHOLD_SECONDS

        if short_shiur:
            logger.info(
                f"{shiur_id}: Shiur is {duration:.0f}s (<{MIN_CHAPTER_DURATION_SECONDS}s threshold). "
                f"Generating summary only (no chapters)."
            )
            chosen_prompt = SUMMARY_ONLY_PROMPT.format(transcript=transcript_text)
        elif long_shiur:
            logger.info(
                f"{shiur_id}: Shiur is {duration:.0f}s (> {SPLIT_CALL_THRESHOLD_SECONDS}s threshold). "
                "Using split-call strategy (separate calls for summary and chapters)."
            )
            
            # 1. Summary Call
            summary_prompt = LONG_SHIUR_SUMMARY_PROMPT.format(transcript=transcript_text)
            summary_result = self._call_gemini(summary_prompt)
            
            # Retry summary if parse failed
            if summary_result and summary_result.get("_parse_failed"):
                # Fallback to strict JSON prompt if the long summary prompt failed
                summary_result = self._call_gemini(STRICT_JSON_PROMPT.format(transcript=transcript_text))
            
            if not summary_result or "data" not in summary_result:
                logger.error(f"{shiur_id}: Long shiur summary call failed")
                return None
            
            # 2. Chapters Call
            chapters_prompt = LONG_SHIUR_CHAPTERS_PROMPT.format(transcript=transcript_text)
            chapters_result = self._call_gemini(chapters_prompt)
            
            # Retry chapters if parse failed
            if chapters_result and chapters_result.get("_parse_failed"):
                chapters_result = self._call_gemini(STRICT_JSON_PROMPT.format(transcript=transcript_text))
            
            if not chapters_result or "data" not in chapters_result:
                logger.error(f"{shiur_id}: Long shiur chapters call failed")
                # Fallback: keep summary result as is (it might have 0 chapters)
                result = summary_result
            else:
                # Merge: Combine summary from A and chapters from B
                result = summary_result
                result["data"]["chapters"] = chapters_result["data"].get("chapters", [])
                
                # Update metrics
                result["input_tokens"] += chapters_result.get("input_tokens", 0)
                result["output_tokens"] += chapters_result.get("output_tokens", 0)
                result["thought_tokens"] += chapters_result.get("thought_tokens", 0)
            
            # Resolve timestamps for the combined result and return
            if isinstance(transcription_data, list):
                result["data"] = self._resolve_chapters_timestamps(result["data"], transcription_data)
            
            chapter_count = len(result["data"].get("chapters", []))
            logger.info(f"{shiur_id}: Split-call summary complete ({chapter_count} chapters) using {self.model}.")
            return result
        else:
            chosen_prompt = SUMMARY_PROMPT.format(transcript=transcript_text)

        logger.info(f"{shiur_id}: Generating summary using {self.model} ({len(transcript_text)} chars)")

        # --- Standard/Short attempt ---
        result = self._call_gemini(chosen_prompt)

        # --- Retry with stricter prompt on JSON parse failure ---
        if result and result.get("_parse_failed"):
            logger.warning(
                f"{shiur_id}: JSON parse failed on first attempt. Retrying with strict prompt..."
            )
            strict_prompt = STRICT_JSON_PROMPT.format(transcript=transcript_text)
            retry_result = self._call_gemini(strict_prompt)

            if retry_result and not retry_result.get("_parse_failed"):
                result = retry_result
            else:
                # Final fallback: log raw response for manual inspection, return None
                raw = (retry_result or result or {}).get("text", "<no text>")
                logger.error(
                    f"{shiur_id}: Summary generation failed after strict retry. "
                    f"RAW LLM RESPONSE FOR MANUAL INSPECTION:\n{raw}"
                )
                return None

        if result and "data" in result:
            # Resolve timestamps for chapters (only meaningful when we have word-level data)
            if isinstance(transcription_data, list) and not short_shiur:
                result["data"] = self._resolve_chapters_timestamps(result["data"], transcription_data)

            chapter_count = len(result["data"].get("chapters", []))
            logger.info(
                f"{shiur_id}: Summary generated ({chapter_count} chapter(s)) using {self.model}."
            )
            return result
        elif result and not result.get("_parse_failed"):
            logger.info(f"{shiur_id}: Summary generated (fallback text mode) using {self.model}")
            return result
        else:
            logger.error(f"{shiur_id}: Summary generation failed")
            return None
