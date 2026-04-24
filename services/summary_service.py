import dotenv
from typing import Dict, List, Any, Optional
from utils.logger import get_logger
from core.config import settings
from services.refinement_service import RefinementService
from services.timestamp_resolver import resolve_chapters_timestamps, resolve_quiz_timestamps
from prompts.refinement_promts import (
    SUMMARY_PROMPT,
    SUMMARY_ONLY_PROMPT,
    STRICT_JSON_PROMPT,
    LONG_SHIUR_SUMMARY_PROMPT,
    LONG_SHIUR_CHAPTERS_PROMPT
)
dotenv.load_dotenv()

logger = get_logger(__name__, "word_level_refinement_service.log")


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

    def _parse_length_to_seconds(self, length_str: str) -> Optional[float]:
        if not length_str:
            return None
        parts = length_str.strip().split(":")
        try:
            parts = [int(p) for p in parts]
            if len(parts) == 3:
                return parts[0] * 3600 + parts[1] * 60 + parts[2]
            if len(parts) == 2:
                return parts[0] * 60 + parts[1]
            return float(parts[0])
        except (ValueError, IndexError):
            return None

    def _get_review_question_count(self, duration_seconds: Optional[float]) -> int:
        if duration_seconds is None:
            return 5
        if duration_seconds < 600:
            return 3
        if duration_seconds < 1800:
            return 5
        if duration_seconds < 3600:
            return 7
        return 10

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
                json_mode=True,
            )
        except Exception as e:
            logger.error(f"Summary: model call failed - {e}")
            return None

    def generate(self, transcription_data: Any, shiur_id: Any, shiur_details: Optional[Dict] = None) -> Optional[Dict[str, Any]]:
        """
        Generate a summary and (optionally) chapters from transcription data.

        - Retries with a stricter prompt if the first response fails JSON parsing.
        - Logs the raw LLM response for manual inspection if all retries fail parsing.
        - The LLM may legitimately return a single chapter when there are no meaningful topic shifts.

        Args:
            transcription_data: List of word/segment dicts, or plain text string
            shiur_id: Used for logging
            shiur_details: Optional dict with shiur metadata (title, teachers, length, date, description)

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

        details = shiur_details or {}
        length_str = details.get("shiur_length", "")
        effective_duration = duration if duration is not None else self._parse_length_to_seconds(length_str)
        prompt_params = {
            "shiur_title": details.get("shiur_title", ""),
            "shiur_teachers": details.get("shiur_teachers", ""),
            "shiur_length": length_str,
            "shiur_date": details.get("shiur_date", ""),
            "shiur_description": details.get("shiur_description", ""),
            "num_review_questions": self._get_review_question_count(effective_duration),
            "transcript": transcript_text,
        }

        long_shiur = duration is not None and duration > SPLIT_CALL_THRESHOLD_SECONDS
        force_split = settings.FORCE_SPLIT_SUMMARY_CHAPTERS

        if long_shiur or force_split:
            strategy_reason = "Long shiur" if long_shiur else "Forced split"
            logger.info(
                f"{shiur_id}: {strategy_reason} ({duration:.0f}s). "
                "Using split-call strategy (separate calls for summary and chapters)."
            )

            # 1. Summary Call
            summary_prompt = LONG_SHIUR_SUMMARY_PROMPT.format(**prompt_params)
            summary_result = self._call_gemini(summary_prompt)

            # Retry summary if parse failed
            if summary_result and summary_result.get("_parse_failed"):
                # Fallback to strict JSON prompt if the long summary prompt failed
                summary_result = self._call_gemini(STRICT_JSON_PROMPT.format(**prompt_params))

            if not summary_result or "data" not in summary_result:
                logger.error(f"{shiur_id}: Split summary call failed")
                return None

            # 2. Chapters Call
            chapters_prompt = LONG_SHIUR_CHAPTERS_PROMPT.format(**prompt_params)
            chapters_result = self._call_gemini(chapters_prompt)

            # Retry chapters if parse failed
            if chapters_result and chapters_result.get("_parse_failed"):
                chapters_result = self._call_gemini(STRICT_JSON_PROMPT.format(**prompt_params))

            if not chapters_result or "data" not in chapters_result:
                logger.error(f"{shiur_id}: Split chapters call failed")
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
                result["data"] = resolve_chapters_timestamps(result["data"], transcription_data)
                result["data"] = resolve_quiz_timestamps(result["data"], transcription_data)

            chapter_count = len(result["data"].get("chapters", []))
            logger.info(f"{shiur_id}: Split-call summary complete ({chapter_count} chapters) using {self.model}.")
            return result
        else:
            chosen_prompt = SUMMARY_PROMPT.format(**prompt_params)

        logger.info(f"{shiur_id}: Generating summary using {self.model} ({len(transcript_text)} chars)")

        # --- Standard attempt ---
        result = self._call_gemini(chosen_prompt)

        # --- Retry with stricter prompt on JSON parse failure ---
        if result and result.get("_parse_failed"):
            logger.warning(
                f"{shiur_id}: JSON parse failed on first attempt. Retrying with strict prompt..."
            )
            strict_prompt = STRICT_JSON_PROMPT.format(**prompt_params)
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
            # Resolve timestamps for chapters and quiz (only meaningful when we have word-level data)
            if isinstance(transcription_data, list):
                result["data"] = resolve_chapters_timestamps(result["data"], transcription_data)
                result["data"] = resolve_quiz_timestamps(result["data"], transcription_data)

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
