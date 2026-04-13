import os
import re
import time
import requests
import dotenv
from typing import Dict, List, Any, Optional
import json
import bisect
from rapidfuzz import fuzz

from utils.logger import get_logger
from core.config import settings
dotenv.load_dotenv()

logger = get_logger(__name__, "word_level_refinement_service.log")


SPLIT_CALL_THRESHOLD_SECONDS = 8000

SUMMARY_PROMPT = """\
You are a scholar and expert specializing in Jewish Torah, Halacha, Talmud, Hebrew, and Yiddish.
You will receive the full transcript of a Torah lecture (shiur).

YOUR TASK:
Analyze the transcript and generate a comprehensive summary and a detailed chapter breakdown in JSON format.
The transcript is word-level output, so it may contain transcription errors. Use your deep knowledge of Torah to correct for these in your summary and chapter titles.

OUTPUT FORMAT:
Return ONLY a JSON object with the following structure:
{{
  "summary": "A clear, fluent English summary of the overall shiur (2-4 paragraphs). Identify core concepts, sources, and practical lessons. Do not use markdown headers or bullet points in this field.",
  "chapters": [
    {{
      "title": "Concise Chapter Title",
      "starting_sentence": "The exact sentence (or a distinct fragment) from the transcript where this specific topic begins. This will be used as an anchor. Don't even change a sigle character from the original trascript.",
      "summary": "A brief summary of what is discussed in this specific chapter."
    }}
  ]
}}

GUIDELINES:
- Identification: Identify core Torah concepts and sources (Gemara, Rishonim, Acharonim).
- Chapters: Create chapters one or more depending on content. If the shiur covers a single topic with no meaningful transitions, return exactly 1 chapter with the opening sentence as starting_sentence.
- Starting Sentence: Ensure the 'starting_sentence' is copied verbatim (or as close as possible) from the transcript at the point where the topic shifts.
- Language: Use scholarly English appropriate for a Torah audience.
- JSON: Ensure the output is valid, parsable JSON. No conversational filler or markdown blocks outside the JSON.

TRANSCRIPT:
{transcript}
"""

SUMMARY_ONLY_PROMPT = """\
You are a scholar and expert specializing in Jewish Torah, Halacha, Talmud, Hebrew, and Yiddish.
You will receive the transcript of a short Torah lecture (shiur).

YOUR TASK:
Generate a concise summary. This shiur is too short for chapter extraction, so return ONLY a summary.

OUTPUT FORMAT:
Return ONLY a JSON object:
{{
  "summary": "A clear, fluent English summary of the shiur (1-2 paragraphs). Identify key concepts and sources.",
  "chapters": []
}}

TRANSCRIPT:
{transcript}
"""

STRICT_JSON_PROMPT = """\
You are a scholar and expert specializing in Jewish Torah, Halacha, Talmud, Hebrew, and Yiddish.
You will receive the full transcript of a Torah lecture (shiur).

CRITICAL INSTRUCTION: Your entire response MUST be a single, valid JSON object and nothing else.
Do NOT include markdown code fences, backticks, comments, or any text outside the JSON.

Required JSON structure:
{{
  "summary": "2-4 paragraph English summary of the shiur.",
  "chapters": [
    {{
      "title": "Chapter title",
      "starting_sentence": "Verbatim fragment from the transcript where this topic begins. Don't even change a sigle character from the original trascript.",
      "summary": "Brief summary of this chapter."
    }}
  ]
}}

Return 1 or more chapters. If there are no meaningful topic shifts, return a single chapter.

TRANSCRIPT:
{transcript}
"""

LONG_SHIUR_SUMMARY_PROMPT = """\
You are a scholar and expert specializing in Jewish Torah, Halacha, Talmud, Hebrew, and Yiddish.
You will receive the full transcript of a long Torah lecture (shiur).

YOUR TASK:
Generate a deep, comprehensive summary of the overall shiur. Focus on the progression of ideas, core concepts, sources mentioned (Gemara, Rishonim, Acharonim), and practical conclusions.

OUTPUT FORMAT:
Return ONLY a JSON object:
{{
  "summary": "A clear, fluent English summary (3-5 paragraphs). Do not use markdown headers or bullet points in this field.",
  "chapters": []
}}

TRANSCRIPT:
{transcript}
"""

LONG_SHIUR_CHAPTERS_PROMPT = """\
You are a scholar and expert specializing in Jewish Torah, Halacha, Talmud, Hebrew, and Yiddish.
You will receive the full transcript of a long Torah lecture (shiur).

YOUR TASK:
Generate an exhaustive, detailed chapter breakdown for this long lecture. 
Identify ALL significant topic shifts, shifts in sources, or shifts in the focus of the discussion.
Because this is a very long lecture, provide granular chapters to ensure the listener can navigate efficiently.

OUTPUT FORMAT:
Return ONLY a JSON object:
{{
  "summary": "",
  "chapters": [
    {{
      "title": "Concise Chapter Title",
      "starting_sentence": "The exact sentence (or a distinct fragment) from the transcript where this specific topic begins. Don't even change a sigle character from the original trascript.",
      "summary": "A brief summary of what is discussed in this specific chapter."
    }}
  ]
}}

TRANSCRIPT:
{transcript}
"""


class GeminiSummaryGenerator:
    """Generates shiur summaries and chapters using the Gemini API."""

    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("Gemini API key is required")
        self.api_key = api_key
        self.base_url = "https://generativelanguage.googleapis.com/v1beta/models"
        self.headers = {"Content-Type": "application/json"}
        self.model = settings.SUMMARY_MODEL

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
        """Call Gemini API. Returns dict with parsed JSON and usage metadata."""
        model = self.model
        url = f"{self.base_url}/{model}:generateContent?key={self.api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": 0.2,
                "responseMimeType": "application/json"
            }
        }

        max_retries = 3
        base_timeout = 120
        retriable_codes = [429, 502, 503, 504]

        for attempt in range(max_retries):
            timeout = base_timeout * (2 ** attempt)
            try:
                logger.trace(f"Summary: Calling Gemini {model} (attempt {attempt+1}/{max_retries}, timeout {timeout}s)")
                resp = requests.post(url, headers=self.headers, json=payload, timeout=timeout)

                if resp.status_code in retriable_codes:
                    wait = (2 ** attempt) * 2
                    if attempt < max_retries - 1:
                        logger.warning(f"Summary: HTTP {resp.status_code}, retrying in {wait}s...")
                        time.sleep(wait)
                        continue
                    else:
                        logger.error(f"Summary: HTTP {resp.status_code} after {max_retries} attempts")
                        return None

                resp.raise_for_status()
                data = resp.json()

                candidates = data.get("candidates", [])
                if not candidates:
                    logger.error("Summary: No candidates returned by Gemini")
                    return None

                candidate = candidates[0]
                content = candidate.get("content", {})
                parts = content.get("parts", [])
                if not parts:
                    logger.error(f"Summary: Empty content. finishReason={candidate.get('finishReason')}")
                    return None

                response_text = parts[0].get("text", "").strip()
                usage = data.get("usageMetadata", {})

                try:
                    parsed_json = json.loads(response_text)
                    return {
                        "data": parsed_json,
                        "text": response_text,
                        "input_tokens": usage.get("promptTokenCount", 0),
                        "output_tokens": usage.get("candidatesTokenCount", 0),
                    }
                except json.JSONDecodeError:
                    # Return raw text so caller can decide whether to retry
                    logger.warning(f"Summary: JSON parse failed on attempt {attempt+1}. Raw: {response_text[:300]}...")
                    return {
                        "_parse_failed": True,
                        "text": response_text,
                        "input_tokens": usage.get("promptTokenCount", 0),
                        "output_tokens": usage.get("candidatesTokenCount", 0),
                    }

            except requests.exceptions.Timeout:
                logger.warning(f"Summary: Timeout on attempt {attempt+1}/{max_retries}")
                if attempt == max_retries - 1:
                    logger.error("Summary: All attempts timed out")
                    return None
            except requests.exceptions.RequestException as e:
                logger.error(f"Summary: Request error: {e}")
                return None
            except Exception as e:
                logger.error(f"Summary: Unexpected error: {e}")
                return None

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

        long_shiur = duration is not None and duration > SPLIT_CALL_THRESHOLD_SECONDS
        force_split = settings.FORCE_SPLIT_SUMMARY_CHAPTERS

        if long_shiur or force_split:
            strategy_reason = "Long shiur" if long_shiur else "Forced split"
            logger.info(
                f"{shiur_id}: {strategy_reason} ({duration:.0f}s). "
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
                logger.error(f"{shiur_id}: Split summary call failed")
                return None
            
            # 2. Chapters Call
            chapters_prompt = LONG_SHIUR_CHAPTERS_PROMPT.format(transcript=transcript_text)
            chapters_result = self._call_gemini(chapters_prompt)
            
            # Retry chapters if parse failed
            if chapters_result and chapters_result.get("_parse_failed"):
                chapters_result = self._call_gemini(STRICT_JSON_PROMPT.format(transcript=transcript_text))
            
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
            
            # Resolve timestamps for the combined result and return
            if isinstance(transcription_data, list):
                result["data"] = self._resolve_chapters_timestamps(result["data"], transcription_data)
            
            chapter_count = len(result["data"].get("chapters", []))
            logger.info(f"{shiur_id}: Split-call summary complete ({chapter_count} chapters) using {self.model}.")
            return result
        else:
            chosen_prompt = SUMMARY_PROMPT.format(transcript=transcript_text)

        logger.info(f"{shiur_id}: Generating summary using {self.model} ({len(transcript_text)} chars)")

        # --- Standard attempt ---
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
            if isinstance(transcription_data, list):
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

class OpenAISummaryGenerator(GeminiSummaryGenerator):
    """Generates shiur summaries and chapters using the OpenAI API."""

    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("OpenAI API key is required")
        self.api_key = api_key
        self.base_url = "https://api.openai.com/v1/chat/completions"
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        self.model = settings.SUMMARY_MODEL

    def _call_openai(self, prompt: str) -> Optional[Dict[str, Any]]:
        """Call OpenAI API. Returns dict with parsed JSON and usage metadata."""
        model = self.model
        
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a helpful scholar assistant."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.2,
            "response_format": {"type": "json_object"}
        }
        
        if "o1" in model or "o3" in model:
            payload.pop("temperature", None)

        max_retries = 3
        base_timeout = 180
        retriable_codes = [429, 500, 502, 503, 504]

        for attempt in range(max_retries):
            timeout = base_timeout * (2 ** attempt)
            try:
                logger.trace(f"Summary: Calling OpenAI {model} (attempt {attempt+1}/{max_retries}, timeout {timeout}s)")
                resp = requests.post(self.base_url, headers=self.headers, json=payload, timeout=timeout)

                if resp.status_code in retriable_codes:
                    wait = (2 ** attempt) * 2
                    if attempt < max_retries - 1:
                        logger.warning(f"Summary: HTTP {resp.status_code}, retrying in {wait}s...")
                        time.sleep(wait)
                        continue
                    else:
                        logger.error(f"Summary: HTTP {resp.status_code} after {max_retries} attempts")
                        return None

                resp.raise_for_status()
                data = resp.json()

                choice = data.get("choices", [])[0]
                response_text = choice.get("message", {}).get("content", "").strip()
                usage = data.get("usage", {})
                
                # Reasoning tokens

                try:
                    parsed_json = json.loads(response_text)
                    return {
                        "data": parsed_json,
                        "text": response_text,
                        "input_tokens": usage.get("prompt_tokens", 0),
                        "output_tokens": usage.get("completion_tokens", 0),
                    }
                except json.JSONDecodeError:
                    logger.warning(f"Summary: JSON parse failed on attempt {attempt+1}. Raw: {response_text[:300]}...")
                    return {
                        "_parse_failed": True,
                        "text": response_text,
                        "input_tokens": usage.get("prompt_tokens", 0),
                        "output_tokens": usage.get("completion_tokens", 0),
                    }

            except Exception as e:
                logger.error(f"Summary: Unexpected error: {e}")
                if attempt < max_retries - 1:
                    time.sleep((2 ** attempt) * 2)
                    continue
                return None

        return None

    def generate(self, transcription_data: Any, shiur_id: Any) -> Optional[Dict[str, Any]]:
        """
        Generate a summary and (optionally) chapters from transcription data using OpenAI.
        """
        if isinstance(transcription_data, list):
            transcript_text = self._extract_text(transcription_data)
            duration = self._get_duration(transcription_data)
        elif isinstance(transcription_data, str):
            transcript_text = transcription_data
            duration = None
        else:
            logger.error(f"{shiur_id}: Unsupported transcription data type: {type(transcription_data)}")
            return None

        if not transcript_text.strip():
            logger.warning(f"{shiur_id}: Transcript is empty, skipping summary generation")
            return None

        long_shiur = duration is not None and duration > SPLIT_CALL_THRESHOLD_SECONDS
        force_split = settings.FORCE_SPLIT_SUMMARY_CHAPTERS

        if long_shiur or force_split:
            # 1. Summary Call
            summary_prompt = LONG_SHIUR_SUMMARY_PROMPT.format(transcript=transcript_text)
            summary_result = self._call_openai(summary_prompt)
            
            if not summary_result or "data" not in summary_result:
                logger.error(f"{shiur_id}: Split summary call failed")
                return None
            
            # 2. Chapters Call
            chapters_prompt = LONG_SHIUR_CHAPTERS_PROMPT.format(transcript=transcript_text)
            chapters_result = self._call_openai(chapters_prompt)
            
            if not chapters_result or "data" not in chapters_result:
                logger.error(f"{shiur_id}: Split chapters call failed")
                result = summary_result
            else:
                result = summary_result
                result["data"]["chapters"] = chapters_result["data"].get("chapters", [])
                result["input_tokens"] += chapters_result.get("input_tokens", 0)
                result["output_tokens"] += chapters_result.get("output_tokens", 0)
            
            if isinstance(transcription_data, list):
                result["data"] = self._resolve_chapters_timestamps(result["data"], transcription_data)
            
            return result
        else:
            chosen_prompt = SUMMARY_PROMPT.format(transcript=transcript_text)

        logger.info(f"{shiur_id}: Generating summary using {self.model} ({len(transcript_text)} chars)")
        result = self._call_openai(chosen_prompt)

        if result and result.get("_parse_failed"):
            logger.warning(f"{shiur_id}: JSON parse failed on first attempt. Retrying with strict prompt...")
            strict_prompt = STRICT_JSON_PROMPT.format(transcript=transcript_text)
            retry_result = self._call_openai(strict_prompt)
            if retry_result and not retry_result.get("_parse_failed"):
                result = retry_result

        if result and "data" in result:
            if isinstance(transcription_data, list):
                result["data"] = self._resolve_chapters_timestamps(result["data"], transcription_data)
            return result
        else:
            logger.error(f"{shiur_id}: Summary generation failed")
            return None
