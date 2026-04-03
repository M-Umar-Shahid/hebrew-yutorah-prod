import os
import re
import time
import requests
import dotenv
from typing import Dict, List, Any, Optional

from utils.logger import get_logger

dotenv.load_dotenv()

logger = get_logger(__name__, "word_level_refinement_service.log")

SUMMARY_PROMPT = """\
You are a scholar and expert summarizer specializing in Jewish Torah, Halacha, Talmud, Hebrew, and Yiddish.
You will receive the full raw transcript of a Torah lecture (shiur) delivered by a Rabbi.
The transcript is word-level output from a speech-to-text engine, so it may contain transcription errors, mixed languages, or fragmented phrasing.

YOUR TASK:
Write a clear, fluent, and engaging English summary of the shiur in 2–4 paragraphs.

GUIDELINES:
- Identify the core Torah concepts, sources (Gemara, Rishonim, Acharonim, stories, etc.) the Rabbi discusses.
- Highlight the practical lesson or takeaway the Rabbi offers.
- Use respectful, scholarly language appropriate for a Torah audience.
- Do NOT include filler phrases like "In this lecture..." or "The Rabbi says...". Start directly with the content.
- Do NOT use markdown, bullet points, or headers. Plain paragraphs only.
- If the transcript is incoherent, still extract the best possible summary from what is available.

TRANSCRIPT:
{transcript}
"""


class GeminiSummaryGenerator:
    """Generates shiur summaries using the Gemini API."""

    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("Gemini API key is required")
        self.api_key = api_key
        self.base_url = "https://generativelanguage.googleapis.com/v1beta/models"
        self.headers = {"Content-Type": "application/json"}
        self.model = os.getenv("SUMMARY_MODEL", "gemini-2.5-flash-lite")

    def _extract_text(self, words: List[Dict[str, Any]]) -> str:
        """Flatten word-level transcription data to plain text."""
        if not words:
            return ""
        # Handle both word-level dicts and sentence-level dicts
        parts = []
        for item in words:
            if isinstance(item, dict):
                text = item.get("word") or item.get("text") or ""
                if text:
                    parts.append(text.strip())
        return " ".join(parts)

    def _call_gemini(self, prompt: str, max_tokens: int = 65536) -> Optional[Dict[str, Any]]:
        """Call Gemini API with basic retry logic. Returns dict with 'text' and 'usage'."""
        model = self.model
        url = f"{self.base_url}/{model}:generateContent?key={self.api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": 0.4
            }
        }

        max_retries = int(os.getenv("MAX_RETRIES", 3))
        base_timeout = int(os.getenv("BASE_TIMEOUT", 120))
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

                usage = data.get("usageMetadata", {})
                return {
                    "text": parts[0].get("text", "").strip(),
                    "input_tokens": usage.get("promptTokenCount", 0),
                    "output_tokens": usage.get("candidatesTokenCount", 0),
                    "thought_tokens": usage.get("thoughtsTokenCount", 0)
                }

            except requests.exceptions.Timeout:
                logger.warning(f"Summary: Timeout on attempt {attempt+1}/{max_retries}")
                if attempt == max_retries - 1:
                    logger.error("Summary: All attempts timed out")
                    return None
            except requests.exceptions.RequestException as e:
                logger.error(f"Summary: Request error: {e}")
                return None

        return None

    def generate(self, transcription_data: Any, shiur_id: Any) -> Optional[Dict[str, Any]]:
        """
        Generate a summary from transcription data.

        Args:
            transcription_data: List of word/segment dicts (or plain text string)
            shiur_id: For logging purposes

        Returns:
            Dict containing 'text' and 'input_tokens', 'output_tokens' or None if generation failed
        """
        if isinstance(transcription_data, str):
            transcript_text = transcription_data
        elif isinstance(transcription_data, list):
            transcript_text = self._extract_text(transcription_data)
        else:
            logger.error(f"{shiur_id}: Unsupported transcription data type: {type(transcription_data)}")
            return None

        if not transcript_text.strip():
            logger.warning(f"{shiur_id}: Transcript is empty, skipping summary generation")
            return None

        prompt = SUMMARY_PROMPT.format(transcript=transcript_text)
        logger.info(f"{shiur_id}: Generating summary using {self.model} ({len(transcript_text)} chars)")

        result = self._call_gemini(prompt)

        if result and result.get("text"):
            logger.info(f"{shiur_id}: Summary generated using {self.model} ({len(result['text'])} chars)")
            return result
        else:
            logger.error(f"{shiur_id}: Summary generation failed")
            return None
