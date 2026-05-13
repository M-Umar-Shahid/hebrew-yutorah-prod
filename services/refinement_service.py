"""
services/refinement_service.py
------------------------------
Shared service for calling Gemini models via either the Vertex AI SDK or
the public Gemini REST API.

Both `refine_word_level.py` and `services/summary_service.py` use this
module so that retry logic, region handling, JSON parsing, and cost
calculation live in exactly one place.
"""

import json
import re
import time
import requests
from typing import Any, Dict, Optional

from google.api_core import exceptions as google_exceptions
from google.genai import Client as GenAIClient, types as genai_types, errors as genai_errors
from google.oauth2 import service_account

from utils.logger import get_logger

logger = get_logger(__name__, "word_level_refinement_service.log")

MODEL_PRICING: Dict[str, Dict[str, float]] = {
    "gemini-2.5-pro":                {"input": 1.25,  "output": 10.00},
    "gemini-2.5-flash":              {"input": 0.30,  "output": 2.50},
    "gemini-2.5-flash-lite":         {"input": 0.10,  "output": 0.40},
    "gemini-3.1-flash-lite-preview": {"input": 0.25,  "output": 1.50},
    "gemini-3-flash-preview":        {"input": 0.50,  "output": 3.00},
}


def calculate_cost(
    input_tokens: int,
    output_tokens: int,
    model: str,
    thought_tokens: int = 0,
) -> float:
    """
    Return USD cost for a single API call.

    Thought tokens are billed at the output rate (Gemini 2.x behaviour).
    Returns 0.0 when the model is not found in MODEL_PRICING.
    """
    price = MODEL_PRICING.get(model)
    if not price:
        return 0.0
    input_cost  = (input_tokens / 1_000_000) * price["input"]
    output_cost = ((output_tokens + thought_tokens) / 1_000_000) * price["output"]
    return input_cost + output_cost


class RefinementService:
    """
    Thin wrapper around both the Vertex AI SDK and the Gemini REST API.

    Usage
    -----
    client = RefinementService(
        api_key=...,                          # Gemini REST key
        vertex_project_id=...,               # triggers Vertex path when set
        vertex_credentials_path=...,         # optional service-account JSON
    )
    result = client.generate(prompt, model="gemini-2.5-flash")
    # result is a dict:
    # {
    #   "text": str,
    #   "input_tokens": int,
    #   "output_tokens": int,
    #   "thought_tokens": int,
    #   "finish_reason": str,
    #   "_parse_failed": bool,      # only present when json_mode=True and parsing failed
    #   "data": dict | None,       # only present when json_mode=True and parsing succeeded
    # }
    """

    _REST_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: str = "",
        vertex_project_id: Optional[str] = None,
        vertex_credentials_path: Optional[str] = None,
        vertex_location: str = "global",
    ):
        self.api_key = api_key
        self.vertex_project_id = vertex_project_id
        self.vertex_location = vertex_location
        self._use_vertex = bool(vertex_project_id)
        self.vertex_credentials: Any = None

        if vertex_credentials_path and vertex_project_id:
            self.vertex_credentials = service_account.Credentials.from_service_account_file(
                vertex_credentials_path,
                scopes=["https://www.googleapis.com/auth/cloud-platform"],
            )

    # ── Public entry-point ────────────────────────────────────────────────

    def generate(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 65536,
        temperature: float = 0.1,
        json_mode: bool = False,
        audio_bytes: Optional[bytes] = None,
        audio_mime_type: str = "audio/mpeg",
        thinking_budget: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Call the model and return a normalised result dict.

        Pass ``thinking_budget=0`` to disable thinking tokens entirely (useful
        for gemini-3-flash-preview and similar models where thinking is on by
        default but not needed for every task).

        If `json_mode=True` the response is parsed as JSON; on failure the
        dict will contain ``"_parse_failed": True`` instead of ``"data"``.
        """
        if self._use_vertex:
            raw = self._call_vertex(prompt, model, max_tokens, temperature, json_mode, audio_bytes, audio_mime_type, thinking_budget)
        else:
            raw = self._call_rest(prompt, model, max_tokens, temperature, json_mode, audio_bytes, audio_mime_type, thinking_budget)

        if json_mode:
            return self._parse_json(raw)
        return raw

    # ── Vertex AI ─────────────────────────────────────────────────────────

    def _call_vertex(
        self,
        prompt: str,
        model: str,
        max_tokens: int,
        temperature: float,
        json_mode: bool,
        audio_bytes: Optional[bytes] = None,
        audio_mime_type: str = "audio/mpeg",
        thinking_budget: Optional[int] = None,
    ) -> Dict[str, Any]:
        max_retries = 5
        for attempt in range(max_retries):
            timeout_ms = 180_000 * (2 ** attempt)
            try:
                logger.trace(
                    f"Vertex AI: calling {model} "
                    f"(attempt {attempt+1}/{max_retries}, timeout {timeout_ms}ms)"
                )
                client = GenAIClient(
                    vertexai=True,
                    project=self.vertex_project_id,
                    location=self.vertex_location,
                    credentials=self.vertex_credentials,
                    http_options=genai_types.HttpOptions(timeout=timeout_ms),
                )
                cfg = genai_types.GenerateContentConfig(
                    max_output_tokens=max_tokens,
                    temperature=temperature,
                )
                if json_mode:
                    cfg.response_mime_type = "application/json"
                if thinking_budget is not None:
                    cfg.thinking_config = genai_types.ThinkingConfig(
                        thinking_budget=thinking_budget
                    )

                if audio_bytes:
                    contents = [genai_types.Content(role="user", parts=[
                        genai_types.Part(inline_data=genai_types.Blob(mime_type=audio_mime_type, data=audio_bytes)),
                        genai_types.Part(text=prompt),
                    ])]
                else:
                    contents = prompt

                response = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=cfg,
                )

                usage = response.usage_metadata or {}
                finish_reason = "UNKNOWN"
                if response.candidates:
                    fr = response.candidates[0].finish_reason
                    finish_reason = fr.name if hasattr(fr, "name") else str(fr)

                text = ""
                if response.candidates and response.candidates[0].content:
                    parts = response.candidates[0].content.parts or []
                    text = "".join(
                        part.text
                        for part in parts
                        if getattr(part, "text", None) and not getattr(part, "thought", False)
                    ).strip()

                return {
                    "text": text,
                    "input_tokens":  getattr(usage, "prompt_token_count",     0) or 0,
                    "output_tokens": getattr(usage, "candidates_token_count", 0) or 0,
                    "thought_tokens":getattr(usage, "thoughts_token_count",   0) or 0,
                    "finish_reason": finish_reason,
                }

            except (google_exceptions.ServiceUnavailable, google_exceptions.DeadlineExceeded, genai_errors.ClientError, genai_errors.ServerError) as e:
                # Catch 429s specifically if they come as ClientError (often from the new SDK)
                error_msg = str(e)
                if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                    wait = 20 * (2 ** attempt)
                    if attempt < max_retries - 1:
                        logger.warning(f"Vertex AI rate-limited (attempt {attempt+1}/{max_retries}). Sleeping {wait}s…")
                        time.sleep(wait)
                        continue
                    raise
                
                # Other retriable errors
                wait = (2 ** attempt)
                if attempt < max_retries - 1:
                    logger.warning(f"Vertex AI error (attempt {attempt+1}/{max_retries}): {e}. Retrying in {wait}s…")
                    time.sleep(wait)
                    continue
                raise

            except google_exceptions.ResourceExhausted as e:
                wait = 20 * (2 ** attempt)
                if attempt < max_retries - 1:
                    logger.warning(f"Vertex AI rate-limited (attempt {attempt+1}/{max_retries}). Sleeping {wait}s…")
                    time.sleep(wait)
                    continue
                raise

        raise RuntimeError(f"Vertex AI call failed after {max_retries} attempts.")

    # ── Gemini REST ───────────────────────────────────────────────────────

    def _call_rest(
        self,
        prompt: str,
        model: str,
        max_tokens: int,
        temperature: float,
        json_mode: bool,
        audio_bytes: Optional[bytes] = None,
        audio_mime_type: str = "audio/mpeg",
        thinking_budget: Optional[int] = None,
    ) -> Dict[str, Any]:
        import base64
        url = f"{self._REST_BASE}/{model}:generateContent?key={self.api_key}"
        gen_config: Dict[str, Any] = {
            "maxOutputTokens": max_tokens,
            "temperature": temperature,
        }
        if json_mode:
            gen_config["responseMimeType"] = "application/json"
        if thinking_budget is not None:
            gen_config["thinkingConfig"] = {"thinkingBudget": thinking_budget}

        if audio_bytes:
            parts = [
                {"inlineData": {"mimeType": audio_mime_type, "data": base64.b64encode(audio_bytes).decode("utf-8")}},
                {"text": prompt},
            ]
        else:
            parts = [{"text": prompt}]

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_config,
        }

        max_retries = 5
        base_timeout = 500
        retriable = {429, 502, 503, 504}

        for attempt in range(max_retries):
            timeout = base_timeout * (2 ** attempt)
            try:
                logger.trace(
                    f"Gemini REST: calling {model} "
                    f"(attempt {attempt+1}/{max_retries}, timeout {timeout}s)"
                )
                resp = requests.post(
                    url,
                    headers={"Content-Type": "application/json"},
                    json=payload,
                    timeout=timeout,
                )

                if resp.status_code in retriable:
                    if resp.status_code == 429:
                        wait = 20 * (2 ** attempt)
                    else:
                        wait = (2 ** attempt) * 2
                    
                    if attempt < max_retries - 1:
                        logger.warning(f"Gemini REST HTTP {resp.status_code}. Retrying in {wait:.2f}s…")
                        time.sleep(wait)
                        continue
                    raise RuntimeError(f"HTTP {resp.status_code} after {max_retries} attempts")

                resp.raise_for_status()
                data = resp.json()

                if not data.get("candidates"):
                    raise ValueError("No candidates returned by Gemini REST")

                candidate = data["candidates"][0]
                finish_reason = candidate.get("finishReason", "UNKNOWN")

                if "content" not in candidate or "parts" not in candidate["content"]:
                    raise ValueError(f"Gemini REST response failed: {finish_reason}")

                text = candidate["content"]["parts"][0].get("text", "")
                usage = data.get("usageMetadata", {})

                return {
                    "text": text.strip(),
                    "input_tokens":  usage.get("promptTokenCount",     0),
                    "output_tokens": usage.get("candidatesTokenCount", 0),
                    "thought_tokens":usage.get("thoughtsTokenCount",   0),
                    "finish_reason": finish_reason,
                }

            except ValueError as e:
                wait = (2 ** attempt) * 2
                logger.warning(f"Gemini REST logical failure (attempt {attempt+1}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(wait)
                    continue
                raise

            except requests.exceptions.Timeout:
                logger.warning(f"Gemini REST timeout (attempt {attempt+1}, {timeout}s)")
                if attempt == max_retries - 1:
                    raise
                continue

            except requests.exceptions.RequestException as e:
                logger.error(f"Gemini REST request error: {e}")
                raise

        raise RuntimeError(f"Gemini REST call failed after {max_retries} attempts.")

    # ── JSON parsing helper ───────────────────────────────────────────────

    @staticmethod
    def _parse_json(raw: Dict[str, Any]) -> Dict[str, Any]:
        """
        Attempt to parse ``raw["text"]`` as JSON.

        Returns the original dict enriched with either:
        - ``"data": <parsed>``  on success, or
        - ``"_parse_failed": True``  on failure.
        """
        text = raw.get("text", "").strip()
        if not text:
            raw["_parse_failed"] = True
            return raw

        # 1. Strip markdown code fences if the model added them
        if "```" in text:
            text = re.sub(r"```(?:json)?\s*(.*?)\s*```", r"\1", text, flags=re.DOTALL).strip()

        # 2. If it doesn't start with {, try to find the actual JSON object
        # (Handles conversational filler like "Here is your JSON: { ... }")
        if not text.startswith("{"):
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1 and end > start:
                text = text[start : end + 1]

        try:
            # 3. Use strict=False to allow literal control characters (like raw newlines) in strings
            raw["data"] = json.loads(text, strict=False)
            raw["text"] = text
            return raw
        except json.JSONDecodeError as e:
            # Heuristic fix for unescaped internal double quotes (common in Hebrew: Gershayim)
            # Match " between Hebrew characters and escape it.
            fixed_text = re.sub(r'([\u0590-\u05FF])"([\u0590-\u05FF])', r'\1\"\2', text)
            
            if fixed_text != text:
                try:
                    raw["data"] = json.loads(fixed_text, strict=False)
                    raw["text"] = fixed_text
                    logger.info("JSON parse succeeded after Hebrew quote heuristic fix.")
                    return raw
                except json.JSONDecodeError:
                    pass

            logger.warning(f"JSON parse failed: {e}. Preview: {text[:300]}…")
            raw["_parse_failed"] = True
            raw["text"] = text
            return raw
