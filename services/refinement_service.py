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
import random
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
    "gemini-2.5-pro":            {"input": 1.25,  "output": 10.00},
    "gemini-2.5-flash":          {"input": 0.30,  "output": 2.50},
    "gemini-2.5-flash-lite":     {"input": 0.10,  "output": 0.40},
    "gemini-3.1-flash-lite-preview": {"input": 0.25, "output": 1.50},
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
        use_flex: bool = True,
        fallback_model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Call the model and return a normalised result dict.

        If `json_mode=True` the response is parsed as JSON.
        
        If `use_flex=True` (Vertex only), it uses the cost-effective Flex tier.
        On 429/Resource Exhausted, it auto-falls back to the Standard tier 
        for the same model. If that still fails, it tries the `fallback_model`.
        """
        def _exec_call(m, s_type):
            if self._use_vertex:
                return self._call_vertex(prompt, m, max_tokens, temperature, json_mode, service_type=s_type)
            return self._call_rest(prompt, m, max_tokens, temperature, json_mode)

        # 1. Attempt Primary Model (preferably in Flex mode)
        primary_service = "flex" if use_flex and self._use_vertex else "standard"
        try:
            raw = _exec_call(model, primary_service)
            raw["used_model"] = model
            raw["used_service"] = primary_service
        except Exception as e:
            err_str = str(e).upper()
            is_quota = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "QUOTA" in err_str
            
            if not is_quota:
                raise

            # 2. Fallback to Standard tier for SAME model if Flex was used
            if use_flex and primary_service == "flex":
                logger.warning(f"Flex tier for {model} at capacity. Falling back to Standard tier...")
                try:
                    raw = _exec_call(model, "standard")
                    raw["used_model"] = model
                    raw["used_service"] = "standard"
                except Exception as e2:
                    if not fallback_model or not is_quota: raise 
                    # Proceed to case 3 (fallback model)
                    is_quota = True 
                else:
                    return self._parse_json(raw) if json_mode else raw

            # 3. Fallback to a different Model (Standard tier)
            if fallback_model and is_quota:
                logger.warning(f"Primary model {model} completely at capacity. Falling back to {fallback_model}...")
                raw = _exec_call(fallback_model, "standard")
                raw["used_model"] = fallback_model
                raw["used_service"] = "standard"
            else:
                raise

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
        service_type: str = "standard",
    ) -> Dict[str, Any]:
        # Flex tier is latency-tolerant; Standard is for real-time.
        is_flex = (service_type == "flex")
        base_timeout_ms = 300_000 if is_flex else 120_000
        max_retries = 2 if is_flex else 5 # Lower retries for flex to trigger standard fallback faster

        for attempt in range(max_retries):
            timeout_ms = base_timeout_ms * (2 ** attempt)
            try:
                logger.trace(
                    f"Vertex AI ({service_type}): calling {model} "
                    f"(attempt {attempt+1}/{max_retries}, timeout {timeout_ms}ms)"
                )
                
                hdrs = {}
                if is_flex:
                    # Google header for Flex PayGo tier
                    hdrs["X-Vertex-AI-LLM-Request-Type"] = "flex"

                client = GenAIClient(
                    vertexai=True,
                    project=self.vertex_project_id,
                    location=self.vertex_location,
                    credentials=self.vertex_credentials,
                    http_options=genai_types.HttpOptions(
                        timeout=timeout_ms,
                        headers=hdrs if hdrs else None
                    ),
                )
                cfg = genai_types.GenerateContentConfig(
                    max_output_tokens=max_tokens,
                    temperature=temperature,
                )
                if json_mode:
                    cfg.response_mime_type = "application/json"

                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=cfg,
                )

                usage = response.usage_metadata or {}
                finish_reason = "UNKNOWN"
                if response.candidates:
                    fr = response.candidates[0].finish_reason
                    finish_reason = fr.name if hasattr(fr, "name") else str(fr)

                return {
                    "text": (response.text or "").strip(),
                    "input_tokens":  getattr(usage, "prompt_token_count",     0) or 0,
                    "output_tokens": getattr(usage, "candidates_token_count", 0) or 0,
                    "thought_tokens":getattr(usage, "thoughts_token_count",   0) or 0,
                    "finish_reason": finish_reason,
                }

            except (google_exceptions.ServiceUnavailable, google_exceptions.DeadlineExceeded, genai_errors.ClientError) as e:
                # Catch 429s specifically if they come as ClientError (often from the new SDK)
                error_msg = str(e)
                if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                    wait = (2 ** attempt) * 5 + random.uniform(0, 1) # Longer wait for rate limits
                    logger.warning(f"Vertex AI rate-limited (attempt {attempt+1}/{max_retries}). Sleeping {wait:.2f}s…")
                    time.sleep(wait)
                    continue
                
                # Other retriable errors
                wait = (2 ** attempt) + random.uniform(0, 1)
                logger.warning(f"Vertex AI error (attempt {attempt+1}/{max_retries}): {e}. Retrying in {wait:.2f}s…")
                time.sleep(wait)
                continue

            except google_exceptions.ResourceExhausted:
                wait = (2 ** attempt) * 5 + random.uniform(0, 1)
                logger.warning(f"Vertex AI rate-limited (attempt {attempt+1}/{max_retries}). Sleeping {wait:.2f}s…")
                time.sleep(wait)
                continue

            except Exception as e:
                logger.error(f"Vertex AI permanent error: {e}")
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
    ) -> Dict[str, Any]:
        url = f"{self._REST_BASE}/{model}:generateContent?key={self.api_key}"
        gen_config: Dict[str, Any] = {
            "maxOutputTokens": max_tokens,
            "temperature": temperature,
        }
        if json_mode:
            gen_config["responseMimeType"] = "application/json"

        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": gen_config,
        }

        # REST API (Generative Language) doesn't use the Vertex 'flex' service type concept
        base_timeout_sec = 180
        max_retries = 5
        retriable = {429, 502, 503, 504}

        for attempt in range(max_retries):
            timeout = base_timeout_sec * (2 ** attempt)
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
                    wait = (2 ** attempt) * 2
                    if attempt < max_retries - 1:
                        logger.warning(f"Gemini REST HTTP {resp.status_code}. Retrying in {wait}s…")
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
            logger.warning(f"JSON parse failed: {e}. Preview: {text[:300]}…")
            raw["_parse_failed"] = True
            raw["text"] = text
            return raw
