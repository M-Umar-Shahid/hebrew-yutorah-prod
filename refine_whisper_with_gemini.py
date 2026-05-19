"""
refine_whisper_with_gemini.py
-----------------------------
Use the Gemini sentence-level transcription as a reference to correct
word-level Whisper output via an LLM call.

For each chunk of Whisper words the script:
  1. Finds the Gemini sentences that cover the same time window.
  2. Sends both to Gemini as prompt context.
  3. Receives corrections in the form  INDEX: corrected_word  (same format
     as refine_word_level.py).
  4. Patches corrected words back into the Whisper list, preserving all
     original timestamps exactly.

Usage:
    python refine_whisper_with_gemini.py --shiur-id 1065428
    python refine_whisper_with_gemini.py --shiur-ids 1065428 1170813 1170814
    python refine_whisper_with_gemini.py --gemini-json path/g.json --whisper-json path/w.json
    python refine_whisper_with_gemini.py --shiur-ids 1065428 --samples-dir samples/ --out-dir output/
    python refine_whisper_with_gemini.py --shiur-ids 1065428 --model gemini-2.5-flash
"""

import argparse
import csv
import datetime
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

import dotenv

dotenv.load_dotenv()

from rapidfuzz import fuzz

from prompts.refinement_promts import WHISPER_GEMINI_REFINEMENT_PROMPT
from services.refinement_service import RefinementService, calculate_cost
from core.config import settings

# ── Configuration ─────────────────────────────────────────────────────────────

SAMPLES_DIR     = "samples"
GEMINI_SUFFIX   = "_gemini_flash_transcription.json"
WHISPER_SUFFIXES = ["_finetuned_word.json", "_whisper_api_word.json"]
OUTPUT_SUFFIX   = "_whisper_gemini_refined.json"

DEFAULT_MODEL      = "gemini-3-flash-preview"
DEFAULT_CHUNK_SIZE = 2000   # words per API call
DEFAULT_MAX_WORKERS = 4

CSV_PATH    = os.path.join(SAMPLES_DIR, "refinement_cost_log.csv")
CSV_HEADERS = [
    "Timestamp", "ShiurID", "Refinement_Model",
    "Refinement_Input_Tokens", "Refinement_Output_Tokens", "Refinement_Thought_Tokens",
    "Refinement_Cost_USD", "Transcription_Cost_USD", "Total_Cost_USD",
    "Total_Words", "Corrections", "Total_Chunks",
    "Elapsed_Sec", "Gemini_Source", "Whisper_Source",
    "Success", "Error",
]


def _init_csv(out_dir: str = SAMPLES_DIR) -> str:
    path = os.path.join(out_dir, "refinement_cost_log.csv")
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(CSV_HEADERS)
    return path


def _append_csv(path: str, row: dict) -> None:
    with open(path, "a", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fieldnames=CSV_HEADERS, extrasaction="ignore").writerow(row)


# ── Data helpers ──────────────────────────────────────────────────────────────

def extract_words(whisper_data: dict) -> list:
    """Return the word list regardless of Whisper output format."""
    return whisper_data.get("words") or whisper_data.get("word_timestamps") or []


def build_gemini_segments(gemini_data: dict) -> list:
    """
    Return list of {text} dicts in transcript order.

    Handles two formats:
    - Old: transcript is a list of {timestamp, text} dicts
    - New: transcript is a plain string (paragraphs separated by blank lines)
    """
    transcript = gemini_data.get("transcript", [])

    if isinstance(transcript, list):
        return [{"text": seg["text"]} for seg in transcript]

    # Plain string — split on blank lines to get paragraph-level segments
    paragraphs = [p.strip() for p in transcript.split("\n\n") if p.strip()]
    if not paragraphs:
        # Fall back to sentence-per-line split
        paragraphs = [ln.strip() for ln in transcript.splitlines() if ln.strip()]
    return [{"text": p} for p in paragraphs]


def gemini_reference_for_chunk(
    gemini_segs: list,
    chunk_words: list,
    anchor_words: int = 25,
) -> str:
    """
    Return only the Gemini sentences that correspond to this Whisper chunk.

    Strategy — fuzzy anchor search:
      1. Take the first `anchor_words` Whisper words → "start anchor".
      2. Take the last  `anchor_words` Whisper words → "end anchor".
      3. For each Gemini sentence compute token_set_ratio against each anchor.
      4. The sentence with the highest score for each anchor becomes the
         boundary.  All sentences in [start_boundary, end_boundary] are
         returned as the reference.

    This is robust against timestamp inaccuracies and works whether the chunk
    covers 5 minutes or the full audio: the fuzzy match pins the correct slice
    of the Gemini transcript regardless of how many total segments exist.
    """
    n = len(gemini_segs)
    if n == 0:
        return ""
    if n == 1:
        return gemini_segs[0]["text"]

    sample = min(anchor_words, len(chunk_words))
    first_q = " ".join(w["word"] for w in chunk_words[:sample]).lower()
    last_q  = " ".join(w["word"] for w in chunk_words[-sample:]).lower()

    def best_idx(query: str) -> int:
        scores = [fuzz.token_set_ratio(query, s["text"].lower()) for s in gemini_segs]
        return scores.index(max(scores))

    first_idx = best_idx(first_q)
    last_idx  = best_idx(last_q)

    start = min(first_idx, last_idx)
    end   = max(first_idx, last_idx) + 1

    return "\n".join(s["text"] for s in gemini_segs[start:end])


# ── Core refinement ───────────────────────────────────────────────────────────

def refine_chunk(
    chunk: List[Dict],
    gemini_reference: str,
    model: str,
    client_kwargs: Dict,
) -> Dict:
    """
    Send one chunk of Whisper words + matching Gemini sentences to the LLM.
    Returns {words: [...patched...], input_tokens, output_tokens, thought_tokens}.

    A fresh RefinementService is created per call so each ThreadPoolExecutor
    thread owns its own gRPC/HTTP connection — avoids the
    'thread._ident is None in _get_related_thread' error.
    """
    if not chunk:
        return {"words": [], "input_tokens": 0, "output_tokens": 0, "thought_tokens": 0, "corrections": 0}

    client = RefinementService(**client_kwargs)

    word_list = "\n".join(f"{i}: {w['word']}" for i, w in enumerate(chunk))

    prompt = f"""{WHISPER_GEMINI_REFINEMENT_PROMPT}

GEMINI REFERENCE:
{gemini_reference}

Total words in this block: {len(chunk)}. Indices 0 to {len(chunk) - 1}.

WHISPER WORD-LIST:
{word_list}
"""

    result = client.generate(prompt, model, max_tokens=65536, temperature=0.1, thinking_budget=0)
    text = result["text"]

    # Strip markdown fences if the model added them
    if "```" in text:
        text = re.sub(r"```(?:\w+)?\n(.*?)\n```", r"\1", text, flags=re.DOTALL)

    # Parse corrections: "INDEX: word"  (val may be empty → delete, or contain spaces → split)
    corrections: Dict[int, str] = {}
    for line in text.splitlines():
        m = re.match(r"^(\d+):?\s*(.*)", line.strip())
        if m:
            idx = int(m.group(1))
            val = m.group(2).strip()
            if idx < len(chunk):
                corrections[idx] = val   # empty string = delete; "[DELETE]" = delete

    # Patch words — timestamps preserved; split-word corrections get proportional timestamps
    patched = []
    for i, orig in enumerate(chunk):
        if i not in corrections:
            patched.append({
                "word":        orig["word"],
                "start":       orig["start"],
                "end":         orig["end"],
                "probability": orig.get("probability", 0),
            })
            continue

        val = corrections[i]

        # Explicit delete
        if not val or val == "[DELETE]":
            continue

        # Split joined words into separate entries with proportional timestamps
        parts = val.split()
        if len(parts) > 1:
            duration = orig["end"] - orig["start"]
            part_dur = duration / len(parts)
            for j, part in enumerate(parts):
                patched.append({
                    "word":        part,
                    "start":       round(orig["start"] + j * part_dur, 3),
                    "end":         round(orig["start"] + (j + 1) * part_dur, 3),
                    "probability": orig.get("probability", 0),
                })
        else:
            patched.append({
                "word":        val,
                "start":       orig["start"],
                "end":         orig["end"],
                "probability": orig.get("probability", 0),
            })

    return {
        "words":         patched,
        "corrections":   len(corrections),
        "input_tokens":  result["input_tokens"],
        "output_tokens": result["output_tokens"],
        "thought_tokens": result["thought_tokens"],
    }


# ── Per-shiur pipeline ────────────────────────────────────────────────────────

def refine_shiur(
    gemini_data: dict,
    whisper_data: dict,
    model: str,
    chunk_size: int,
    max_workers: int,
) -> dict:
    words        = extract_words(whisper_data)
    gemini_segs  = build_gemini_segments(gemini_data)

    if not words:
        return {"words": [], "input_tokens": 0, "output_tokens": 0, "thought_tokens": 0, "corrections": 0}

    client_kwargs = {
        "api_key":                  settings.GEMINI_API_KEY or "",
        "vertex_project_id":        settings.VERTEX_AI_PROJECT_ID,
        "vertex_credentials_path":  settings.VERTEX_AI_CREDENTIALS_PATH,
        "vertex_location":          getattr(settings, "VERTEX_AI_LOCATION", "global"),
    }

    chunks = [words[i:i + chunk_size] for i in range(0, len(words), chunk_size)]
    results = [None] * len(chunks)

    total_input = total_output = total_thought = total_corrections = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {}
        for idx, chunk in enumerate(chunks):
            reference = gemini_reference_for_chunk(gemini_segs, chunk)
            future_map[executor.submit(refine_chunk, chunk, reference, model, client_kwargs)] = idx

        for future in as_completed(future_map):
            idx = future_map[future]
            res = future.result()   # let exceptions propagate
            results[idx] = res
            total_input       += res["input_tokens"]
            total_output      += res["output_tokens"]
            total_thought     += res["thought_tokens"]
            total_corrections += res["corrections"]
            done = sum(1 for r in results if r is not None)
            print(f"    chunk {done}/{len(chunks)} done  ({res['corrections']} corrections)")

    final_words = []
    for res in results:
        if res:
            final_words.extend(res["words"])

    refinement_cost = calculate_cost(total_input, total_output, model, total_thought)

    return {
        "words":         final_words,
        "input_tokens":  total_input,
        "output_tokens": total_output,
        "thought_tokens": total_thought,
        "corrections":   total_corrections,
        "total_chunks":  len(chunks),
        "cost":          refinement_cost,
    }


# ── File-level helpers ────────────────────────────────────────────────────────

def find_whisper_path(samples_dir: str, shiur_id: int) -> Optional[str]:
    for suffix in WHISPER_SUFFIXES:
        p = os.path.join(samples_dir, f"{shiur_id}{suffix}")
        if os.path.exists(p):
            return p
    return None


def process_shiur(
    shiur_id: int,
    samples_dir: str,
    out_dir: str,
    model: str,
    chunk_size: int,
    max_workers: int,
) -> bool:
    gemini_path  = os.path.join(samples_dir, f"{shiur_id}{GEMINI_SUFFIX}")
    whisper_path = find_whisper_path(samples_dir, shiur_id)
    out_path     = os.path.join(out_dir, f"{shiur_id}{OUTPUT_SUFFIX}")

    if not os.path.exists(gemini_path):
        print(f"  SKIP {shiur_id}: Gemini JSON not found — {gemini_path}")
        return False
    if whisper_path is None:
        print(f"  SKIP {shiur_id}: no Whisper word JSON found in {samples_dir}/")
        return False

    print(f"\n{'='*60}")
    print(f"  Shiur    : {shiur_id}")
    print(f"  Gemini   : {os.path.basename(gemini_path)}")
    print(f"  Whisper  : {os.path.basename(whisper_path)}")
    print(f"  Model    : {model}")

    csv_path = _init_csv(out_dir)

    try:
        with open(gemini_path,  "r", encoding="utf-8") as fh:
            gemini_data  = json.load(fh)
        with open(whisper_path, "r", encoding="utf-8") as fh:
            whisper_data = json.load(fh)

        # Read Gemini transcription cost if the JSON has it (produced by test_gemini_transcription.py)
        transcription_cost = gemini_data.get("cost", {}).get("total", 0.0)

        start = datetime.datetime.now()
        result = refine_shiur(gemini_data, whisper_data, model, chunk_size, max_workers)
        elapsed = (datetime.datetime.now() - start).total_seconds()
    except Exception as e:
        print(f"  FAILED: {e}")
        _append_csv(csv_path, {
            "Timestamp":          datetime.datetime.now().isoformat(),
            "ShiurID":            shiur_id,
            "Refinement_Model":   model,
            "Gemini_Source":      os.path.basename(gemini_path),
            "Whisper_Source":     os.path.basename(whisper_path) if whisper_path else "",
            "Success":            False,
            "Error":              str(e),
        })
        return False

    refinement_cost = result["cost"]
    total_cost = transcription_cost + refinement_cost

    output = {
        "shiur_id": shiur_id,
        "shiur":    gemini_data.get("shiur") or whisper_data.get("shiur") or {},
        "refined_at":    datetime.datetime.now().isoformat(),
        "refining_model": model,
        "gemini_source":  os.path.basename(gemini_path),
        "whisper_source": os.path.basename(whisper_path),
        "stats": {
            "total_words":   len(result["words"]),
            "corrections":   result["corrections"],
            "total_chunks":  result["total_chunks"],
            "input_tokens":  result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "thought_tokens": result["thought_tokens"],
            "elapsed_sec":   round(elapsed, 2),
            "cost": {
                "transcription_usd": round(transcription_cost, 6),
                "refinement_usd":    round(refinement_cost,    6),
                "total_usd":         round(total_cost,         6),
            },
        },
        "words": result["words"],
    }

    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(output, fh, ensure_ascii=False, indent=2)

    csv_path = _init_csv(out_dir)
    _append_csv(csv_path, {
        "Timestamp":                   datetime.datetime.now().isoformat(),
        "ShiurID":                     shiur_id,
        "Refinement_Model":            model,
        "Refinement_Input_Tokens":     result["input_tokens"],
        "Refinement_Output_Tokens":    result["output_tokens"],
        "Refinement_Thought_Tokens":   result["thought_tokens"],
        "Refinement_Cost_USD":         f"{refinement_cost:.6f}",
        "Transcription_Cost_USD":      f"{transcription_cost:.6f}",
        "Total_Cost_USD":              f"{total_cost:.6f}",
        "Total_Words":                 len(result["words"]),
        "Corrections":                 result["corrections"],
        "Total_Chunks":                result["total_chunks"],
        "Elapsed_Sec":                 f"{elapsed:.2f}",
        "Gemini_Source":               os.path.basename(gemini_path),
        "Whisper_Source":              os.path.basename(whisper_path),
        "Success":                     True,
        "Error":                       "",
    })

    stats = output["stats"]
    print(f"  Words      : {stats['total_words']}")
    print(f"  Corrections: {stats['corrections']}")
    print(f"  Tokens     : {stats['input_tokens']} in / {stats['output_tokens']} out")
    print(f"  Time       : {elapsed:.1f}s")
    print(f"  Saved → {out_path}")
    print(f"\n  {'─'*48}")
    print(f"  COST SUMMARY")
    print(f"  {'─'*48}")
    if transcription_cost:
        print(f"  Gemini transcription  : ${transcription_cost:.4f}")
    else:
        print(f"  Gemini transcription  :  (cost not in JSON)")
    print(f"  Whisper+Gemini refine : ${refinement_cost:.4f}")
    print(f"  {'─'*48}")
    print(f"  TOTAL                 : ${total_cost:.4f}")
    print(f"  Cost log → {csv_path}")
    print(f"  {'─'*48}")
    return True


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Refine Whisper word timestamps using Gemini transcription as reference"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--shiur-id",    type=int,
                      help="Single shiur ID")
    mode.add_argument("--shiur-ids",   type=int, nargs="+", metavar="ID",
                      help="Multiple shiur IDs (space-separated)")
    mode.add_argument("--gemini-json", type=str,
                      help="Direct path to a Gemini transcription JSON")

    parser.add_argument("--whisper-json",  type=str,
                        help="Direct path to a Whisper word JSON (required with --gemini-json)")
    parser.add_argument("--samples-dir",   default=SAMPLES_DIR,
                        help=f"Directory containing input JSONs (default: {SAMPLES_DIR})")
    parser.add_argument("--out-dir",       default=SAMPLES_DIR,
                        help=f"Output directory (default: {SAMPLES_DIR})")
    parser.add_argument("--model",         default=DEFAULT_MODEL,
                        help=f"Gemini model to use (default: {DEFAULT_MODEL})")
    parser.add_argument("--chunk-size",    type=int, default=DEFAULT_CHUNK_SIZE,
                        help=f"Words per API call (default: {DEFAULT_CHUNK_SIZE})")
    parser.add_argument("--max-workers",   type=int, default=DEFAULT_MAX_WORKERS,
                        help=f"Parallel API calls (default: {DEFAULT_MAX_WORKERS})")

    args = parser.parse_args()

    if args.gemini_json:
        if not args.whisper_json:
            parser.error("--whisper-json is required when using --gemini-json")
        with open(args.gemini_json,  "r", encoding="utf-8") as fh:
            gemini_data  = json.load(fh)
        with open(args.whisper_json, "r", encoding="utf-8") as fh:
            whisper_data = json.load(fh)

        transcription_cost = gemini_data.get("cost", {}).get("total", 0.0)
        result   = refine_shiur(gemini_data, whisper_data, args.model, args.chunk_size, args.max_workers)
        refinement_cost = result["cost"]
        total_cost = transcription_cost + refinement_cost

        shiur_id = gemini_data.get("shiur_id", "unknown")
        out_path = os.path.join(args.out_dir, f"{shiur_id}{OUTPUT_SUFFIX}")
        os.makedirs(args.out_dir, exist_ok=True)

        output = {
            "shiur_id":       shiur_id,
            "shiur":          gemini_data.get("shiur") or whisper_data.get("shiur") or {},
            "refined_at":     datetime.datetime.now().isoformat(),
            "refining_model": args.model,
            "stats": {
                "total_words":   len(result["words"]),
                "corrections":   result["corrections"],
                "total_chunks":  result["total_chunks"],
                "input_tokens":  result["input_tokens"],
                "output_tokens": result["output_tokens"],
                "thought_tokens": result["thought_tokens"],
                "cost": {
                    "transcription_usd": round(transcription_cost, 6),
                    "refinement_usd":    round(refinement_cost,    6),
                    "total_usd":         round(total_cost,         6),
                },
            },
            "words": result["words"],
        }
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(output, fh, ensure_ascii=False, indent=2)

        csv_path = _init_csv(args.out_dir)
        _append_csv(csv_path, {
            "Timestamp":                   datetime.datetime.now().isoformat(),
            "ShiurID":                     shiur_id,
            "Refinement_Model":            args.model,
            "Refinement_Input_Tokens":     result["input_tokens"],
            "Refinement_Output_Tokens":    result["output_tokens"],
            "Refinement_Thought_Tokens":   result["thought_tokens"],
            "Refinement_Cost_USD":         f"{refinement_cost:.6f}",
            "Transcription_Cost_USD":      f"{transcription_cost:.6f}",
            "Total_Cost_USD":              f"{total_cost:.6f}",
            "Total_Words":                 len(result["words"]),
            "Corrections":                 result["corrections"],
            "Total_Chunks":                result["total_chunks"],
            "Elapsed_Sec":                 "",
            "Gemini_Source":               os.path.basename(args.gemini_json),
            "Whisper_Source":              os.path.basename(args.whisper_json),
            "Success":                     True,
            "Error":                       "",
        })

        print(f"Corrections: {result['corrections']} / {len(result['words'])} words")
        print(f"\n  {'─'*48}")
        print(f"  COST SUMMARY")
        print(f"  {'─'*48}")
        if transcription_cost:
            print(f"  Gemini transcription  : ${transcription_cost:.4f}")
        else:
            print(f"  Gemini transcription  :  (cost not in JSON)")
        print(f"  Whisper+Gemini refine : ${refinement_cost:.4f}")
        print(f"  {'─'*48}")
        print(f"  TOTAL                 : ${total_cost:.4f}")
        print(f"  Cost log → {csv_path}")
        print(f"  {'─'*48}")
        print(f"Saved → {out_path}")
        return

    ids = [args.shiur_id] if args.shiur_id else args.shiur_ids
    ok = fail = 0
    for shiur_id in ids:
        if process_shiur(shiur_id, args.samples_dir, args.out_dir,
                         args.model, args.chunk_size, args.max_workers):
            ok += 1
        else:
            fail += 1

    if len(ids) > 1:
        print(f"\nDone — {ok} OK, {fail} failed.")


if __name__ == "__main__":
    main()
