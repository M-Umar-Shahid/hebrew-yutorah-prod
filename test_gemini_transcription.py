"""
test_gemini_transcription.py
----------------------------
Transcribe YuTorah shiurim via Vertex AI Gemini with audio_timestamp=True.

Single shiur:
    python test_gemini_transcription.py --shiur-id 1065428
    python test_gemini_transcription.py --pending

Batch (reads IDs from samples/ directory JSON files):
    python test_gemini_transcription.py --batch
    python test_gemini_transcription.py --batch --skip-existing --samples-dir samples/
"""

import argparse
import csv
import datetime
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
import dotenv
from google import genai
from google.genai import types
from google.oauth2 import service_account

dotenv.load_dotenv()

from manager.shiur_api_manager import ShiurAPI

# ── Configuration ─────────────────────────────────────────────────────────────

VERTEX_PROJECT  = os.environ.get("VERTEX_AI_PROJECT_ID", "")
VERTEX_CREDS    = os.environ.get("VERTEX_AI_CREDENTIALS_PATH", "")

MODEL = "gemini-3-flash-preview"

MODEL_PRICING = {
    "input":          0.50,   # $/M tokens
    "output":         3.00,   # $/M tokens
    "thinking_output": 3.00,  # $/M tokens
}

SAMPLES_DIR   = "samples"
AUDIO_DIR     = "inbox"
CSV_PATH      = os.path.join(SAMPLES_DIR, "transcription_performance.csv")
OUTPUT_SUFFIX = "gemini_flash_transcription"

CSV_HEADERS = [
    "Timestamp", "ShiurID", "Model",
    "Input_Tokens", "Output_Tokens", "Thought_Tokens", "Total_Tokens",
    "Input_Cost_USD", "Output_Cost_USD", "Thought_Cost_USD", "Total_Cost_USD",
    "Audio_Length_Declared_Sec", "Total_Time_Sec",
    "Segments_Count", "Success", "Error",
]

# ── Prompt ────────────────────────────────────────────────────────────────────

TRANSCRIPTION_PROMPT = """\
Role: You are an expert transcriptionist specializing in Jewish educational content (Shiurim).
Task: Transcribe the uploaded audio file verbatim.

Language Instructions:
- The primary language is English.
- Hebrew Terms: When the speaker uses common "Yeshivish" terms or short Hebrew words \
(e.g., "sevara," "pshat," "halacha"), transcribe them in English transliteration.
- Hebrew Quotes: If the speaker quotes a full verse (Pasuk), a line of Gemara, or a long \
phrase in Hebrew, render that specific part in Hebrew script (e.g., "ויהי אור").

Formatting & Timestamps:
- Provide a timestamp for every single sentence.
- Use the format: [MM:SS] Text of the sentence.
- Accuracy Check: You must ensure the timestamps correspond exactly to when the first word \
of that sentence is spoken. Do not hallucinate or guess the timing; if you are unsure, \
provide the best possible estimate based on the audio clock.
- Identify the speaker if there are multiple people (e.g., students asking questions).

Output: A clean, professional transcript.\
"""

# ── Helpers ───────────────────────────────────────────────────────────────────

def build_vertex_client() -> genai.Client:
    credentials = None
    if VERTEX_CREDS and os.path.exists(VERTEX_CREDS):
        credentials = service_account.Credentials.from_service_account_file(
            VERTEX_CREDS,
            scopes=["https://www.googleapis.com/auth/cloud-platform"],
        )
    return genai.Client(
        vertexai=True,
        project=VERTEX_PROJECT,
        location="global",
        credentials=credentials,
    )


def get_shiur_info(shiur_id: int) -> dict:
    api = ShiurAPI()
    try:
        details = api.get_shiur_details(shiur_id)
    except Exception as e:
        raise RuntimeError(f"get_shiur_details raised: {e}") from e
    if not details:
        raise RuntimeError(f"get_shiur_details returned empty for shiur {shiur_id}.")
    if not details.get("shiur_url"):
        raise RuntimeError(f"No audio URL in details for shiur {shiur_id}.")
    return details


def get_pending_shiur_info() -> tuple:
    api = ShiurAPI()
    pending = api.get_pending_shiur(count=1, dateFilter=0)
    if not pending:
        raise RuntimeError("No pending shiurim in the queue.")
    item = pending[0]
    shiur_id = item["id"]
    details = api.get_shiur_details(shiur_id)
    if not details.get("shiur_url"):
        details["shiur_url"] = item.get("url", "")
    return shiur_id, details


def download_audio(audio_url: str, shiur_id: int) -> str:
    os.makedirs(AUDIO_DIR, exist_ok=True)
    filename = os.path.basename(urlparse(audio_url).path) or f"audio_{shiur_id}.mp3"
    filepath = os.path.join(AUDIO_DIR, filename)
    if os.path.exists(filepath):
        size_mb = os.path.getsize(filepath) / 1024 / 1024
        print(f"  Audio cached: {filepath} ({size_mb:.1f} MB)")
        return filepath
    print(f"  Downloading: {audio_url}")
    resp = requests.get(audio_url, stream=True, timeout=300)
    resp.raise_for_status()
    with open(filepath, "wb") as fh:
        for chunk in resp.iter_content(chunk_size=8192):
            if chunk:
                fh.write(chunk)
    print(f"  Downloaded: {filepath} ({os.path.getsize(filepath)/1024/1024:.1f} MB)")
    return filepath


def parse_transcript(transcript: str) -> list:
    """
    Handles two formats the model produces:

    Mode 1 — timestamp at line start (single speaker, one sentence per line):
        **[00:00]** First sentence.
        **[00:04]** Second sentence.

    Mode 2 — inline timestamps after speaker labels (multi-speaker / interview):
        **Host:** [00:00] First sentence. [00:04] Second sentence.
        **Rabbi X:** [00:09] Reply.
    """
    ts_line_re = re.compile(r'^\*{0,2}\[(\d{1,2}:\d{2}(?::\d{2})?)\]\*{0,2}\s*(.*)')
    ts_inline_re = re.compile(r'\*{0,2}\[(\d{1,2}:\d{2}(?::\d{2})?)\]\*{0,2}')
    # Speaker label: "**Name:**" or "Name:" at beginning of a paragraph
    trailing_speaker_re = re.compile(
        r'\s*\n+\s*\*{0,2}[A-Z][^*\[\n\r]{1,60}?:\*{0,2}\s*$'
    )

    # ── Mode 1: line-start timestamps ────────────────────────────────────────
    segments = []
    for line in transcript.splitlines():
        line = line.strip()
        if not line:
            continue
        m = ts_line_re.match(line)
        if m:
            segments.append({"timestamp": m.group(1), "text": m.group(2).strip()})
        elif segments:
            segments[-1]["text"] += " " + line

    if segments:
        return segments

    # ── Mode 2: inline timestamps (interview / multi-speaker) ────────────────
    matches = list(ts_inline_re.finditer(transcript))
    if not matches:
        return []

    for i, m in enumerate(matches):
        ts = m.group(1)
        text_start = m.end()
        text_end = matches[i + 1].start() if i + 1 < len(matches) else len(transcript)
        raw = transcript[text_start:text_end]
        # Strip trailing "**Speaker:**" that belongs to the next segment
        raw = trailing_speaker_re.sub('', raw)
        text = re.sub(r'\s+', ' ', raw).strip()
        if text:
            segments.append({"timestamp": ts, "text": text})

    return segments


def length_str_to_seconds(length: str) -> int:
    parts = [int(p) for p in length.split(":") if p.isdigit()]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return 0


def calculate_cost(input_tokens: int, output_tokens: int, thought_tokens: int) -> dict:
    i = (input_tokens   / 1_000_000) * MODEL_PRICING["input"]
    o = (output_tokens  / 1_000_000) * MODEL_PRICING["output"]
    t = (thought_tokens / 1_000_000) * MODEL_PRICING["thinking_output"]
    return {"input_cost": i, "output_cost": o, "thought_cost": t, "total": i + o + t}


def print_shiur_header(shiur_id: int, details: dict) -> None:
    print("\n" + "=" * 65)
    print(f"  Shiur ID : {shiur_id}")
    print(f"  Title    : {details.get('shiur_title', 'N/A')}")
    print(f"  Teacher  : {details.get('shiur_teachers', 'N/A')}")
    print(f"  Length   : {details.get('shiur_length', 'N/A')}")
    print(f"  Date     : {details.get('shiur_date', 'N/A')}")
    print("=" * 65)


def init_csv():
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CSV_HEADERS)


def append_csv_row(row: dict):
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS, extrasaction="ignore")
        writer.writerow(row)


def extract_ids_from_samples(samples_dir: str) -> list:
    ids = set()
    for fname in os.listdir(samples_dir):
        if fname.endswith(".json"):
            m = re.match(r'^(\d+)', fname)
            if m:
                ids.add(int(m.group(1)))
    return sorted(ids)

# ── Core transcription (shared by single & batch) ─────────────────────────────

def _run_transcription(client: genai.Client, shiur_id: int, details: dict) -> dict:
    """Download audio, call Vertex AI, return result dict. Raises on failure."""
    processing_start = time.time()

    audio_path = download_audio(details["shiur_url"], shiur_id)

    suffix = Path(audio_path).suffix.lower()
    mime_type = {".mp3": "audio/mpeg", ".wav": "audio/wav",
                 ".m4a": "audio/mp4",  ".ogg": "audio/ogg",
                 ".flac": "audio/flac"}.get(suffix, "audio/mpeg")

    print(f"  Reading audio ({os.path.getsize(audio_path)/1024/1024:.1f} MB) …")
    with open(audio_path, "rb") as fh:
        audio_bytes = fh.read()

    print(f"  Sending to Vertex AI {MODEL} (audio_timestamp=True) …")
    api_start = time.time()
    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Content(role="user", parts=[
                types.Part(text=TRANSCRIPTION_PROMPT),
                types.Part(inline_data=types.Blob(mime_type=mime_type, data=audio_bytes)),
            ])
        ],
        config=types.GenerateContentConfig(
            audio_timestamp=True,
            max_output_tokens=65536,
            temperature=0.1,
        ),
    )
    api_response_time = time.time() - api_start
    processing_time   = time.time() - processing_start

    transcript    = response.text or ""
    usage         = response.usage_metadata
    input_tokens  = getattr(usage, "prompt_token_count",     0) or 0
    output_tokens = getattr(usage, "candidates_token_count", 0) or 0
    thought_tokens = getattr(usage, "thoughts_token_count",  0) or 0
    costs   = calculate_cost(input_tokens, output_tokens, thought_tokens)
    segments = parse_transcript(transcript)

    result = {
        "shiur_id": shiur_id,
        "shiur": {
            "id":      shiur_id,
            "title":   details.get("shiur_title", ""),
            "teacher": details.get("shiur_teachers", ""),
            "length":  details.get("shiur_length", ""),
            "date":    details.get("shiur_date", ""),
        },
        "model":   MODEL,
        "backend": "vertex_ai",
        "raw_transcript": transcript,
        "transcript": segments,
        "usage": {
            "input_tokens":  input_tokens,
            "output_tokens": output_tokens,
            "thought_tokens": thought_tokens,
            "total_tokens":  input_tokens + output_tokens + thought_tokens,
        },
        "cost": costs,
        "timing": {
            "total_time_sec": round(processing_time, 2),
        },
    }

    out_file = os.path.join(SAMPLES_DIR, f"{shiur_id}_{OUTPUT_SUFFIX}.json")
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(f"  Saved → {out_file}")

    return result, processing_time, segments

# ── Single-shiur mode ─────────────────────────────────────────────────────────

def run_single(shiur_id: int, details: dict):
    init_csv()
    client = build_vertex_client()
    print_shiur_header(shiur_id, details)

    try:
        result, proc_time, segments = _run_transcription(client, shiur_id, details)
    except Exception as e:
        append_csv_row({
            "Timestamp": datetime.datetime.now().isoformat(),
            "ShiurID":   shiur_id,
            "Model":     MODEL,
            "Success":   False,
            "Error":     str(e),
        })
        raise

    costs = result["cost"]
    usage = result["usage"]
    declared_secs = length_str_to_seconds(details.get("shiur_length", "0:00"))

    append_csv_row({
        "Timestamp":                 datetime.datetime.now().isoformat(),
        "ShiurID":                   shiur_id,
        "Model":                     MODEL,
        "Input_Tokens":              usage["input_tokens"],
        "Output_Tokens":             usage["output_tokens"],
        "Thought_Tokens":            usage["thought_tokens"],
        "Total_Tokens":              usage["total_tokens"],
        "Input_Cost_USD":            f"{costs['input_cost']:.6f}",
        "Output_Cost_USD":           f"{costs['output_cost']:.6f}",
        "Thought_Cost_USD":          f"{costs['thought_cost']:.6f}",
        "Total_Cost_USD":            f"{costs['total']:.6f}",
        "Audio_Length_Declared_Sec": declared_secs,
        "Total_Time_Sec":            f"{proc_time:.2f}",
        "Segments_Count":            len(segments),
        "Success":                   True,
        "Error":                     "",
    })

    print("\n" + "=" * 65)
    print("TRANSCRIPT")
    print("=" * 65)
    for seg in segments:
        print(f"[{seg['timestamp']}] {seg['text']}")

    print("\n" + "=" * 65)
    print("USAGE & COST REPORT")
    print("=" * 65)
    print(f"  Model              : {MODEL} (Vertex AI)")
    print(f"  Total time         : {proc_time:.1f} s")
    print()
    print(f"  Input tokens       : {usage['input_tokens']:>10,}  (prompt + audio)")
    print(f"  Output tokens      : {usage['output_tokens']:>10,}")
    if usage["thought_tokens"]:
        print(f"  Thinking tokens    : {usage['thought_tokens']:>10,}")
    print()
    print(f"  Input cost         :  ${costs['input_cost']:.6f}")
    print(f"  Output cost        :  ${costs['output_cost']:.6f}")
    if usage["thought_tokens"]:
        print(f"  Thinking cost      :  ${costs['thought_cost']:.6f}")
    print(f"  ─────────────────────────────────────────────────────")
    print(f"  TOTAL COST         :  ${costs['total']:.6f}")
    print(f"  Cost log           :  {CSV_PATH}")
    print("=" * 65)

# ── Batch mode ────────────────────────────────────────────────────────────────

def run_batch(samples_dir: str, skip_existing: bool):
    init_csv()
    client = build_vertex_client()

    ids = extract_ids_from_samples(samples_dir)
    if not ids:
        print(f"No shiur IDs found in {samples_dir}/")
        return

    print(f"Found {len(ids)} shiur IDs: {ids}\n")

    total_cost = 0.0
    total_time = 0.0
    success_count = fail_count = 0

    for i, shiur_id in enumerate(ids, 1):
        out_file = os.path.join(samples_dir, f"{shiur_id}_{OUTPUT_SUFFIX}.json")
        if skip_existing and os.path.exists(out_file):
            print(f"[{i}/{len(ids)}] {shiur_id} — already transcribed, skipping.")
            continue

        print(f"\n[{i}/{len(ids)}] Shiur {shiur_id}")
        try:
            details = get_shiur_info(shiur_id)
            print(f"  {details.get('shiur_title', '')} | {details.get('shiur_teachers', '')} | {details.get('shiur_length', '')}")

            result, proc_time, segments = _run_transcription(client, shiur_id, details)

            costs = result["cost"]
            usage = result["usage"]
            declared_secs = length_str_to_seconds(details.get("shiur_length", "0:00"))

            append_csv_row({
                "Timestamp":                 datetime.datetime.now().isoformat(),
                "ShiurID":                   shiur_id,
                "Model":                     MODEL,
                "Input_Tokens":              usage["input_tokens"],
                "Output_Tokens":             usage["output_tokens"],
                "Thought_Tokens":            usage["thought_tokens"],
                "Total_Tokens":              usage["total_tokens"],
                "Input_Cost_USD":            f"{costs['input_cost']:.6f}",
                "Output_Cost_USD":           f"{costs['output_cost']:.6f}",
                "Thought_Cost_USD":          f"{costs['thought_cost']:.6f}",
                "Total_Cost_USD":            f"{costs['total']:.6f}",
                "Audio_Length_Declared_Sec": declared_secs,
                "Total_Time_Sec":            f"{proc_time:.2f}",
                "Segments_Count":            len(segments),
                "Success":                   True,
                "Error":                     "",
            })

            total_cost += costs["total"]
            total_time += proc_time
            success_count += 1
            print(f"  Time: {proc_time:.1f}s | ${costs['total']:.4f} | {len(segments)} segments")

        except Exception as e:
            fail_count += 1
            print(f"  FAILED: {e}")
            append_csv_row({
                "Timestamp": datetime.datetime.now().isoformat(),
                "ShiurID":   shiur_id,
                "Model":     MODEL,
                "Success":   False,
                "Error":     str(e),
            })

        if i < len(ids):
            time.sleep(2)

    print("\n" + "=" * 65)
    print("BATCH SUMMARY")
    print("=" * 65)
    print(f"  Total shiurim  : {len(ids)}")
    print(f"  Succeeded      : {success_count}")
    print(f"  Failed         : {fail_count}")
    print(f"  Total cost     : ${total_cost:.4f}")
    print(f"  Total time     : {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"  Cost log       : {CSV_PATH}")
    print("=" * 65)

# ── Extract mode ─────────────────────────────────────────────────────────────

def run_extract(directory: str):
    """
    For each *_gemini_flash_transcription.json in directory:
      - Use transcript[] if non-empty
      - Otherwise re-parse raw_transcript and patch the JSON in place
    Saves a human-readable .txt file next to each JSON.
    """
    json_files = sorted(
        f for f in os.listdir(directory)
        if f.endswith(f"_{OUTPUT_SUFFIX}.json")
    )
    if not json_files:
        print(f"No transcription JSON files found in {directory}/")
        return

    print(f"Found {len(json_files)} transcription file(s) in {directory}/\n")
    reparsed = saved = 0

    for fname in json_files:
        json_path = os.path.join(directory, fname)
        with open(json_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)

        segments = data.get("transcript") or []

        if not segments:
            raw = data.get("raw_transcript", "")
            if not raw:
                print(f"  SKIP  {fname}  — no transcript and no raw_transcript")
                continue
            segments = parse_transcript(raw)
            data["transcript"] = segments
            with open(json_path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=2)
            print(f"  RE-PARSED  {fname}  → {len(segments)} segments")
            reparsed += 1
        else:
            print(f"  OK         {fname}  → {len(segments)} segments")

        shiur = data.get("shiur", {})
        header_lines = [
            f"Title   : {shiur.get('title', 'N/A')}",
            f"Teacher : {shiur.get('teacher', 'N/A')}",
            f"Length  : {shiur.get('length', 'N/A')}",
            f"Date    : {shiur.get('date', 'N/A')}",
            f"Model   : {data.get('model', 'N/A')}",
            "=" * 65,
            "",
        ]
        transcript_lines = [f"[{s['timestamp']}] {s['text']}" for s in segments]

        txt_path = json_path.replace(f"_{OUTPUT_SUFFIX}.json", "_transcript.txt")
        with open(txt_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(header_lines + transcript_lines) + "\n")

        print(f"             saved → {os.path.basename(txt_path)}")
        saved += 1

    print(f"\nDone. {saved} text file(s) written, {reparsed} JSON(s) re-parsed.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def run_id_list(ids: list, samples_dir: str, skip_existing: bool):
    """Transcribe an explicit list of shiur IDs, same reporting as --batch."""
    init_csv()
    client = build_vertex_client()

    print(f"Transcribing {len(ids)} shiur(s): {ids}\n")

    total_cost = 0.0
    total_time = 0.0
    success_count = fail_count = 0

    for i, shiur_id in enumerate(ids, 1):
        out_file = os.path.join(samples_dir, f"{shiur_id}_{OUTPUT_SUFFIX}.json")
        if skip_existing and os.path.exists(out_file):
            print(f"[{i}/{len(ids)}] {shiur_id} — already transcribed, skipping.")
            continue

        print(f"\n[{i}/{len(ids)}] Shiur {shiur_id}")
        try:
            details = get_shiur_info(shiur_id)
            print(f"  {details.get('shiur_title', '')} | {details.get('shiur_teachers', '')} | {details.get('shiur_length', '')}")

            result, proc_time, segments = _run_transcription(client, shiur_id, details)

            costs = result["cost"]
            usage = result["usage"]
            declared_secs = length_str_to_seconds(details.get("shiur_length", "0:00"))

            append_csv_row({
                "Timestamp":                 datetime.datetime.now().isoformat(),
                "ShiurID":                   shiur_id,
                "Model":                     MODEL,
                "Input_Tokens":              usage["input_tokens"],
                "Output_Tokens":             usage["output_tokens"],
                "Thought_Tokens":            usage["thought_tokens"],
                "Total_Tokens":              usage["total_tokens"],
                "Input_Cost_USD":            f"{costs['input_cost']:.6f}",
                "Output_Cost_USD":           f"{costs['output_cost']:.6f}",
                "Thought_Cost_USD":          f"{costs['thought_cost']:.6f}",
                "Total_Cost_USD":            f"{costs['total']:.6f}",
                "Audio_Length_Declared_Sec": declared_secs,
                "Total_Time_Sec":            f"{proc_time:.2f}",
                "Segments_Count":            len(segments),
                "Success":                   True,
                "Error":                     "",
            })

            total_cost += costs["total"]
            total_time += proc_time
            success_count += 1
            print(f"  Time: {proc_time:.1f}s | ${costs['total']:.4f} | {len(segments)} segments")

        except Exception as e:
            fail_count += 1
            print(f"  FAILED: {e}")
            append_csv_row({
                "Timestamp": datetime.datetime.now().isoformat(),
                "ShiurID":   shiur_id,
                "Model":     MODEL,
                "Success":   False,
                "Error":     str(e),
            })

        if i < len(ids):
            time.sleep(2)

    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)
    print(f"  Total shiurim  : {len(ids)}")
    print(f"  Succeeded      : {success_count}")
    print(f"  Failed         : {fail_count}")
    print(f"  Total cost     : ${total_cost:.4f}")
    print(f"  Total time     : {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"  Cost log       : {CSV_PATH}")
    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(description="Transcribe YuTorah Shiurim via Vertex AI Gemini")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--shiur-id",  type=int,      help="Transcribe a single shiur by ID")
    mode.add_argument("--shiur-ids", type=int, nargs="+", metavar="ID",
                      help="Transcribe a list of shiur IDs (space-separated)")
    mode.add_argument("--ids-file",  type=str,      help="Path to a text file with one shiur ID per line")
    mode.add_argument("--pending",   action="store_true", help="Transcribe next pending shiur from queue")
    mode.add_argument("--batch",     action="store_true", help="Batch-transcribe all IDs found in samples dir")
    mode.add_argument("--extract",   action="store_true", help="Extract/repair transcripts from existing JSON files")

    parser.add_argument("--dir",          default=SAMPLES_DIR,
                        help=f"Output directory (default: {SAMPLES_DIR})")
    parser.add_argument("--samples-dir",  default=SAMPLES_DIR, help=argparse.SUPPRESS)
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip shiurim that already have a transcription JSON")
    args = parser.parse_args()

    out_dir = args.dir or args.samples_dir

    if args.extract:
        run_extract(out_dir)
    elif args.batch:
        run_batch(out_dir, args.skip_existing)
    elif args.shiur_ids:
        run_id_list(args.shiur_ids, out_dir, args.skip_existing)
    elif args.ids_file:
        with open(args.ids_file, "r", encoding="utf-8") as fh:
            ids = [int(line.strip()) for line in fh if line.strip().isdigit()]
        if not ids:
            print(f"No valid IDs found in {args.ids_file}")
            return
        run_id_list(ids, out_dir, args.skip_existing)
    elif args.pending:
        print("Fetching next pending shiur …")
        shiur_id, details = get_pending_shiur_info()
        run_single(shiur_id, details)
    else:
        print(f"Fetching details for shiur {args.shiur_id} …")
        details = get_shiur_info(args.shiur_id)
        run_single(args.shiur_id, details)


if __name__ == "__main__":
    main()
