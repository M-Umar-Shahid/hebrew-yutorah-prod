"""
extract_text.py
---------------
Extract text from transcription JSONs (Whisper or Gemini).

Plain text (no timestamps):
    python3 extract_text.py <file.json>
    python3 extract_text.py <directory/>

With word-level timestamps (Whisper only):
    python3 extract_text.py <file.json>   --timestamps
    python3 extract_text.py <directory/> --timestamps

With segment-level timestamps (Gemini or Whisper segments):
    python3 extract_text.py <file.json>   --segments
    python3 extract_text.py <directory/> --segments
"""

import argparse
import json
import os
import re
import sys


def seconds_to_ts(seconds: float) -> str:
    s = int(seconds)
    m, s = divmod(s, 60)
    frac = seconds - int(seconds)
    return f"{m:02d}:{s:02d}.{int(frac * 100):02d}"


def clean_word(word: str) -> str:
    return re.sub(r"[^\w֐-׿'.,!?;:]", "", word).strip()


# ── Extraction modes ──────────────────────────────────────────────────────────

def extract_plain(data: dict) -> str:
    """Return space-joined plain words, no timestamps."""
    words = []
    word_ts = data.get("word_timestamps", [])
    if word_ts:
        for item in word_ts:
            w = clean_word(item.get("word", ""))
            if w:
                words.append(w)
    else:
        for seg in data.get("transcript", []):
            for token in seg.get("text", "").split():
                w = clean_word(token)
                if w:
                    words.append(w)
    return " ".join(words)


def extract_word_timestamps(data: dict) -> str:
    """
    Word-level timestamps from word_timestamps array (Whisper).
    Format: [MM:SS.cc]  word
    """
    word_ts = data.get("word_timestamps", [])
    if not word_ts:
        return ""
    lines = []
    for item in word_ts:
        w = item.get("word", "").strip()
        start = item.get("start", 0.0)
        if w:
            lines.append(f"[{seconds_to_ts(start)}]  {w}")
    return "\n".join(lines)


def extract_segment_timestamps(data: dict) -> str:
    """
    Segment-level timestamps from transcript array (Gemini or Whisper).
    Format: [MM:SS] sentence text
    """
    segments = data.get("transcript", [])
    if not segments:
        return ""
    lines = []
    for seg in segments:
        ts   = seg.get("timestamp", "")
        text = seg.get("text", "").strip()
        if text:
            lines.append(f"[{ts}] {text}")
    return "\n".join(lines)


# ── File processor ────────────────────────────────────────────────────────────

def process_file(input_path: str, mode: str) -> bool:
    try:
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"  ERROR {os.path.basename(input_path)}: {e}")
        return False

    if not isinstance(data, dict):
        print(f"  SKIP  {os.path.basename(input_path)} — unexpected JSON format")
        return False

    if mode == "timestamps":
        content = extract_word_timestamps(data)
        if not content:
            print(f"  SKIP  {os.path.basename(input_path)} — no word_timestamps found (Whisper files only)")
            return False
        suffix = "_word_ts.txt"
    elif mode == "segments":
        content = extract_segment_timestamps(data)
        if not content:
            print(f"  SKIP  {os.path.basename(input_path)} — no transcript segments found")
            return False
        suffix = "_segments.txt"
    else:
        content = extract_plain(data)
        if not content:
            print(f"  SKIP  {os.path.basename(input_path)} — no text found")
            return False
        suffix = ".txt"

    base        = os.path.splitext(input_path)[0]
    output_path = base + suffix
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)

    word_count = len(content.split("\n") if mode == "timestamps" else content.split())
    label      = "words" if mode == "timestamps" else ("segments" if mode == "segments" else "words")
    print(f"  OK    {os.path.basename(input_path)} → {os.path.basename(output_path)}  ({word_count} {label})")
    return True


def process_directory(dir_path: str, mode: str):
    json_files = sorted(f for f in os.listdir(dir_path) if f.endswith(".json"))
    if not json_files:
        print(f"No JSON files found in {dir_path}/")
        return

    print(f"Processing {len(json_files)} file(s) in {dir_path}/  [mode: {mode}]\n")
    ok = fail = 0
    for fname in json_files:
        success = process_file(os.path.join(dir_path, fname), mode)
        ok   += success
        fail += not success

    print(f"\nDone. {ok} extracted, {fail} skipped/failed.")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract text from Whisper / Gemini transcription JSONs"
    )
    parser.add_argument("target", help="JSON file or directory to process")

    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--timestamps", action="store_true",
        help="Word-level timestamps [MM:SS.cc] word  (Whisper word_timestamps only)"
    )
    mode_group.add_argument(
        "--segments", action="store_true",
        help="Segment-level timestamps [MM:SS] text  (Gemini or Whisper segments)"
    )

    args = parser.parse_args()
    mode = "timestamps" if args.timestamps else ("segments" if args.segments else "plain")

    if os.path.isdir(args.target):
        process_directory(args.target, mode)
    elif os.path.isfile(args.target):
        process_file(args.target, mode)
    else:
        print(f"Error: '{args.target}' is not a valid file or directory.")
        sys.exit(1)
