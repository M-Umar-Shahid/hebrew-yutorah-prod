"""
transcribe_finetuned.py
-----------------------
Transcribe YuTorah shiurim with the fine-tuned faster-whisper model.

Usage:
    python transcribe_finetuned.py --shiur-ids 745165 1113804 930889
    python transcribe_finetuned.py --ids-file ids.txt
    python transcribe_finetuned.py --shiur-ids 745165 --out-dir /my/output

Options:
    --shiur-ids ID [ID ...]   Space-separated list of shiur IDs
    --ids-file  PATH          Text file with one shiur ID per line
    --out-dir   PATH          Output directory (default: samples/)
    --skip-existing           Skip shiurim that already have an output JSON
    --model-dir PATH          Override model path (default: MODEL_DIR below)
"""

import argparse
import gc
import json
import os
import time
from typing import Dict
from urllib.parse import urlparse

import requests
import torch
import dotenv
from faster_whisper import WhisperModel

dotenv.load_dotenv()

from manager.shiur_api_manager import ShiurAPI

# ── Configuration ─────────────────────────────────────────────────────────────

MODEL_DIR   = os.environ.get(
    "FINETUNED_WHISPER_PATH",
    "/home/nofal/v10_word_level/whisper-large-turbo-finetuned-ct2",
)
AUDIO_DIR   = "inbox"
SAMPLES_DIR = "samples"

# ── Model loader (singleton) ──────────────────────────────────────────────────

_model: WhisperModel = None


def get_model(model_dir: str) -> WhisperModel:
    global _model
    if _model is not None:
        return _model
    device       = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    print(f"Loading model from {model_dir} on {device} …")
    _model = WhisperModel(model_dir, device=device, compute_type=compute_type, local_files_only=True)
    print("Model loaded.\n")
    return _model


# ── Audio download ────────────────────────────────────────────────────────────

def download_audio(audio_url: str, shiur_id: int) -> str:
    os.makedirs(AUDIO_DIR, exist_ok=True)
    filename = os.path.basename(urlparse(audio_url).path) or f"audio_{shiur_id}.mp3"
    filepath = os.path.join(AUDIO_DIR, filename)
    if os.path.exists(filepath):
        print(f"  Cached  : {filepath} ({os.path.getsize(filepath)/1024/1024:.1f} MB)")
        return filepath
    print(f"  Downloading: {audio_url}")
    resp = requests.get(audio_url, stream=True, timeout=300)
    resp.raise_for_status()
    with open(filepath, "wb") as fh:
        for chunk in resp.iter_content(chunk_size=8192):
            if chunk:
                fh.write(chunk)
    print(f"  Downloaded : {filepath} ({os.path.getsize(filepath)/1024/1024:.1f} MB)")
    return filepath


# ── Transcription ─────────────────────────────────────────────────────────────

def transcribe(model: WhisperModel, audio_path: str) -> tuple:
    """Returns (output_dict, duration_seconds)."""
    segments_iter, info = model.transcribe(audio_path, word_timestamps=True, beam_size=5)

    words = []
    for seg in segments_iter:
        if seg.words:
            for w in seg.words:
                words.append({
                    "word":        w.word.strip(),
                    "start":       round(w.start, 3),
                    "end":         round(w.end, 3),
                    "probability": round(w.probability, 3),
                })

    duration = float(getattr(info, "duration", None) or
                     (words[-1]["end"] if words else 0.0))

    return {
        "language":             info.language,
        "language_probability": info.language_probability,
        "words":                words,
    }, duration


# ── Per-shiur runner ──────────────────────────────────────────────────────────

def process_shiur(shiur_id: int, model: WhisperModel, out_dir: str) -> bool:
    print(f"\n{'='*60}")
    print(f"  Shiur ID : {shiur_id}")

    api = ShiurAPI()
    details = api.get_shiur_details(shiur_id)
    if not details or not details.get("shiur_url"):
        print(f"  ERROR: no audio URL found for shiur {shiur_id}")
        return False

    print(f"  Title    : {details.get('shiur_title', 'N/A')}")
    print(f"  Teacher  : {details.get('shiur_teachers', 'N/A')}")
    print(f"  Length   : {details.get('shiur_length', 'N/A')}")

    start = time.time()
    try:
        audio_path = download_audio(details["shiur_url"], shiur_id)
        result, duration = transcribe(model, audio_path)
        elapsed = time.time() - start

        output = {
            "shiur_id": shiur_id,
            "shiur": {
                "title":   details.get("shiur_title", ""),
                "teacher": details.get("shiur_teachers", ""),
                "length":  details.get("shiur_length", ""),
                "date":    details.get("shiur_date", ""),
            },
            **result,
            "timing": {
                "audio_duration_sec": round(duration, 2),
                "elapsed_sec":        round(elapsed, 2),
            },
        }

        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{shiur_id}_finetuned_word.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(output, fh, ensure_ascii=False, indent=2)

        print(f"  Words    : {len(result['words'])}")
        print(f"  Duration : {duration:.1f}s  |  Elapsed: {elapsed:.1f}s")
        print(f"  Saved    : {out_path}")
        return True

    except Exception as e:
        print(f"  FAILED: {e}")
        return False


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Transcribe YuTorah shiurim with the fine-tuned faster-whisper model"
    )

    id_group = parser.add_mutually_exclusive_group(required=True)
    id_group.add_argument("--shiur-ids", type=int, nargs="+", metavar="ID",
                          help="Space-separated list of shiur IDs")
    id_group.add_argument("--ids-file",  type=str,
                          help="Text file with one shiur ID per line")

    parser.add_argument("--out-dir",       default=SAMPLES_DIR,
                        help=f"Output directory (default: {SAMPLES_DIR})")
    parser.add_argument("--model-dir",     default=MODEL_DIR,
                        help=f"Path to the CTranslate2 model (default: {MODEL_DIR})")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip shiurim that already have an output JSON")
    args = parser.parse_args()

    if args.shiur_ids:
        ids = args.shiur_ids
    else:
        with open(args.ids_file, "r", encoding="utf-8") as fh:
            ids = [int(l.strip()) for l in fh if l.strip().isdigit()]
        if not ids:
            print(f"No valid IDs found in {args.ids_file}")
            return

    print(f"Shiur IDs  : {ids}")
    print(f"Output dir : {args.out_dir}")
    print(f"Model      : {args.model_dir}\n")

    model = get_model(args.model_dir)

    success = fail = 0
    total_start = time.time()

    for i, shiur_id in enumerate(ids, 1):
        out_path = os.path.join(args.out_dir, f"{shiur_id}_finetuned_word.json")
        if args.skip_existing and os.path.exists(out_path):
            print(f"[{i}/{len(ids)}] {shiur_id} — skipping (already exists).")
            continue

        print(f"\n[{i}/{len(ids)}]", end="")
        ok = process_shiur(shiur_id, model, args.out_dir)
        if ok:
            success += 1
        else:
            fail += 1

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"  Total    : {len(ids)}")
    print(f"  Success  : {success}")
    print(f"  Failed   : {fail}")
    print(f"  Time     : {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    print(f"{'='*60}")

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
