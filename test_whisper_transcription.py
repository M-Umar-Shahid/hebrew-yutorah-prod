"""
test_whisper_transcription.py
-----------------------------
Transcribe YuTorah shiurim with word-level timestamps.

  OpenAI Whisper-1 API (cloud, word-level):
    python test_whisper_transcription.py --whisper-api --shiur-id 1065428
    python test_whisper_transcription.py --whisper-api --batch

  Local HuggingFace Whisper (word-level):
    python test_whisper_transcription.py --whisper-local --shiur-id 1065428
    python test_whisper_transcription.py --whisper-local --batch

  Batch options:
    --batch --skip-existing   skip shiurim that already have a JSON output
    --batch --dir path/to/dir scan a different directory for shiur IDs

Setup:
  OPENAI_API_KEY must be set in .env for --whisper-api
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

dotenv.load_dotenv()

from manager.shiur_api_manager import ShiurAPI

# ── Config ────────────────────────────────────────────────────────────────────

OPENAI_API_KEY        = os.environ.get("OPENAI_API_KEY", "")
LOCAL_WHISPER_MODEL   = os.environ.get("WHISPER_MODEL", "openai/whisper-large-v3-turbo")
FINETUNED_MODEL_PATH  = os.environ.get("FINETUNED_WHISPER_PATH", "/home/nofal/v10_word_level/whisper-large-turbo-finetuned-ct2")

SAMPLES_DIR = "samples"
AUDIO_DIR   = "inbox"
CSV_PATH    = os.path.join(SAMPLES_DIR, "whisper_performance.csv")

# OpenAI Whisper API: $0.006 per minute of audio
WHISPER_API_PRICE_PER_MIN = 0.006

CSV_HEADERS = [
    "Timestamp", "ShiurID", "Model", "Backend",
    "Audio_Duration_Sec", "Total_Time_Sec",
    "Cost_USD", "Segments_Count", "Word_Count",
    "Success", "Error",
]

# ── Shared helpers ────────────────────────────────────────────────────────────

def seconds_to_mmss(seconds: float) -> str:
    if not seconds:
        return "00:00"
    s = int(seconds)
    m, s = divmod(s, 60)
    return f"{m:02d}:{s:02d}"


def length_str_to_seconds(length: str) -> int:
    parts = [int(p) for p in (length or "").split(":") if p.isdigit()]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return 0


def group_words_into_segments(words: list) -> list:
    """Group flat word-level timestamps into readable sentence segments."""
    segments = []
    current_words = []
    current_start = None

    for w in words:
        text = w.get("word", "").strip()
        start = w.get("start", 0.0)
        if not text:
            continue
        if current_start is None:
            current_start = start
        current_words.append(text)
        if text.endswith((".", "!", "?", "...")) or len(current_words) >= 20:
            segments.append({
                "timestamp": seconds_to_mmss(current_start),
                "text": " ".join(current_words),
            })
            current_words = []
            current_start = None

    if current_words:
        segments.append({
            "timestamp": seconds_to_mmss(current_start),
            "text": " ".join(current_words),
        })
    return segments


def get_shiur_info(shiur_id: int) -> dict:
    api = ShiurAPI()
    details = api.get_shiur_details(shiur_id)
    if not details:
        raise RuntimeError(f"No details found for shiur {shiur_id}")
    if not details.get("shiur_url"):
        raise RuntimeError(f"No audio URL for shiur {shiur_id}")
    return details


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


def extract_ids_from_samples(samples_dir: str) -> list:
    ids = set()
    for fname in os.listdir(samples_dir):
        if fname.endswith(".json"):
            m = re.match(r"^(\d+)", fname)
            if m:
                ids.add(int(m.group(1)))
    return sorted(ids)


def init_csv():
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CSV_HEADERS)


def append_csv_row(row: dict):
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=CSV_HEADERS, extrasaction="ignore").writerow(row)


def save_result(result: dict, suffix: str) -> str:
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    path = os.path.join(SAMPLES_DIR, f"{result['shiur_id']}_{suffix}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(f"  Saved → {path}")
    return path


def print_header(shiur_id: int, details: dict, backend: str):
    print("\n" + "=" * 65)
    print(f"  Shiur ID : {shiur_id}")
    print(f"  Title    : {details.get('shiur_title', 'N/A')}")
    print(f"  Teacher  : {details.get('shiur_teachers', 'N/A')}")
    print(f"  Length   : {details.get('shiur_length', 'N/A')}")
    print(f"  Backend  : {backend}")
    print("=" * 65)


# ── Backend 1: OpenAI Whisper API ─────────────────────────────────────────────

def transcribe_openai_api(audio_path: str) -> dict:
    """Cloud Whisper-1 with word + segment level timestamps."""
    try:
        import openai
    except ImportError:
        raise RuntimeError("openai package not installed. Run: pip install openai")

    if not OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY not set. Uncomment it in .env and reload."
        )

    size_mb = os.path.getsize(audio_path) / 1024 / 1024
    if size_mb > 25:
        raise RuntimeError(
            f"File is {size_mb:.1f} MB — OpenAI Whisper API limit is 25 MB."
        )

    client = openai.OpenAI(api_key=OPENAI_API_KEY)
    print(f"  Calling OpenAI Whisper-1 ({size_mb:.1f} MB) …")

    with open(audio_path, "rb") as f:
        response = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            response_format="verbose_json",
            timestamp_granularities=["word", "segment"],
        )

    word_timestamps = [
        {"word": w.word, "start": round(w.start, 3), "end": round(w.end, 3)}
        for w in (response.words or [])
    ]
    # Use API-provided segments for sentence-level transcript
    segments = [
        {"timestamp": seconds_to_mmss(s.start), "text": s.text.strip()}
        for s in (response.segments or [])
    ]
    # Fall back to grouping words if segments are empty
    if not segments and word_timestamps:
        segments = group_words_into_segments(word_timestamps)

    audio_duration = float(getattr(response, "duration", 0) or 0)

    return {
        "model":              "whisper-1",
        "backend":            "openai_api",
        "transcript":         segments,
        "word_timestamps":    word_timestamps,
        "audio_duration_sec": audio_duration,
        "cost":               {"total": round((audio_duration / 60) * WHISPER_API_PRICE_PER_MIN, 6)},
    }


# ── Backend 2: Local HuggingFace Whisper ──────────────────────────────────────

_hf_pipeline = None


def get_hf_pipeline():
    global _hf_pipeline
    if _hf_pipeline is not None:
        return _hf_pipeline

    try:
        import torch
        from transformers import pipeline as hf_pipeline
    except ImportError:
        raise RuntimeError("transformers / torch not installed")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype  = torch.float16 if device == "cuda" else torch.float32
    print(f"  Loading '{LOCAL_WHISPER_MODEL}' on {device} …")

    _hf_pipeline = hf_pipeline(
        "automatic-speech-recognition",
        model=LOCAL_WHISPER_MODEL,
        torch_dtype=dtype,
        device=device,
    )
    return _hf_pipeline


def transcribe_hf_local(audio_path: str) -> dict:
    """Local HuggingFace Whisper with word-level timestamps."""
    pipe = get_hf_pipeline()
    size_mb = os.path.getsize(audio_path) / 1024 / 1024
    print(f"  Transcribing locally ({size_mb:.1f} MB) …")

    result = pipe(
        audio_path,
        return_timestamps="word",
        chunk_length_s=30,
        stride_length_s=5,
        generate_kwargs={"language": "english", "task": "transcribe"},
    )

    chunks = result.get("chunks", [])
    word_timestamps = [
        {
            "word":  c["text"].strip(),
            "start": round(c["timestamp"][0], 3) if c["timestamp"] else 0.0,
            "end":   round(c["timestamp"][1], 3) if (c["timestamp"] and c["timestamp"][1]) else (round(c["timestamp"][0], 3) if c["timestamp"] else 0.0),
        }
        for c in chunks
        if c["text"].strip()
    ]
    segments = group_words_into_segments(word_timestamps)
    audio_duration = word_timestamps[-1]["end"] if word_timestamps else 0.0

    return {
        "model":              LOCAL_WHISPER_MODEL,
        "backend":            "local_huggingface",
        "transcript":         segments,
        "word_timestamps":    word_timestamps,
        "audio_duration_sec": audio_duration,
        "cost":               {"total": 0.0},
    }


# ── Backend 3: Fine-tuned faster-whisper (CTranslate2) ───────────────────────

_fw_model = None


def get_fw_model():
    global _fw_model
    if _fw_model is not None:
        return _fw_model

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise RuntimeError("faster-whisper not installed. Run: pip install faster-whisper")

    if not os.path.isdir(FINETUNED_MODEL_PATH):
        raise RuntimeError(
            f"Fine-tuned model not found at '{FINETUNED_MODEL_PATH}'. "
            "Set FINETUNED_WHISPER_PATH in .env to override."
        )

    import torch
    device       = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    print(f"  Loading fine-tuned faster-whisper from {FINETUNED_MODEL_PATH} on {device} …")

    _fw_model = WhisperModel(
        FINETUNED_MODEL_PATH,
        device=device,
        compute_type=compute_type,
        local_files_only=True,
    )
    return _fw_model


def transcribe_finetuned(audio_path: str) -> dict:
    """Fine-tuned faster-whisper (CTranslate2) with word-level timestamps."""
    model = get_fw_model()
    size_mb = os.path.getsize(audio_path) / 1024 / 1024
    print(f"  Transcribing with fine-tuned model ({size_mb:.1f} MB) …")

    segments_iter, info = model.transcribe(audio_path, word_timestamps=True, beam_size=5)

    word_timestamps = []
    for seg in segments_iter:
        if seg.words:
            for w in seg.words:
                word_timestamps.append({
                    "word":  w.word.strip(),
                    "start": round(w.start, 3),
                    "end":   round(w.end, 3),
                    "probability": round(w.probability, 3),
                })

    audio_duration = float(getattr(info, "duration", None) or
                           (word_timestamps[-1]["end"] if word_timestamps else 0.0))

    segments = group_words_into_segments(word_timestamps)

    return {
        "model":              FINETUNED_MODEL_PATH,
        "backend":            "finetuned_faster_whisper",
        "transcript":         segments,
        "word_timestamps":    word_timestamps,
        "audio_duration_sec": audio_duration,
        "cost":               {"total": 0.0},
    }


# ── Core run (single shiur) ───────────────────────────────────────────────────

def _suffix_for(backend: str) -> str:
    return {"openai_api": "whisper_api_word",
            "local_huggingface": "whisper_local_word",
            "finetuned_faster_whisper": "whisper_finetuned_word"}[backend]


def _model_name_for(backend: str) -> str:
    return {"openai_api": "whisper-1",
            "local_huggingface": LOCAL_WHISPER_MODEL,
            "finetuned_faster_whisper": FINETUNED_MODEL_PATH}[backend]


def _transcribe(backend: str, audio_path: str) -> dict:
    if backend == "openai_api":
        return transcribe_openai_api(audio_path)
    if backend == "local_huggingface":
        return transcribe_hf_local(audio_path)
    return transcribe_finetuned(audio_path)


def run_single(shiur_id: int, details: dict, backend: str):
    init_csv()
    print_header(shiur_id, details, backend)
    proc_start = time.time()
    model_name = _model_name_for(backend)
    suffix     = _suffix_for(backend)

    try:
        audio_path = download_audio(details["shiur_url"], shiur_id)
        info = _transcribe(backend, audio_path)

        proc_time = time.time() - proc_start
        result = {
            "shiur_id": shiur_id,
            "shiur": {
                "id":      shiur_id,
                "title":   details.get("shiur_title", ""),
                "teacher": details.get("shiur_teachers", ""),
                "length":  details.get("shiur_length", ""),
                "date":    details.get("shiur_date", ""),
            },
            **info,
            "timing": {"total_time_sec": round(proc_time, 2)},
        }
        save_result(result, suffix)

    except Exception as e:
        append_csv_row({
            "Timestamp": datetime.datetime.now().isoformat(),
            "ShiurID":   shiur_id,
            "Model":     model_name,
            "Backend":   backend,
            "Success":   False,
            "Error":     str(e),
        })
        raise

    segments = info["transcript"]
    words    = info["word_timestamps"]

    print("\n" + "=" * 65)
    print("TRANSCRIPT  (sentence-level)")
    print("=" * 65)
    for seg in segments:
        print(f"[{seg['timestamp']}] {seg['text']}")

    print("\n" + "=" * 65)
    print("WORD TIMESTAMPS  (first 10)")
    print("=" * 65)
    for w in words[:10]:
        print(f"  [{w['start']:>7.3f}s → {w['end']:.3f}s]  {w['word']}")
    if len(words) > 10:
        print(f"  … {len(words) - 10} more words")

    print("\n" + "=" * 65)
    print("REPORT")
    print("=" * 65)
    print(f"  Model          : {info['model']} ({backend})")
    print(f"  Audio duration : {info['audio_duration_sec']:.1f} s")
    print(f"  Total time     : {proc_time:.1f} s")
    print(f"  Segments       : {len(segments)}")
    print(f"  Words          : {len(words)}")
    print(f"  Cost           : ${info['cost']['total']:.6f}")
    print(f"  Log            : {CSV_PATH}")
    print("=" * 65)

    append_csv_row({
        "Timestamp":          datetime.datetime.now().isoformat(),
        "ShiurID":            shiur_id,
        "Model":              info["model"],
        "Backend":            backend,
        "Audio_Duration_Sec": f"{info['audio_duration_sec']:.1f}",
        "Total_Time_Sec":     f"{proc_time:.2f}",
        "Cost_USD":           f"{info['cost']['total']:.6f}",
        "Segments_Count":     len(segments),
        "Word_Count":         len(words),
        "Success":            True,
        "Error":              "",
    })


# ── Batch mode ────────────────────────────────────────────────────────────────

def run_batch(backend: str, samples_dir: str, skip_existing: bool):
    init_csv()
    suffix     = _suffix_for(backend)
    model_name = _model_name_for(backend)

    ids = extract_ids_from_samples(samples_dir)
    if not ids:
        print(f"No shiur IDs found in {samples_dir}/")
        return

    print(f"Found {len(ids)} shiur IDs: {ids}\n")

    if backend == "local_huggingface":
        get_hf_pipeline()
    elif backend == "finetuned_faster_whisper":
        get_fw_model()

    total_cost = total_time = 0.0
    success_count = fail_count = 0

    for i, shiur_id in enumerate(ids, 1):
        out_file = os.path.join(samples_dir, f"{shiur_id}_{suffix}.json")
        if skip_existing and os.path.exists(out_file):
            print(f"[{i}/{len(ids)}] {shiur_id} — skipping (already exists).")
            continue

        print(f"\n[{i}/{len(ids)}] Shiur {shiur_id}")
        proc_start = time.time()

        try:
            details    = get_shiur_info(shiur_id)
            audio_path = download_audio(details["shiur_url"], shiur_id)
            info       = _transcribe(backend, audio_path)

            proc_time = time.time() - proc_start
            result = {
                "shiur_id": shiur_id,
                "shiur": {
                    "id":      shiur_id,
                    "title":   details.get("shiur_title", ""),
                    "teacher": details.get("shiur_teachers", ""),
                    "length":  details.get("shiur_length", ""),
                    "date":    details.get("shiur_date", ""),
                },
                **info,
                "timing": {"total_time_sec": round(proc_time, 2)},
            }
            save_result(result, suffix)

            append_csv_row({
                "Timestamp":          datetime.datetime.now().isoformat(),
                "ShiurID":            shiur_id,
                "Model":              info["model"],
                "Backend":            backend,
                "Audio_Duration_Sec": f"{info['audio_duration_sec']:.1f}",
                "Total_Time_Sec":     f"{proc_time:.2f}",
                "Cost_USD":           f"{info['cost']['total']:.6f}",
                "Segments_Count":     len(info["transcript"]),
                "Word_Count":         len(info["word_timestamps"]),
                "Success":            True,
                "Error":              "",
            })

            total_cost += info["cost"]["total"]
            total_time += proc_time
            success_count += 1
            print(f"  Time: {proc_time:.1f}s | ${info['cost']['total']:.4f} | "
                  f"{len(info['transcript'])} segments | {len(info['word_timestamps'])} words")

        except Exception as e:
            fail_count += 1
            print(f"  FAILED: {e}")
            append_csv_row({
                "Timestamp": datetime.datetime.now().isoformat(),
                "ShiurID":   shiur_id,
                "Model":     model_name,
                "Backend":   backend,
                "Success":   False,
                "Error":     str(e),
            })

        if i < len(ids) and backend == "openai_api":
            time.sleep(1)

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


# ── ID-list mode ─────────────────────────────────────────────────────────────

def run_id_list(backend: str, ids: list, samples_dir: str, skip_existing: bool):
    """Transcribe an explicit list of shiur IDs, same reporting as --batch."""
    init_csv()
    suffix     = _suffix_for(backend)
    model_name = _model_name_for(backend)

    print(f"Transcribing {len(ids)} shiur(s): {ids}\n")

    if backend == "local_huggingface":
        get_hf_pipeline()
    elif backend == "finetuned_faster_whisper":
        get_fw_model()

    total_cost = total_time = 0.0
    success_count = fail_count = 0

    for i, shiur_id in enumerate(ids, 1):
        out_file = os.path.join(samples_dir, f"{shiur_id}_{suffix}.json")
        if skip_existing and os.path.exists(out_file):
            print(f"[{i}/{len(ids)}] {shiur_id} — skipping (already exists).")
            continue

        print(f"\n[{i}/{len(ids)}] Shiur {shiur_id}")
        proc_start = time.time()

        try:
            details    = get_shiur_info(shiur_id)
            audio_path = download_audio(details["shiur_url"], shiur_id)
            info       = _transcribe(backend, audio_path)

            proc_time = time.time() - proc_start
            result = {
                "shiur_id": shiur_id,
                "shiur": {
                    "id":      shiur_id,
                    "title":   details.get("shiur_title", ""),
                    "teacher": details.get("shiur_teachers", ""),
                    "length":  details.get("shiur_length", ""),
                    "date":    details.get("shiur_date", ""),
                },
                **info,
                "timing": {"total_time_sec": round(proc_time, 2)},
            }
            save_result(result, suffix)

            append_csv_row({
                "Timestamp":          datetime.datetime.now().isoformat(),
                "ShiurID":            shiur_id,
                "Model":              info["model"],
                "Backend":            backend,
                "Audio_Duration_Sec": f"{info['audio_duration_sec']:.1f}",
                "Total_Time_Sec":     f"{proc_time:.2f}",
                "Cost_USD":           f"{info['cost']['total']:.6f}",
                "Segments_Count":     len(info["transcript"]),
                "Word_Count":         len(info["word_timestamps"]),
                "Success":            True,
                "Error":              "",
            })

            total_cost += info["cost"]["total"]
            total_time += proc_time
            success_count += 1
            print(f"  Time: {proc_time:.1f}s | ${info['cost']['total']:.4f} | "
                  f"{len(info['transcript'])} segments | {len(info['word_timestamps'])} words")

        except Exception as e:
            fail_count += 1
            print(f"  FAILED: {e}")
            append_csv_row({
                "Timestamp": datetime.datetime.now().isoformat(),
                "ShiurID":   shiur_id,
                "Model":     model_name,
                "Backend":   backend,
                "Success":   False,
                "Error":     str(e),
            })

        if i < len(ids) and backend == "openai_api":
            time.sleep(1)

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


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Transcribe YuTorah Shiurim with word-level timestamps"
    )

    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--whisper-api",       action="store_true",
                         help="OpenAI Whisper-1 cloud API (word-level)")
    backend.add_argument("--whisper-local",     action="store_true",
                         help="Local HuggingFace Whisper model (word-level)")
    backend.add_argument("--whisper-finetuned", action="store_true",
                         help=f"Fine-tuned faster-whisper CTranslate2 model (FINETUNED_WHISPER_PATH or default {FINETUNED_MODEL_PATH})")

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--shiur-id",  type=int, help="Transcribe a single shiur by ID")
    mode.add_argument("--shiur-ids", type=int, nargs="+", metavar="ID",
                      help="Transcribe a list of shiur IDs (space-separated)")
    mode.add_argument("--ids-file",  type=str,
                      help="Path to a text file with one shiur ID per line")
    mode.add_argument("--batch",     action="store_true",
                      help="Batch-transcribe all IDs found in samples dir")

    parser.add_argument("--dir",           default=SAMPLES_DIR,
                        help=f"Output directory (default: {SAMPLES_DIR})")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip shiurim that already have a transcription JSON")

    args    = parser.parse_args()
    if args.whisper_api:
        backend = "openai_api"
    elif args.whisper_local:
        backend = "local_huggingface"
    else:
        backend = "finetuned_faster_whisper"

    if args.batch:
        run_batch(backend, args.dir, args.skip_existing)
    elif args.shiur_ids:
        run_id_list(backend, args.shiur_ids, args.dir, args.skip_existing)
    elif args.ids_file:
        with open(args.ids_file, "r", encoding="utf-8") as fh:
            ids = [int(line.strip()) for line in fh if line.strip().isdigit()]
        if not ids:
            print(f"No valid IDs found in {args.ids_file}")
            return
        run_id_list(backend, ids, args.dir, args.skip_existing)
    else:
        details = get_shiur_info(args.shiur_id)
        run_single(args.shiur_id, details, backend)


if __name__ == "__main__":
    main()
