
import json

import sys

import os

 

# Work around Windows symlink issues with HuggingFace cache

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

 

from faster_whisper import WhisperModel

 

def transcribe_with_word_timestamps(mp3_path):

    # Check if file exists

    if not os.path.exists(mp3_path):

        print(f"Error: File {mp3_path} not found.")

        return

 

    # Initialize model: large-v3-turbo from local directory

    print("Loading model...")

    model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "./whisper-large-turbo-finetuned/checkpoint-1000")

    model = WhisperModel(model_dir, device="cuda", compute_type="float16")

 

    print(f"Transcribing: {mp3_path}...")

    # key parameter: word_timestamps=True

    segments, info = model.transcribe(mp3_path, word_timestamps=True, beam_size=5)

 

    output_data = {

        "language": info.language,

        "language_probability": info.language_probability,

        "words": []

    }

 

    # Process segments and extract individual words

    for segment in segments:

        if segment.words:

            for word in segment.words:

                output_data["words"].append({

                    "word": word.word.strip(),

                    "start": round(word.start, 3),

                    "end": round(word.end, 3),

                    "probability": round(word.probability, 3)

                })

 

    # Save to JSON

    output_filename = os.path.splitext(mp3_path)[0] + "_transcript.json"

    with open(output_filename, "w", encoding="utf-8") as f:

        json.dump(output_data, f, indent=4, ensure_ascii=False)

 

    print(f"Done! Transcription saved to: {output_filename}")

    print(f"Total words transcribed: {len(output_data['words'])}")

 

if __name__ == "__main__":

    if len(sys.argv) < 2:

        print("Usage: python transcribe.py <path_to_mp3_file>")

    else:

        transcribe_with_word_timestamps(sys.argv[1])
