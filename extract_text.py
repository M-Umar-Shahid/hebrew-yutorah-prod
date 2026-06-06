import json
import sys
import os
import re

def extract_text(input_path):
    """
    Extracts transcription text from JSON files and saves to .txt.
    Supports:
    - Gemini transcription: JSON with "transcript" field (plain text)
    - Word-level transcription: JSON with "words" array (word objects with timestamps)
    """
    if not os.path.exists(input_path):
        print(f"Error: File {input_path} does not exist.")
        return

    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        output_text = None

        # Check if this is a Gemini transcription (has "transcript" field)
        if isinstance(data, dict) and "transcript" in data:
            output_text = data.get("transcript", "").strip()
            if output_text:
                print(f"Extracted Gemini transcript ({len(output_text)} chars)")

        # Otherwise, try to extract from words array
        if not output_text:
            words_data = []
            if isinstance(data, dict):
                words_data = data.get("words", [])
            elif isinstance(data, list):
                words_data = data

            if words_data:
                words = []
                for item in words_data:
                    if isinstance(item, dict):
                        word = item.get("word", "")
                    elif isinstance(item, str):
                        word = item
                    else:
                        continue

                    if word.strip():
                        words.append(word.strip())

                output_text = " ".join(words)
                print(f"Extracted word-level transcript ({len(words)} words)")

        if not output_text:
            print("Error: No transcript or words found in JSON.")
            return

        # Determine output filename (same name, .txt extension)
        output_path = os.path.splitext(input_path)[0] + ".txt"
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(output_text)

        print(f"Success! Text saved to: {output_path}")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 extract_text.py <path_to_json>")
    else:
        extract_text(sys.argv[1])