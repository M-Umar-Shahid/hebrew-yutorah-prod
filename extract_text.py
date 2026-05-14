import json
import sys
import os
import re

def extract_text(input_path):
    """
    Extracts words from a transcription JSON and saves them to a text file.
    No timestamps, brackets, commas, or punctuation.
    """
    if not os.path.exists(input_path):
        print(f"Error: File {input_path} does not exist.")
        return

    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        words_data = []
        # Support both {"words": [...]} and a direct list [...]
        if isinstance(data, dict):
            words_data = data.get("words", [])
        elif isinstance(data, list):
            words_data = data
            
        if not words_data:
            print("No words found in JSON.")
            return

        words = []
        for item in words_data:
            if isinstance(item, dict):
                word = item.get("word", "")
            elif isinstance(item, str):
                word = item
            else:
                continue

            if word:
                # Remove punctuation as requested ("no commas or anything")
                # We keep alphanumeric characters and Hebrew characters
                # \w matches English letters and digits. \u0590-\u05FF covers Hebrew.
                clean_word = re.sub(r'[^\w\u0590-\u05FF]', '', word)
                if clean_word.strip():
                    words.append(clean_word.strip())
        
        # Join with a single space to form the "sentence form" (actually a continuous stream)
        output_text = " ".join(words)
        
        # Determine output filename (same name, .txt extension)
        output_path = os.path.splitext(input_path)[0] + ".txt"
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(output_text)
            
        print(f"Success! Extracted text ({len(words)} words) saved to: {output_path}")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 extract_text.py <path_to_json>")
    else:
        extract_text(sys.argv[1])
