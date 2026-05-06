import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from utils.logger import get_logger
from services.summary_service import GeminiSummaryGenerator
from manager.shiur_api_manager import ShiurAPI
from core.config import settings

logger = get_logger(__name__, "local_summary_generation.log")

# Initialize summary generator
_gemini_api_key = os.getenv("GEMINI_API_KEY", "")
summary_generator = None
if _gemini_api_key:
    try:
        summary_generator = GeminiSummaryGenerator(_gemini_api_key)
        logger.info(f"Summary generator initialized (model: {summary_generator.model})")
    except Exception as e:
        logger.error(f"Summary generator init failed: {e}")
else:
    logger.error("GEMINI_API_KEY not set — cannot generate summaries.")

def process_single_file(input_filepath: str, output_filepath: str, api: ShiurAPI = None):
    """Process a single transcription file to generate a summary."""
    filename = os.path.basename(input_filepath)
    # Extract audio_id from filename, assuming format like {audio_id}_transcript.json
    audio_id = filename.split('_')[0] if '_' in filename else filename.split('.')[0]
    
    logger.info(f"{audio_id}: Starting summary generation for {filename}")
    start_time = time.time()

    try:
        with open(input_filepath, 'r', encoding='utf-8') as f:
            transcription_data = json.load(f)
            
        # Extract words based on typical structure
        if isinstance(transcription_data, dict):
            words = transcription_data.get("words", [])
        elif isinstance(transcription_data, list):
            words = transcription_data
        else:
            logger.error(f"{audio_id}: Unsupported JSON structure in {filename}")
            return (audio_id, False, 0)
            
        if not words:
            logger.warning(f"{audio_id}: No words found in {filename}")
            return (audio_id, False, 0)
            
        shiur_details = {}
        if api and audio_id:
            try:
                shiur_details = api.get_shiur_details(audio_id)
                logger.info(f"{audio_id}: Fetched shiur details — title='{shiur_details.get('shiur_title', '')}'")
            except Exception as e:
                logger.warning(f"{audio_id}: Could not fetch shiur details: {e}. Proceeding without metadata.")

        if summary_generator:
            summary_result = summary_generator.generate(words, audio_id, shiur_details=shiur_details)
            if summary_result:
                if "data" in summary_result:
                    llm_data = summary_result["data"]
                else:
                    llm_data = {"summary": summary_result.get("text", "")}

                # Merge all LLM fields into the output
                if isinstance(transcription_data, list):
                    transcription_data = {"words": transcription_data}

                for key, value in llm_data.items():
                    transcription_data[key] = value
                
                # Save the updated data
                os.makedirs(os.path.dirname(output_filepath), exist_ok=True)
                with open(output_filepath, "w", encoding="utf-8") as f:
                    json.dump(transcription_data, f, ensure_ascii=False, indent=2)
                
                elapsed = time.time() - start_time
                logger.info(f"{audio_id}: Generated summary saved to {output_filepath} in {elapsed:.2f}s")
                return (audio_id, True, elapsed)
            else:
                logger.error(f"{audio_id}: Summary generation failed or returned None")
                return (audio_id, False, 0)
        else:
            logger.error(f"{audio_id}: Summary generator is not available.")
            return (audio_id, False, 0)

    except Exception as e:
        logger.error(f"{audio_id}: Unexpected error processing {filename}: {e}")
        return (audio_id, False, 0)

def main():
    parser = argparse.ArgumentParser(description="Local summary generation service")
    parser.add_argument('--input-dir', type=str, default="my_refined_results", help='Directory containing transcription JSON files')
    parser.add_argument('--output-dir', type=str, default="my_refined_results_with_summaries", help='Directory to save JSON files with summaries')
    parser.add_argument('--max-workers', type=int, default=1, help='Number of parallel workers')
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir
    max_workers = args.max_workers

    if not os.path.exists(input_dir):
        logger.error(f"Input directory does not exist: {input_dir}")
        return

    json_files = [f for f in os.listdir(input_dir) if f.endswith('.json') and os.path.isfile(os.path.join(input_dir, f))]
    logger.info(f"Found {len(json_files)} JSON files in {input_dir}")

    if not json_files:
        logger.info("Nothing to process.")
        return

    os.makedirs(output_dir, exist_ok=True)

    api = ShiurAPI()

    success_count = 0
    failure_count = 0
    total_time = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for filename in json_files:
            input_filepath = os.path.join(input_dir, filename)
            output_filepath = os.path.join(output_dir, filename)
            futures.append(executor.submit(process_single_file, input_filepath, output_filepath, api))
            
        for future in as_completed(futures):
            try:
                audio_id, success, elapsed = future.result()
                if success:
                    success_count += 1
                    total_time += elapsed
                else:
                    failure_count += 1
            except Exception as e:
                logger.error(f"Worker exception: {e}")
                failure_count += 1

    logger.info(f"Summary Generation Complete. Success: {success_count}, Failed: {failure_count}, Target output dir: {output_dir}")

if __name__ == "__main__":
    main()
